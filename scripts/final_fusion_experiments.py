#!/usr/bin/env python3
"""CPU-only final fusion comparisons using cached fold-matched predictions."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

from scripts.train_oof_fusion import metrics_dict, normalize_sentence
from scripts.analyze_stacking_errors import word_count

FEATURES = ["svm_z", "roberta_z"]
MODELS = ["SVM", "RoBERTa", "Equal Fusion", "SVM Veto", "Stacking", "Weighted Stacking"]
COLORS = dict(zip(MODELS, ["#7F8C9A", "#4477AA", "#CCBB44", "#AA6677", "#228833", "#66CCEE"]))
BUCKETS = ["0-8", "9-15", "16-25", "26-40", "41+"]

def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def write_csv(df, path):
    # Preserve full precision in machine-readable files; report tables are rounded separately.
    df.to_csv(path, index=False, encoding="utf-8-sig")

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def require(ok, message):
    if not bool(ok):
        raise ValueError(message)

def check_table(df, row_id, source, folds):
    cols = [row_id, source, "text", "y_true", "label_id", "fold", *FEATURES]
    require(set(cols) <= set(df.columns), f"Missing fields: {set(cols)-set(df.columns)}")
    require(df[row_id].notna().all() and df[row_id].is_unique, f"Invalid {row_id}")
    require(df[source].notna().all(), f"Missing {source}")
    require(df["y_true"].isin([0, 1]).all() and df["y_true"].eq(df["label_id"]).all(), "Invalid labels")
    require(set(df["fold"]) == set(range(folds)), "Invalid folds")
    require(np.isfinite(df[FEATURES].to_numpy(float)).all(), "Nonfinite scores")
    require(df.groupby(source)["fold"].nunique().max() == 1, "Source group crosses folds")
    normalized = df["text"].map(normalize_sentence)
    if "norm_text" in df:
        require(normalized.eq(df["norm_text"].fillna("")).all(), "Normalized text mismatch")
    df["norm_text"] = normalized

def threshold(y, score, candidates, target):
    """Exact grid search using sorted scores; >= rule and original tie-break."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    order = np.argsort(score, kind="stable")
    sorted_score, labels = score[order], y[order]
    prefix = np.r_[0, np.cumsum(labels)]
    pos, neg = int(y.sum()), len(y)-int(y.sum())
    rows, best_t, best_f1 = [], float(candidates[0]), -1.0
    for t in candidates:
        i = int(np.searchsorted(sorted_score, t, side="left"))
        fn, tp = int(prefix[i]), pos-int(prefix[i])
        tn, fp = i-fn, neg-(i-fn)
        f1 = 0.5*((2*tp/max(2*tp+fp+fn, 1))+(2*tn/max(2*tn+fp+fn, 1)))
        rows.append({"threshold":float(t), "macro_f1":f1, "accuracy":(tn+tp)/len(y)})
        if f1 > best_f1+1e-12 or (abs(f1-best_f1)<=1e-12 and abs(t-target)<abs(best_t-target)):
            best_t, best_f1 = float(t), f1
    return best_t, pd.DataFrame(rows)

def crossfit(oof, novel, cfg, weighted):
    p_oof = np.full(len(oof), np.nan)
    p_novel = np.full(len(novel), np.nan)
    models, coef = {}, []
    for k in range(cfg["n_splits"]):
        held = oof["fold"].eq(k)
        train = oof.loc[~held].copy()
        train = train.loc[~train["norm_text"].isin(set(oof.loc[held, "norm_text"]))]
        require(train["y_true"].nunique()==2, f"Meta-fold {k}: missing class")
        w = np.ones(len(train))
        if weighted:
            w = 1.0/train.groupby("norm_text")["norm_text"].transform("size").to_numpy(float)
            w /= w.mean()
        lr = LogisticRegression(C=cfg["logistic_C"], max_iter=3000, solver="lbfgs", random_state=cfg["seed"])
        lr.fit(train[FEATURES].to_numpy(float), train["y_true"].to_numpy(int),
               sample_weight=w if weighted else None)
        p_oof[held.to_numpy()] = lr.predict_proba(oof.loc[held, FEATURES].to_numpy(float))[:,1]
        mask = novel["fold"].eq(k)
        p_novel[mask.to_numpy()] = lr.predict_proba(novel.loc[mask, FEATURES].to_numpy(float))[:,1]
        models[k] = lr
        coef.append({"method":"Weighted Stacking" if weighted else "Stacking", "fold":k,
                     "w_svm":lr.coef_[0,0], "w_roberta":lr.coef_[0,1], "bias":lr.intercept_[0],
                     "meta_train_n":len(train), "unique_text_n":train["norm_text"].nunique(),
                     "weight_sum":float(w.sum()), "weight_min":float(w.min()), "weight_max":float(w.max())})
    require(np.isfinite(p_oof).all() and np.isfinite(p_novel).all(), "Missing meta predictions")
    return p_oof, p_novel, models, coef

def scores(df, stack, weighted):
    return {"SVM":df["svm_z"].to_numpy(float), "RoBERTa":df["roberta_z"].to_numpy(float),
            "Equal Fusion":df[FEATURES].mean(axis=1).to_numpy(float),
            # Preserve the legacy continuous ranking proxy, not a calibrated probability.
            "SVM Veto":df[FEATURES].min(axis=1).to_numpy(float),
            "Stacking":stack, "Weighted Stacking":weighted}

def predictions(df, sc, t):
    pred = {m:(s>=t[m]).astype(int) for m,s in sc.items() if m!="SVM Veto"}
    pred["SVM Veto"] = ((df["svm_z"].to_numpy(float)>=t["veto_svm_z"]) &
                        (df["roberta_z"].to_numpy(float)>=t["veto_roberta_z"])).astype(int)
    return pred

def evaluate(df, sc, pred, split, group="overall", name="all"):
    return [{"split":split,"group_type":group,"group":name,"model":m,
             **metrics_dict(df["y_true"].to_numpy(int), pred[m], sc[m])} for m in MODELS]

def bootstrap(df, pred, reps, seed, cluster):
    codes, ids = pd.factorize(df[cluster], sort=True)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=reps)
    y = df["y_true"].to_numpy(int)
    vals = {}
    for m in MODELS:
        p = pred[m]
        counts = np.stack([np.bincount(codes, weights=((y==a)&(p==b)).astype(int),
                       minlength=len(ids)) for a,b in [(0,0),(0,1),(1,0),(1,1)]], axis=1)
        tn,fp,fn,tp = (weights @ counts).T
        vals[m] = {"macro_f1":.5*(2*tn/np.maximum(2*tn+fp+fn,1)+2*tp/np.maximum(2*tp+fp+fn,1)),
                   "accuracy":(tn+tp)/np.maximum(tn+fp+fn+tp,1)}
    rows=[]
    for a,b in [("Stacking",m) for m in MODELS[:4]]+[("Weighted Stacking","Stacking")]:
        for metric in ["macro_f1","accuracy"]:
            d=vals[a][metric]-vals[b][metric]
            rows.append({"cluster_unit":cluster,"comparison":f"{a} minus {b}","metric":metric,
                         "clusters":len(ids),"reps":reps,"mean_difference":d.mean(),
                         "ci95_low":np.quantile(d,.025),"ci95_high":np.quantile(d,.975),
                         "fraction_gt_zero":(d>0).mean()})
    return rows

def save_fig(fig, out, name):
    fig.tight_layout()
    fig.savefig(out/f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out/f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

def figures(metrics, boot, error, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42})
    overall=metrics.query("split == 'novel_validation_fold_matched' and group_type == 'overall'").set_index("model")
    def bars(frame, groups, methods, name, ylabel="Macro-F1"):
        fig,ax=plt.subplots(figsize=(max(6.5, len(groups)*2.2),4))
        x=np.arange(len(groups)); width=.78/len(methods)
        for j,m in enumerate(methods):
            v=[float(frame.loc[(g,m),"value"]) for g in groups]
            b=ax.bar(x+(j-(len(methods)-1)/2)*width,v,width,color=COLORS[m],label=m)
            ax.bar_label(b,fmt="%.3f",fontsize=8,padding=2,rotation=0 if len(methods)<4 else 90)
        ax.set_xticks(x,groups); ax.set_ylim(0,1.14); ax.set_ylabel(ylabel)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=min(3,len(methods)),frameon=False)
        save_fig(fig,out,name)
    main=overall.loc[MODELS[:5],["accuracy","macro_f1"]].reset_index().melt(id_vars="model",var_name="metric",value_name="value")
    bars(main.set_index(["metric","model"]),["accuracy","macro_f1"],MODELS[:5],"fig01_model_comparison","Score")
    b=boot[(boot["cluster_unit"]=="article_id")&(boot["metric"]=="macro_f1")].reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(8,3.8))
    for i,r in b.iterrows():
        ax.plot([100*r.ci95_low,100*r.ci95_high],[i,i],color="#228833",lw=2)
        ax.scatter(100*r.mean_difference,i,color="#228833",zorder=3)
    ax.axvline(0,color=".4",ls="--"); ax.set_yticks(range(len(b)),b["comparison"])
    ax.invert_yaxis(); ax.set_xlabel("Macro-F1 difference (percentage points), 95% cluster bootstrap CI")
    save_fig(fig,out,"fig03_bootstrap_ci")
    fig,axes=plt.subplots(1,2,figsize=(7,3.3))
    for ax,m in zip(axes,["RoBERTa","Stacking"]):
        r=overall.loc[m]; cm=np.array([[r.tn,r.fp],[r.fn,r.tp]],int)
        rates=cm/cm.sum(axis=1,keepdims=True)
        ax.imshow(rates,cmap="Blues",vmin=0,vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f"{cm[i,j]:,}\n{rates[i,j]:.1%}",ha="center",va="center",
                        color="white" if rates[i,j]>.55 else "black")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Human","Machine"],yticklabels=["Human","Machine"],
               xlabel="Predicted",ylabel="True",title=m)
    save_fig(fig,out,"fig04_confusion_matrices")
    dom=metrics.query("split == 'novel_validation_fold_matched' and group_type == 'domain'").copy()
    dom["label"]=dom["group"]+" (n="+dom["n"].astype(str)+")"
    dm=dom.rename(columns={"macro_f1":"value"}).set_index(["label","model"])
    if len(dom):
        bars(dm,dom["label"].unique().tolist(),["RoBERTa","Equal Fusion","SVM Veto","Stacking"],"fig05_domain_comparison")
    length=metrics.query("split == 'novel_validation_fold_matched' and group_type == 'length'")
    groups=[g for g in BUCKETS if g in set(length["group"])]
    if groups:
        fig,ax=plt.subplots(figsize=(7,4))
        for m in ["RoBERTa","Stacking"]:
            r=length[length.model.eq(m)].set_index("group").loc[groups]
            ax.plot(groups,r["macro_f1"],marker="o",label=m,color=COLORS[m])
        n=length[length.model.eq("Stacking")].set_index("group").loc[groups,"n"]
        ax.set_xticks(range(len(groups)),[f"{g}\n(n={v})" for g,v in zip(groups,n)])
        ax.set_xlabel("Sentence length (words)"); ax.set_ylabel("Macro-F1"); ax.set_ylim(0,1.04); ax.legend(frameon=False)
        save_fig(fig,out,"fig06_length_analysis")
    fig,ax=plt.subplots(figsize=(6.5,3.7))
    e=error.iloc[0]
    v=[e.corrected,-e.introduced,e.net_corrected]
    bars_=ax.bar(["Corrected","Introduced","Net corrected"],v,color=["#228833","#AA6677","#4477AA"])
    ax.bar_label(bars_,fmt="%d",padding=3); ax.axhline(0,color=".4"); ax.set_ylabel("Sentences")
    ax.set_ylim(min(v)*1.2,max(v)*1.2)
    save_fig(fig,out,"fig07_error_correction")
    dup=pd.concat([overall.reset_index().assign(group="Overall"),
          dom[dom.group.str.lower().eq("news")].assign(group="News")],ignore_index=True)
    d=dup.rename(columns={"macro_f1":"value"}).set_index(["group","model"])
    bars(d,dup["group"].unique().tolist(),["Stacking","Weighted Stacking"],"fig08_duplicate_weighting")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion-dir",type=Path,default=Path("results/oof_fusion"))
    parser.add_argument("--output-dir",type=Path,default=Path("results/final_experiments/seed_42"))
    parser.add_argument("--bootstrap-reps",type=int,default=2000)
    args=parser.parse_args()
    start=time.monotonic()
    src,out=args.fusion_dir,args.output_dir
    paths={key:src/name for key,name in [("oof","oof_meta_predictions.csv"),("novel","novel_fusion_predictions.csv"),
                                          ("config","fusion_config.json"),("normalization","score_normalization.json")]}
    for p in paths.values():
        require(p.is_file(),f"Missing input: {p}")
    cfg=json.loads(paths["config"].read_text())
    require(args.bootstrap_reps>=100,"Need at least 100 bootstrap repetitions")
    require(src.resolve()!=out.resolve(),"Output must not overwrite cached fusion results")
    out.mkdir(parents=True,exist_ok=True)
    # Remove stale completion flag before any rerun.
    (out/"COMPLETE.json").unlink(missing_ok=True)
    oof=pd.read_csv(paths["oof"],low_memory=False).sort_values("oof_row_id").reset_index(drop=True)
    novel=pd.read_csv(paths["novel"],low_memory=False).sort_values("novel_row_id").reset_index(drop=True)
    check_table(oof,"oof_row_id","source_article_id",cfg["n_splits"])
    check_table(novel,"novel_row_id","article_id",cfg["n_splits"])
    require(novel["fold"].eq(novel["assigned_fold"]).all(),"Novel fold mismatch")
    require(not set(oof["source_article_id"].astype(str)) & set(novel["article_id"].astype(str)), "Source overlap")
    require(not set(oof["norm_text"]) & set(novel["norm_text"]), "Exact text overlap")
    # Confirm cached z-scores actually use OOF-fitted normalization.
    stats=json.loads(paths["normalization"].read_text())
    for df in [oof,novel]:
        for k in range(cfg["n_splits"]):
            mask=df["fold"].eq(k)
            for model,raw,z in [("svm","svm_decision_score","svm_z"),("roberta","roberta_logit_margin","roberta_z")]:
                s=stats[model][str(k)]
                require(np.allclose(df.loc[mask,z],(df.loc[mask,raw]-s["mean"])/s["std"],rtol=1e-7,atol=1e-8),"Z-score mismatch")
    a,b,standard,coef=crossfit(oof,novel,cfg,False)
    c,d,weighted,wcoef=crossfit(oof,novel,cfg,True)
    # Ordinary stacking must reproduce the already archived baseline.
    require(np.allclose(a,oof["stacker_p_machine_oof"],rtol=1e-4,atol=1e-5),"OOF stacking reproduction failed")
    require(np.allclose(b,novel["stacker_p_machine"],rtol=1e-4,atol=1e-5),"Novel stacking reproduction failed")
    oscore, nscore=scores(oof,a,c),scores(novel,b,d)
    t={"SVM":cfg["svm_threshold_z"],"RoBERTa":cfg["roberta_threshold_z"],
       "Stacking":cfg["stacker_threshold"],"veto_svm_z":cfg["veto_svm_z_threshold"],
       "veto_roberta_z":cfg["veto_roberta_z_threshold"]}
    grids=[]
    for m,grid,target in [("Equal Fusion",np.linspace(-4,4,401),0.),("Weighted Stacking",np.linspace(.01,.99,197),.5)]:
        t[m],g=threshold(oof["y_true"],oscore[m],grid,target)
        grids.append(g.assign(model=m))
    op,npred=predictions(oof,oscore,t),predictions(novel,nscore,t)
    for df,p,cols in [(oof,op,{"SVM":"svm_pred_oof_threshold","RoBERTa":"roberta_pred_oof_threshold",
                   "Stacking":"stacker_pred_oof","SVM Veto":"veto_pred_oof"}),
                  (novel,npred,{"SVM":"svm_pred_oof_threshold","RoBERTa":"roberta_pred_oof_threshold",
                   "Stacking":"stacker_pred","SVM Veto":"veto_pred"})]:
        for m,col in cols.items():
            require(np.array_equal(p[m],df[col].to_numpy(int)),f"Saved baseline prediction mismatch: {m}")
    rows=evaluate(oof,oscore,op,"oof_crossfit_diagnostic")
    rows+=evaluate(novel,nscore,npred,"novel_validation_fold_matched")
    novel["length_bucket"]=pd.cut(novel["text"].map(word_count),[-1,8,15,25,40,np.inf],labels=BUCKETS)
    for col,kind in [("domain","domain"),("length_bucket","length")]:
        for name,g in novel.groupby(col,observed=True):
            idx=g.index.to_numpy()
            rows+=evaluate(g,{m:s[idx] for m,s in nscore.items()},{m:p[idx] for m,p in npred.items()},
                           "novel_validation_fold_matched",kind,str(name))
    metrics=pd.DataFrame(rows)
    boot=pd.DataFrame(bootstrap(novel,npred,args.bootstrap_reps,42,"article_id")+
                      bootstrap(novel,npred,args.bootstrap_reps,43,"article_key"))
    y=novel["y_true"].to_numpy(int)
    r,s=npred["RoBERTa"]==y,npred["Stacking"]==y
    cases=np.select([r&s,~r&s,r&~s],["both_correct","corrected","introduced"],default="both_wrong")
    errors=pd.DataFrame([{"both_correct":int((r&s).sum()),"corrected":int((~r&s).sum()),
                          "introduced":int((r&~s).sum()),"both_wrong":int((~r&~s).sum()),
                          "net_corrected":int(s.sum()-r.sum())}])
    write_csv(metrics,out/"metrics.csv")
    report=metrics.copy()
    floats=report.select_dtypes(include="float").columns
    report[floats]=report[floats].round(4)
    write_csv(report,out/"report_metrics.csv")
    write_csv(boot,out/"bootstrap.csv")
    write_csv(errors,out/"error_correction.csv")
    write_csv(pd.DataFrame(coef+wcoef),out/"fusion_coefficients.csv")
    write_csv(pd.concat(grids,ignore_index=True),out/"threshold_search.csv")
    write_json(out/"thresholds.json",t)
    for name,df,sc,pred,id_col,source in [("oof",oof,oscore,op,"oof_row_id","source_article_id"),
                                         ("novel",novel,nscore,npred,"novel_row_id","article_id")]:
        keep=[id_col,source,"article_key","fold","y_true"]
        if "domain" in df: keep.append("domain")
        save=df[keep].copy()
        for m in MODELS:
            save[m+"_score"]=sc[m]
            save[m+"_pred"]=pred[m]
        if name=="novel": save["comparison_group"]=cases
        write_csv(save,out/f"{name}_predictions.csv")
    case=novel[["novel_row_id","article_id","domain","text","y_true"]].copy()
    case["comparison_group"]=cases
    case["roberta_pred"]=npred["RoBERTa"]
    case["stacking_pred"]=npred["Stacking"]
    case["svm_z"]=novel["svm_z"]
    case["roberta_z"]=novel["roberta_z"]
    write_csv(case[case.comparison_group.isin(["corrected","introduced"])].groupby("comparison_group").head(3),
              out/"case_examples.csv")
    joblib.dump({"standard_models":standard,"weighted_models":weighted,"thresholds":t,
                 "score_stats":stats,"config":cfg},out/"fusion_models.joblib")
    figures(metrics,boot,errors,out/"figures")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    manifest={"git_commit":commit,"inputs":{k:{"path":str(p),"sha256":digest(p)} for k,p in paths.items()},
              "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
              "sklearn":sklearn.__version__,"matplotlib":matplotlib.__version__,
              "training_seed":cfg["seed"],"n_splits":cfg["n_splits"],"oof_n":len(oof),"novel_n":len(novel),
              "bootstrap_reps":args.bootstrap_reps,"elapsed_seconds":time.monotonic()-start,
              "threshold_selection":"training-side OOF only; cached original thresholds for original methods",
              "ranking_scores":"SVM and RoBERTa fold-specific z; Veto min(z) legacy ranking proxy",
              "weighting":"inverse normalized text frequency within purged meta-training subset, mean weight 1",
              "limitations":"Novel is development validation; OOF threshold-selection diagnostics are not independent. Base OOF features can share training data across folds; meta cross-fitting is not nested end-to-end CV. Cross-source duplicate dependence may remain.",
              "status":"complete"}
    write_json(out/"manifest.json",manifest)
    summary=metrics.query("split == 'novel_validation_fold_matched' and group_type in ['overall','domain']")
    cols=["group","model","n","accuracy","macro_f1","f1_human","f1_machine","fp","fn","roc_auc"]
    (out/"summary.txt").write_text(summary[cols].to_string(index=False,float_format=lambda x:f"{x:.4f}")+
                                   "\n\n"+errors.to_string(index=False)+"\n",encoding="utf-8")
    write_json(out/"COMPLETE.json",{"status":"complete","manifest":"manifest.json"})
    print((out/"summary.txt").read_text())
    print(f"COMPLETE: {out}")

if __name__=="__main__":
    main()
