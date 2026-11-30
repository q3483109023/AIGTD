#!/usr/bin/env python3
"""Repeat the existing fixed-split OOF experiment; archive aggregate results only."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.final_fusion_experiments import digest, require, write_json, write_csv, save_fig, COLORS, MODELS
from scripts.train_oof_fusion import normalize_sentence

ROOT = Path("results/final_experiments")
LOCAL = Path("outputs/final_multiseed")
SEEDS = [42, 2024, 3407]
BASE = Path("results/oof_fusion")
FOLDS = Path("data/oof_folds")
CONFIG = Path("configs/experiment.yaml")
SPLIT = "novel_validation_fold_matched"

def read(path):
    return pd.read_csv(path, low_memory=False)

def same_rows(a,b,key,columns,context):
    a=a.set_index(key).sort_index()[columns]
    b=b.set_index(key).sort_index()[columns]
    require(a.index.is_unique and b.index.is_unique, f"{context}: duplicate IDs")
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=True)

def verify_folds():
    original=read(BASE/"oof_meta_predictions.csv")
    novel=read(BASE/"novel_fusion_predictions.csv")
    columns=["source_article_id","article_key","text","label_id"]
    paths=[FOLDS/"manifest.json",FOLDS/"novel_validation.csv"]
    for k in range(5):
        fold=FOLDS/f"fold_{k}"
        train,val=read(fold/"train.csv"),read(fold/"validation.csv")
        paths += [fold/"train.csv",fold/"validation.csv"]
        expected_val=original[original.fold.eq(k)]
        normalized=set(expected_val.text.map(normalize_sentence))
        expected_train=original[~original.fold.eq(k)]
        expected_train=expected_train[~expected_train.text.map(normalize_sentence).isin(normalized)]
        same_rows(expected_val,val,"oof_row_id",columns,f"validation fold {k}")
        same_rows(expected_train,train,"oof_row_id",columns,f"train fold {k}")
        # Batch order influences optimization; require original OOF row order.
        require(train.oof_row_id.is_monotonic_increasing and val.oof_row_id.is_monotonic_increasing,
                f"Fold {k} order changed")
    same_rows(novel,read(FOLDS/"novel_validation.csv"),"novel_row_id",
              ["article_id","article_key","text","label_id"],"Novel")
    require(len(original)==52864 and len(novel)==11682,"Unexpected baseline sizes")
    return {str(p):digest(p) for p in paths}

def run_stage(name, args, work, expected, signature):
    marker=work/f"{name}.done.json"
    if marker.exists():
        old=json.loads(marker.read_text())
        require(old["signature"]==signature, f"{name}: changed inputs; preserve existing results and use fresh work directory")
        require(all(p.is_file() and digest(p)==old["outputs"].get(str(p)) for p in expected),
                f"{name}: completed outputs missing or changed")
        print(f"[REUSE] {name}",flush=True)
        return
    cmd=[sys.executable,"-m",*args]
    print("[RUN] "+" ".join(cmd),flush=True)
    start=time.monotonic()
    # Store logs only in the ignored local work directory; subprocess fails fast.
    with (work/f"{name}.log").open("w",encoding="utf-8") as log:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            print(line,end="",flush=True)
            log.write(line); log.flush()
        require(proc.wait()==0,f"{name} failed; see {work/name}.log")
    require(all(p.is_file() for p in expected),f"{name}: missing output")
    write_json(marker,{"signature":signature,"elapsed_seconds":time.monotonic()-start,
                       "outputs":{str(p):digest(p) for p in expected}})

def run_seed(seed,fold_hashes,device):
    work=LOCAL/f"seed_{seed}"
    work.mkdir(parents=True,exist_ok=True)
    out=ROOT/f"seed_{seed}"
    out.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load(CONFIG.read_text())
    require(cfg["project"]["random_seed"]==42,"Original configuration changed")
    cfg["project"]["random_seed"]=seed
    config=work/"experiment.yaml"
    config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
    oof=work/"oof"; fusion=work/"fusion"; models=work/"models"
    base_config=json.loads((BASE/"fusion_config.json").read_text())
    sig={"seed":seed,"fold_hashes":fold_hashes,"config_sha256":digest(config),"epochs":3,
         "device":device,"code_sha256":{p:digest(Path(p)) for p in [
             "scripts/train_svm_oof.py","scripts/train_roberta_oof.py",
             "scripts/train_oof_fusion.py","scripts/final_fusion_experiments.py"]}}
    common=["--config",str(config.resolve()),"--folds-dir",str(FOLDS),"--output-dir",str(oof),"--n-splits","5"]
    run_stage("svm",["scripts.train_svm_oof",*common,"--model-dir",str(models/"svm")],work,
              [oof/"svm_oof_predictions.csv",oof/"svm_novel_fold_predictions.csv"]+
              [models/"svm"/f"svm_fold_{k}.joblib" for k in range(5)],sig)
    run_stage("roberta",["scripts.train_roberta_oof",*common,"--model-dir",str(models/"roberta"),
                         "--epochs","3","--device",device],work,
              [oof/"roberta_oof_predictions.csv",oof/"roberta_novel_fold_predictions.csv"]+
              [models/"roberta"/f"roberta_fold_{k}"/"oof_metadata.json" for k in range(5)],sig)
    run_stage("fusion",["scripts.train_oof_fusion","--oof-dir",str(oof),"--folds-dir",str(FOLDS),
                        "--output-dir",str(fusion),"--n-splits","5","--c",str(base_config["logistic_C"]),
                        "--seed",str(seed),"--veto-grid-size","31"],work,
              [fusion/p for p in ["oof_meta_predictions.csv","novel_fusion_predictions.csv",
                                 "fusion_config.json","score_normalization.json","fusion_models.joblib"]],sig)
    same_rows(read(BASE/"novel_fusion_predictions.csv"),read(fusion/"novel_fusion_predictions.csv"),
              "novel_row_id",["article_id","article_key","text","label_id","assigned_fold"],f"seed {seed} Novel")
    same_rows(read(BASE/"oof_meta_predictions.csv"),read(fusion/"oof_meta_predictions.csv"),
              "oof_row_id",["source_article_id","article_key","text","label_id","fold"],f"seed {seed} OOF")
    run_stage("report",["scripts.final_fusion_experiments","--fusion-dir",str(fusion),"--output-dir",str(out)],work,
              [out/"COMPLETE.json",out/"metrics.csv",out/"manifest.json",out/"thresholds.json",
               out/"bootstrap.csv",out/"fusion_coefficients.csv"],sig)
    stage_times={n:json.loads((work/f"{n}.done.json").read_text())["elapsed_seconds"]
                 for n in ["svm","roberta","fusion","report"]}
    write_json(out/"training_protocol.json",{**sig,"stage_seconds":stage_times,
                "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                "note":"Seed k uses base seed + fold; split seed unchanged. Checkpoints and raw predictions local."})
    print(f"[COMPLETE] seed {seed}",flush=True)

def summarize():
    out=ROOT/"multiseed"
    out.mkdir(parents=True,exist_ok=True)
    (out/"COMPLETE.json").unlink(missing_ok=True)
    frames=[]
    for seed in SEEDS:
        folder=ROOT/f"seed_{seed}"
        if not (folder/"COMPLETE.json").is_file():
            print(f"[PENDING] seed {seed}",flush=True)
            continue
        if seed!=42 and not (folder/"training_protocol.json").is_file():
            print(f"[PENDING] seed {seed} protocol",flush=True)
            continue
        manifest=json.loads((folder/"manifest.json").read_text())
        require(manifest["training_seed"]==seed and manifest["novel_n"]==11682
                and manifest["oof_n"]==52864,f"Invalid manifest seed {seed}")
        d=read(folder/"metrics.csv")
        d=d[(d.split==SPLIT)&((d.group_type=="overall")|((d.group_type=="domain")&(d.group=="news")))].copy()
        require(len(d)==12 and set(d.model)==set(MODELS),"Missing aggregate metrics")
        d["seed"]=seed
        frames.append(d)
    require(frames,"No complete seed results")
    data=pd.concat(frames,ignore_index=True)
    write_csv(data,out/"per_seed_metrics.csv")
    measures=["accuracy","macro_f1","f1_human","f1_machine","roc_auc","average_precision","fp","fn"]
    rows=[]; pairs=[]
    for (group,model),g in data.groupby(["group","model"]):
        row={"group":group,"model":model,"seeds":len(g)}
        for m in measures:
            row[m+"_mean"]=g[m].mean()
            row[m+"_std"]=g[m].std(ddof=1)
        rows.append(row)
    for (group,seed),g in data.groupby(["group","seed"]):
        g=g.set_index("model")
        for a,b in [("Stacking","RoBERTa"),("Equal Fusion","RoBERTa"),("SVM Veto","RoBERTa"),
                    ("Stacking","Equal Fusion"),("Stacking","SVM Veto"),("Weighted Stacking","Stacking")]:
            pairs.append({"group":group,"seed":seed,"comparison":f"{a} minus {b}",
                          "macro_f1_delta":g.loc[a,"macro_f1"]-g.loc[b,"macro_f1"],
                          "accuracy_delta":g.loc[a,"accuracy"]-g.loc[b,"accuracy"]})
    paired=pd.DataFrame(pairs)
    write_csv(paired,out/"paired_deltas.csv")
    write_csv(pd.DataFrame(rows),out/"mean_std.csv")
    ps=paired.groupby(["group","comparison"]).agg(
        seeds=("seed","size"),macro_f1_mean=("macro_f1_delta","mean"),macro_f1_std=("macro_f1_delta","std"),
        accuracy_mean=("accuracy_delta","mean"),accuracy_std=("accuracy_delta","std"),
        wins=("macro_f1_delta",lambda x:int((x>0).sum())),
        ties=("macro_f1_delta",lambda x:int((x==0).sum())),
        losses=("macro_f1_delta",lambda x:int((x<0).sum()))).reset_index()
    write_csv(ps,out/"paired_summary.csv")
    if len(frames)==3:
        fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=False)
        methods=["RoBERTa","Equal Fusion","SVM Veto","Stacking"]
        for ax,group,title in zip(axes,["all","news"],["Overall (n=11,682)","News (n=743)"]):
            g=data[data.group.eq(group)]
            for i,m in enumerate(methods):
                v=g[g.model.eq(m)].set_index("seed").loc[SEEDS,"macro_f1"].to_numpy()
                ax.scatter(i+np.array([-.08,0,.08]),v,color=COLORS[m],alpha=.85)
                ax.errorbar(i,v.mean(),yerr=v.std(ddof=1),fmt="D",color="black",capsize=4,ms=4)
            ax.set_xticks(range(len(methods)),methods,rotation=20,ha="right")
            ax.set_title(title); ax.set_ylabel("Macro-F1")
            ax.grid(axis="y",alpha=.2)
        fig.suptitle("Three training seeds: individual scores and mean +/- sample SD")
        save_fig(fig,out,"fig02_multiseed_stability")
        write_json(out/"COMPLETE.json",{"seeds":SEEDS,"status":"complete",
                   "note":"Fixed split; three paired training repetitions; not independent datasets."})
    print(ps.to_string(index=False,float_format=lambda x:f"{x:.4f}"),flush=True)
    print(f"[SUMMARY] {out}",flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds",type=int,nargs="+",choices=[2024,3407],default=[2024,3407])
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--summary-only",action="store_true")
    args=ap.parse_args()
    if not args.summary_only:
        require((ROOT/"seed_42"/"COMPLETE.json").is_file(),"Missing seed 42 results")
        hashes=verify_folds()
        print("[PASS] All five training/validation splits and Novel match seed 42",flush=True)
        for seed in args.seeds:
            run_seed(seed,hashes,args.device)
    summarize()

if __name__=="__main__":
    main()
