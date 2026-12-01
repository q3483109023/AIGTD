"""Post-processing controls for fixed E2; no training or Novel tuning."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from scripts.experiment_e2_selective_context import load_strict_pair, predict_rule, metrics
from scripts.validate_e2_fixed_rule_novel import load_novel_pair, make_unique_protocols

def choose_threshold(frame):
    y = frame.y_true.to_numpy(int)
    c = frame.context_p_machine.to_numpy(float)
    # Predeclared grid, no evaluation labels. Tie-break: closest to 0.5, then smaller.
    grid = np.arange(50,100,1)/100
    return float(max(grid,key=lambda t:(metrics(y,(c>=t).astype(float))["macro_f1"],-abs(t-.5),-t)))

def evaluate(name, frame, threshold):
    y=frame.y_true.to_numpy(int)
    s=frame.sentence_p_machine.to_numpy(float)
    c=frame.context_p_machine.to_numpy(float)
    L=frame.target_words.to_numpy(int)
    rules={"context_0.5":c,"context_oof_threshold":(c>=threshold).astype(float),
           "human_veto_no_length":np.where((c>=.5)&(s<.5),s,c),
           "human_veto_20":predict_rule("long_human_veto_20",s,c,L)}
    return [{"protocol":name,"method":k,"threshold":threshold if k=="context_oof_threshold" else .5,**metrics(y,v)} for k,v in rules.items()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,default=Path("results/context_oof"))
    p.add_argument("--output-dir",type=Path,default=Path("results/e2_threshold_length_controls"))
    a=p.parse_args()
    oof=load_strict_pair(a.input_dir)
    assert len(oof)==52864
    t=choose_threshold(oof)
    rows=evaluate("oof_training_diagnostic",oof,t)
    x,y,source=load_novel_pair(a.input_dir)
    for name,frame in make_unique_protocols(x,y,source).items():
        assert len(frame)==11682
        rows+=evaluate(name,frame,t)
    out=pd.DataFrame(rows)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    out.to_csv(a.output_dir/"metrics.csv",index=False)
    (a.output_dir/"protocol.json").write_text(json.dumps({"threshold":t,"grid":"0.50 to 0.99, step 0.01","selection":"maximize OOF macro-F1; tie nearest 0.5 then smaller","novel_used_for_threshold":False},indent=2))
    print(out[["protocol","method","threshold","macro_f1","human_fpr","machine_recall","fp_human_to_machine","fn_machine_to_human"]].to_csv(index=False))
if __name__=="__main__":
    main()
