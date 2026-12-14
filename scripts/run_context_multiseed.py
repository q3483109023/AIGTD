#!/usr/bin/env python3
"""Fixed-split E2 training-seed repetitions; publish aggregate metrics only."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.experiment_e2_selective_context import load_strict_pair, metrics, require
from scripts.validate_e2_fixed_rule_novel import load_novel_pair, make_unique_protocols
from scripts.e2_threshold_length_controls import choose_threshold, evaluate

SEEDS = (42, 2024, 3407)
PROTOCOLS = ("oof_training_diagnostic", "novel_five_fold_mean", "novel_source_fold_matched")
METHODS = ("sentence_matched", "context_0.5", "human_veto_20",
           "human_veto_no_length", "context_fixed_0.99", "context_oof_threshold")
MEASURES = ("accuracy", "macro_f1", "f1_human", "f1_machine", "human_fpr",
            "machine_recall", "fp_human_to_machine", "fn_machine_to_human", "threshold")
FOLDS = Path("data/context_oof_folds")
BASE = Path("results/context_oof")
CONFIG = Path("configs/experiment.yaml")
REFERENCE = Path("report/assets/e2_threshold_length_controls.csv")
WORK = Path("outputs/e2_multiseed")
RESULTS = Path("results/e2_multiseed")
MODELS = {"sentence_matched": "text", "context": "context_text"}
CODE = ("train_context_oof.py", "prepare_context_oof_folds.py",
        "experiment_e2_selective_context.py", "validate_e2_fixed_rule_novel.py",
        "e2_threshold_length_controls.py", "train_oof_fusion.py",
        "audit_context_oof_independently.py", "run_context_multiseed.py")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return pd.read_csv(path, low_memory=False, encoding="utf-8-sig")


def json_write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def csv_write(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def pred_paths(folder, model):
    return [folder / f"{model}_oof_predictions.csv",
            folder / f"{model}_novel_fold_predictions.csv"]


def match_rows(expected, actual, keys, name):
    # Compare row identity, labels and both input representations, not scores.
    cols = ["text", "context_text", "label_id", "article_key", "sentence_index"]
    source = next((c for c in ("source_article_id", "article_id")
                   if c in expected and c in actual), None)
    require(source is not None, f"{name}: missing shared source ID")
    cols += [source]
    cols = list(dict.fromkeys(cols))
    require(set(keys + cols) <= set(expected) and set(keys + cols) <= set(actual),
            f"{name}: required identity columns missing")
    a = expected.set_index(keys).sort_index()[cols].astype(str)
    b = actual.set_index(keys).sort_index()[cols].astype(str)
    require(a.index.is_unique and b.index.is_unique, f"{name}: duplicate IDs")
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True,
                                  obj=name)


def baseline_frames():
    oof = load_strict_pair(BASE)
    a, b, source = load_novel_pair(BASE)
    require(len(oof) == 52864 and len(a) == len(b) == 58410, "Baseline row count mismatch")
    return oof, a, b, source


def compute(folder):
    oof = load_strict_pair(folder)
    require(len(oof) == 52864, "OOF row count mismatch")
    a, b, source = load_novel_pair(folder)
    require(len(a) == len(b) == 58410, "Novel prediction count mismatch")
    threshold = choose_threshold(oof)
    frames = {"oof_training_diagnostic": oof, **make_unique_protocols(a, b, source)}
    rows = []
    for name, frame in frames.items():
        require(len(frame) == (52864 if name == PROTOCOLS[0] else 11682),
                f"{name}: unique target count mismatch")
        y = frame.y_true.to_numpy(int)
        s = frame.sentence_p_machine.to_numpy(float)
        c = frame.context_p_machine.to_numpy(float)
        rows.extend(evaluate(name, frame, threshold))
        rows.append({"protocol": name, "method": "sentence_matched", "threshold": .5,
                     **metrics(y, s)})
        rows.append({"protocol": name, "method": "context_fixed_0.99", "threshold": .99,
                     **metrics(y, (c >= .99).astype(float))})
    out = pd.DataFrame(rows)
    validate_metrics(out)
    return out


def validate_metrics(frame):
    require(len(frame) == len(PROTOCOLS) * len(METHODS), "Incomplete metric grid")
    require(not frame.duplicated(["protocol", "method"]).any(), "Duplicate metrics")
    require(set(zip(frame.protocol, frame.method)) ==
            {(p, m) for p in PROTOCOLS for m in METHODS}, "Unexpected metric grid")
    require(np.isfinite(frame[list(MEASURES)].to_numpy(float)).all(), "Nonfinite metrics")
    for p in PROTOCOLS:
        require(frame.loc[frame.protocol.eq(p), "n"].eq(
            52864 if p == PROTOCOLS[0] else 11682).all(), f"{p}: incorrect n")


def verify_historical(out):
    ref = read(REFERENCE)
    idx = ["protocol", "method"]
    cols = ["threshold", "macro_f1", "human_fpr", "machine_recall",
            "fp_human_to_machine", "fn_machine_to_human"]
    a = ref.set_index(idx).sort_index()[cols]
    b = out.set_index(idx).loc[a.index, cols]
    pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-8, atol=1e-9,
                                  obj="Seed 42 archived threshold/length results")


def verify_inputs():
    paths = [FOLDS / "manifest.json", FOLDS / "novel_validation.csv"]
    for k in range(5):
        paths += [FOLDS / f"fold_{k}" / x for x in ("train.csv", "validation.csv")]
    for p in paths:
        require(p.is_file(), f"Missing {p}; run python -m scripts.prepare_context_oof_folds first")
    for model in MODELS:
        for p in pred_paths(BASE, model):
            require(p.is_file(), f"Missing historical seed-42 predictions: {p}")
    manifest = json.loads(paths[0].read_text())
    for key, value in {"n_splits": 5, "context_window": 1, "train_rows": 52864,
                       "novel_validation_rows": 11682}.items():
        require(manifest.get(key) == value, f"Manifest mismatch: {key}")
    checks = manifest.get("checks", {})
    for k in ("every_train_row_in_exactly_one_oof_validation_fold",
              "source_ids_disjoint_per_fold", "article_keys_disjoint_per_fold",
              "training_window_components_disjoint_from_outer_validation_windows",
              "training_window_components_disjoint_from_novel_validation_windows"):
        require(checks.get(k) is True, f"Missing manifest check: {k}")
    # Independently reconstruct the full strict purge, not just validation rows.
    # The temporary audit output is private and avoids races between GPU workers.
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="audit_", dir=WORK) as audit_dir:
        subprocess.run([sys.executable, "-m", "scripts.audit_context_oof_independently",
                        "--folds-dir", str(FOLDS), "--output-dir", audit_dir],
                       check=True, stdout=subprocess.DEVNULL)
        audit = json.loads((Path(audit_dir) / "context_oof_independent_integrity_report.json").read_text())
        require(audit["overall_pass"] and audit["novel_count_matches_handover"],
                "Independent strict-window audit failed")
        require([r["actual_train_rows"] for r in audit["fold_reports"]] ==
                [32516, 32350, 32384, 32784, 32345],
                "Prepared training counts differ from the archived independent audit")
    base_oof = read(pred_paths(BASE, "context")[0])
    base_novel = read(pred_paths(BASE, "context")[1])
    all_val = []
    for k in range(5):
        train = read(FOLDS / f"fold_{k}" / "train.csv")
        val = read(FOLDS / f"fold_{k}" / "validation.csv")
        require(train.oof_row_id.is_monotonic_increasing and val.oof_row_id.is_monotonic_increasing,
                f"Fold {k}: changed row order")
        require(train.fold.ne(k).all() and val.fold.eq(k).all(), f"Fold {k}: invalid membership")
        require(set(train.source_article_id.astype(str)).isdisjoint(val.source_article_id.astype(str)),
                f"Fold {k}: source leakage")
        require(set(train.label_id) == {0, 1}, f"Fold {k}: missing class")
        match_rows(base_oof[base_oof.fold.eq(k)], val, ["oof_row_id", "fold"], f"fold {k} validation")
        expected_train = base_oof[base_oof.oof_row_id.isin(train.oof_row_id)]
        # Original OOF predictions have the validation fold of each row; the
        # prepared candidate training rows retain that original fold ID.
        match_rows(expected_train, train, ["oof_row_id", "fold"], f"fold {k} training subset")
        all_val.append(val)
        print(f"[CHECK] Fold {k}: train={len(train)}, validation={len(val)}", flush=True)
    require(len(pd.concat(all_val)) == 52864, "Validation size mismatch")
    novel = read(paths[1])
    match_rows(base_novel[base_novel.fold.eq(0)], novel, ["novel_row_id"], "Novel targets")
    cfg = yaml.safe_load(CONFIG.read_text())
    tr = cfg["transformer"]
    require(cfg["project"]["random_seed"] == 42, "Expected original seed 42 config")
    require(tr["model_name"] == "roberta-base" and tr["max_length"] == 256
            and tr["context_window"] == 1, "Original transformer configuration differs")
    # Recompute original metrics before any GPU work.
    baseline_frames()
    original = compute(BASE)
    verify_historical(original)
    fingerprint = {"fold_hashes": {str(p): digest(p) for p in paths},
                   "historical_hashes": {str(p): digest(p) for m in MODELS for p in pred_paths(BASE, m)},
                   "config_hash": digest(CONFIG),
                   "reference_hash": digest(REFERENCE),
                   "code_hashes": {n: digest(Path("scripts") / n) for n in CODE},
                   "epochs": 3, "n_splits": 5}
    print("[PASS] Prepared fold identity and archived seed-42 metrics verified", flush=True)
    return fingerprint, original


def run_model(seed, model, config, signature, device):
    root = WORK / f"seed_{seed}"
    predictions = root / "predictions"
    checkpoints = root / "models"
    expected = pred_paths(predictions, model)
    marker = root / f"{model}.done.json"
    if marker.exists():
        previous = json.loads(marker.read_text())
        require(previous["signature"] == signature, f"{model}: inputs changed; preserve outputs, use a fresh work directory")
        require(all(p.is_file() and previous["outputs"].get(str(p)) == digest(p) for p in expected),
                f"{model}: completed outputs missing or changed")
        print(f"[REUSE] seed={seed} {model}", flush=True)
        return
    cmd = [sys.executable, "-u", "-m", "scripts.train_context_oof",
           "--config", str(config.resolve()), "--folds-dir", str(FOLDS),
           "--output-dir", str(predictions), "--model-dir", str(checkpoints),
           "--n-splits", "5", "--epochs", "3", "--device", device,
           "--input-column", MODELS[model], "--run-name", model]
    print("[RUN] " + " ".join(cmd), flush=True)
    start = time.monotonic()
    with (root / f"{model}.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            require(proc.wait() == 0, f"Training failed; see {root / (model + '.log')}")
    require(all(p.is_file() for p in expected), f"{model}: missing output")
    json_write(marker, {"signature": signature, "elapsed_seconds": time.monotonic() - start,
                        "outputs": {str(p): digest(p) for p in expected}})


def verify_predictions(folder):
    for model in MODELS:
        old = pred_paths(BASE, model)
        new = pred_paths(folder, model)
        match_rows(read(old[0]), read(new[0]), ["oof_row_id", "fold"], f"{model} OOF")
        match_rows(read(old[1]), read(new[1]), ["novel_row_id", "fold"], f"{model} Novel")


def save_seed(seed, data, fingerprint, provenance):
    out = RESULTS / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "COMPLETE.json").unlink(missing_ok=True)
    validate_metrics(data)
    csv_write(out / "metrics.csv", data.assign(seed=seed))
    json_write(out / "COMPLETE.json", {"seed": seed, "signature": fingerprint,
               "metrics_sha256": digest(out / "metrics.csv"), **provenance})
    print(f"[COMPLETE] seed={seed}: {out}", flush=True)


def run_seed(seed, fingerprint, device):
    root = WORK / f"seed_{seed}"
    root.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["project"]["random_seed"] = seed
    config = root / "experiment.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    sig = {**fingerprint, "seed": seed, "device": device, "seed_config_hash": digest(config)}
    for model in MODELS:
        run_model(seed, model, config, sig, device)
    folder = root / "predictions"
    verify_predictions(folder)
    times = {m: json.loads((root / f"{m}.done.json").read_text())["elapsed_seconds"] for m in MODELS}
    save_seed(seed, compute(folder), fingerprint, {"provenance": "new_training",
              "device": device, "stage_seconds": times,
              "seed_rule": "base seed + fold",
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()})


def summarize(fingerprint):
    out = RESULTS / "multiseed"
    out.mkdir(parents=True, exist_ok=True)
    (out / "COMPLETE.json").unlink(missing_ok=True)
    frames = []
    for seed in SEEDS:
        folder = RESULTS / f"seed_{seed}"
        marker = folder / "COMPLETE.json"
        if not marker.exists():
            print(f"[PENDING] seed={seed}; no complete three-seed summary yet", flush=True)
            return
        meta = json.loads(marker.read_text())
        require(meta["seed"] == seed and meta["signature"] == fingerprint,
                f"Seed {seed}: incompatible experiment signature")
        require(digest(folder / "metrics.csv") == meta["metrics_sha256"], f"Seed {seed}: modified metrics")
        data = read(folder / "metrics.csv")
        require(data.seed.eq(seed).all(), "Seed column mismatch")
        validate_metrics(data)
        frames.append(data)
    data = pd.concat(frames, ignore_index=True)
    summary = data.groupby(["protocol", "method"], sort=False)[list(MEASURES)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.insert(2, "seeds", len(SEEDS))
    pairs = []
    comparisons = [(m, "context_0.5") for m in METHODS if m != "context_0.5"]
    comparisons += [("human_veto_no_length", "human_veto_20"),
                    ("context_oof_threshold", "human_veto_20"),
                    ("context_fixed_0.99", "human_veto_20")]
    for (protocol, seed), g in data.groupby(["protocol", "seed"], sort=False):
        g = g.set_index("method")
        for a, b in comparisons:
            pairs.append({"protocol": protocol, "seed": seed, "comparison": a + " minus " + b,
                          **{m + "_delta": g.loc[a, m] - g.loc[b, m] for m in MEASURES if m != "threshold"}})
    paired = pd.DataFrame(pairs)
    delta_cols = [c for c in paired.columns if c.endswith("_delta")]
    ps = paired.groupby(["protocol", "comparison"], sort=False)[delta_cols].agg(["mean", "std"])
    ps.columns = [f"{m}_{s}" for m, s in ps.columns]
    ps = ps.reset_index()
    ps.insert(2, "seeds", len(SEEDS))
    csv_write(out / "per_seed_metrics.csv", data)
    csv_write(out / "mean_std.csv", summary)
    csv_write(out / "paired_deltas.csv", paired)
    csv_write(out / "paired_summary.csv", ps)
    display = summary[["protocol", "method", "seeds"]].copy()
    for m in MEASURES:
        precision = 1 if m.startswith(("fp_", "fn_")) else 4
        display[m] = [f"{a:.{precision}f} ± {b:.{precision}f}"
                      for a, b in zip(summary[m + "_mean"], summary[m + "_std"])]
    csv_write(out / "report_table.csv", display)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Sentence", "Context 0.5", "Veto ≥20", "Veto all", "Fixed 0.99", "OOF-tuned"]
    for protocol in PROTOCOLS:
        fig, ax = plt.subplots(figsize=(9, 4))
        g = data[data.protocol.eq(protocol)]
        for i, method in enumerate(METHODS):
            v = g[g.method.eq(method)].set_index("seed").loc[list(SEEDS), "macro_f1"].to_numpy()
            ax.scatter(i + np.array([-.08, 0, .08]), v, color="#4477AA", alpha=.8)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), fmt="D", color="black", capsize=4)
        ax.set_xticks(range(len(METHODS)), labels, rotation=15, ha="right")
        ax.set_ylabel("Macro-F1")
        ax.set_title(protocol.replace("_", " ") + " — 3 seeds, mean ± sample SD")
        ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        fig.savefig(out / (protocol + ".png"), dpi=250)
        plt.close(fig)
    json_write(out / "COMPLETE.json", {"seeds": list(SEEDS), "status": "complete",
               "note": "Fixed splits; sample SD (ddof=1) across training seeds, not folds or bootstrap. Novel is development data."})
    print(display[["protocol", "method", "macro_f1", "accuracy"]].to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", choices=[2024, 3407], default=[2024, 3407])
    p.add_argument("--device", default="cuda")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--no-summary", action="store_true", help="For parallel seeds; run --summary-only afterward.")
    a = p.parse_args()
    require(not (a.preflight and a.summary_only), "Choose one mode")
    require(len(a.seeds) == len(set(a.seeds)), "Duplicate requested seeds")
    fingerprint, original = verify_inputs()
    if a.preflight:
        return
    # Only the coordinator writes seed 42. Parallel workers have disjoint dirs.
    if not a.no_summary:
        save_seed(42, original, fingerprint, {"provenance": "archived_seed42_predictions_replayed",
                   "historical_metrics_verified": True})
    if not a.summary_only:
        for seed in a.seeds:
            run_seed(seed, fingerprint, a.device)
    if not a.no_summary:
        summarize(fingerprint)


if __name__ == "__main__":
    main()
