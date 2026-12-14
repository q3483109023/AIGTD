# E2 multi-seed replication

Base: experiment/e2-threshold-length-controls (8154a5d). No changes to
Stage-1 Stacking, experiment A, data split, or existing E2 results.

## Run on the original training server

Use the existing Python/PyTorch environment in the repository root.
Preserve local datasets and existing predictions. Prepare the strict folds
only if they are missing, using the original row-fold manifest.

    python -m scripts.run_context_multiseed --preflight
    python -u -m scripts.run_context_multiseed --device cuda

The preflight checks dataset identity against historical predictions,
manifest certifications, and exact reproduction of the archived seed-42
threshold/length results. If it fails, resolve the mismatch rather than
changing the expected results or data. It does not independently establish
that the historical GPU configuration was identical; compare original
training records if the server configuration was changed.

Default: replay the historical seed-42 predictions; independently train
Sentence-matched and Context for five folds each under seeds 2024 and
3407 (20 new trainings). Fixed 3 epochs, seed + fold, original YAML settings.
No threshold/length rules require retraining. OOF-selected thresholds are
selected separately per seed on OOF only; fixed 0.99 is reported separately.
OOF-selected results on the same OOF predictions are development diagnostics,
not held-out performance. Both Novel protocols are development evaluations,
not blind test data.

For two available GPUs, run in separate terminals after preflight:

    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_context_multiseed --seeds 2024 --device cuda --no-summary
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_context_multiseed --seeds 3407 --device cuda --no-summary

After both succeed:

    python -m scripts.run_context_multiseed --summary-only

Run again with identical arguments to reuse completed model/seed stages.
An interrupted model stage restarts its five folds; this is not per-fold
checkpoint recovery. A changed input/config/code signature aborts rather
than mixing incompatible runs.

## Results

Only aggregate results are written to results/e2_multiseed/seed_*/ and
results/e2_multiseed/multiseed/. The latter includes per_seed_metrics.csv,
mean_std.csv, paired_deltas.csv, paired_summary.csv, report_table.csv,
three error-bar plots, and COMPLETE.json only when all three seeds pass.
Standard deviation is the sample SD (ddof=1). Report each protocol
separately. Fixed 0.99 and per-seed OOF-tuned thresholds are separate controls.
Do not claim a fixed 20-word veto beats all controls.

Raw predictions, model checkpoints, and logs live in outputs/e2_multiseed/
(ignored by Git). Do not commit them. Do not use git add -A. Archive only:

    git add results/e2_multiseed/
    git commit -m "Archive E2 three-seed aggregate results"
    git push origin experiment/e2-multiseed

Do not commit an incomplete run as a completed three-seed experiment.
