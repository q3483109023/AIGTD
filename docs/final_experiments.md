# Final experiments: CPU phase

Run from repository root with the existing AIGTD environment:

    python -m scripts.final_fusion_experiments

No transformer training, model downloads or GPU are needed. The script uses the
existing results/oof_fusion/oof_meta_predictions.csv and novel_fusion_predictions.csv
and validates row identity, source grouping, text isolation, normalization and the
original stacking predictions before adding equal-score fusion and inverse-frequency
weighted stacking. Thresholds are selected only on OOF scores. Existing results
are unchanged. All new output goes to results/final_experiments/seed_42.

Outputs include metrics (full precision and 4-decimal report view), thresholds,
coefficients, paired source-cluster bootstrap, reproducibility manifest, and seven
report-ready PNG/PDF figures. OOF/Novel row-level predictions, text examples,
and fitted model bundles are saved locally and ignored by Git. Do not force-add them. Figure 02
(multiseed) is deferred until other training seeds actually exist. Do not report
the Novel split as a blind test. The Veto continuous score retains the original
min(z) ranking proxy for comparability.

The completion marker is written only after all outputs are generated.

    git add results/final_experiments/seed_42
    git commit -m "Archive seed 42 fusion ablations and report figures"
    git push origin HEAD:validation/e2-fixed-veto-novel

For other seeds, provide --fusion-dir and --output-dir for their separately
generated fusion artifacts. Do not overwrite the original OOF models/results.
