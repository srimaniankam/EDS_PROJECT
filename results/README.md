# Results and analysis

The supplied result archive is extracted here without changing its contents. CSVs contain final test metrics, monthly metrics, stability, uncertainty and duplicate sensitivity. NPZ files contain saved predictions and stability feature selections (not the original dataset). `eds_figures/` contains four figures in PNG and PDF formats.

See [methodology and results](../docs/RESULTS.pdf) for the full 14-configuration validation comparison and recorded efficiency table. Separate validation and efficiency CSVs were not present in the supplied archive; the notebook can generate them.

![Feature budget comparison](eds_figures/03_feature_count_validation.png)

![Final confusion matrices](eds_figures/01_test_confusion_matrices.png)

![Monthly test performance](eds_figures/02_monthly_test_performance.png)

![Training subset stability](eds_figures/04_training_subset_stability.png)

`validation_comparison_from_report.csv` transcribes the rounded values in Table 2, page 4 of RESULTS.pdf; it is not a raw notebook export.
