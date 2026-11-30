# Feature-Budget Trade-offs in Static Malware Detection under a False-Positive Constraint

**Team STATIX | Essentials of Data Science | Mahindra University**

## Project overview

Static malware detection classifies Windows Portable Executable (PE) files using numerical properties without executing them. This project investigates whether a detector can use substantially fewer features while maintaining high malware recall and controlling false alarms. It compares established classifiers and feature selectors under a chronological evaluation protocol, rather than proposing a new classifier.

[Introduction and problem statement](docs/INTRODUCTION_PROBLEM_STATEMENT.pdf) · [Methodology and results](docs/RESULTS.pdf) · [Final research paper](docs/FINAL_RESEARCH_PAPER.pdf)

## Project demonstration video

**[Watch the project demonstration video](https://drive.google.com/file/d/1yDI9xklukDIA1rPhiXPlO07jE_RA2w-Y/view?usp=sharing)**

The direct link is also available in [video/PROJECT_DEMO_VIDEO_LINK.txt](video/PROJECT_DEMO_VIDEO_LINK.txt).

## Team members

| Name | Roll number |
|---|---|
| NANDHA KISHORE REDDY | SE24UMCS039 |
| VARUN NAIDU BANKI | SE24UMCS064 |
| SRIMANI ANKAM | SE24UMCS066 |
| SAMARTHA REDDY | SE24UMCS075 |

## Objectives

- Compare 14 LightGBM and Random Forest configurations using all 2,381 features or budgets of 50, 100 and 250.
- Compare training-derived gain importance and sampled mutual information (10,000 training rows).
- Maximize validation recall subject to observed FPR ≤ 1%.
- Measure prediction time, serialized size, selection overhead, stability and later-period performance.

## Dataset and preprocessing

[BODMAS official dataset](https://github.com/whyisyoung/BODMAS) contains 134,435 samples: 77,142 benign and 57,293 malware. The project uses existing numerical features and metadata, not raw executables. Audits reported no missing or infinite feature values, invalid timestamps or duplicate file hashes. No scaling, imputation or class rebalancing was applied. Metadata is excluded from predictors.

| Partition | Time window | Samples | Benign | Malware |
|---|---|---:|---:|---:|
| Training | Before May 2020 | 83,967 | 49,735 | 34,232 |
| Validation | May–June 2020 | 23,969 | 14,303 | 9,666 |
| Test | July–September 2020 | 26,499 | 13,104 | 13,395 |

[Dataset download and provenance](data/DATASET_SOURCE.md)

## Methodology

1. Load and audit numerical features, labels and timestamps; inspect class counts and temporal coverage.
2. Partition chronologically; derive feature rankings only from training data.
3. Train LightGBM (300 estimators, learning rate 0.05, 31 leaves) and Random Forest (200 trees, square-root feature sampling), using fixed settings.
4. Select thresholds on validation data under the 1% observed FPR ceiling.
5. Freeze full and gain-selected 50-feature LightGBM models for later-period testing. Evaluate uncertainty, duplicate sensitivity and monthly behavior; assess stability across five training subsets.

## Results

| Final test metric | Full LightGBM | Gain-50 LightGBM |
|---|---:|---:|
| Features | 2,381 | 50 |
| Recall (%) | 99.813363 | 99.731243 |
| FPR (%) | 0.732601 | 0.763126 |
| Precision (%) | 99.287093 | 99.257003 |
| F1 | 0.995495 | 0.994936 |
| ROC-AUC | 0.999942 | 0.999844 |
| Average precision | 0.999944 | 0.999855 |
| False negatives | 25 | 36 |
| False positives | 96 | 100 |
| Median batch prediction (ms) | 706.5907 | 229.7080 |
| Serialized model (MiB) | 1.1027 | 1.0123 |

The compact model reduces input count by 97.90% and achieves approximately 3.08× faster measured batch prediction, at a recall loss of 0.0821 percentage points. It misses 11 additional malware samples and produces four additional false alarms. The paired bootstrap 95% recall-loss interval is 0.0224–0.1420 percentage points. Mean feature overlap across five training subsets is 87%.

Gain selection outperformed sampled MI at matching budgets in validation. Full Random Forest achieved 99.6069% validation recall at 0.9788% FPR; full LightGBM achieved 99.9586% recall at 0.7900% FPR. Final test results are reported only for the two frozen LightGBM models.

![Validation comparison](results/eds_figures/03_feature_count_validation.png)

![Test confusion matrices](results/eds_figures/01_test_confusion_matrices.png)

[All result files and figures](results/README.md)

## Repository structure

```text
data/          Metadata and dataset source
docs/          Introduction, results and final research paper
notebooks/     Original Jupyter notebook and Python export
results/       CSV tables, NPZ outputs and figures
video/         Demonstration video link
README.md      Project overview
requirements.txt  Python dependencies
```

## How to execute

Open the [implementation notebook](notebooks/EDS_PROJECT_IMPLEMENTATION.ipynb) in Google Colab. Download the original `bodmas.npz` using the dataset source and upload it alongside `bodmas_metadata.csv` into `/content/`. Install the dependencies and run the notebook cells in order. The notebook generates the required model checkpoints. See [detailed execution instructions](notebooks/README.md) and [requirements.txt](requirements.txt). The Python export is Colab/IPython-oriented, not a standalone command-line program.

## Limitations and future work

The findings concern one historical dataset and model-stage batch prediction, not feature extraction or production deployment. Uneven timestamp coverage, possible family dependence, fixed model settings and incomplete hardware documentation limit generalization. Future work includes newer independent datasets, family-aware evaluation and end-to-end timing.

## References

- Yang et al., BODMAS (2021), https://doi.org/10.1109/SPW53761.2021.00020
- Anderson and Roth, EMBER (2018), https://doi.org/10.48550/arXiv.1804.04637
- Full literature and references: [final research paper](docs/FINAL_RESEARCH_PAPER.pdf).
