# Dataset source: BODMAS

Official repository: https://github.com/whyisyoung/BODMAS

Yang et al., BODMAS: An Open Dataset for Learning based Temporal Analysis of PE Malware, IEEE SPW 2021. https://doi.org/10.1109/SPW53761.2021.00020

Download the original pre-extracted numerical `bodmas.npz` from the official repository's dataset links. The feature archive is not bundled. The supplied `bodmas_metadata.csv` is included here. Keep both files in their original corresponding row order. The NPZ must contain arrays `X` and `y`.

The project reused existing public data rather than collecting new samples. No raw executables are required or executed. Metadata contains hashes, timestamps and family information; these are not predictors. See the source repository for original collection details and usage terms.
