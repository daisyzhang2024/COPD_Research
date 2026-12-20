# COPD vs Healthy Cough Classification

This project tests whether the cough sounds clinicians associate with COPD can tell COPD coughs from healthy coughs in audio recordings. The four characteristics are:

1. Wet and rattling
2. Longer duration
3. Wheezing or whistling
4. Low-pitched rumbling (rhonchi)

Each recording is turned into 13 acoustic measurements that stand in for these characteristics. Five models are then compared on those measurements: Linear Regression, Ridge, Logistic Regression, Random Forest and Gradient Boosting.

## Files

| File | Purpose |
|---|---|
| `Cough-COPD(CC).rar` | Original dataset archive (**not in git**, see below) |
| `open_rar.py` | Extracts the archive into `extracted_data/` |
| `extracted_data/Cough-COPD(CC)/{train,test}/{COPD,Healthy}/*.wav` | Extracted recordings |
| `cough_models.py` | Feature extraction, model training and evaluation (the whole analysis) |
| `requirements.txt` | Exact package versions used |
| `features.csv` | *Generated:* 13 features per recording, plus `file`, `label` (1 = COPD) and `split` |
| `model_results.csv` | *Generated:* test-set metrics for each model |

## Reproducing the analysis

### 1. Set up the environment (Python 3.14.7)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`soundfile` needs the system `libsndfile` library. Its pip wheels include it on macOS, Windows and most Linux systems.

### 2. Get and extract the audio

The dataset is not in this repository because it is too large for GitHub: the archive is 524 MB and the extracted audio is 1.1 GB. Both are listed in `.gitignore`. Download `Cough-COPD(CC).rar` from Zenodo (https://zenodo.org/records/14881818) and put it in the project's top folder.


Skip this step if `extracted_data/` already exists.

```bash
.venv/bin/python open_rar.py
```

`rarfile` needs an unrar tool. On macOS, install one with `brew install unar` or `brew install rar`. If you prefer, extract the archive by hand into `extracted_data/`. The script prints the archive's file list and then extracts everything.

Check that you have the expected number of files:

| Split | COPD | Healthy | Total |
|---|---|---|---|
| train | 176 | 505 | 681 |
| test | 45 | 127 | 172 |

The recordings are 48 kHz stereo WAV files.

### 3. Run the analysis

```bash
.venv/bin/python cough_models.py
```

On the first run, the script extracts features from all 853 recordings and saves them to `features.csv`, which takes a few minutes. Later runs reuse that file. Delete `features.csv` to force feature extraction to run again.

The script prints three things:
- the average of each feature for COPD and Healthy coughs, with each feature's single-variable AUC
- the model comparison table, which is also saved to `model_results.csv`
- the feature importance for each model

All random processes use seed `42`, so you should get identical results.

## Method

### Preprocessing

Each recording goes through these steps:

1. The left and right channels are averaged to make it mono.
2. It is resampled to 16 kHz.
3. Its volume is scaled so the loudest point is at 1.0.
4. It is cut into 32 ms windows (512 samples) that start every 16 ms (256 samples), using a Hann window.

A window counts as part of the cough if its loudness is within 30 dB of the loudest window in the recording. All the spectral features below use only these cough windows.

### Features

Each characteristic is measured by 3–4 features:

| Characteristic | Feature | How it is computed |
|---|---|---|
| **Wet / rattling** | `wet_flatness` | Mean spectral flatness, i.e. how noise-like rather than tonal the sound is |
| | `wet_crackle_rate` | Sharp transients per second of coughing. The signal is high-pass filtered at 200 Hz (4th-order Butterworth), and peaks in its absolute value are counted if they exceed median + 6×MAD and are at least 5 ms apart. |
| | `wet_roughness` | Standard deviation of the change in loudness (dB) from one cough window to the next |
| | `wet_zcr_std` | Standard deviation of the zero-crossing rate across cough windows |
| **Duration** | `dur_total_s` | Length of the recording in seconds |
| | `dur_active_s` | Total length of the cough windows in seconds |
| | `dur_n_bursts` | Number of separate runs of cough windows (cough bursts) |
| **Wheeze / whistling** | `wheeze_tonality_db` | Mean ratio of the spectral peak to the spectral mean in the 100–2500 Hz band, in dB |
| | `wheeze_tonal_frac` | Fraction of cough windows whose tonality is above 15 dB |
| | `wheeze_peak_freq_std` | Standard deviation of the frequency of that spectral peak |
| **Rhonchi** | `rhonchi_low_ratio` | Share of spectral energy below 300 Hz |
| | `rhonchi_centroid_hz` | Mean spectral centroid |
| | `rhonchi_rolloff_hz` | Mean frequency below which 85% of the energy falls |

### Models

The models use the dataset's own train/test split.

| Model | Settings |
|---|---|
| Linear Regression | StandardScaler, then OLS on the 0/1 label. The continuous prediction is used as the score. |
| Ridge Regression | StandardScaler, then Ridge with α = 1.0 |
| Logistic Regression | StandardScaler, then logistic regression with `class_weight="balanced"` |
| Random Forest | 500 trees, `min_samples_leaf=2`, `class_weight="balanced"` |
| Gradient Boosting | 300 trees, learning rate 0.05, depth 3, subsample 0.8 |

About 26% of the coughs are COPD, so a fixed cutoff of 0.5 would be misleading. Instead, each model's cutoff is set as follows:

1. Run 5-fold stratified cross-validation on the **training set only**.
2. Choose the cutoff that gives the highest balanced accuracy on those cross-validated predictions.
3. Refit the model on the full training set.
4. Apply that cutoff to the test set once.

The test set plays no part in choosing models or cutoffs.

### Metrics

- **CV_AUC:** AUC on the training set's cross-validated predictions
- **Test_AUC, Test_Acc, Test_BalAcc, Test_F1:** AUC, accuracy, balanced accuracy and F1 on the test set
- **Sensitivity:** share of COPD coughs correctly flagged
- **Specificity:** share of healthy coughs correctly cleared

## Expected results

| Model | CV AUC | Test AUC | Accuracy | Balanced acc. | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| Linear Regression | 0.760 | 0.770 | 0.663 | 0.714 | 0.822 | 0.606 |
| Ridge Regression | 0.760 | 0.770 | 0.663 | 0.714 | 0.822 | 0.606 |
| Logistic Regression | 0.761 | 0.764 | 0.645 | 0.674 | 0.733 | 0.614 |
| Random Forest | 0.788 | 0.836 | 0.814 | 0.781 | 0.711 | 0.850 |
| Gradient Boosting | 0.780 | 0.821 | 0.797 | 0.733 | 0.600 | 0.866 |

A model that always predicts "Healthy" gets 0.738 accuracy on the test set.

## Caveats

- **Some features went the opposite way to the clinical description.** COPD coughs were longer, as expected. But healthy coughs scored as more tonal (`wheeze_tonal_frac`, single-variable AUC 0.32) and had more energy below 300 Hz. All 13 features are weak on their own (single-variable AUCs between 0.32 and 0.57). The models may be picking up differences in how the recordings were made rather than wheeze or rhonchi themselves.
- **The test set is small.** It has 45 COPD coughs, so one cough changes sensitivity by about 2 points.
- **The models were run on only one train/test split.** Differences of a few points between models may not be reliable.
- **MFCCs were tried and dropped.** Adding 39 MFCC features raised Random Forest's test AUC to 0.879, but accuracy fell to 0.738. That version is not included here.
