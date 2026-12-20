"""
COPD vs Healthy cough classification from clinically motivated acoustic features.

Features are engineered proxies for the four clinical characteristics:
  1. Wet / rattling          -> spectral flatness, crackle (transient) rate, envelope roughness
  2. Longer duration         -> active cough duration, total duration
  3. Wheezing / whistling    -> tonality (spectral peak prominence 100-2500 Hz), fraction of tonal frames
  4. Low-pitched rumbling    -> low-frequency (<300 Hz) energy ratio, spectral centroid, rolloff
                               (rhonchi)

Models compared: Linear Regression, Ridge, Logistic Regression (reference),
Random Forest, Gradient Boosting.

Usage:  .venv/bin/python cough_models.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, resample_poly, find_peaks
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "extracted_data" / "Cough-COPD(CC)"
SR = 16000          # resample everything to 16 kHz
FRAME = 512         # 32 ms
HOP = 256           # 16 ms
SEED = 42


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
def load(path):
    y, sr = sf.read(path, always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g)
    peak = np.max(np.abs(y)) or 1.0
    return y / peak


def frames(y):
    if len(y) < FRAME:
        y = np.pad(y, (0, FRAME - len(y)))
    n = 1 + (len(y) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    return y[idx] * np.hanning(FRAME)


def extract(path):
    y = load(path)
    F = frames(y)
    rms = np.sqrt((F ** 2).mean(axis=1)) + 1e-10
    rms_db = 20 * np.log10(rms)
    active = rms_db > rms_db.max() - 30           # frames within 30 dB of peak = cough
    if active.sum() < 3:
        active[:] = True

    spec = np.abs(np.fft.rfft(F, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(FRAME, 1 / SR)
    S = spec[active]
    tot = S.sum(axis=1)

    # ---- 2. Duration -------------------------------------------------------
    total_dur = len(y) / SR
    active_dur = active.sum() * HOP / SR
    # number of separate cough bursts
    bursts = np.sum(np.diff(np.r_[0, active.astype(int)]) == 1)

    # ---- 4. Rhonchi: low-pitched rumbling ----------------------------------
    low_ratio = S[:, freqs < 300].sum(axis=1) / tot
    centroid = (S * freqs).sum(axis=1) / tot
    cum = np.cumsum(S, axis=1) / tot[:, None]
    rolloff = freqs[np.argmax(cum >= 0.85, axis=1)]

    # ---- 3. Wheeze: tonal / whistling --------------------------------------
    band = (freqs >= 100) & (freqs <= 2500)
    Sb = S[:, band]
    tonality = Sb.max(axis=1) / Sb.mean(axis=1)            # peak-to-mean ratio
    tonal_frac = np.mean(10 * np.log10(tonality) > 15)      # frames with strong tonal peak
    tonal_freq = freqs[band][np.argmax(Sb, axis=1)]

    # ---- 1. Wet / rattling -------------------------------------------------
    flatness = np.exp(np.log(S).mean(axis=1)) / S.mean(axis=1)
    # crackles: short sharp transients in the high-passed signal
    hp = sosfiltfilt(butter(4, 200, "hp", fs=SR, output="sos"), y)
    env = np.abs(hp)
    thr = np.median(env) + 6 * np.median(np.abs(env - np.median(env))) + 1e-6
    peaks, _ = find_peaks(env, height=thr, distance=int(0.005 * SR))
    crackle_rate = len(peaks) / max(active_dur, 1e-3)
    # envelope roughness: frame-to-frame energy fluctuation inside cough
    roughness = np.std(np.diff(rms_db[active])) if active.sum() > 2 else 0.0
    zcr = np.mean(np.abs(np.diff(np.sign(F[active]), axis=1)) > 0, axis=1)

    return {
        # wet / rattling
        "wet_flatness": flatness.mean(),
        "wet_crackle_rate": crackle_rate,
        "wet_roughness": roughness,
        "wet_zcr_std": zcr.std(),
        # duration
        "dur_total_s": total_dur,
        "dur_active_s": active_dur,
        "dur_n_bursts": bursts,
        # wheeze
        "wheeze_tonality_db": 10 * np.log10(tonality).mean(),
        "wheeze_tonal_frac": tonal_frac,
        "wheeze_peak_freq_std": tonal_freq.std(),
        # rhonchi
        "rhonchi_low_ratio": low_ratio.mean(),
        "rhonchi_centroid_hz": centroid.mean(),
        "rhonchi_rolloff_hz": rolloff.mean(),
    }


def build(split):
    rows = []
    for label, cls in [(1, "COPD"), (0, "Healthy")]:
        for p in sorted((DATA / split / cls).glob("*.wav")):
            r = extract(p)
            r.update(file=p.name, label=label)
            rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def models():
    sc = StandardScaler
    return {
        "Linear Regression": make_pipeline(sc(), LinearRegression()),
        "Ridge Regression": make_pipeline(sc(), Ridge(alpha=1.0)),
        "Logistic Regression": make_pipeline(sc(), LogisticRegression(
            class_weight="balanced", max_iter=2000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, class_weight="balanced", min_samples_leaf=2, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED),
    }


def scores(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return m.predict(X)                       # regressors: continuous output


def best_threshold(y, s):
    """Pick threshold maximizing balanced accuracy (classes are imbalanced ~1:3)."""
    cand = np.unique(s)
    ba = [balanced_accuracy_score(y, s >= t) for t in cand]
    return cand[int(np.argmax(ba))]


def main():
    cache = Path(__file__).parent / "features.csv"
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        print("Extracting features (one-time)...")
        tr, te = build("train"), build("test")
        tr["split"], te["split"] = "train", "test"
        df = pd.concat([tr, te], ignore_index=True)
        df.to_csv(cache, index=False)
    feats = [c for c in df.columns if c not in ("file", "label", "split")]
    tr, te = df[df.split == "train"], df[df.split == "test"]
    Xtr, ytr, Xte, yte = tr[feats].values, tr.label.values, te[feats].values, te.label.values
    print(f"Train: {len(tr)} ({ytr.sum()} COPD) | Test: {len(te)} ({yte.sum()} COPD)\n")

    # Univariate check: does each feature differ between groups?
    print("Feature means (COPD vs Healthy) and single-feature AUC on train:")
    for f in feats:
        auc = roc_auc_score(ytr, tr[f])
        print(f"  {f:22s} COPD={tr[tr.label==1][f].mean():9.3f}  "
              f"Healthy={tr[tr.label==0][f].mean():9.3f}  AUC={auc:.3f}")
    print()

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results = []
    fitted = {}
    for name, m in models().items():
        # threshold chosen from 5-fold CV on TRAIN only (no test leakage)
        method = "predict_proba" if hasattr(m, "predict_proba") else "predict"
        cv_s = cross_val_predict(m, Xtr, ytr, cv=cv, method=method)
        cv_s = cv_s[:, 1] if cv_s.ndim == 2 else cv_s
        t = best_threshold(ytr, cv_s)
        m.fit(Xtr, ytr)
        fitted[name] = m
        s = scores(m, Xte)
        p = (s >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
        results.append({
            "model": name,
            "CV_AUC": roc_auc_score(ytr, cv_s),
            "Test_AUC": roc_auc_score(yte, s),
            "Test_Acc": accuracy_score(yte, p),
            "Test_BalAcc": balanced_accuracy_score(yte, p),
            "Test_F1": f1_score(yte, p),
            "Sensitivity": tp / (tp + fn),
            "Specificity": tn / (tn + fp),
        })
    res = pd.DataFrame(results).set_index("model").round(3)
    print("Model comparison (threshold tuned on train CV for balanced accuracy):")
    print(res.to_string())
    res.to_csv(Path(__file__).parent / "model_results.csv")
    print(f"\nBaseline (always 'Healthy') accuracy: {1 - yte.mean():.3f}")

    print("\nFeature importance:")
    imp = pd.DataFrame({
        "Ridge_coef": fitted["Ridge Regression"][-1].coef_,
        "Logistic_coef": fitted["Logistic Regression"][-1].coef_[0],
        "RF_importance": fitted["Random Forest"].feature_importances_,
        "GB_importance": fitted["Gradient Boosting"].feature_importances_,
    }, index=feats).round(3).sort_values("RF_importance", ascending=False)
    print(imp.to_string())


if __name__ == "__main__":
    main()
