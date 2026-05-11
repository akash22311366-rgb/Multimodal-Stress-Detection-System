"""
Improved audio emotion recognition — v2 pipeline.

Feature vector (161 dims):
  MFCC mean(40) + std(40) + delta_mean(40)  = 120
  Chroma mean(12)                            =  12
  Spectral Contrast mean(7) + std(7)         =  14
  Tonnetz mean(6)                            =   6
  ZCR mean+std                               =   2
  Spectral Centroid mean+std                 =   2
  Spectral Rolloff mean                      =   1
  RMS mean+std                               =   2
  Pitch mean+std (piptrack)                  =   2
  TOTAL                                      = 161

Saves: emotion_model_v2.pkl, scaler_v2.pkl, encoder_v2.pkl
"""

import os, sys, glob, time, warnings
import numpy as np
import librosa
import joblib

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("Warning: imbalanced-learn not installed. SMOTE disabled.")

DATASET_PATH = os.path.join(os.path.dirname(__file__), 'Datasets', 'Ravedess dataset')
OUT_DIR      = os.path.dirname(__file__)

EMOTION_MAP = {
    '01': 'neutral', '02': 'calm',     '03': 'happy',    '04': 'sad',
    '05': 'angry',   '06': 'fearful',  '07': 'disgust',  '08': 'surprised',
}

# ─────────────────────────────────────────────────────────────
# 1.  AUDIO PREPROCESSING (live mic)
# ─────────────────────────────────────────────────────────────

def preprocess_audio(y, sr):
    """Normalise, trim silence, mono-ensure for live/file audio."""
    y = np.array(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y, _ = librosa.effects.trim(y, top_db=25)
    peak = np.max(np.abs(y))
    if peak > 1e-6:
        y = y / peak * 0.9
    return y


# ─────────────────────────────────────────────────────────────
# 2.  FEATURE EXTRACTION (161 dims)
# ─────────────────────────────────────────────────────────────

N_FEATURES = 161

def extract_features_v2(y, sr=22050):
    """Return a (161,) float32 feature vector from an audio array."""
    try:
        y = preprocess_audio(y, sr)
        if len(y) < sr * 0.1:
            return None

        # MFCC
        mfccs     = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_d    = librosa.feature.delta(mfccs)
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std  = np.std(mfccs,  axis=1)
        mfcc_dm   = np.mean(mfcc_d, axis=1)

        # Chroma
        chroma      = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)

        # Spectral Contrast
        sc       = librosa.feature.spectral_contrast(y=y, sr=sr)
        sc_mean  = np.mean(sc, axis=1)
        sc_std   = np.std(sc,  axis=1)

        # Tonnetz
        harm         = librosa.effects.harmonic(y)
        tz           = librosa.feature.tonnetz(y=harm, sr=sr)
        tonnetz_mean = np.mean(tz, axis=1)

        # ZCR
        zcr     = librosa.feature.zero_crossing_rate(y)
        zcr_arr = np.array([np.mean(zcr), np.std(zcr)])

        # Spectral Centroid
        cent     = librosa.feature.spectral_centroid(y=y, sr=sr)
        cent_arr = np.array([np.mean(cent), np.std(cent)])

        # Rolloff
        roll     = librosa.feature.spectral_rolloff(y=y, sr=sr)
        roll_arr = np.array([np.mean(roll)])

        # RMS
        rms     = librosa.feature.rms(y=y)
        rms_arr = np.array([np.mean(rms), np.std(rms)])

        # Pitch via piptrack
        pitches, _ = librosa.piptrack(y=y, sr=sr)
        pv          = pitches[pitches > 0]
        pitch_arr   = np.array([
            np.mean(pv) if len(pv) > 0 else 0.0,
            np.std(pv)  if len(pv) > 0 else 0.0,
        ])

        feat = np.concatenate([
            mfcc_mean, mfcc_std, mfcc_dm,   # 120
            chroma_mean,                      #  12
            sc_mean, sc_std,                  #  14
            tonnetz_mean,                     #   6
            zcr_arr, cent_arr,                #   4
            roll_arr, rms_arr, pitch_arr,     #   5
        ]).astype(np.float32)

        assert feat.shape == (N_FEATURES,), f"Shape mismatch: {feat.shape}"
        return feat

    except Exception as e:
        import traceback
        print(f"[v2] Feature extraction error: {e}")
        traceback.print_exc()
        return None


def extract_features_v2_from_file(file_path, sr=22050, duration=3.0):
    """Load a wav file and call extract_features_v2."""
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration)
        return extract_features_v2(y, sr)
    except Exception as e:
        print(f"[v2] Load error {file_path}: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# 3.  DATA LOADING + AUGMENTATION
# ─────────────────────────────────────────────────────────────

def _augment_variants(y, sr):
    """Yield (original + 4 augmented) audio arrays."""
    yield y
    try: yield librosa.effects.time_stretch(y, rate=0.9)
    except: pass
    try: yield librosa.effects.time_stretch(y, rate=1.1)
    except: pass
    try: yield librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
    except: pass
    try: yield librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)
    except: pass
    noise = np.random.randn(len(y)).astype(np.float32) * 0.004
    yield y + noise


def build_dataset(dataset_path=DATASET_PATH, augment=True, cache_path=None):
    """Extract v2 features from RAVDESS, return X, y, encoder."""
    if cache_path and os.path.exists(cache_path):
        print(f"Loading feature cache: {cache_path}")
        d = np.load(cache_path, allow_pickle=True)
        enc = LabelEncoder()
        enc.classes_ = d['classes']
        return d['X'], d['y'], enc

    wav_files = sorted(glob.glob(
        os.path.join(dataset_path, 'Actor_*', '*.wav')))
    print(f"Found {len(wav_files)} wav files.")

    raw_labels = []
    for f in wav_files:
        code = os.path.basename(f).split('-')[2]
        raw_labels.append(EMOTION_MAP.get(code, 'unknown'))

    encoder = LabelEncoder()
    encoder.fit([l for l in raw_labels if l != 'unknown'])
    print(f"Classes: {list(encoder.classes_)}")

    X, y = [], []
    t0 = time.time()

    for idx, (fpath, label) in enumerate(zip(wav_files, raw_labels)):
        if label == 'unknown':
            continue
        try:
            audio, sr = librosa.load(fpath, sr=22050, duration=3.0)
        except Exception as e:
            print(f"  Skip {os.path.basename(fpath)}: {e}")
            continue

        variants = list(_augment_variants(audio, sr)) if augment else [audio]
        for v in variants:
            feat = extract_features_v2(v, sr)
            if feat is not None:
                X.append(feat)
                y.append(encoder.transform([label])[0])

        if (idx + 1) % 100 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (idx + 1) * (len(wav_files) - idx - 1)
            print(f"  {idx+1}/{len(wav_files)}  ETA {eta/60:.1f} min")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    print(f"Dataset built: {X.shape}  labels unique: {np.unique(y)}")

    if cache_path:
        np.savez_compressed(cache_path, X=X, y=y, classes=encoder.classes_)
        print(f"Cache saved: {cache_path}")

    return X, y, encoder


# ─────────────────────────────────────────────────────────────
# 4.  TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────

def train_and_save(dataset_path=DATASET_PATH, out_dir=OUT_DIR,
                   augment=True, use_cache=True):
    cache = os.path.join(out_dir, 'ravdess_features_v2.npz') if use_cache else None

    print("\n=== Building dataset ===")
    X, y, encoder = build_dataset(dataset_path, augment=augment, cache_path=cache)

    print("\n=== Train/test split ===")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Train: {X_tr.shape}  Test: {X_te.shape}")

    print("\n=== Scaling ===")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s  = scaler.transform(X_te)

    if HAS_SMOTE:
        print("=== SMOTE ===")
        sm = SMOTE(random_state=42)
        X_tr_s, y_tr = sm.fit_resample(X_tr_s, y_tr)
        print(f"After SMOTE: {X_tr_s.shape}")

    print("\n=== Training ensemble ===")

    svc = SVC(C=10, gamma='scale', kernel='rbf',
              probability=True, class_weight='balanced', random_state=42)
    rf  = RandomForestClassifier(n_estimators=300, max_depth=20,
                                  min_samples_split=4, class_weight='balanced',
                                  random_state=42, n_jobs=1)
    mlp = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500,
                        early_stopping=True, random_state=42)

    print("  Fitting SVC  ...")
    svc.fit(X_tr_s, y_tr)
    print("  Fitting RF   ...")
    rf.fit(X_tr_s, y_tr)
    print("  Fitting MLP  ...")
    mlp.fit(X_tr_s, y_tr)

    ensemble = VotingClassifier(
        estimators=[('svc', svc), ('rf', rf), ('mlp', mlp)],
        voting='soft', n_jobs=1)
    # VotingClassifier needs fit() for sklearn; skip re-fitting estimators
    ensemble.estimators_ = [svc, rf, mlp]
    ensemble.le_         = encoder   # expose label encoder inside voting clf
    ensemble.classes_    = np.unique(y_tr)
    # Mark as fitted
    ensemble.named_estimators_ = {'svc': svc, 'rf': rf, 'mlp': mlp}

    print("\n=== Evaluation ===")
    # Predict using ensemble manually (soft vote)
    def soft_predict(clf_list, X_sc):
        probas = np.mean([c.predict_proba(X_sc) for c in clf_list], axis=0)
        return np.argmax(probas, axis=1), probas

    tr_pred, _  = soft_predict([svc, rf, mlp], X_tr_s)
    te_pred, _  = soft_predict([svc, rf, mlp], X_te_s)
    tr_acc = accuracy_score(y_tr, tr_pred)
    te_acc = accuracy_score(y_te, te_pred)

    print(f"\nTrain accuracy : {tr_acc*100:.1f}%")
    print(f"Test  accuracy : {te_acc*100:.1f}%")
    print()
    print("Classification report:")
    print(classification_report(y_te, te_pred, target_names=encoder.classes_))

    cm = confusion_matrix(y_te, te_pred)
    print("Confusion matrix (rows=true, cols=pred):")
    header = f"{'':>12}" + "".join(f"{c[:4]:>8}" for c in encoder.classes_)
    print(header)
    for i, lbl in enumerate(encoder.classes_):
        print(f"{lbl:>12}" + "".join(f"{cm[i,j]:>8}" for j in range(len(encoder.classes_))))

    print("\n=== Saving artifacts ===")
    model_out   = os.path.join(out_dir, 'emotion_model_v2.pkl')
    scaler_out  = os.path.join(out_dir, 'scaler_v2.pkl')
    encoder_out = os.path.join(out_dir, 'encoder_v2.pkl')

    # Save the three fitted classifiers as a dict (simple, avoids VotingClassifier pickle issues)
    joblib.dump({'svc': svc, 'rf': rf, 'mlp': mlp}, model_out)
    joblib.dump(scaler,  scaler_out)
    joblib.dump(encoder, encoder_out)

    print(f"  {model_out}")
    print(f"  {scaler_out}")
    print(f"  {encoder_out}")
    print("\nDone!")
    return tr_acc, te_acc


if __name__ == '__main__':
    train_and_save()
