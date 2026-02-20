# gesture_classifier.py

import os
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

# -----------------------------
# Parameters
# -----------------------------
DATA_DIR = "posture_dataset_collection"
EMG_DIR = os.path.join(DATA_DIR, "emg_data")
LABEL_DIR = os.path.join(DATA_DIR, "labels")

# -----------------------------
# Higuchi Fractal Dimension
# -----------------------------
def compute_higuchi_fd(x, kmax=10):
    x = np.asarray(x, dtype=float)
    N = len(x)
    L = np.zeros(kmax)
    for k in range(1, kmax + 1):
        Lk = []
        for m in range(k):
            idxs = np.arange(1, int(np.floor((N - m) / k)) + 1)
            Lmk = np.sum(np.abs(x[m + idxs * k - k] - x[m + (idxs - 1) * k]))
            Lmk = Lmk * (N - 1) / (len(idxs) * k)
            Lk.append(Lmk)
        L[k - 1] = np.mean(Lk)
    # avoid log(0)
    L[L <= 1e-10] = 1e-10
    lnL = np.log(L)  
    lnk = np.log(1.0 / np.arange(1, kmax + 1))
    # Linear fit to log-log plot
    H = np.polyfit(lnk, lnL, 1)[0]
    return H

# -----------------------------
# Basic EMG Features
# -----------------------------
def compute_rms(x):
    return np.sqrt(np.mean(x ** 2))

def compute_mav(x):
    return np.mean(np.abs(x))

def compute_wl(x):
    return np.sum(np.abs(np.diff(x)))

def compute_zc(x, threshold=0.01):
    x = np.asarray(x)
    return ((x[:-1] * x[1:] < 0) & (np.abs(x[:-1] - x[1:]) > threshold)).sum()

# -----------------------------
# Load EMG data
# -----------------------------
def load_emg():
    emg_files = []
    for root, dirs, files in os.walk(DATA_DIR):
        for f in files:
            if f.endswith(".hdf5") and "emg" in f.lower():
                emg_files.append(os.path.join(root, f))
    emg_files.sort()
    print(f"Found {len(emg_files)} EMG files.")

    all_emg = []
    for f in tqdm(emg_files, desc="Loading EMG files"):
        with h5py.File(f, "r") as hf:
            for key in hf.keys():
                data = np.array(hf[key])  # shape: (channels, samples)
                all_emg.append(data)
    return all_emg

# -----------------------------
# Load labels
# -----------------------------
def load_labels():
    label_files = []
    for root, dirs, files in os.walk(DATA_DIR):
        for f in files:
            if f.endswith(".csv") and "trial" in f.lower():
                label_files.append(os.path.join(root, f))
    label_files.sort()
    print(f"Found {len(label_files)} label files.")

    all_labels = []
    mapping = {1: "Power", 2: "Lateral", 3: "Pointer", 4: "Tripod", 5: "Open", 6: "Rest"}
    for f in tqdm(label_files, desc="Loading label files"):
        df = pd.read_csv(f)
        labels = df['grasp'].map(mapping).tolist()
        all_labels.extend(labels)
    return all_labels

# -----------------------------
# Compute features for all trials
# -----------------------------
def compute_features(emg_data):
    features = []
    print("Computing features...")
    for trial in tqdm(emg_data, desc="Computing Higuchi features"):
        trial_features = []
        for ch in range(trial.shape[0]):
            x = trial[ch]
            trial_features.extend([
                compute_higuchi_fd(x),
                compute_rms(x),
                compute_mav(x),
                compute_wl(x),
                compute_zc(x)
            ])
        features.append(trial_features)
    return np.array(features)

# -----------------------------
# Main
# -----------------------------
def main():
    print("Loading EMG...")
    emg_data = load_emg()
    print(f"Loaded {len(emg_data)} trials of EMG data.")
    print(f"First trial shape: {emg_data[0].shape}")

    print("Loading labels...")
    labels = load_labels()
    print(f"Loaded {len(labels)} labels.")
    print(f"First trial label: {labels[0]}")

    X = compute_features(emg_data)
    y = np.array(labels)

    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accuracies = []

    for train_idx, test_idx in skf.split(X_scaled, y):
        X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        accuracies.append(acc)

    print(f"Cross-validated accuracy: {np.mean(accuracies)*100:.2f}%")

if __name__ == "__main__":
    main()