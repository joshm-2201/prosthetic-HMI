import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# 1️⃣ Load trial labels
# -----------------------------
trials_csv_path = "Posture_dataset_collection/data/participant_1/participant1_day1_block1/trials.csv"
labels_df = pd.read_csv(trials_csv_path)

print("Trials CSV preview:")
print(labels_df.head())
print("Columns:", labels_df.columns)

# We'll use 'target_position' as the label
y = labels_df['target_position'].values

# -----------------------------
# 2️⃣ Load EMG data
# -----------------------------
emg_hdf5_path = "Posture_dataset_collection/data/participant_1/participant1_day1_block1/emg_data.hdf5"

with h5py.File(emg_hdf5_path, "r") as f:
    trial_keys = list(f.keys())
    print("Number of trials in HDF5:", len(trial_keys))
    
    X_list = []
    for trial in trial_keys:
        trial_data = np.array(f[trial])  # shape = (channels, time)
        
        # -----------------------------
        # 3️⃣ Feature extraction per trial
        # -----------------------------
        # Compute features across time (axis=1)
        mav = np.mean(np.abs(trial_data), axis=1)      # Mean Absolute Value
        rms = np.sqrt(np.mean(trial_data**2, axis=1))  # Root Mean Square
        
        # Combine all features into a single vector per trial
        features = np.concatenate([mav, rms])  # 16 channels x 2 features = 32
        X_list.append(features)

# Stack features into a single matrix
X = np.vstack(X_list)
print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)

# -----------------------------
# 4️⃣ Split into train/test
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 5️⃣ Train classifier
# -----------------------------
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# -----------------------------
# 6️⃣ Evaluate
# -----------------------------
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")