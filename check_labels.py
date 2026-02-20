import h5py

FILE_NAME = "data/emg_data.hdf5"

with h5py.File(FILE_NAME, "r") as f:
    print("Keys:", list(f.keys()))
    print("\nAttributes:", dict(f.attrs))