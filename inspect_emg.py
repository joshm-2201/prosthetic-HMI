import h5py
import numpy as np
import matplotlib.pyplot as plt


FILE_NAME = "data/emg_data.hdf5"


def print_structure(name, obj):
    """Print the structure of the HDF5 file"""
    if isinstance(obj, h5py.Dataset):
        print(f"DATASET: {name}")
        print(f"  Shape: {obj.shape}")
        print(f"  Dtype: {obj.dtype}")
        print("-" * 40)
    elif isinstance(obj, h5py.Group):
        print(f"GROUP: {name}")
        print("-" * 40)


def find_first_dataset(h5file):
    """Find and return the first dataset in the file"""
    for key in h5file:
        item = h5file[key]
        if isinstance(item, h5py.Dataset):
            return item
        elif isinstance(item, h5py.Group):
            for subkey in item:
                subitem = item[subkey]
                if isinstance(subitem, h5py.Dataset):
                    return subitem
    return None


def main():
    print("\nOpening file...\n")

    with h5py.File(FILE_NAME, "r") as f:

        print("=== FILE STRUCTURE ===\n")
        f.visititems(print_structure)

        dataset = find_first_dataset(f)

        if dataset is None:
            print("No dataset found in file.")
            return

        print("\n=== LOADING FIRST DATASET ===\n")

        data = dataset[:]

        print("Loaded dataset shape:", data.shape)
        print("Data type:", data.dtype)

        if data.ndim == 1:
            plt.plot(data[:2000])
            plt.title("EMG Signal (Single Channel)")
        else:
            plt.plot(data[:2000, 0])
            plt.title("EMG Signal (Channel 0)")

        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.show()


if __name__ == "__main__":
    main()