import h5py
import numpy as np
import matplotlib.pyplot as plt

FILE_NAME = "data/emg_data.hdf5"


def main():
    print("Opening file...\n")

    all_trials = []

    with h5py.File(FILE_NAME, "r") as f:

        keys = list(f.keys())
        print("Number of datasets found:", len(keys))
        print("First 10 dataset names:", keys[:10])
        print("-" * 50)

        # Load all trials
        for key in keys:
            data = f[key][:]  # Convert to NumPy array
            all_trials.append(data)

    print("Finished loading.\n")

    print("Number of trials:", len(all_trials))
    print("Shape of first trial:", all_trials[0].shape)
    print("Data type:", all_trials[0].dtype)
    print("-" * 50)

    # Determine minimum length (since some trials differ slightly)
    min_length = min(trial.shape[1] for trial in all_trials)
    print("Minimum trial length:", min_length)

    # Trim all trials to same length
    trimmed_trials = [trial[:, :min_length] for trial in all_trials]

    # Convert to single NumPy array
    data_array = np.array(trimmed_trials)

    print("Final stacked shape:", data_array.shape)
    print("Shape meaning: (trials, channels, samples)")
    print("-" * 50)

    # Plot first trial, first channel
    plt.figure()
    plt.plot(data_array[0, 0, :])
    plt.title("Trial 0 - Channel 0")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.show()


if __name__ == "__main__":
    main()