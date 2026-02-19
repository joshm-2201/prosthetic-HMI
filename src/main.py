import numpy as np
import matplotlib.pyplot as plt

# simulate EMG
relaxed = 0.1 * np.random.randn(500)
contract = 1.0 * np.random.randn(500)
signal = np.concatenate([relaxed, contract, relaxed])

# windowing
window_size = 100
step = 50

for i in range(0, len(signal)-window_size, step):
    window = signal[i:i+window_size]
    rms = np.sqrt(np.mean(window**2))

    if rms > 0.5:
        print("GRASP")
    else:
        print("RELAX")

plt.plot(signal)
plt.title("Simulated EMG")
plt.show()