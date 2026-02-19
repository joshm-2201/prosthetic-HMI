import numpy as np
import time
import matplotlib.pyplot as plt

from feature_extraction import rms
from classifier import classify

rms_values = []

# Simulated EMG stream
relaxed = 0.1 * np.random.randn(500)
contract = 1.0 * np.random.randn(500)
signal = np.concatenate([relaxed, contract, relaxed])

window_size = 100
step = 50

buffer = []
processed_samples = 0

for sample in signal:
    buffer.append(sample)

    # Once we have enough samples
    if len(buffer) >= window_size:

        window = buffer[:window_size]
        value = rms(window)
        rms_values.append(value)

        gesture = classify(value)
        print(f"RMS: {value:.3f} -> {gesture}")


        # Slide window forward
        buffer = buffer[step:]

    # simulate real-time delay
    time.sleep(0.005)

plt.figure(figsize=(10, 6))

# Plot raw signal
plt.subplot(2, 1, 1)
plt.plot(signal)
plt.title("Simulated EMG Signal")

# Plot RMS over time
plt.subplot(2, 1, 2)
plt.plot(rms_values)
plt.axhline(0.5, linestyle='--')  # threshold line
plt.title("RMS Over Time")

plt.tight_layout()
plt.show()
