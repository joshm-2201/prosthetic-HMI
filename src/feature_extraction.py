import numpy as np

def rms(window):
    window = np.array(window)   # convert list → numpy array
    return np.sqrt(np.mean(window ** 2))
