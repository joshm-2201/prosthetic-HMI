import numpy as np

def compute_higuchi_fd(signal, kmax=10):
    """
    Compute Higuchi Fractal Dimension for 1D signal
    signal: 1D numpy array
    kmax: maximum interval
    """
    N = len(signal)
    L = []
    x = signal.astype(np.float64)
    
    for k in range(1, kmax+1):
        Lk = 0
        for m in range(k):
            # Make indices integers
            idxs = np.arange(1, int(np.floor((N - m)/k)), dtype=int)
            Lmk = np.sum(np.abs(x[m + idxs*k] - x[m + (idxs-1)*k]))
            Lmk = (Lmk * (N - 1) / (len(idxs) * k)) / k
            Lk += Lmk
        L.append(np.log(Lk / k))
    
    ln_k = np.log(1.0 / np.arange(1, kmax+1))
    # Linear regression to estimate slope
    p = np.polyfit(ln_k, L, 1)
    return p[0]