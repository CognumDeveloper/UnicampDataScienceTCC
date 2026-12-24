import numpy as np
from scipy.stats import kurtosis, skew

def feature_names(n_bands: int) -> list[str]:
    return ["rms", "kurtosis", "skewness", "crest_factor", "peak_to_peak"] + [
        f"fft_band_{i + 1}" for i in range(n_bands)
    ]


def extract_features(X: np.ndarray, n_bands: int = 8) -> np.ndarray:

    """
    X: (N, T) -> (N, 5 + n_bands).

    Atributos: RMS, curtose, assimetria, fator de crista, pico a pico e energia em `n_bands`
    bandas lineares do espectro de amplitude (0 a fs/2). Energia = soma de |FFT|^2 / T na banda.
    Calculado em float64 e sobre a matriz X do próprio split (a mesma que entra na CNN).
    """

    X = np.asarray(X, dtype=np.float64)
    n, t = X.shape
    rms = np.sqrt(np.mean(X**2, axis=1))
    kurt = kurtosis(X, axis=1, fisher=False)           # curtose de Pearson (normal = 3)
    skw = skew(X, axis=1)
    peak = np.max(np.abs(X), axis=1)
    crest = peak / np.maximum(rms, 1e-12)
    p2p = np.ptp(X, axis=1)

    spec = np.abs(np.fft.rfft(X, axis=1)) ** 2 / t     # (N, T/2+1)
    spec = spec[:, 1:]                                 # remove a componente DC
    edges = np.linspace(0, spec.shape[1], n_bands + 1).astype(int)
    bands = np.stack([spec[:, a:b].sum(axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=1)

    return np.column_stack([rms, kurt, skw, crest, p2p, bands]).astype(np.float32)