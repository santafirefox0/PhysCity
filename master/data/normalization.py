import numpy as np

class ZScoreNormalizer:
    def __init__(self, mean=None, std=None, eps=1e-6):
        self.mean = mean
        self.std = std
        self.eps = eps

    def fit(self, x):
        self.mean = x.mean(axis=0, keepdims=True)
        self.std = x.std(axis=0, keepdims=True)
        self.std = np.maximum(self.std, self.eps)
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean

class GlobalZScoreNormalizer:
    def __init__(self, mean=None, std=None, eps=1e-6):
        self.mean = mean
        self.std = std
        self.eps = eps

    def fit(self, x):
        self.mean = np.asarray(x.mean(), dtype=np.float32)
        self.std = np.asarray(max(float(x.std()), self.eps), dtype=np.float32)
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean

class MinMaxNormalizer:
    def __init__(self, mn=None, mx=None, eps=1e-6):
        self.mn = mn
        self.mx = mx
        self.eps = eps

    def fit(self, x):
        self.mn = x.min(axis=0, keepdims=True)
        self.mx = x.max(axis=0, keepdims=True)
        return self

    def transform(self, x):
        return (x - self.mn) / (self.mx - self.mn + self.eps)

    def inverse(self, x):
        return x * (self.mx - self.mn + self.eps) + self.mn

def make_normalizer(name):
    if name == "zscore":
        return ZScoreNormalizer()
    if name == "global_zscore":
        return GlobalZScoreNormalizer()
    if name == "minmax":
        return MinMaxNormalizer()
    raise ValueError(f"Unknown normalizer: {name}")
