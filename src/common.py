import numpy as np, pandas as pd, yaml, random, torch

LABELS = ("Label", "Attack")

def cfg(path="configs/config.yaml"):
    return yaml.safe_load(open(path))

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def feature_names(df):
    return [c for c in df.columns if c not in LABELS]

class Prep:
    """log1p + min-max, fitted on TRAIN only (no leakage)."""
    def fit(self, X):
        L = np.log1p(np.clip(X, 0, None))
        self.lo, self.hi = L.min(0), L.max(0)
        self.rng = np.where(self.hi - self.lo == 0, 1.0, self.hi - self.lo)
        return self
    def transform(self, X):
        L = np.log1p(np.clip(X, 0, None))
        return np.clip((L - self.lo) / self.rng, 0, 1).astype("float32")
    def inverse(self, Z):
        return np.expm1(Z * self.rng + self.lo)

def load_profiles(names, path="configs/profiles.yaml"):
    y = yaml.safe_load(open(path))
    prof = {k: list(v) for k, v in y["profiles"].items()}
    allg = []
    for g, lst in y.get("groups", {}).items():
        prof[f"medium+{g}"] = prof["medium"] + lst
        allg += lst
    prof["strong"] = prof["medium"] + allg
    out = {}
    for k, lst in prof.items():
        miss = [n for n in lst if n not in names]
        if miss: print(f"[WARN] profile '{k}': not in data -> {miss}")
        out[k] = np.array([1.0 if n in lst else 0.0 for n in names], "float32")
    out["unconstrained"] = np.ones(len(names), "float32")
    return out

RULES = [("MAX_IP_PKT_LEN", "MIN_IP_PKT_LEN"), ("LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT")]

def repair(prep, Z, Z0, mask, names):
    """Post-hoc validity repair: ordering rules, then re-freeze immutable features."""
    X = prep.inverse(Z)
    ix = {n: i for i, n in enumerate(names)}
    for a, b in RULES:
        if a in ix and b in ix:
            X[:, ix[a]] = np.maximum(X[:, ix[a]], X[:, ix[b]])
    Zr = prep.transform(X)
    return np.where(mask > 0, Zr, Z0).astype("float32")

def load_inc(names, path="configs/profiles.yaml"):
    lst = yaml.safe_load(open(path)).get("increase_only", [])
    return np.array([1.0 if n in lst else 0.0 for n in names], "float32")