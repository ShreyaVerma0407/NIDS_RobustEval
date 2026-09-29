import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

class MLP(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(d,128), nn.ReLU(), nn.Linear(128,64), nn.ReLU(), nn.Linear(64,1))
    def forward(s, x): return s.net(x).squeeze(-1)

def train_mlp(X, y, seed, epochs=8, bs=1024, lr=1e-3):
    torch.manual_seed(seed)
    m = MLP(X.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=lr)
    X = torch.from_numpy(X); y = torch.from_numpy(y.astype("float32"))
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            idx = perm[i:i+bs]
            loss = F.binary_cross_entropy_with_logits(m(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

@torch.no_grad()
def proba_mlp(m, X):
    return torch.sigmoid(m(torch.from_numpy(X))).numpy()

def train_xgb(X, y, seed):
    return XGBClassifier(n_estimators=200, max_depth=8, tree_method="hist",
                         n_jobs=-1, random_state=seed).fit(X, y)

def train_rf(X, y, seed):
    return RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2,
                                  n_jobs=-1, random_state=seed).fit(X, y)