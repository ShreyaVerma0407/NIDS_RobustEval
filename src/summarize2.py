import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
r = pd.read_csv("results/tables/defense_results.csv")

def ci(x):
    x = x.dropna()
    return stats.t.ppf(0.975, len(x) - 1) * x.sem() if len(x) > 1 else np.nan

def tab(df, idx, col, val):
    g = df.groupby(idx + [col])[val]
    m, c = g.mean(), g.apply(ci)
    s = pd.Series([f"{a:.3f}" if np.isnan(b) else f"{a:.3f}±{b:.3f}"
                   for a, b in zip(m, c)], index=m.index)
    return s.unstack(col)

print("seeds:", sorted(r.seed.unique()))
print("\n=== Cross-dataset clean AUC: all features vs no-shortcut ===")
x = r[r.exp.isin(["clean_cross", "clean_cross_noshortcut"])]
print(tab(x, ["ds", "model"], "exp", "auc"))
print("\n=== In-dataset clean macro-style F1: all vs no-shortcut ===")
x = r[r.exp.isin(["clean_in", "clean_in_noshortcut"])]
print(tab(x, ["ds", "model"], "exp", "f1"))
print("\n=== Defense: clean F1 / FPR ===")
print(tab(r[r.exp == "defense_clean"], ["ds", "model"], "exp", "f1"))
print(tab(r[r.exp == "defense_clean"], ["ds", "model"], "exp", "fpr"))
for f in [2.0, 4.0]:
    print(f"\n=== Defense: white-box ASR on MLP, factor x{f} ===")
    d = r[(r.exp == "defense_attack") & (r.factor == f)]
    print(tab(d, ["ds", "model"], "profile", "asr"))
for f in [2.0, 4.0]:
    print(f"\n=== Trees: transfer vs black-box ASR, factor x{f} ===")
    t = r[(r.exp == "trees_attack") & (r.factor == f)]
    t = t.assign(col=t.profile + "|" + t.attack)
    print(tab(t, ["ds", "model"], "col", "asr"))