import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
r = pd.read_csv("results/tables/defense_results.csv")

def ci(x):
    x = x.dropna()
    return stats.t.ppf(0.975, len(x) - 1) * x.sem() if len(x) > 1 else np.nan

def tab(df, idx, col, val):
    g = df.groupby(idx + [col])[val]
    m, c = g.mean(), g.apply(ci)
    s = pd.Series([f"{a:.3f}" if np.isnan(b) else f"{a:.3f}±{b:.3f}" for a, b in zip(m, c)], index=m.index)
    return s.unstack(col)

def show(title, df, idx, col, val):
    print(f"\n=== {title} ===")
    print("(no rows)" if len(df) == 0 else tab(df, idx, col, val).to_string())

print("seeds:", sorted(r.seed.unique()))
for v in ["f1", "recall", "fpr"]:
    show(f"Clean in-dataset {v}", r[r.exp == "clean_in"], ["ds", "model"], "exp", v)
x = r[r.exp.isin(["clean_cross", "clean_cross_noshortcut"])]
show("Cross-dataset clean AUC: all features vs no-shortcut", x, ["ds", "model"], "exp", "auc")
x = r[r.exp.isin(["clean_in", "clean_in_noshortcut"])]
show("In-dataset F1: all vs no-shortcut", x, ["ds", "model"], "exp", "f1")
for v in ["f1", "recall", "fpr"]:
    show(f"Defense clean {v}", r[r.exp == "defense_clean"], ["ds"], "model", v)
show("Defense clean cross-dataset AUC", r[r.exp == "defense_clean_cross"], ["ds"], "model", "auc")
for f in [2.0, 4.0]:
    d = r[(r.exp == "defense_attack") & (r.factor == f)]
    show(f"White-box ASR on MLP variants, x{f}", d, ["ds", "model"], "profile", "asr")
    show(f"Recall under attack, x{f}", d, ["ds", "model"], "profile", "recall")
for f in [2.0, 4.0]:
    t = r[(r.exp == "trees_attack") & (r.factor == f)]
    t = t.assign(col=t.profile + "|" + t.attack)
    show(f"Trees: transfer vs black-box ASR, x{f}", t, ["ds", "model"], "col", "asr")
c = r[r.exp == "defense_check"]
c = c.assign(col=c.profile + "|" + c.attack)
show("Gradient-masking check at x4 (compare with white-box 10-step PGD ASR above)", c, ["ds", "model"], "col", "asr")