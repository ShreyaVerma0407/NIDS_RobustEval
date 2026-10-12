import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
r = pd.read_csv("results/tables/defense_results.csv")
Path("results/figures").mkdir(parents=True, exist_ok=True)

def gbar(df, cat, hue, val, title, fname, ylabel):
    g = df.groupby([cat, hue])[val].agg(["mean", "sem"]).reset_index()
    cats = list(dict.fromkeys(g[cat])); hues = list(dict.fromkeys(g[hue]))
    w = 0.8 / len(hues); fig, ax = plt.subplots(figsize=(8, 4))
    for i, h in enumerate(hues):
        s = g[g[hue] == h].set_index(cat).reindex(cats)
        ax.bar(np.arange(len(cats)) + i * w, s["mean"], w, yerr=s["sem"].fillna(0), capsize=2, label=str(h))
    ax.set_xticks(np.arange(len(cats)) + w * (len(hues) - 1) / 2)
    ax.set_xticklabels(cats, rotation=15)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(); fig.tight_layout()
    fig.savefig(f"results/figures/{fname}.png", dpi=200); plt.close(fig)

da = r[r.exp == "defense_attack"]
d = da[(da.model == "std") & (da.factor == 4.0)]
gbar(d, "profile", "ds", "asr", "Standard MLP: ASR by attacker profile (x4)", "fig1_asr_by_profile", "Attack success rate")
for pn in ["strong", "unconstrained"]:
    d = da[(da.profile == pn) & (da.factor == 4.0)]
    gbar(d, "ds", "model", "asr", f"Defenses vs {pn} attacker (x4)", f"fig2_defense_{pn}", "Attack success rate")
x = r[r.exp.isin(["clean_cross", "clean_cross_noshortcut"])].copy()
x["setting"] = x["ds"] + "/" + x["model"]
gbar(x, "setting", "exp", "auc", "Cross-dataset clean AUC: all features vs no-shortcut", "fig3_cross_auc", "AUC")
print("figures saved to results/figures")