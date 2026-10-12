import pandas as pd, numpy as np
from scipy import stats
r = pd.read_csv("results/tables/defense_results.csv")
pairs = [("at_con", "std"), ("at_unc", "std"), ("at_con", "at_unc")]

def holm(p):
    p = np.asarray(p, float); k = len(p); order = np.argsort(p); adj = np.empty(k); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (k - rank) * p[i]); adj[i] = min(run, 1.0)
    return adj

def run(df, keys, val):
    pv = df.pivot_table(index=keys + ["seed"], columns="model", values=val).reset_index()
    out = []
    for k, g in pv.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        for a, b in pairs:
            if a not in g or b not in g: continue
            x = (g[a] - g[b]).dropna().to_numpy(); n = len(x)
            if n < 2: continue
            sd = x.std(ddof=1); m = x.mean()
            h = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
            dz = m / sd if sd > 0 else np.nan
            p = stats.ttest_1samp(x, 0).pvalue if (n >= 5 and sd > 0) else np.nan
            out.append(dict(zip(keys, k), metric=val, cmp=f"{a}-{b}", n=n, diff=m, ci95=h, dz=dz, p=p))
    o = pd.DataFrame(out)
    if len(o):
        o["p_holm"] = np.nan; ok = o.p.notna()
        if ok.any(): o.loc[ok, "p_holm"] = holm(o.loc[ok, "p"])
    return o

parts = []
da = r[r.exp == "defense_attack"]
for v in ["asr", "recall"]:
    parts.append(run(da, ["ds", "profile", "factor"], v))
dc = r[r.exp == "defense_clean"]
for v in ["f1", "fpr"]:
    parts.append(run(dc, ["ds"], v))
o = pd.concat([p for p in parts if len(p)], ignore_index=True)
o.to_csv("results/tables/stats_defense.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(o.round(3).to_string())
print("\nNegative diff = first model has LOWER value. For asr/fpr lower is better; for recall/f1 higher is better.")