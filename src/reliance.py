import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
pc = pd.read_csv("results/tables/per_class.csv")
pc = pc[pc.train == pc.test]
for ds in ["unsw", "cic18"]:
    cnt = pd.read_parquet(f"data/processed/{ds}_test.parquet")["Attack"].value_counts()
    d = pc[pc.train == ds].copy(); d["n"] = d.attack.map(cnt)
    small = sorted(d[d.n < 30].attack.unique())
    d = d[d.n >= 30]
    t = d.pivot_table(index="attack", columns="profile", values="recall_adv", aggfunc="mean")
    t.insert(0, "clean", d.groupby("attack").recall_clean.mean())
    t.insert(0, "n_test", d.groupby("attack").n.first())
    print(f"\n=== {ds}: MLP per-class recall, clean vs attacked (x4), mean over seeds ===")
    print(t.round(3).to_string())
    print("excluded (<30 test flows):", small)