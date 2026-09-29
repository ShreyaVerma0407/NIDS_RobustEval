import pandas as pd, yaml, sys
sys.path.insert(0, "src")
from common import feature_names

tr = {n: pd.read_parquet(f"data/processed/{n}_train.parquet") for n in ["unsw", "cic18"]}
te = {n: pd.read_parquet(f"data/processed/{n}_test.parquet") for n in ["unsw", "cic18"]}
f = {n: feature_names(d) for n, d in tr.items()}

print("n features:", {n: len(v) for n, v in f.items()})
print("only in unsw :", sorted(set(f["unsw"]) - set(f["cic18"])))
print("only in cic18:", sorted(set(f["cic18"]) - set(f["unsw"])))
print("same order   :", f["unsw"] == f["cic18"])

print("\nFEATURES (unsw):")
for c in f["unsw"]: print(" ", c)

prof = yaml.safe_load(open("configs/profiles.yaml"))["profiles"]
for k, lst in prof.items():
    print(f"\nprofile {k}: missing from data ->", [x for x in lst if x not in f["unsw"]])

for n in te:
    vc = te[n]["Attack"].value_counts()
    print(f"\n[{n}] test class counts (rows={len(te[n])}); classes <30 flagged:")
    for cl, v in vc.items():
        print(f"  {cl:35s} {v}" + ("   <-- too few" if v < 30 else ""))
    print("label balance:", te[n]["Label"].value_counts().to_dict())