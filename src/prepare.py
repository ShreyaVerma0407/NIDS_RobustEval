import sys, json
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from common import cfg

DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT"]
MIN_CLASS = 10
CHUNK = 250_000

def chunks(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        for b in pq.ParquetFile(path).iter_batches(batch_size=CHUNK):
            yield b.to_pandas()
    else:
        yield from pd.read_csv(path, chunksize=CHUNK, low_memory=False)

def main(name):
    c = cfg(); seed = c["seed"]; rng = np.random.default_rng(seed)
    path = c["datasets"][name]["path"]
    seen, pools, raw_counts = set(), {}, {}
    stats = dict(rows=0, bad_rows=0, duplicates=0)

    for ch in chunks(path):
        ch.columns = [x.strip() for x in ch.columns]
        assert {"Label", "Attack"} <= set(ch.columns), ch.columns.tolist()
        stats["rows"] += len(ch)
        ch = ch.drop(columns=[x for x in DROP if x in ch.columns])
        feats = [x for x in ch.columns if x not in ("Label", "Attack")]
        ch[feats] = ch[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
        ch[feats] = ch[feats].replace([np.inf, -np.inf], np.nan)
        n = len(ch); ch = ch.dropna(); stats["bad_rows"] += n - len(ch)

        # global exact-duplicate removal (features + attack label)
        h = pd.util.hash_pandas_object(ch[feats + ["Attack"]], index=False).to_numpy().tolist()
        keep = np.fromiter((v not in seen and not seen.add(v) for v in h), bool, len(h))
        stats["duplicates"] += int((~keep).sum()); ch = ch[keep].copy()

        ch["Label"] = ch["Label"].astype(int)
        ch["_k"] = rng.random(len(ch)).astype("float32")
        for cls, g in ch.groupby("Attack"):
            raw_counts[cls] = raw_counts.get(cls, 0) + len(g)
            cap = c["cap_benign"] if str(cls).lower() == "benign" else c["cap_attack"]
            p = g if cls not in pools else pd.concat([pools[cls], g], ignore_index=True)
            pools[cls] = p.nsmallest(cap, "_k") if len(p) > cap else p
        print("processed rows so far:", stats["rows"], end="\r")

    print()
    small = [k for k, v in raw_counts.items() if v < MIN_CLASS]
    if small: print("[WARN] dropping classes with <", MIN_CLASS, "unique flows:", small)
    df = pd.concat([v for k, v in pools.items() if k not in small], ignore_index=True).drop(columns="_k")
    print(df["Attack"].value_counts())
    tr, te = train_test_split(df, test_size=c["test_size"], stratify=df["Attack"], random_state=seed)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("results/logs").mkdir(parents=True, exist_ok=True)
    tr.to_parquet(f"data/processed/{name}_train.parquet")
    te.to_parquet(f"data/processed/{name}_test.parquet")
    json.dump(dict(dataset=name, seed=seed, caps=[c["cap_attack"], c["cap_benign"]], stats=stats,
                   unique_rows_per_class=raw_counts, final_rows=len(df), train=len(tr), test=len(te)),
              open(f"results/logs/prepare_{name}.json", "w"), indent=2)
    print("saved", len(tr), len(te), "| log: results/logs/prepare_%s.json" % name)

if __name__ == "__main__":
    main(sys.argv[1])