import numpy as np
import pandas as pd
import time

from pathlib import Path

from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
    average_precision_score,
)

from common import (
    cfg,
    seed_all,
    feature_names,
    Prep,
    load_profiles,
    load_inc,
    repair,
)

from models import train_mlp, proba_mlp, train_xgb, train_rf

from attacks import pgd


C = cfg()
rows, cls_rows = [], []


def load(n):
    return (
        pd.read_parquet(f"data/processed/{n}_train.parquet"),
        pd.read_parquet(f"data/processed/{n}_test.parquet"),
    )


def metrics(y, p):
    yh = (p >= 0.5).astype(int)

    fp = ((yh == 1) & (y == 0)).sum()
    tn = ((yh == 0) & (y == 0)).sum()

    return dict(
        f1=f1_score(y, yh),
        precision=precision_score(y, yh, zero_division=0),
        recall=recall_score(y, yh),
        fpr=fp / max(fp + tn, 1),
        auc=roc_auc_score(y, p),
        ap=average_precision_score(y, p),
    )


data = {n: load(n) for n in C["datasets"]}

f_u = feature_names(data["unsw"][0])
f_c = feature_names(data["cic18"][0])

names = [c for c in f_u if c in set(f_c)]

print(
    "using",
    len(names),
    "shared features; dropped:",
    sorted(set(f_u) ^ set(f_c)),
)

for n in data:
    data[n] = tuple(
        d[names + ["Label", "Attack"]]
        for d in data[n]
    )

profiles = load_profiles(names)
inc = load_inc(names)


for seed in C["model_seeds"]:

    for A, B in [("unsw", "cic18"), ("cic18", "unsw")]:

        seed_all(seed)
        t0 = time.time()

        trA = data[A][0]

        prep = Prep().fit(
            trA[names].to_numpy()
        )

        Ztr = prep.transform(
            trA[names].to_numpy()
        )

        ytr = trA["Label"].to_numpy()

        models = {
            "mlp": train_mlp(Ztr, ytr, seed),
            "xgb": train_xgb(Ztr, ytr, seed),
            "rf": train_rf(Ztr, ytr, seed),
        }

        predict = {
            "mlp": lambda Z: proba_mlp(models["mlp"], Z),
            "xgb": lambda Z: models["xgb"].predict_proba(Z)[:, 1],
            "rf": lambda Z: models["rf"].predict_proba(Z)[:, 1],
        }

        print(
            f"seed {seed} train {A} done in "
            f"{time.time() - t0:.0f}s"
        )

        for tgt in (A, B):

            te = data[tgt][1]

            Z = prep.transform(
                te[names].to_numpy()
            )

            y = te["Label"].to_numpy()
            atk = te["Attack"].to_numpy()

            mal = y == 1

            clean_pred = {
                k: (f(Z) >= 0.5)
                for k, f in predict.items()
            }

            # Clean results
            for k, f in predict.items():

                rows.append(
                    dict(
                        seed=seed,
                        train=A,
                        test=tgt,
                        model=k,
                        profile="clean",
                        eps=0,
                        **metrics(y, f(Z)),
                        asr=np.nan,
                    )
                )

            # Adversarial evaluation
            for pname, mask in profiles.items():

                for eps in C["attack"]["factors"]:

                    evec = (
                        np.log(eps) / prep.rng
                    ).astype("float32")

                    Za = Z.copy()

                    adv = pgd(
                        models["mlp"],
                        Z[mal],
                        evec,
                        C["attack"]["steps"],
                        mask,
                        inc,
                    )

                    Za[mal] = repair(
                        prep,
                        adv,
                        Z[mal],
                        mask,
                        names,
                    )

                    for k, f in predict.items():

                        p = f(Za)
                        yh = p >= 0.5

                        det = clean_pred[k] & mal

                        asr = (
                            (det & ~yh).sum()
                            / max(det.sum(), 1)
                        )

                        rows.append(
                            dict(
                                seed=seed,
                                train=A,
                                test=tgt,
                                model=k,
                                profile=pname,
                                eps=eps,
                                **metrics(y, p),
                                asr=asr,
                                ndet=int(det.sum()),
                            )
                        )

                        if (
                            k == "mlp"
                            and eps
                            == C["attack"]["factors"][-1]
                        ):

                            for cl in np.unique(atk[mal]):

                                s = atk == cl

                                cls_rows.append(
                                    dict(
                                        seed=seed,
                                        train=A,
                                        test=tgt,
                                        profile=pname,
                                        attack=cl,
                                        recall_clean=clean_pred[k][s].mean(),
                                        recall_adv=yh[s].mean(),
                                    )
                                )

            Path("results/tables").mkdir(
                parents=True,
                exist_ok=True,
            )

            pd.DataFrame(rows).to_csv(
                "results/tables/main_results.csv",
                index=False,
            )

            pd.DataFrame(cls_rows).to_csv(
                "results/tables/per_class.csv",
                index=False,
            )


print("done")