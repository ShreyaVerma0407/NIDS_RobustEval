import time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from common import cfg, seed_all, feature_names, Prep, load_profiles, load_inc, repair
from models import MLP, train_mlp, proba_mlp, train_xgb, train_rf
from attacks import pgd

C = cfg()
SEEDS = C["model_seeds"]
FACTORS = [2.0, 4.0]
EVAL_PROFILES = ["medium", "strong", "unconstrained"]
TRAIN_FACTOR = 2.0
N_BB, BB_ITERS = 3000, 30
SHORTCUT = ["L4_DST_PORT", "L7_PROTO", "PROTOCOL", "MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN",
            "TCP_WIN_MAX_OUT", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID",
            "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE"]

data = {n: pd.concat([pd.read_parquet(f"data/processed/{n}_train.parquet"),
                      pd.read_parquet(f"data/processed/{n}_test.parquet")], ignore_index=True)
        for n in C["datasets"]}
f_u, f_c = feature_names(data["unsw"]), feature_names(data["cic18"])
names = [c for c in f_u if c in set(f_c)]
profiles = load_profiles(names)
inc = load_inc(names)
zero = np.zeros(len(names), "float32")
rows = []

def R(**k):
    rows.append(k)

def mets(y, p):
    yh = p >= 0.5
    fp = (yh & (y == 0)).sum(); tn = ((~yh) & (y == 0)).sum()
    return dict(f1=f1_score(y, yh), recall=recall_score(y, yh),
                fpr=fp / max(fp + tn, 1), auc=roc_auc_score(y, p))

def train_mlp_at(X, y, seed, mask, inc_v, evec, steps=5, epochs=8, bs=1024, lr=1e-3):
    torch.manual_seed(seed)
    m = MLP(X.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xt = torch.from_numpy(X); yt = torch.from_numpy(y.astype("float32"))
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]; xb, yb = Xt[idx], yt[idx]
            mal = yb == 1
            if mal.any():
                adv = torch.from_numpy(pgd(m, xb[mal].numpy(), evec, steps, mask, inc_v))
                xb = torch.cat([xb, adv]); yb = torch.cat([yb, torch.ones(len(adv))])
            loss = F.binary_cross_entropy_with_logits(m(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

def rs_attack(f, Z, ev, mask, ic, iters, rng):
    """Query-based black-box random search; uses only output probabilities."""
    lo = np.clip(Z - ev * (1 - ic), 0, 1); hi = np.clip(Z + ev, 0, 1)
    best = Z.copy(); pb = f(best)
    for _ in range(iters):
        sel = (rng.random(Z.shape) < 0.3) & (mask > 0)
        corner = np.where(rng.random(Z.shape) < 0.5, lo, hi)
        cand = np.where(sel, corner, best)
        pc = f(cand); imp = pc < pb
        best[imp] = cand[imp]; pb[imp] = pc[imp]
    return best

def fit3(Z, y, seed):
    m = {"mlp": train_mlp(Z, y, seed), "xgb": train_xgb(Z, y, seed), "rf": train_rf(Z, y, seed)}
    pred = {"mlp": lambda X: proba_mlp(m["mlp"], X),
            "xgb": lambda X: m["xgb"].predict_proba(X)[:, 1],
            "rf": lambda X: m["rf"].predict_proba(X)[:, 1]}
    return pred, m

def save():
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv("results/tables/defense_results.csv", index=False)

for seed in SEEDS:
    for A, B in [("unsw", "cic18"), ("cic18", "unsw")]:
        t0 = time.time(); seed_all(seed); rng = np.random.default_rng(seed)
        tr, te = train_test_split(data[A], test_size=C["test_size"],
                                  stratify=data[A]["Attack"], random_state=seed)
        prep = Prep().fit(tr[names].to_numpy())
        Ztr = prep.transform(tr[names].to_numpy()); ytr = tr["Label"].to_numpy()
        Zte = prep.transform(te[names].to_numpy()); yte = te["Label"].to_numpy()
        ZB = prep.transform(data[B][names].to_numpy()); yB = data[B]["Label"].to_numpy()
        base = dict(seed=seed, ds=A)

        pred, std = fit3(Ztr, ytr, seed)
        for k, f in pred.items():
            R(**base, exp="clean_in", model=k, **mets(yte, f(Zte)))
            R(**base, exp="clean_cross", model=k, **mets(yB, f(ZB)))

        # shortcut-feature ablation
        n2 = [n for n in names if n not in SHORTCUT]
        p2 = Prep().fit(tr[n2].to_numpy())
        pred2, _ = fit3(p2.transform(tr[n2].to_numpy()), ytr, seed)
        Z2te = p2.transform(te[n2].to_numpy()); Z2B = p2.transform(data[B][n2].to_numpy())
        for k, f in pred2.items():
            R(**base, exp="clean_in_noshortcut", model=k, **mets(yte, f(Z2te)))
            R(**base, exp="clean_cross_noshortcut", model=k, **mets(yB, f(Z2B)))

        # defended MLPs
        evt = (np.log(TRAIN_FACTOR) / prep.rng).astype("float32")
        defended = {"std": std["mlp"],
                    "at_unc": train_mlp_at(Ztr, ytr, seed, profiles["unconstrained"], zero, evt),
                    "at_con": train_mlp_at(Ztr, ytr, seed, profiles["strong"], inc, evt)}
        mal = yte == 1
        for dn, dm in defended.items():
            pc = proba_mlp(dm, Zte)
            R(**base, exp="defense_clean", model=dn, **mets(yte, pc))
            R(**base, exp="defense_clean_cross", model=dn, **mets(yB, proba_mlp(dm, ZB)))
            det = mal & (pc >= 0.5)
            for pn in EVAL_PROFILES:
                mk = profiles[pn]; ic = zero if pn == "unconstrained" else inc
                for fct in FACTORS:
                    ev = (np.log(fct) / prep.rng).astype("float32")
                    adv = pgd(dm, Zte[mal], ev, 10, mk, ic)
                    Za = Zte.copy(); Za[mal] = repair(prep, adv, Zte[mal], mk, names)
                    pa = proba_mlp(dm, Za)
                    R(**base, exp="defense_attack", model=dn, profile=pn, factor=fct,
                      asr=(det & (pa < 0.5)).sum() / max(det.sum(), 1),
                      recall=recall_score(yte, pa >= 0.5), ndet=int(det.sum()))
            # gradient-masking check: stronger and gradient-free attacks on the defended MLP
            sub_i = rng.choice(np.where(mal)[0], size=min(N_BB, int(mal.sum())), replace=False)
            Zs_ = Zte[sub_i]; fm = (lambda X, m=dm: proba_mlp(m, X))
            dets = fm(Zs_) >= 0.5
            if dets.sum() > 0:
                for pn in ["strong", "unconstrained"]:
                    mk = profiles[pn]; ic = zero if pn == "unconstrained" else inc
                    ev = (np.log(4.0) / prep.rng).astype("float32")
                    for an, adv in {"pgd50": pgd(dm, Zs_, ev, 50, mk, ic),
                                    "blackbox_rs": rs_attack(fm, Zs_, ev, mk, ic, BB_ITERS, rng)}.items():
                        pa = fm(repair(prep, adv, Zs_, mk, names))
                        R(**base, exp="defense_check", model=dn, profile=pn, factor=4.0, attack=an,
                          asr=(dets & (pa < 0.5)).sum() / dets.sum(), ndet=int(dets.sum()))

        # trees: transfer vs query-based black-box on the same flows
        sub = rng.choice(np.where(mal)[0], size=min(N_BB, int(mal.sum())), replace=False)
        Zs = Zte[sub]
        for k in ["xgb", "rf"]:
            f = pred[k]; detk = f(Zs) >= 0.5
            if detk.sum() == 0: continue
            for pn in EVAL_PROFILES:
                mk = profiles[pn]; ic = zero if pn == "unconstrained" else inc
                for fct in FACTORS:
                    ev = (np.log(fct) / prep.rng).astype("float32")
                    advs = {"transfer": pgd(std["mlp"], Zs, ev, 10, mk, ic),
                            "blackbox_rs": rs_attack(f, Zs, ev, mk, ic, BB_ITERS, rng)}
                    for an, adv in advs.items():
                        pa = f(repair(prep, adv, Zs, mk, names))
                        R(**base, exp="trees_attack", model=k, profile=pn, factor=fct, attack=an,
                          asr=(detk & (pa < 0.5)).sum() / detk.sum(), ndet=int(detk.sum()))
        save()
        print(f"seed {seed} train {A} done in {time.time()-t0:.0f}s", flush=True)
print("done")