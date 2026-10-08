import pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
r = pd.read_csv("results/tables/main_results.csv")
key = ["train", "test", "model"]
print("=== CLEAN (F1 / recall / FPR) ===")
print(r[r.profile == "clean"].groupby(key)[["f1", "recall", "fpr"]].mean().round(3))
emax = r.eps.max()
a = r[(r.eps == emax)]
print(f"\n=== ATTACK SUCCESS RATE, eps={emax} ===")
print(a.pivot_table(index=key, columns="profile", values="asr").round(3))
print(f"\n=== RECALL UNDER ATTACK, eps={emax} ===")
print(a.pivot_table(index=key, columns="profile", values="recall").round(3))
print("\n=== MLP ASR vs eps (in-dataset) ===")
m = r[(r.model == "mlp") & (r.train == r.test) & (r.profile != "clean")]
print(m.pivot_table(index=["train", "profile"], columns="eps", values="asr").round(3))
print("\n=== AUC / PR-AUC, clean (threshold-free) ===")
print(r[r.profile == "clean"].groupby(key)[["auc", "ap"]].mean().round(3))
print("\n=== min #detected malicious flows behind each ASR (small = unreliable) ===")
print(r[r.profile != "clean"].groupby(key)["ndet"].min())
print("\n=== FEATURE-GROUP ABLATION: MLP, in-dataset ASR ===")
gr = r[(r.model == "mlp") & (r.train == r.test) & (r.eps.isin([2.0, 4.0]))
       & (r.profile.str.startswith("medium") | r.profile.isin(["strong", "unconstrained"]))]
print(gr.pivot_table(index=["train", "eps"], columns="profile", values="asr").round(3))