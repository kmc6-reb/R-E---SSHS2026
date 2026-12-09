"""KCNH2: 좌표 단독 vs PL 단독, 섭동 크기(ρ0)에 따른 pooled AUC. 점=구조 표본, 선=평균±SD(10개)."""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[2]
name = sys.argv[1] if len(sys.argv) > 1 else "KCNH2"
mg = ROOT / "results/gnm_robustness_cp_fixed_rhocal_acc65" / f"{name}_merged_0to6.5_draws.csv"
d = pd.read_csv(mg) if mg.exists() else pd.read_csv(ROOT / "results/gnm_robustness_cp_fixed" / f"{name}_draws.csv")
N = d.rep.nunique()
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
col = {"좌표": "#c0504d", "PL": "#1f5fa8"}
fig, ax = plt.subplots(figsize=(5.4, 3.9), dpi=200)
for k, m in enumerate(["좌표", "PL"]):
    g = d[d.model == m]; clean = g.auc_clean.iloc[0]
    xs = [0.0] + sorted(g.rho0.unique()); mu = [clean]; sd = [0.0]
    for r in xs[1:]:
        v = g[g.rho0 == r].auc.values; mu.append(v.mean()); sd.append(v.std())
        ax.scatter(np.full(len(v), r) + (-0.02 if k == 0 else 0.02), v, s=9, color=col[m], alpha=0.25, lw=0)
    ax.errorbar(xs, mu, yerr=sd, color=col[m], marker="o", ms=5, lw=1.8, capsize=3, label=("좌표 단독" if m == "좌표" else "PL 단독"))
ax.axhline(0.5, color="gray", ls=":", lw=0.8)
ax.set_xlabel("섭동 크기 ρ0 (Å, GNM)"); ax.set_ylabel("pooled AUC")
ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5]); ax.set_title(f"{name}: 섭동에 따른 AUC (평균±SD, 구조 표본 {N}개)", fontsize=10)
ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.25)
fig.tight_layout()
out = ROOT / "results/gnm_robustness_cp_fixed" / f"fig_{name}_n{N}.png"; fig.savefig(out); print(out)
