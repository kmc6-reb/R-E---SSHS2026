"""KCNH2 좌표 단독 vs PL 단독: ρ0별 pooled AUC 평균±SE(=SD/√N) 한 패널(축은 데이터 범위로 자름)."""
import sys, pathlib, argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("name", nargs="?", default="KCNH2")
ap.add_argument("--src", default="results/gnm_robustness_cp_fixed_rhocal_step01/{name}_merged_0.1to6.5_draws.csv")
ap.add_argument("--rmax", type=float, default=1.5); ap.add_argument("--suffix", default="thermal_step01_auc")
A = ap.parse_args(); name = A.name
d = pd.read_csv(ROOT / A.src.format(name=name)); d = d[d.rho0 <= A.rmax + 1e-9]
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
col = {"좌표": "#c0504d", "PL": "#1f5fa8"}
rhos = sorted(d.rho0.unique()); N = d.rep.nunique()
P = {m: d[d.model == m].pivot(index="rep", columns="rho0", values="auc")[rhos] for m in col}
clean = {m: d[d.model == m].auc_clean.iloc[0] for m in col}
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
span = rhos[-1]; ylo, yhi = 1, 0
for k, m in enumerate(col):
    xs = np.array([0.0] + rhos); mu = np.array([clean[m]] + list(P[m].mean())); sd = np.array([0.0] + list(P[m].std(ddof=1) / np.sqrt(N)))
    ax.errorbar(xs + (-1 if k == 0 else 1) * 0.006 * span, mu, yerr=sd, color=col[m], marker="o", ms=4.5, lw=1.6, capsize=2.5,
                label=("좌표 단독" if m == "좌표" else "PL 단독"))
    ylo, yhi = min(ylo, (mu - sd).min()), max(yhi, (mu + sd).max())
pad = 0.06 * (yhi - ylo)
ax.set_ylim(ylo - pad, yhi + pad); ax.set_xlim(-0.05 * span, span * 1.04)
ax.set_xticks([0] + rhos); ax.set_xticklabels(["0"] + [f"{r:g}" for r in rhos], fontsize=8)
ax.set_ylabel("pooled AUC (평균 ± SE)"); ax.set_xlabel("섭동 크기 ρ0 (Å, GNM)")
ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.grid(alpha=0.25)
ax.set_title(f"{name}: 섭동 크기에 따른 AUC (구조 표본 {N}개)", fontsize=10)
fig.tight_layout()
out = ROOT / "results/gnm_robustness_cp_fixed" / f"fig_{name}_AUC_{A.suffix}.png"; fig.savefig(out); print(out, ylo, yhi)
