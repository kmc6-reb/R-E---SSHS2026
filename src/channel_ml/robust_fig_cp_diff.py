"""KCNH2 좌표 단독 vs PL 단독: (위) ρ0별 AUC 평균±SD, (아래) 구조 표본끼리 짝지은 차이 PL−좌표의 평균과 95% bootstrap CI.
CI가 0을 제외하는 지점은 채운 마커, 포함하는 지점은 빈 마커. 아래 패널 오른쪽 끝에 전 범위 합산 평균 격차와 CI를 표시."""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[2]
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("name", nargs="?", default="KCNH2")
ap.add_argument("--src", default="results/gnm_robustness_cp_fixed_rhocal_acc65/{name}_merged_0to6.5_draws.csv")
ap.add_argument("--rmax", type=float, default=None); ap.add_argument("--suffix", default="0to6.5")
ap.add_argument("--pooled_label", default="전 범위")
ap.add_argument("--pool_min", type=float, default=None)  # 합산에 쓸 최소 ρ0(예: 0.2). 없으면 그림의 전체 ρ0
A = ap.parse_args(); name = A.name
d = pd.read_csv(ROOT / A.src.format(name=name))
if A.rmax is not None: d = d[d.rho0 <= A.rmax + 1e-9]
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
col = {"좌표": "#c0504d", "PL": "#1f5fa8"}; rng = np.random.default_rng(0); B = 10000
rhos = sorted(d.rho0.unique()); N = d.rep.nunique()
P = {m: d[d.model == m].pivot(index="rep", columns="rho0", values="auc")[rhos] for m in col}
clean = {m: d[d.model == m].auc_clean.iloc[0] for m in col}

fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 6.6), dpi=200, sharex=True, gridspec_kw=dict(height_ratios=[1.35, 1]))
span = rhos[-1]
for k, m in enumerate(col):
    xs = [0.0] + rhos; mu = [clean[m]] + list(P[m].mean()); sd = [0.0] + list(P[m].std(ddof=1))
    a1.errorbar(np.array(xs) + (-1 if k == 0 else 1) * 0.006 * span, mu, yerr=sd, color=col[m], marker="o", ms=4.5, lw=1.6, capsize=2.5,
                label=("좌표 단독" if m == "좌표" else "PL 단독"))
a1.axhline(0.5, color="gray", ls=":", lw=0.8); a1.set_ylabel("pooled AUC (평균 ± SD)")
a1.legend(frameon=False, fontsize=9, loc="upper right"); a1.grid(alpha=0.25)
a1.set_title(f"{name}: 섭동 크기에 따른 AUC와 짝지은 차이 (구조 표본 {N}개)", fontsize=10)

G = (P["PL"] - P["좌표"]).values  # (rep, rho)
mean = G.mean(0)
boot = np.array([G[rng.integers(0, N, N)].mean(0) for _ in range(B)])
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
for x, mu_, l, h in zip(rhos, mean, lo, hi):
    sig = l > 0 or h < 0
    a2.errorbar(x, mu_, yerr=[[mu_ - l], [h - mu_]], fmt="o", ms=5.5, color="#1f5fa8", mfc=("#1f5fa8" if sig else "white"), capsize=3, lw=1.4)
pm = np.array([r >= (A.pool_min or -1) - 1e-9 for r in rhos]); pooled = G[:, pm].mean(1); pb = np.array([pooled[rng.integers(0, N, N)].mean() for _ in range(B)]); pl, ph = np.percentile(pb, [2.5, 97.5])
span = rhos[-1]; xp = rhos[-1] + 0.09 * span + 0.1
a2.errorbar(xp, pooled.mean(), yerr=[[pooled.mean() - pl], [ph - pooled.mean()]], fmt="D", ms=6, color="black", capsize=3, lw=1.6)
a2.text(xp, ph + 0.003, f"{A.pooled_label}\n{pooled.mean():+.3f}\n[{pl:+.3f}, {ph:+.3f}]", ha="center", va="bottom", fontsize=7.5)
a2.axhline(0, color="gray", lw=0.9)
a2.set_ylabel("PL - 좌표 (평균, 95% CI)"); a2.set_xlabel("섭동 크기 ρ0 (Å, GNM)"); a2.grid(alpha=0.25)
a2.set_xticks([0] + rhos + [xp]); a2.set_xticklabels(["0"] + [f"{r:g}" for r in rhos] + ["합산"], fontsize=(8 if len(rhos) <= 10 else 6.5))
a2.text(0.01, 0.03, "채운 점: 95% CI가 0을 제외   빈 점: 0을 포함", transform=a2.transAxes, fontsize=7.5, color="#444")
a2.set_ylim(min(lo.min(), pl) - 0.01, max(hi.max(), ph) + 0.03)
fig.tight_layout()
out = ROOT / "results/gnm_robustness_cp_fixed" / f"fig_{name}_AUC_diff_{A.suffix}.png"; fig.savefig(out); print(out.name)
for x, mu_, l, h in zip(rhos, mean, lo, hi): print(f"{x}: {mu_:+.4f} [{l:+.4f},{h:+.4f}]")
print(f"합산: {pooled.mean():+.4f} [{pl:+.4f},{ph:+.4f}]")
