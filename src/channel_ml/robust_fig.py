"""KCNH2·Kir2.1: 섭동 크기(rho0)에 따른 AUC (vanilla + 좌표 vs vanilla + PL). 고정 XGB 설정, GNM, 이웃 재선택, 구조 표본 5개(점=평균, 막대=표준편차), rho0=0은 섭동 없는 기준."""
import csv, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parents[2]
for f in ("Malgun Gothic", "NanumGothic"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
COL = {"vanilla + 좌표": "#c0504d", "vanilla + PL": "#1f5fa8"}
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), dpi=300)
for ax, name in zip(axes, ["KCNH2", "Kir2.1"]):
    rows = list(csv.DictReader(open(ROOT / "results" / "gnm_robustness_vc_fixed" / f"{name}_draws.csv", encoding="utf-8-sig")))
    for m, c in COL.items():
        rs = sorted({float(r["rho0"]) for r in rows})
        clean = float([r for r in rows if r["model"] == m][0]["auc_clean"])
        xs, mu, sd = [0.0], [clean], [0.0]
        for rho in rs:
            a = np.array([float(r["auc"]) for r in rows if r["model"] == m and float(r["rho0"]) == rho])
            xs.append(rho); mu.append(a.mean()); sd.append(a.std())
        ax.errorbar(xs, mu, yerr=sd, color=c, marker="o", ms=4.5, lw=1.6, capsize=3, label=m)
    ax.set_title(name, fontsize=11); ax.set_xlabel(r"섭동 크기 $\rho_0$ (Å)"); ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.grid(alpha=0.3, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("pooled AUC"); axes[0].legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout()
out = ROOT / "results" / "gnm_robustness_vc_fixed" / "fig_auc_vs_noise.png"; fig.savefig(out); fig.savefig(ROOT / "docs" / "paper" / "figs" / "fig_auc_vs_noise.png"); print(out)
