"""EDA 시각화(평균 ± 1 표준편차만): 라벨별 persistence landscape λ1(t) 곡선.

변이 하나마다 H0/H1/H2의 λ1(t)를 구해 라벨(이온채널 = 병원성/양성, Kir2.1 = 발현 저하/그 외)별로 평균과 평균 ± 1SD(표본 표준편차, ddof=1) 띠를 그린다.
x축은 실제 Å(공통), 같은 행의 H0/H1/H2는 y 눈금을 공유한다. 판정 기준은 두지 않는다(순수 시각화).
출력: results/eda/mean_sd_{데이터}.png/.pdf (데이터별 1장) + results/eda/mean_sd_all.png/.pdf (전체 한 장)
사용법: python src/channel_ml/eda_plot.py [데이터 이름들...]   (기본: KCNQ1 KCNH2 SCN5A RYR2 Kir2.1)
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from channel_ml import data as D  # noqa: E402
from channel_ml.pl import COMMON_GRID as T, lambda1_curves  # noqa: E402

OUT = D.ROOT / "results" / "eda"
COLORS = {1: "#c0392b", 0: "#2471a3"}
DIM_TITLES = ["H0 (components)", "H1 (loops)", "H2 (cavities)"]


def style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "savefig.facecolor": "white"})


def draw_row(axes, L, y, names, ylabel):
    for dim in range(3):
        ax = axes[dim]
        for lab in (1, 0):
            x = L[y == lab, dim, :].astype(np.float64)
            mu, sd = x.mean(0), x.std(0, ddof=1)
            ax.fill_between(T, mu - sd, mu + sd, color=COLORS[lab], alpha=0.25, lw=0)
            ax.plot(T, mu, color=COLORS[lab], lw=1.6, label=f"{names[lab]} (n={len(x)})")
        ax.axvline(0, color="gray", lw=0.6, ls=":")
        ax.set_xlim(T[0], T[-1])
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")


def main(names):
    style(); OUT.mkdir(parents=True, exist_ok=True)
    curves = {}
    for nm in names:
        d = D.load(nm); curves[nm] = (lambda1_curves(d.diagrams), d.y, d.label_names, len(d.y))
        L, y, ln, n = curves[nm]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), constrained_layout=True, sharey=True)
        draw_row(axes, L, y, ln, rf"$\lambda_1(t)$  mean $\pm$ 1 SD")
        for dim in range(3):
            axes[dim].set_title(DIM_TITLES[dim]); axes[dim].set_xlabel(r"filtration scale $t$ ($\mathrm{\AA}$)")
        fig.suptitle(f"{nm}: persistence landscape by label (n={n})", fontsize=10)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"mean_sd_{nm}.{ext}", dpi=250 if ext == "png" else None, bbox_inches="tight")
        plt.close(fig)
        print("저장:", OUT / f"mean_sd_{nm}.png", flush=True)
    fig, axes = plt.subplots(len(names), 3, figsize=(11, 2.7 * len(names)), constrained_layout=True, sharex=True, squeeze=False)
    for r, nm in enumerate(names):
        L, y, ln, n = curves[nm]
        draw_row(axes[r], L, y, ln, f"{nm}\n" + r"$\lambda_1(t)$")
        for dim in range(3):
            axes[r, dim].sharey(axes[r, 0])
            if r == 0:
                axes[r, dim].set_title(DIM_TITLES[dim])
            if r == len(names) - 1:
                axes[r, dim].set_xlabel(r"filtration scale $t$ ($\mathrm{\AA}$)")
    fig.suptitle(r"Persistence landscape $\lambda_1(t)$: mean $\pm$ 1 SD by label", fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"mean_sd_all.{ext}", dpi=250 if ext == "png" else None, bbox_inches="tight")
    print("저장:", OUT / "mean_sd_all.png")


if __name__ == "__main__":
    main(sys.argv[1:] or list(D.DATASETS))
