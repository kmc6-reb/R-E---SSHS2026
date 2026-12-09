"""보고서(docs/paper)용 그림. 양식 규격: 그림은 가로 13 cm 미만·300 ppi 이상, 차트는 가로 7 cm × 세로 5 cm 정도, 글씨 8~9 pt.

fig_tda_paper.png : 변이 하나의 국소 Cα 점군 -> H1 고리 -> persistence diagram -> landscape (5.0 in 폭, 글씨 7 pt 이상)
fig_gain_chart.png: GNM 섭동 크기에 따른 baseline + PL의 AUC 이득 (7 cm × 5 cm, 한 차트에 세 계열)
사용법: python src/channel_ml/paper_figs.py
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from channel_ml import tda_figure as TF  # noqa: E402
from channel_ml.pl import landscape_layers  # noqa: E402

ROOT = TF.D.ROOT
OUT = ROOT / "docs" / "paper" / "figs"
FONT = r"C:\Windows\Fonts\HANDotum.ttf"
if pathlib.Path(FONT).exists():
    fm.fontManager.addfont(FONT); FAMILY = fm.FontProperties(fname=FONT).get_name()
else:
    FAMILY = "DejaVu Sans"


def style(fs):
    plt.rcParams.update({"font.family": [FAMILY, "DejaVu Sans"], "font.size": fs, "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0, "pdf.fonttype": 42,
                         "savefig.facecolor": "white", "mathtext.default": "regular", "axes.unicode_minus": True})


def tda_example(name="KCNH2"):
    ex = TF.pick_example(name); a = TF.analyse(name, ex); style(7)
    h1 = a["h1"]; l1, l2 = a["loops"]; lo, hi = h1.min() - 0.3, h1.max() + 0.3
    t = np.arange(lo, hi, 0.01); L = landscape_layers(h1, t, 3)
    fig = plt.figure(figsize=(5.0, 3.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95])
    ax = fig.add_subplot(gs[0, 0], projection="3d"); TF.cloud(ax, a); TF.face_view(ax, a["pts"], np.arange(len(a["pts"])))
    ax.set_title(f"Cα cloud (n = {len(a['pts'])})", fontsize=7, pad=1)
    for k, (lp, col) in enumerate(((l1, TF.C1), (l2, TF.C2))):
        ax = fig.add_subplot(gs[0, 1 + k], projection="3d"); TF.cloud(ax, a, col, lp["birth"], lp)
        n_res = len(lp["cycle"]) if lp["cycle"] else "?"
        ax.set_title(f"Loop {k + 1} ({n_res} res.)\n[{lp['birth']:.2f}, {lp['death']:.2f}] Å", fontsize=7, color=col, pad=1)
    ax = fig.add_subplot(gs[1, 0]); ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.5); ax.scatter(h1[:, 0], h1[:, 1], s=3.5, c="0.25", lw=0, alpha=0.7)
    for lp, col, k in ((l1, TF.C1, 1), (l2, TF.C2, 2)):
        ax.scatter([lp["birth"]], [lp["death"]], s=24, facecolor="none", edgecolor=col, lw=0.9)
        ax.annotate(str(k), (lp["birth"], lp["death"]), xytext=(-7, 2), textcoords="offset points", fontsize=7, color=col, fontweight="bold")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal"); ax.set_xlabel("Birth (Å)", labelpad=1); ax.set_ylabel("Death (Å)", labelpad=1); ax.set_title("H1 diagram", fontsize=7, pad=2)
    ax = fig.add_subplot(gs[1, 1]); top = h1[np.argsort(-(h1[:, 1] - h1[:, 0]))[:15]]
    for k, (b, de) in enumerate(top):
        ax.plot([b, de], [k, k], color=TF.C1 if k == 0 else (TF.C2 if k == 1 else "0.45"), lw=1.3 if k < 2 else 0.8, solid_capstyle="butt")
    ax.set_ylim(len(top), -1); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(lo, hi); ax.set_xlabel("Filtration value (Å)", labelpad=1); ax.set_title("H1 barcode (top 15)", fontsize=7, pad=2)
    ax = fig.add_subplot(gs[1, 2])
    for k, (ls, lw) in enumerate((("-", 1.0), ("--", 0.8), (":", 0.8))):
        ax.plot(t, L[k], color="k", ls=ls, lw=lw, label=r"$\lambda_" + str(k + 1) + "$")
    for lp, col in ((l1, TF.C1), (l2, TF.C2)):
        ax.plot([lp["birth"], (lp["birth"] + lp["death"]) / 2, lp["death"]], [0, (lp["death"] - lp["birth"]) / 2, 0], color=col, lw=0.8)
    ax.set_xlim(lo, hi); ax.set_ylim(0, None); ax.set_xlabel("$t$ (Å)", labelpad=1); ax.set_ylabel(r"$\lambda_k(t)$ (Å)", labelpad=1); ax.set_title("H1 landscape", fontsize=7, pad=2)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.6, borderaxespad=0.1)
    for letter, bx in zip("abcdef", fig.axes[:6]):
        (bx.text2D if hasattr(bx, "text2D") else bx.text)(-0.02 if letter in "abc" else -0.30 if letter == "d" else -0.08, 1.12, f"({letter})", transform=bx.transAxes, fontsize=7.5, fontweight="bold")
    fig.savefig(OUT / "fig_tda_paper.png", dpi=300); plt.close(fig)
    print("tda", ex["wt"] + str(ex["pos"]) + ex["mut"], a["loops"][0]["birth"], a["loops"][0]["death"])


def gain_chart():
    style(8)
    rows = {}
    for key, path, model_a, model_b in (("KCNH2 (TPE)", "results/gnm_robustness_coords/KCNH2_draws.csv", "baseline", "baseline + PL"),
                                       ("Kir2.1 (TPE)", "results/gnm_robustness_coords/Kir2.1_draws.csv", "baseline", "baseline + PL")):
        d = pd.read_csv(ROOT / path, encoding="utf-8-sig"); d = d[d.kind == "GNM"]
        s = {}
        for rho, g in d.groupby("rho0"):
            a = g[g.model == model_a].sort_values("rep").auc.values; b = g[g.model == model_b].sort_values("rep").auc.values
            s[rho] = ((b - a).mean(), (b - a).std())
        clean = d[d.model == model_b].auc_clean.iloc[0] - d[d.model == model_a].auc_clean.iloc[0]
        rows[key] = {0.0: (clean, 0.0), **s}
    d = pd.read_csv(ROOT / "results/h1_formal/KCNH2_robust_draws.csv", encoding="utf-8-sig")
    s = {}
    for rho, g in d.groupby("rho0"):
        a = g[g.model == "baseline"].sort_values("rep").auc.values; b = g[g.model == "baseline + PL(H1)"].sort_values("rep").auc.values
        s[rho] = ((b - a).mean(), (b - a).std())
    rows["KCNH2 (H1)"] = {0.0: (d[d.model == "baseline + PL(H1)"].auc_clean.iloc[0] - d[d.model == "baseline"].auc_clean.iloc[0], 0.0), **s}
    fig, ax = plt.subplots(figsize=(7 / 2.54, 5 / 2.54), constrained_layout=True)
    for (key, v), (col, mk) in zip(rows.items(), (("#0072B2", "o"), ("#D55E00", "s"), ("#009E73", "^"))):
        xs = sorted(v); off = {0: -0.03, 1: 0.0, 2: 0.03}[list(rows).index(key)]; ax.errorbar([x + off for x in xs], [v[x][0] for x in xs], yerr=[v[x][1] for x in xs], color=col, marker=mk, ms=3, lw=1.0, capsize=1.5, elinewidth=0.6, label=key)
    ax.axhline(0, color="0.5", lw=0.5, ls=":")
    ax.set_xlabel(r"$\rho_0$ (Å)", labelpad=1); ax.set_ylabel("AUC gain of PL", labelpad=1); ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)
    fig.savefig(OUT / "fig_gain_chart.png", dpi=300); plt.close(fig)
    for k, v in rows.items():
        print(k, {x: (round(m, 4), round(sd, 4)) for x, (m, sd) in v.items()})


def gain_chart_kcnh2():
    """fig_gain_chart_kcnh2.png: gain_chart와 같은 자료에서 KCNH2 두 계열(TPE, H1 고정)만 그린다(보고서 6장용)."""
    style(8)
    rows = {}
    d = pd.read_csv(ROOT / "results/gnm_robustness_coords/KCNH2_draws.csv", encoding="utf-8-sig"); d = d[d.kind == "GNM"]
    s = {}
    for rho, g in d.groupby("rho0"):
        a = g[g.model == "baseline"].sort_values("rep").auc.values; b = g[g.model == "baseline + PL"].sort_values("rep").auc.values
        s[rho] = ((b - a).mean(), (b - a).std())
    rows["KCNH2 (TPE)"] = {0.0: (d[d.model == "baseline + PL"].auc_clean.iloc[0] - d[d.model == "baseline"].auc_clean.iloc[0], 0.0), **s}
    d = pd.read_csv(ROOT / "results/h1_formal/KCNH2_robust_draws.csv", encoding="utf-8-sig")
    s = {}
    for rho, g in d.groupby("rho0"):
        a = g[g.model == "baseline"].sort_values("rep").auc.values; b = g[g.model == "baseline + PL(H1)"].sort_values("rep").auc.values
        s[rho] = ((b - a).mean(), (b - a).std())
    rows["KCNH2 (H1)"] = {0.0: (d[d.model == "baseline + PL(H1)"].auc_clean.iloc[0] - d[d.model == "baseline"].auc_clean.iloc[0], 0.0), **s}
    fig, ax = plt.subplots(figsize=(7 / 2.54, 5 / 2.54), constrained_layout=True)
    for i, ((key, v), (col, mk)) in enumerate(zip(rows.items(), (("#0072B2", "o"), ("#009E73", "^")))):
        xs = sorted(v); off = (-0.02, 0.02)[i]
        ax.errorbar([x + off for x in xs], [v[x][0] for x in xs], yerr=[v[x][1] for x in xs], color=col, marker=mk, ms=3, lw=1.0, capsize=1.5, elinewidth=0.6, label=key)
    ax.axhline(0, color="0.5", lw=0.5, ls=":")
    ax.set_xlabel(r"$\rho_0$ (Å)", labelpad=1); ax.set_ylabel("AUC gain of PL", labelpad=1); ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)
    fig.savefig(OUT / "fig_gain_chart_kcnh2.png", dpi=300); plt.close(fig)
    for k, v in rows.items():
        print(k, {x: (round(m, 4), round(sd, 4)) for x, (m, sd) in v.items()})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "kcnh2":
        gain_chart_kcnh2()
    else:
        tda_example(); gain_chart()
