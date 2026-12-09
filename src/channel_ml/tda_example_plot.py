"""TDA 도해: 변이 하나의 국소 Cα 점군 -> 가중 alpha 복합체 -> persistence diagram -> persistence landscape.

차이가 잘 드러나도록 고른 예시(illustrative)이며 전형적인 경우가 아니다. 분포 전체는 results/eda/mean_sd_*.png 참조.
선택 규칙: 대상 차원의 λ1 최댓값(가장 긴 바 길이의 절반)이 전체 변이의 상위 10%인 병원성 변이와 하위 10%인 양성 변이 중,
반경 18 Å 이웃 수 차이가 3 이하인 쌍(차이가 작은 순, 그다음 λ1 최댓값 차이가 큰 순, 같은 위치는 한 번만).
 - KCNH2: H1, F106A(병원성) vs L433K(양성), 이웃 수 48 / 48
 - RYR2 : H2, N4895H(병원성) vs M4256T(양성), 이웃 수 65 / 65
 - Kir2.1: H1, F292A(발현 저하) vs L245G(그 외), 이웃 수 90 / 90 (같은 규칙의 후보 중 무게중심 거리도 비슷한 쌍: 37.7 / 35.5 Å)
그림 구성(예시마다 한 행): (a) 국소 점군과 가장 긴 바의 생성·소멸 단체, (b) persistence diagram, (c) λ1~λ3.
 - H1: 생성 간선(주황)과 그 간선을 지나는 최단 고리(생성 시각의 간선 그래프에서 구한 대표 고리의 한 예), 소멸 삼각형(초록).
 - H2: 생성 삼각형(주황), 소멸 사면체(초록).
필트레이션 값은 GUDHI weighted alpha(power distance)에 부호 있는 제곱근을 적용한 값(Å)이다.
이름 뒤에 ":top2"를 붙이면(예: Kir2.1:top2) 예시마다 수명이 가장 긴 바 두 개의 고리를 따로 그린 그림(tda_example_{이름}_top2)을 만든다.
사용법: python src/channel_ml/tda_example_plot.py [데이터 이름들...]   (기본: 전부)   출력: results/eda/tda_example_{데이터}.png/.pdf
"""
import pathlib
import sys

import gudhi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from channel_ml import data as D  # noqa: E402
from channel_ml.pl import landscape_layers  # noqa: E402
from tda.assembly import load_assembly  # noqa: E402
from tda.residue_properties import residue_radius  # noqa: E402
import robustness_gnm as rg  # noqa: E402  (GENE_CONFIG, RAW_DIR만 사용)

OUT = D.ROOT / "results" / "eda"
RADIUS = 18.0
EXAMPLES = {
    "KCNH2": dict(dim=1, items=[("pathogenic", 106, "F", "A"), ("benign", 433, "L", "K")]),
    "RYR2": dict(dim=2, items=[("pathogenic", 4895, "N", "H"), ("benign", 4256, "M", "T")]),
    "Kir2.1": dict(dim=1, items=[("low expression", 292, "F", "A"), ("other", 245, "L", "G")]),
    # 하위 1%(λ1 최댓값 ≤ 1.13)에서 고른 변형: 이웃 수 차이 3 이하인 쌍은 이것 하나뿐이었다(62 / 59). 무게중심 거리는 48.3 / 30.0 Å로 다르다.
    # 중앙값 예시: 각 라벨의 λ1 최댓값 중앙값(발현 저하 2.65, 그 외 2.21) ±0.05 안에서 이웃 수가 같은 쌍(72 / 72). 무게중심 거리 53.7 / 44.0 Å.
    "Kir2.1_median": dict(dim=1, gene="Kir2.1", items=[("low expression", 152, "D", "F"), ("other", 324, "H", "A")]),
    "Kir2.1_low1": dict(dim=1, gene="Kir2.1", items=[("low expression", 283, "S", "I"), ("other", 87, "I", "A")]),
}
COL = {"pathogenic": "#c0392b", "benign": "#2471a3", "low expression": "#c0392b", "other": "#2471a3"}
C_BIRTH, C_DEATH = "#e67e22", "#27ae60"
q = lambda v: np.sign(v) * np.sqrt(np.abs(v))


def assembly(gene):
    if gene == "Kir2.1":
        S = D._kir_structure()
        return S["xyz"], S["aa"], S["idx"]
    cfg = rg.GENE_CONFIG[gene]
    path = rg.RAW_DIR / f"{cfg['pdb']}.{cfg.get('ext', 'pdb')}"
    if cfg["mode"] == "assembly":
        explicit = list(cfg["explicit_chains"]) if cfg["explicit_chains"] else None
        asm = load_assembly(path, cfg["ref_chain"], explicit)
        center_copy = cfg["ref_chain"] if explicit else f"{cfg['ref_chain']}0"
    else:
        asm = load_assembly(path, cfg["chain"], [cfg["chain"]]); center_copy = cfg["chain"]
    copy = np.array([a[0] for a in asm]); res = np.array([a[1] for a in asm]); aa = np.array([a[2] for a in asm])
    xyz = np.stack([a[3] for a in asm])
    cidx = {r: i for i, (c, r) in enumerate(zip(copy, res)) if c == center_copy}
    return xyz, aa, cidx


def analyse(xyz, aa, cidx, pos, wt, mut, dim, rank=0):
    """rank: 대상 차원에서 수명이 rank번째로 긴 바(0 = 가장 긴 바)의 생성·소멸 단체를 강조한다."""
    ci = cidx[pos]
    assert aa[ci] == wt, f"야생형 불일치: 구조 {aa[ci]} vs {wt}"
    sel = np.where(np.linalg.norm(xyz - xyz[ci], axis=1) <= RADIUS)[0]
    pts = xyz[sel] - xyz[ci]
    r = np.array([residue_radius(mut if j == ci else aa[j]) for j in sel])
    st = gudhi.AlphaComplex(points=pts, weights=r ** 2).create_simplex_tree()
    st.compute_persistence()
    dg = {d: [] for d in range(3)}
    for d_, (b, de) in st.persistence():
        if d_ <= 2 and np.isfinite(de):
            dg[d_].append((q(b), q(de)))
    dg = {d: np.array(v).reshape(-1, 2) for d, v in dg.items()}
    bars = []
    for bs, ds in st.persistence_pairs():
        if len(bs) == dim + 1 and len(ds) == dim + 2:
            bars.append((q(st.filtration(bs)), q(st.filtration(ds)), list(bs), list(ds)))
    bars.sort(key=lambda x: -(x[1] - x[0]))
    b, de, bs, ds = bars[rank]
    # 생성 시각의 간선 그래프 (도해용 배경과 H1 대표 고리 계산)
    edges = [(s, q(f)) for s, f in st.get_skeleton(1) if len(s) == 2]
    cyc = None
    if dim == 1:
        u, v = bs
        E = [(s[0], s[1]) for s, f in edges if f <= b + 1e-12 and set(s) != {u, v}]
        w = [np.linalg.norm(pts[i] - pts[j]) for i, j in E]
        n = len(pts)
        G = coo_matrix((w, ([e[0] for e in E], [e[1] for e in E])), shape=(n, n))
        _, pred = dijkstra(G, directed=False, indices=u, return_predecessors=True)
        path = [v]
        while path[-1] != u and pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        cyc = path if path[-1] == u else None
    return dict(pts=pts, r=r, center=int(np.where(sel == ci)[0][0]), dg=dg, bar=(b, de), bs=bs, ds=ds, edges=edges, cyc=cyc, n=len(sel))


def view_from(ax, pts, focus):
    """강조 단체(고리/사면체)의 평면이 화면을 향하도록 시점을 잡는다."""
    P = pts[focus] - pts[focus].mean(0)
    nrm = np.linalg.svd(P)[2][-1]
    if nrm[2] < 0:
        nrm = -nrm
    ax.view_init(elev=np.degrees(np.arcsin(nrm[2])), azim=np.degrees(np.arctan2(nrm[1], nrm[0])))


def draw_cloud(ax, a, dim, color):
    pts, b, de = a["pts"], *a["bar"]
    for (i, j), f in a["edges"]:
        if f <= b + 1e-12:
            ax.plot(*pts[[i, j]].T, color="0.75", lw=0.4, zorder=1)
    ax.scatter(*pts.T, s=(a["r"] ** 2) * 2.2, c="0.55", alpha=0.55, lw=0, depthshade=True)
    ax.scatter(*pts[a["center"]], s=90, c=color, marker="*", edgecolor="k", lw=0.5, zorder=5)
    if dim == 1:
        if a["cyc"] is not None:
            loop = a["cyc"] + [a["cyc"][0]]
            ax.plot(*pts[loop].T, color=C_BIRTH, lw=1.6, alpha=0.9, zorder=4)
        ax.plot(*pts[a["bs"]].T, color=C_BIRTH, lw=3.2, zorder=6)
        ax.add_collection3d(Poly3DCollection([pts[a["ds"]]], facecolor=C_DEATH, alpha=0.55, edgecolor=C_DEATH, lw=1.2))
        focus = a["cyc"] if a["cyc"] is not None else a["ds"]
    else:
        ax.add_collection3d(Poly3DCollection([pts[a["bs"]]], facecolor=C_BIRTH, alpha=0.7, edgecolor=C_BIRTH, lw=1.4))
        t = a["ds"]
        faces = [pts[[t[i], t[j], t[k]]] for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
        ax.add_collection3d(Poly3DCollection(faces, facecolor=C_DEATH, alpha=0.25, edgecolor=C_DEATH, lw=1.2))
        focus = a["ds"]
    view_from(ax, pts, focus)
    lim = 0.62 * RADIUS  # 원근 투영의 여백을 줄여 점군을 크게 보이게 한다(18 Å 구 전체가 화면에 들어온다)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()


C_RANK = ("#e67e22", "#8e44ad")  # 수명 1위, 2위 바의 색


def main_top2(tag):
    """예시마다 수명이 가장 긴 H1 바 두 개의 고리를 따로 그린다(각각 그 바가 생기는 시각의 복합체)."""
    ex = EXAMPLES[tag]; dim = ex["dim"]; gene = ex.get("gene", tag); xyz, aa, cidx = assembly(gene)
    res = [(lab, f"{wt}{pos}{mut}", [analyse(xyz, aa, cidx, pos, wt, mut, dim, rank=k) for k in range(2)]) for lab, pos, wt, mut in ex["items"]]
    allbd = np.concatenate([a[0]["dg"][dim] for _, _, a in res])
    lo, hi = allbd.min() - 0.3, allbd.max() + 0.3
    t = np.arange(lo, hi, 0.01)
    ymax = max(landscape_layers(a[0]["dg"][dim], t, 1).max() for _, _, a in res) * 1.12
    fig = plt.figure(figsize=(15, 7.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.15, 1.15, 1, 1.2])
    global C_BIRTH
    keep = C_BIRTH
    for row, (lab, name, A) in enumerate(res):
        c = COL[lab]; d = A[0]["dg"][dim]
        for k in range(2):
            b, de = A[k]["bar"]; C_BIRTH = C_RANK[k]
            ax = fig.add_subplot(gs[row, k], projection="3d"); draw_cloud(ax, A[k], dim, c)
            ax.set_title(f"{gene} {name} ({lab}), n = {A[k]['n']}\nloop #{k + 1}: bar [{b:.2f}, {de:.2f}], {len(A[k]['cyc']) if A[k]['cyc'] else '?'} residues", fontsize=8.5, color=C_RANK[k])
            print(f"{gene} {name} ({lab}) 바 {k + 1}위: [{b:.3f}, {de:.3f}], 수명 {de - b:.3f}, 대표 고리 길이 {len(A[k]['cyc']) if A[k]['cyc'] else None}")
        ax = fig.add_subplot(gs[row, 2])
        ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8); ax.scatter(d[:, 0], d[:, 1], s=14, c=c, alpha=0.6, lw=0)
        for k in range(2):
            b, de = A[k]["bar"]
            ax.scatter([b], [de], s=80, facecolor="none", edgecolor=C_RANK[k], lw=1.6)
            ax.annotate(f"#{k + 1}", (b, de), xytext=(-16, 4), textcoords="offset points", fontsize=8, color=C_RANK[k])
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(r"birth ($\AA$)"); ax.set_ylabel(r"death ($\AA$)"); ax.set_title(f"H{dim} persistence diagram ({len(d)} bars)", fontsize=9)
        ax = fig.add_subplot(gs[row, 3]); L = landscape_layers(d, t, 3)
        for k, (ls, lw) in enumerate((("-", 1.8), ("--", 1.2), (":", 1.2))):
            ax.plot(t, L[k], color=c, ls=ls, lw=lw, label=rf"$\lambda_{k + 1}$")
        for k in range(2):
            b, de = A[k]["bar"]
            ax.plot([b, (b + de) / 2, de], [0, (de - b) / 2, 0], color=C_RANK[k], lw=1.0, alpha=0.9)
            ax.annotate(f"#{k + 1}: {(de - b) / 2:.2f}", ((b + de) / 2, (de - b) / 2), xytext=(5, 2), textcoords="offset points", fontsize=7.5, color=C_RANK[k])
        ax.set_xlim(lo, hi); ax.set_ylim(0, ymax); ax.set_xlabel(r"filtration value $t$ ($\AA$)"); ax.set_ylabel(r"$\lambda_k(t)$ ($\AA$)")
        ax.set_title(f"H{dim} persistence landscape", fontsize=9); ax.legend(frameon=False, fontsize=8, loc="upper left")
    C_BIRTH = keep
    fig.suptitle(f"{gene}: illustrative examples (not typical cases). Two most persistent H{dim} bars per example; each loop panel shows the complex at that bar's birth time "
                 "(thick: birth edge, thin: a shortest loop through it, green: death triangle).", fontsize=8.5)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"tda_example_{tag}_top2.{ext}", dpi=220)
    plt.close(fig)


def main(names=None):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "savefig.facecolor": "white"})
    OUT.mkdir(parents=True, exist_ok=True)
    for gene in (names or list(EXAMPLES)):
        if gene.endswith(":top2"):
            main_top2(gene[:-5]); continue
        ex = EXAMPLES[gene]; dim = ex["dim"]; tag = gene; gene = ex.get("gene", gene); xyz, aa, cidx = assembly(gene)
        res = [(lab, f"{wt}{pos}{mut}", analyse(xyz, aa, cidx, pos, wt, mut, dim)) for lab, pos, wt, mut in ex["items"]]
        allbd = np.concatenate([a["dg"][dim] for _, _, a in res])
        lo, hi = allbd.min() - 0.3, allbd.max() + 0.3
        t = np.arange(lo, hi, 0.01)
        ymax = max(landscape_layers(a["dg"][dim], t, 1).max() for _, _, a in res) * 1.12
        fig = plt.figure(figsize=(11.5, 7.2), constrained_layout=True)
        gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1.25])
        for row, (lab, name, a) in enumerate(res):
            b, de = a["bar"]; c = COL[lab]
            ax = fig.add_subplot(gs[row, 0], projection="3d"); draw_cloud(ax, a, dim, c)
            ax.set_title(f"{gene} {name} ({lab}),  n = {a['n']} C$\\alpha$ within 18 $\\AA$", fontsize=9, color=c)
            ax = fig.add_subplot(gs[row, 1]); d = a["dg"][dim]
            ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8)
            ax.scatter(d[:, 0], d[:, 1], s=14, c=c, alpha=0.6, lw=0)
            ax.scatter([b], [de], s=70, facecolor="none", edgecolor="k", lw=1.2)
            ax.annotate(f"longest bar\n[{b:.2f}, {de:.2f}]", (b, de), xytext=(8, -26), textcoords="offset points", fontsize=7.5)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
            ax.set_xlabel(r"birth ($\AA$)"); ax.set_ylabel(r"death ($\AA$)"); ax.set_title(f"H{dim} persistence diagram ({len(d)} bars)", fontsize=9)
            ax = fig.add_subplot(gs[row, 2]); L = landscape_layers(d, t, 3)
            for k, (ls, lw) in enumerate((("-", 1.8), ("--", 1.2), (":", 1.2))):
                ax.plot(t, L[k], color=c, ls=ls, lw=lw, label=rf"$\lambda_{k + 1}$")
            ax.plot([b, (b + de) / 2, de], [0, (de - b) / 2, 0], color="k", lw=0.7, alpha=0.6)
            ax.annotate(rf"max $\lambda_1$ = {(de - b) / 2:.2f}", ((b + de) / 2, (de - b) / 2), xytext=(6, 2), textcoords="offset points", fontsize=7.5)
            ax.set_xlim(lo, hi); ax.set_ylim(0, ymax); ax.set_xlabel(r"filtration value $t$ ($\AA$)"); ax.set_ylabel(rf"$\lambda_k(t)$ ($\AA$)")
            ax.set_title(f"H{dim} persistence landscape", fontsize=9); ax.legend(frameon=False, fontsize=8, loc="upper left")
            print(f"{gene} {name} ({lab}): n={a['n']}, H{dim} 바 {len(d)}개, 가장 긴 바 [{b:.3f}, {de:.3f}], λ1 최대 {(de - b) / 2:.3f}, "
                  f"생성 단체 {a['bs']}, 소멸 단체 {a['ds']}" + (f", 대표 고리 길이 {len(a['cyc'])}" if a["cyc"] is not None else ""))
        what = ("orange: birth edge and a shortest loop through it; green: death triangle" if dim == 1
                else "orange: birth triangle; green: death tetrahedron")
        fig.suptitle(f"{gene}: illustrative examples (not typical cases). Left: complex at the birth time of the longest H{dim} bar ({what}).", fontsize=8.5)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"tda_example_{tag}.{ext}", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
