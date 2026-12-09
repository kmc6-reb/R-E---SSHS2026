"""논문용 TDA 도해: 데이터마다 변이 하나의 국소 Cα 점군 -> 가중 alpha 복합체 -> H1 persistence barcode·diagram -> persistence landscape.
그림과 함께 그림에 쓴 좌표·바·고리·landscape 값을 CSV로 저장한다.

예시 선택(데이터마다 하나, 규칙 기반): 양성 라벨(병원성 / 발현 저하) 변이 중 H1 λ1 최댓값(가장 긴 H1 바 길이의 절반)과 반경 18 Å 이웃 수가
각각 양성 변이 분포의 중앙값에 가장 가까운 변이(두 값을 표준편차로 나눈 거리의 합 최소). 즉 극단 예시가 아니라 양성의 전형적인 변이다.
그림 구성: (a) 국소 Cα 점군(점 크기 ∝ 가중치 r²), (b)(c) 수명이 가장 긴 H1 바 1·2위가 생기는 시각의 복합체와 대표 고리,
(d) persistence diagram, (e) barcode(수명 상위 20개), (f) λ1~λ3. 필트레이션 값은 GUDHI weighted alpha(power distance)에 부호 있는 제곱근을 적용한 값(Å).
출력: results/tda_figure/fig_tda_{데이터}.pdf/png, results/tda_figure/{데이터}/{points,complex_edges,bars_H1,loops,diagram_all,landscape_H1}.csv, meta.json
사용법: python src/channel_ml/tda_figure.py [KCNH2 RYR2 Kir2.1]
"""
import json
import pathlib
import sys

import gudhi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from channel_ml import data as D  # noqa: E402
from channel_ml.pl import landscape_layers  # noqa: E402
from tda.assembly import load_assembly  # noqa: E402
from tda.residue_properties import residue_radius  # noqa: E402
import robustness_gnm as rg  # noqa: E402

OUT = D.ROOT / "results" / "tda_figure"
RADIUS = 18.0
POS_NAME = {"KCNH2": "pathogenic", "RYR2": "pathogenic", "Kir2.1": "low expression"}
C1, C2, CD, CM, CPT = "#E69F00", "#0072B2", "#009E73", "#CC79A7", "#7f7f7f"  # Okabe-Ito 색약 친화 팔레트
q = lambda v: np.sign(v) * np.sqrt(np.abs(v))


def structure(name):
    """조립체 Cα의 (사슬 사본, 잔기 번호, 아미노산, 좌표)와 변이 위치(기준 사슬) -> 인덱스."""
    if name == "Kir2.1":
        asm = load_assembly(D.RAW_DMS / "7ZDZ.pdb", "A", ["A", "B", "C", "D"]); center = "A"
    else:
        cfg = rg.GENE_CONFIG[name]; path = rg.RAW_DIR / f"{cfg['pdb']}.{cfg.get('ext', 'pdb')}"
        explicit = list(cfg["explicit_chains"]) if cfg["explicit_chains"] else None
        asm = load_assembly(path, cfg["ref_chain"], explicit); center = cfg["ref_chain"] if explicit else f"{cfg['ref_chain']}0"
    copy = np.array([a[0] for a in asm]); res = np.array([a[1] for a in asm]); aa = np.array([a[2] for a in asm]); xyz = np.stack([a[3] for a in asm])
    return copy, res, aa, xyz, {r: i for i, (c, r) in enumerate(zip(copy, res)) if c == center}


def pick_example(name):
    d = D.load("Kir2.1" if name == "Kir2.1" else name) if name != "Kir2.1" else D.load("Kir2.1")
    y = d.y; t = np.arange(-3, 6 + 1e-9, 0.05)
    s = np.array([landscape_layers(g, t, 1)[0].max() for g in d.diagrams[1]]); nn = d.vanilla[:, 1]
    pos_i = np.where(y == 1)[0]
    ms, mn = np.median(s[pos_i]), np.median(nn[pos_i]); ss, sn = s[pos_i].std(), nn[pos_i].std()
    score = np.abs(s[pos_i] - ms) / ss + np.abs(nn[pos_i] - mn) / sn
    copy, res, aa, xyz, cidx = structure(name)
    mut = mutations(name, d)
    for k in np.argsort(score):
        i = pos_i[k]; p = int(d.pos[i])
        if p in cidx and len(d.diagrams[1][i]) >= 2:
            return dict(pos=p, wt=str(aa[cidx[p]]), mut=str(mut[i]), lam1max=float(s[i]), neighbors=int(nn[i]), median_lam1max=float(ms), median_neighbors=float(mn), n_pos=int(len(pos_i)))
    raise RuntimeError("후보 없음")


def mutations(name, d):
    if name == "Kir2.1":
        z = np.load(D.PROC / "dms_eda" / "kir21_ml_diagrams.npz", allow_pickle=True)
        return np.array([k.split("_")[1] for k in z["key"][z["ok"]]])
    h = np.load(D.PROC / "honest_features_r18.npz", allow_pickle=True); zz = np.load(D.PROC / "ion_eda" / "diagrams.npz", allow_pickle=True)
    return h["mut"][np.where((h["gene"] == name) & zz["ok"])[0]]


def analyse(name, ex):
    copy, res, aa, xyz, cidx = structure(name)
    ci = cidx[ex["pos"]]; assert aa[ci] == ex["wt"]
    sel = np.where(np.linalg.norm(xyz - xyz[ci], axis=1) <= RADIUS)[0]
    pts = xyz[sel] - xyz[ci]; r = np.array([residue_radius(ex["mut"] if j == ci else aa[j]) for j in sel])
    st = gudhi.AlphaComplex(points=pts, weights=r ** 2).create_simplex_tree(); st.compute_persistence()
    allbars = []
    for dim, (b, de) in st.persistence():
        if dim <= 2 and np.isfinite(de):
            allbars.append((dim, q(b), q(de)))
    pairs = [(q(st.filtration(bs)), q(st.filtration(ds)), list(bs), list(ds)) for bs, ds in st.persistence_pairs() if len(bs) == 2 and len(ds) == 3]
    pairs.sort(key=lambda x: -(x[1] - x[0]))
    edges = [(s[0], s[1], q(f)) for s, f in st.get_skeleton(1) if len(s) == 2]
    loops = []
    for rank in range(2):
        b, de, bs, ds = pairs[rank]; u, v = bs
        E = [(i, j) for i, j, f in edges if f <= b + 1e-12 and {i, j} != {u, v}]
        w = [np.linalg.norm(pts[i] - pts[j]) for i, j in E]; n = len(pts)
        G = coo_matrix((w, ([e[0] for e in E], [e[1] for e in E])), shape=(n, n))
        _, pred = dijkstra(G, directed=False, indices=u, return_predecessors=True)
        path = [v]
        while path[-1] != u and pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        loops.append(dict(rank=rank + 1, birth=b, death=de, bs=bs, ds=ds, cycle=path if path[-1] == u else None))
    return dict(sel=sel, ci=ci, pts=pts, r=r, center=int(np.where(sel == ci)[0][0]), copy=copy[sel], res=res[sel], aa=aa[sel], xyz=xyz[sel],
                bars=np.array(allbars), h1=np.array([(b, de) for b, de, _, _ in pairs]), edges=edges, loops=loops)


def face_view(ax, pts, idx):
    P = pts[idx] - pts[idx].mean(0); nrm = np.linalg.svd(P)[2][-1]
    nrm = nrm if nrm[2] >= 0 else -nrm
    ax.view_init(elev=np.degrees(np.arcsin(nrm[2])), azim=np.degrees(np.arctan2(nrm[1], nrm[0])))


def cloud(ax, a, color_loop=None, t_edge=None, loop=None):
    pts = a["pts"]
    if t_edge is not None:
        for i, j, f in a["edges"]:
            if f <= t_edge + 1e-12:
                ax.plot(*pts[[i, j]].T, color="0.78", lw=0.3, zorder=1)
    ax.scatter(*pts.T, s=2.4 * a["r"] ** 2, c=CPT, alpha=0.6, lw=0, depthshade=True)
    ax.scatter(*pts[a["center"]], s=55, c=CM, marker="*", edgecolor="k", lw=0.4, zorder=6)
    if loop is not None:
        cyc = loop["cycle"]
        if cyc is not None:
            ax.plot(*pts[cyc + [cyc[0]]].T, color=color_loop, lw=1.3, zorder=4)
        ax.plot(*pts[loop["bs"]].T, color=color_loop, lw=2.6, zorder=5)
        ax.add_collection3d(Poly3DCollection([pts[loop["ds"]]], facecolor=CD, alpha=0.5, edgecolor=CD, lw=0.8))
        face_view(ax, pts, cyc if cyc is not None else loop["ds"])
    lim = 0.62 * RADIUS
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim); ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()


def figure(name, ex, a, tag):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white", "mathtext.default": "regular"})
    h1 = a["h1"]; l1, l2 = a["loops"]
    lo, hi = h1.min() - 0.3, h1.max() + 0.3
    t = np.arange(lo, hi, 0.01); L = landscape_layers(h1, t, 3)
    fig = plt.figure(figsize=(7.2, 4.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95])
    ax = fig.add_subplot(gs[0, 0], projection="3d"); cloud(ax, a); face_view(ax, a["pts"], np.arange(len(a["pts"])))
    ax.set_title(f"Local C$\\alpha$ cloud\n(n = {len(a['pts'])}, radius 18 $\\AA$)", fontsize=7, pad=2)
    for k, (lp, col) in enumerate(((l1, C1), (l2, C2))):
        ax = fig.add_subplot(gs[0, 1 + k], projection="3d"); cloud(ax, a, col, lp["birth"], lp)
        n_res = len(lp["cycle"]) if lp["cycle"] else None
        ax.set_title(f"Loop {k + 1}" + (f" ({n_res} residues)" if n_res else "") + f"\nbirth {lp['birth']:.2f}, death {lp['death']:.2f} $\\AA$", fontsize=7, color=col, pad=2)
    ax = fig.add_subplot(gs[1, 0]); ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.6)
    ax.scatter(h1[:, 0], h1[:, 1], s=7, c="0.25", lw=0, alpha=0.7)
    for lp, col, k in ((l1, C1, 1), (l2, C2, 2)):
        ax.scatter([lp["birth"]], [lp["death"]], s=42, facecolor="none", edgecolor=col, lw=1.1)
        ax.annotate(str(k), (lp["birth"], lp["death"]), xytext=(-9, 3), textcoords="offset points", fontsize=7, color=col, fontweight="bold")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal"); ax.set_xlabel("Birth ($\\AA$)"); ax.set_ylabel("Death ($\\AA$)"); ax.set_title("H1 persistence diagram", fontsize=7.5)
    ax = fig.add_subplot(gs[1, 1]); top = h1[np.argsort(-(h1[:, 1] - h1[:, 0]))[:20]]
    for k, (b, de) in enumerate(top):
        col = C1 if k == 0 else (C2 if k == 1 else "0.45")
        ax.plot([b, de], [k, k], color=col, lw=1.6 if k < 2 else 1.0, solid_capstyle="butt")
    ax.set_ylim(len(top), -1); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(lo, hi)
    ax.set_xlabel("Filtration value ($\\AA$)"); ax.set_title("H1 barcode (20 longest bars)", fontsize=7.5)
    ax = fig.add_subplot(gs[1, 2])
    for k, (ls, lw) in enumerate((("-", 1.2), ("--", 0.9), (":", 0.9))):
        ax.plot(t, L[k], color="k", ls=ls, lw=lw, label=f"$\\lambda_{k + 1}$")
    for lp, col in ((l1, C1), (l2, C2)):
        ax.plot([lp["birth"], (lp["birth"] + lp["death"]) / 2, lp["death"]], [0, (lp["death"] - lp["birth"]) / 2, 0], color=col, lw=0.9, alpha=0.9)
    ax.set_xlim(lo, hi); ax.set_ylim(0, None); ax.set_xlabel("Filtration value $t$ ($\\AA$)"); ax.set_ylabel("$\\lambda_k(t)$ ($\\AA$)")
    ax.set_title("H1 persistence landscape", fontsize=7.5); ax.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.8)
    for letter, bx in zip("abcdef", [fig.axes[0], fig.axes[1], fig.axes[2], fig.axes[3], fig.axes[4], fig.axes[5]]):
        bx.text2D(0.0, 1.07, f"({letter})", transform=bx.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left") if hasattr(bx, "text2D") else \
            bx.text(-0.2 if letter in "d" else -0.08, 1.08, f"({letter})", transform=bx.transAxes, fontsize=8, fontweight="bold")
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"fig_tda_{tag}.{ext}", **kw)
    plt.close(fig)


def export(name, ex, a, tag):
    d = OUT / tag; d.mkdir(parents=True, exist_ok=True)
    cyc_nodes = {lp["rank"]: set(lp["cycle"] or []) for lp in a["loops"]}
    pts = pd.DataFrame(dict(index=np.arange(len(a["pts"])), chain_copy=a["copy"], residue_number=a["res"], amino_acid=a["aa"], radius_A=a["r"], weight_r2=a["r"] ** 2,
                            x_A=a["xyz"][:, 0], y_A=a["xyz"][:, 1], z_A=a["xyz"][:, 2], x_rel_A=a["pts"][:, 0], y_rel_A=a["pts"][:, 1], z_rel_A=a["pts"][:, 2]))
    pts["is_mutated_site"] = pts["index"] == a["center"]
    for k in (1, 2):
        pts[f"in_loop{k}"] = pts["index"].isin(cyc_nodes[k])
    pts.to_csv(d / "points.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(a["edges"], columns=["i", "j", "filtration_value_A"]).to_csv(d / "complex_edges.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dict(dim=a["bars"][:, 0].astype(int), birth_A=a["bars"][:, 1], death_A=a["bars"][:, 2], persistence_A=a["bars"][:, 2] - a["bars"][:, 1])).to_csv(d / "diagram_all.csv", index=False, encoding="utf-8-sig")
    h1 = a["h1"]; o = np.argsort(-(h1[:, 1] - h1[:, 0]))
    pd.DataFrame(dict(rank=np.arange(1, len(h1) + 1), birth_A=h1[o, 0], death_A=h1[o, 1], persistence_A=h1[o, 1] - h1[o, 0], tent_peak_A=(h1[o, 1] - h1[o, 0]) / 2)).to_csv(d / "bars_H1.csv", index=False, encoding="utf-8-sig")
    rows = []
    for lp in a["loops"]:
        cyc = lp["cycle"]
        rows.append(dict(rank=lp["rank"], birth_A=lp["birth"], death_A=lp["death"], persistence_A=lp["death"] - lp["birth"],
                         birth_edge=f"{lp['bs'][0]}-{lp['bs'][1]}", death_triangle="-".join(map(str, lp["ds"])),
                         loop_node_indices=" ".join(map(str, cyc)) if cyc else "", loop_residues=" ".join(f"{a['copy'][i]}:{a['res'][i]}{a['aa'][i]}" for i in cyc) if cyc else "",
                         n_loop_residues=len(cyc) if cyc else ""))
    pd.DataFrame(rows).to_csv(d / "loops.csv", index=False, encoding="utf-8-sig")
    lo, hi = h1.min() - 0.3, h1.max() + 0.3; t = np.arange(lo, hi, 0.01); L = landscape_layers(h1, t, 3)
    pd.DataFrame(dict(t_A=t, lambda1=L[0], lambda2=L[1], lambda3=L[2])).to_csv(d / "landscape_H1.csv", index=False, encoding="utf-8-sig")
    meta = dict(dataset=name, variant=f"{ex['wt']}{ex['pos']}{ex['mut']}", label=POS_NAME[name], radius_A=RADIUS, n_points=int(len(a["pts"])),
                selection="positive-class variant whose H1 max-lambda1 and 18 A neighbour count are both closest to the positive-class medians (distance = sum of |difference|/SD)",
                lambda1_max=ex["lam1max"], neighbors=ex["neighbors"], positive_median_lambda1_max=ex["median_lam1max"], positive_median_neighbors=ex["median_neighbors"],
                n_positive=ex["n_pos"], weights="residue radius^2 from Zamyatnin volume (sphere radius); mutated site uses the substituted amino acid",
                filtration="GUDHI weighted alpha (power distance), signed square root, units A", coordinates="x_A,y_A,z_A: assembly coordinates (PDB frame); *_rel_A: relative to the mutated C-alpha")
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        ex = pick_example(name); a = analyse(name, ex); tag = name
        figure(name, ex, a, tag); export(name, ex, a, tag)
        l1, l2 = a["loops"]
        print(f"{name}: {ex['wt']}{ex['pos']}{ex['mut']} ({POS_NAME[name]}), λ1max {ex['lam1max']:.2f} (양성 중앙값 {ex['median_lam1max']:.2f}), 이웃 {ex['neighbors']} (중앙값 {ex['median_neighbors']:.0f}), "
              f"점 {len(a['pts'])}개, 고리1 [{l1['birth']:.2f}, {l1['death']:.2f}] {len(l1['cycle']) if l1['cycle'] else None}잔기, 고리2 [{l2['birth']:.2f}, {l2['death']:.2f}] {len(l2['cycle']) if l2['cycle'] else None}잔기", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["KCNH2", "RYR2", "Kir2.1"])
