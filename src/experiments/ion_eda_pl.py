"""심장 이온채널 변이 분류 EDA: 라벨(병원성/양성)별 persistence landscape(PL) 평균 비교 + 대표 분자 Cα 시각화.

조교님 피드백: 학습 전에 EDA로 근거를 확인할 것.
 1) 변이마다 국소 Cα point cloud(반경 18A, 4량체 조립체, 변이 잔기 가중치=치환 아미노산 부피)를 만들어
    persistence diagram -> persistence landscape(H0/H1/H2 각 3개 층, 100점 격자)로 변환.
    point cloud는 기존 최종 데이터셋(data/processed/honest_features_r18.npz)과 동일하며, 저장된 요약통계와의 일치를 검증한다.
 2) 라벨별 평균 PL을 비교(전체 풀링 / 유전자 구성 표준화 / 유전자별). 유전자 구성이 라벨과 강하게 얽혀 있어
    (KCNH2 88.8% 병원성 vs SCN5A 21.1%) 풀링 비교만으로는 해석하면 안 된다.
 3) 각 라벨에서 PL이 평균에 가장 가까운 변이를 대표 분자로 골라 Cα point cloud를 3D로 그린다.

산출물: data/processed/ion_eda/ (PNG 300dpi + PDF + 3D 대화형 HTML + 통계표 CSV/TXT)
사용법:
  python src/experiments/ion_eda_pl.py            # 계산(캐시 사용) + 그림 저장
  python src/experiments/ion_eda_pl.py --show     # 저장 후 matplotlib 대화형 창으로 띄움(3D 회전 가능)
  python src/experiments/ion_eda_pl.py --open     # 저장 후 HTML(3D 대화형)과 PNG를 기본 프로그램으로 열기
  python src/experiments/ion_eda_pl.py --recompute  # 캐시 무시하고 persistence diagram 재계산
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = PROC / "ion_eda"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "diagrams.npz"

RADIUS = 18.0
T_RES = 100        # landscape 격자 수 (다른 스크립트가 쓰는 기본 격자, 퍼센타일 범위)
# 이온채널 시각화용 공통 격자: 모든 차원(H0/H1/H2)이 같은 x 범위를 쓰고 값을 clipping/정규화하지 않는다(실제 Å 눈금).
X_LO, X_HI, X_STEP = -4.0, 8.0, 0.1
COMMON_GRID = np.round(np.arange(X_LO, X_HI + 1e-9, X_STEP), 10)
K_LAND = 3         # landscape 층 수
N_BOOT = 1000
N_PERM = 500
SEED = 0
DIM_NAMES = ["H0 (components)", "H1 (loops)", "H2 (cavities)"]
LABEL_NAMES = {1: "Pathogenic", 0: "Benign"}
COLORS = {1: "#c0392b", 0: "#2471a3"}
GENE_ORDER = ["KCNQ1", "KCNH2", "SCN5A", "RYR2"]

_GENE_CACHE: dict = {}


def obj_array(items):
    out = np.empty(len(items), dtype=object)
    for i, it in enumerate(items):
        out[i] = it
    return out


# ----------------------------------------------------------------------------- 조립체/point cloud
def load_gene(gene):
    if gene in _GENE_CACHE:
        return _GENE_CACHE[gene]
    import robustness_gnm as rg
    from tda.assembly import load_assembly
    cfg = rg.GENE_CONFIG[gene]
    pdb_path = RAW / f"{cfg['pdb']}.{cfg.get('ext', 'pdb')}"
    if cfg["mode"] == "assembly":
        explicit = list(cfg["explicit_chains"]) if cfg["explicit_chains"] else None
        assembly = load_assembly(pdb_path, cfg["ref_chain"], explicit)
        center_copy = cfg["ref_chain"] if explicit else f"{cfg['ref_chain']}0"
    else:
        assembly = load_assembly(pdb_path, cfg["chain"], [cfg["chain"]])
        center_copy = cfg["chain"]
    g = dict(
        copy_ids=np.array([a[0] for a in assembly]), resnums=np.array([a[1] for a in assembly]),
        aa1s=np.array([a[2] for a in assembly]), coords=np.stack([a[3] for a in assembly]),
        center_copy=center_copy,
    )
    g["center_index"] = {rn: i for i, (c, rn) in enumerate(zip(g["copy_ids"], g["resnums"])) if c == center_copy}
    _GENE_CACHE[gene] = g
    return g


def local_cloud(gene, pos, wt, mut, mode="mut"):
    """기존 파이프라인(robustness_gnm._compute_one_variant)과 동일한 국소 point cloud. 실패 시 None."""
    from tda.residue_properties import residue_radius
    g = load_gene(gene)
    idx = g["center_index"].get(pos)
    if idx is None or g["aa1s"][idx] != wt:
        return None
    d = np.linalg.norm(g["coords"] - g["coords"][idx], axis=1)
    mask = d <= RADIUS
    if mask.sum() < 4:
        return None
    sel = np.where(mask)[0]
    w = np.array([residue_radius((mut if mode == "mut" else wt) if i == idx else g["aa1s"][i]) ** 2 for i in sel])
    return dict(points=g["coords"][sel], weights=w, copy_ids=g["copy_ids"][sel], resnums=g["resnums"][sel],
                aa1s=g["aa1s"][sel], center=int(np.where(sel == idx)[0][0]))


def diagrams_task(args):
    from tda.persistence import compute_persistence
    gene, rows, mode = args
    out = []
    for ridx, pos, wt, mut in rows:
        cl = local_cloud(gene, int(pos), str(wt), str(mut), mode)
        if cl is None:
            out.append((ridx, None))
            continue
        try:
            dg = compute_persistence(cl["points"], max_dim=2, weights=cl["weights"])
        except Exception:  # noqa: BLE001
            out.append((ridx, None))
            continue
        out.append((ridx, (dg[0], dg[1], dg[2], len(cl["points"]))))
    return out


def build_diagrams(d, recompute=False, mode="mut"):
    cache = CACHE if mode == "mut" else OUT / "diagrams_wt.npz"
    if cache.exists() and not recompute:
        z = np.load(cache, allow_pickle=True)
        return z["d0"], z["d1"], z["d2"], z["npts"], z["ok"]
    N = len(d["y"])
    tasks = []
    for gene in GENE_ORDER:
        idx = np.where(d["gene"] == gene)[0]
        for s in range(0, len(idx), 150):
            ch = idx[s:s + 150]
            tasks.append((gene, [(int(i), int(d["pos"][i]), str(d["wt"][i]), str(d["mut"][i])) for i in ch], mode))
    print(f"persistence diagram 계산({mode} 가중치): 변이 {N}개, 작업 {len(tasks)}개", flush=True)
    d0, d1, d2 = [None] * N, [None] * N, [None] * N
    npts, ok = np.zeros(N, dtype=int), np.zeros(N, dtype=bool)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=10) as ex:
        for s in range(0, len(tasks), 30):
            for res in ex.map(diagrams_task, tasks[s:s + 30]):
                for ridx, r in res:
                    if r is not None:
                        d0[ridx], d1[ridx], d2[ridx], npts[ridx] = r
                        ok[ridx] = True
            print(f"  {min(s + 30, len(tasks))}/{len(tasks)} 작업 ({time.time() - t0:.0f}s), 성공 {ok.sum()}", flush=True)
    d0, d1, d2 = obj_array(d0), obj_array(d1), obj_array(d2)
    np.savez(cache, d0=d0, d1=d1, d2=d2, npts=npts, ok=ok)
    return d0, d1, d2, npts, ok


# ----------------------------------------------------------------------------- landscape
def landscape_layers(dg, t, k=K_LAND):
    out = np.zeros((k, len(t)))
    if len(dg) == 0:
        return out
    tent = np.clip(np.minimum(t[None, :] - dg[:, 0][:, None], dg[:, 1][:, None] - t[None, :]), 0, None)
    s = -np.sort(-tent, axis=0)[:k]
    out[: len(s)] = s
    return out


def build_landscapes(dgs, grids=None):
    if grids is None:
      grids = []
      for dim in range(3):
          allb = np.concatenate([g[:, 0] for g in dgs[dim] if g is not None and len(g)])
          alld = np.concatenate([g[:, 1] for g in dgs[dim] if g is not None and len(g)])
          grids.append(np.linspace(np.percentile(allb, 1), np.percentile(alld, 99), T_RES))  # 라벨 미사용
    N = len(dgs[0])
    L = np.zeros((N, 3, K_LAND, len(grids[0])))
    for i in range(N):
        for dim in range(3):
            if dgs[dim][i] is not None:
                L[i, dim] = landscape_layers(dgs[dim][i], grids[dim])
    return L, grids


def check_against_gudhi(dgs, grids, rng):
    from gudhi.representations import Landscape
    errs = []
    for dim in range(3):
        cand = [i for i, g in enumerate(dgs[dim]) if g is not None and len(g) >= 3]
        for i in rng.choice(cand, 5, replace=False):
            ls = Landscape(num_landscapes=K_LAND, resolution=len(grids[dim]), sample_range=[grids[dim][0], grids[dim][-1]])
            ref = ls.fit_transform([dgs[dim][i]])[0].reshape(K_LAND, len(grids[dim]))
            errs.append(np.abs(ref / np.sqrt(2) - landscape_layers(dgs[dim][i], grids[dim])).max())  # GUDHI는 tent 높이에 sqrt(2) 스케일 관례를 씀
    return float(np.max(errs))


# ----------------------------------------------------------------------------- 통계
def cluster_ids(d):
    keys = [f"{g}_{p}" for g, p in zip(d["gene"], d["pos"])]
    _, inv = np.unique(keys, return_inverse=True)
    return inv


def mean_curves_with_ci(Lk, y, gene, clu, rng):
    """Lk: (N, 3, T) 한 층(λ1)의 landscape. 풀링 평균과 유전자 구성 표준화 평균(+ 클러스터 부트스트랩 95% CI)."""
    N, _, T = Lk.shape
    C = clu.max() + 1
    genes = [g for g in GENE_ORDER if g in set(gene)]
    gw = {g: np.mean(gene == g) for g in genes}
    # 클러스터별 합/개수 (라벨, 유전자 단위)
    S = {}
    cnt = {}
    for lab in (0, 1):
        for g in genes:
            m = (y == lab) & (gene == g)
            s = np.zeros((C, 3 * T)); n = np.zeros(C)
            np.add.at(s, clu[m], Lk[m].reshape(m.sum(), -1)); np.add.at(n, clu[m], 1)
            S[(lab, g)], cnt[(lab, g)] = s, n

    def estimate(mult):
        pooled, std = {}, {}
        for lab in (0, 1):
            tot_s = sum(mult @ S[(lab, g)] for g in genes)
            tot_n = sum(mult @ cnt[(lab, g)] for g in genes)
            pooled[lab] = tot_s / tot_n[:, None]
            acc = 0
            for g in genes:
                n_g = mult @ cnt[(lab, g)]
                acc = acc + gw[g] * (mult @ S[(lab, g)]) / np.maximum(n_g, 1e-9)[:, None]
            std[lab] = acc
        return pooled, std

    base_p, base_s = estimate(np.ones((1, C)))
    boot_mult = rng.multinomial(C, np.full(C, 1 / C), size=N_BOOT).astype(float)
    bp, bs = estimate(boot_mult)
    out = {}
    for name, base, boot in (("pooled", base_p, bp), ("standardized", base_s, bs)):
        for lab in (0, 1):
            out[(name, lab)] = (base[lab][0].reshape(3, T),
                                np.percentile(boot[lab], 2.5, axis=0).reshape(3, T),
                                np.percentile(boot[lab], 97.5, axis=0).reshape(3, T))
        diff = boot[1] - boot[0]
        out[(name, "diff")] = ((base[1] - base[0])[0].reshape(3, T),
                               np.percentile(diff, 2.5, axis=0).reshape(3, T), np.percentile(diff, 97.5, axis=0).reshape(3, T))
    return out


def _adj_auc(a, y, strata, min_n=5):
    """층(strata) 안에서만 비교한 AUC를 쌍 수(n1*n0)로 가중평균(Van Elteren형). 층 안에 두 라벨이 min_n 미만이면 제외."""
    from scipy.stats import mannwhitneyu
    num = den = 0.0
    for s_ in np.unique(strata):
        m = strata == s_
        n1, n0 = int((y[m] == 1).sum()), int((y[m] == 0).sum())
        if n1 < min_n or n0 < min_n:
            continue
        num += mannwhitneyu(a[m][y[m] == 1], a[m][y[m] == 0]).statistic
        den += n1 * n0
    return num / den


def auc_table(A, y, gene, npts, rng, label):
    """A: (N,3) λ1 아래 면적. 라벨 분리도를 세 가지 보정 수준에서 계산:
    풀링 / 유전자 층화 / 유전자 x n_points 4분위 층화(국소 밀도=매몰 정도 통제). 순열검정은 층 안에서 라벨을 섞음.
    ※ 같은 위치의 변이들은 같은 point cloud를 공유해 독립이 아니므로 순열 p값은 낙관적이다(효과 크기를 우선 볼 것)."""
    genes = [g for g in GENE_ORDER if g in set(gene)]
    strata_gene = np.array([genes.index(g) for g in gene])
    q = np.zeros(len(y), dtype=int)
    for gi, g in enumerate(genes):
        m = gene == g
        q[m] = np.digitize(npts[m], np.quantile(npts[m], [0.25, 0.5, 0.75]))
    strata_gq = strata_gene * 4 + q
    rows = []
    for dim in range(3):
        a = A[:, dim]
        r = dict(label=label, dim=DIM_NAMES[dim], mean_path=a[y == 1].mean(), mean_benign=a[y == 0].mean())
        from scipy.stats import mannwhitneyu
        r["pooled"] = mannwhitneyu(a[y == 1], a[y == 0]).statistic / ((y == 1).sum() * (y == 0).sum())
        for name, st in (("gene", strata_gene), ("gene_npts", strata_gq)):
            obs = _adj_auc(a, y, st)
            perm = []
            for _ in range(N_PERM):
                yp = y.copy()
                for s_ in np.unique(st):
                    m = np.where(st == s_)[0]
                    yp[m] = rng.permutation(y[m])
                perm.append(_adj_auc(a, yp, st))
            perm = np.array(perm)
            r[name] = obs
            r[name + "_p"] = (np.sum(np.abs(perm - 0.5) >= abs(obs - 0.5)) + 1) / (N_PERM + 1)
        r["per_gene"] = {g: (mannwhitneyu(a[gene == g][y[gene == g] == 1], a[gene == g][y[gene == g] == 0]).statistic /
                             ((y[gene == g] == 1).sum() * (y[gene == g] == 0).sum())) if min((y[gene == g] == 1).sum(), (y[gene == g] == 0).sum()) >= 5 else float("nan")
                         for g in genes}
        rows.append(r)
    return rows


def print_auc_rows(rows):
    print(f"{'설정':<26}{'차원':<17}{'평균(병원성)':>11}{'평균(양성)':>10}{'풀링':>7}{'유전자층화':>10}{'p':>8}{'유전자×n_pts':>13}{'p':>8}   유전자별 AUC")
    for r in rows:
        pg = " ".join(f"{g}:{v:.2f}" for g, v in r["per_gene"].items())
        print(f"{r['label']:<26}{r['dim']:<17}{r['mean_path']:>11.3f}{r['mean_benign']:>10.3f}{r['pooled']:>7.3f}{r['gene']:>10.3f}{r['gene_p']:>8.4f}{r['gene_npts']:>13.3f}{r['gene_npts_p']:>8.4f}   {pg}")


def pick_representatives(L, y, gene, subset_mask, layers=1, normalize=False, step=X_STEP):
    """subset 안에서 라벨별 평균 PL(3차원 x 지정한 층 수; 기본 λ1만=그림에 그려지는 값)에 가장 가까운 변이.
    normalize=False(기본): 차원별 정규화 없이 원래 단위의 L2 거리 sqrt(sum_dim ∫(λ-mean)^2 dt) (격자 간격 step을 곱해 적분).
    normalize=True: 차원별 전체 분산으로 나눔(이전 버전, 다른 스크립트와의 호환용)."""
    Fall = L[:, :, :layers, :].reshape(len(L), 3, -1)
    scale = np.sqrt(((Fall[subset_mask] - Fall[subset_mask].mean(0)) ** 2).mean(axis=(0, 2))) + 1e-12 if normalize else np.ones(3)
    w = 1.0 if normalize else step
    res = {}
    for lab in (0, 1):
        m = subset_mask & (y == lab)
        mu = Fall[m].mean(0)
        dist = np.sqrt(w * (((Fall[m] - mu) / scale[None, :, None]) ** 2).sum(axis=(1, 2)))
        order = np.argsort(dist)
        idx = np.where(m)[0][order[0]]
        res[lab] = (int(idx), float(dist[order[0]]), float(np.mean(dist <= dist[order[0]])), float(np.median(dist)), int(m.sum()))
    return res


# ----------------------------------------------------------------------------- 그림
def style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 110,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def fmt_x(ax):
    """모든 패널이 같은 x 범위/눈금(실제 Å)을 쓰도록 고정. t=0(구 반지름 = 잔기 고유 반지름)을 점선으로 표시."""
    ax.set_xlim(X_LO, X_HI)
    ax.set_xticks(np.arange(X_LO, X_HI + 1e-9, 2))
    ax.axvline(0, color="#aaa", lw=0.6, ls=":", zorder=0)


def fig_mean_pl(curves, grids, n_by_label, tag):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.4), constrained_layout=True, sharex=True, sharey="row")
    rows = [("pooled", "Pooled (raw)"), ("standardized", "Gene-standardized"), ("diff", "Difference (Pathogenic - Benign), gene-standardized")]
    for r, (key, title) in enumerate(rows):
        for dim in range(3):
            ax = axes[r, dim]
            t = grids[dim]
            if key == "diff":
                m, lo, hi = curves[("standardized", "diff")]
                ax.fill_between(t, lo[dim], hi[dim], color="#555", alpha=0.25, lw=0)
                ax.plot(t, m[dim], color="#222", lw=1.5)
                ax.axhline(0, color="k", lw=0.6, ls=":")
                ax.set_ylabel(r"$\Delta\lambda_1$")
            else:
                for lab in (1, 0):
                    m, lo, hi = curves[(key, lab)]
                    ax.fill_between(t, lo[dim], hi[dim], color=COLORS[lab], alpha=0.25, lw=0)
                    ax.plot(t, m[dim], color=COLORS[lab], lw=1.5, label=f"{LABEL_NAMES[lab]} (n={n_by_label[lab]})")
                ax.set_ylabel(r"mean $\lambda_1(t)$")
            fmt_x(ax)
            if r == 0:
                ax.set_title(DIM_NAMES[dim])
            if r == 2:
                ax.set_xlabel(r"filtration scale $t$ ($\mathrm{\AA}$)")
            if dim == 0 and r < 2:
                ax.legend(loc="best", frameon=False)
            if dim == 2:
                ax.text(1.02, 0.5, title, transform=ax.transAxes, rotation=270, va="center", fontsize=9, color="#444")
    fig.suptitle("Mean persistence landscape ($\\lambda_1$) by label - cardiac ion channel variants (band: 95% cluster-bootstrap CI)", fontsize=11)
    return fig


def fig_per_gene(L, grids, y, gene):
    import matplotlib.pyplot as plt
    genes = [g for g in GENE_ORDER if g in set(gene)]
    fig, axes = plt.subplots(len(genes), 3, figsize=(11, 2.6 * len(genes)), constrained_layout=True, sharex=True, sharey="row")
    for r, g in enumerate(genes):
        for dim in range(3):
            ax = axes[r, dim]
            for lab in (1, 0):
                m = (gene == g) & (y == lab)
                if m.sum() < 2:
                    continue
                x = L[m, dim, 0, :]
                mu, sd = x.mean(0), x.std(0, ddof=1)    # 개별 변이의 퍼짐(SD): n이 커져도 줄어들지 않는다(평균의 SE와 다름)
                ax.fill_between(grids[dim], mu - sd, mu + sd, color=COLORS[lab], alpha=0.25, lw=0)
                ax.plot(grids[dim], mu, color=COLORS[lab], lw=1.4, label=f"{LABEL_NAMES[lab]} (n={m.sum()})")
            fmt_x(ax)
            if r == 0:
                ax.set_title(DIM_NAMES[dim])
            if dim == 0:
                ax.set_ylabel(f"{g}\n" + r"mean $\lambda_1$")
                ax.legend(frameon=False, loc="best")
            if r == len(genes) - 1:
                ax.set_xlabel(r"filtration scale $t$ ($\mathrm{\AA}$)")
    fig.suptitle("Mean persistence landscape by label within each gene (band: mean +- 1 SD of individual variants)", fontsize=11)
    return fig


def backbone_segments(cl):
    segs = []
    grp = cl.get("backbone_groups", cl["copy_ids"])
    order = np.lexsort((cl["resnums"], grp))
    for a, b in zip(order[:-1], order[1:]):
        if grp[a] == grp[b] and cl["resnums"][b] - cl["resnums"][a] == 1 \
                and np.linalg.norm(cl["points"][a] - cl["points"][b]) < 4.5:
            segs.append((cl["points"][a], cl["points"][b]))
    return segs


COPY_PALETTE = ["#7f8c8d", "#1abc9c", "#9b59b6", "#e67e22", "#16a085", "#34495e", "#d35400", "#8e44ad"]


def draw_cloud(ax, cl, title):
    copies = list(dict.fromkeys(cl["copy_ids"].tolist()))
    for k, c in enumerate(copies):
        m = cl["copy_ids"] == c
        p = cl["points"][m]
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=cl.get("point_size", 14), color=cl.get("palette", {}).get(c, COPY_PALETTE[k % len(COPY_PALETTE)]),
                   alpha=0.85, depthshade=True, label=f"{cl.get('legend_prefix', 'subunit')} {c}".strip())
    for a, b in backbone_segments(cl):
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color="#999", lw=0.7, alpha=0.8)
    c0 = cl["points"][cl["center"]]
    ax.scatter(*c0, s=170, marker="*", color="#e74c3c", edgecolor="k", linewidth=0.6, zorder=10, label=cl.get("center_label", "variant site"))
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(r"x ($\mathrm{\AA}$)"); ax.set_ylabel(r"y ($\mathrm{\AA}$)"); ax.set_zlabel(r"z ($\mathrm{\AA}$)")
    ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    span = max(np.ptp(cl["points"], axis=0).max() / 2, 5) * 1.05
    ctr = cl["points"].mean(0)
    ax.set_xlim(ctr[0] - span, ctr[0] + span); ax.set_ylim(ctr[1] - span, ctr[1] + span); ax.set_zlim(ctr[2] - span, ctr[2] + span)
    ax.set_box_aspect((1, 1, 1))


def fig_representatives(d, L, grids, curves, reps, key, tag, subtitle):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11.5, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.35, 1])
    clouds = {}
    for col, lab in enumerate((1, 0)):
        i = reps[lab][0]
        gene, pos, wt, mut = str(d["gene"][i]), int(d["pos"][i]), str(d["wt"][i]), str(d["mut"][i])
        cl = local_cloud(gene, pos, wt, mut)
        clouds[lab] = (cl, gene, pos, wt, mut, i)
        ax = fig.add_subplot(gs[0, col * 3:(col + 1) * 3], projection="3d")
        n_lab = int(reps[lab][4])
        draw_cloud(ax, cl, f"{LABEL_NAMES[lab]}: {gene} {wt}{pos}{mut}\n"
                           f"{len(cl['points'])} C$\\alpha$ within {RADIUS:.0f} $\\mathrm{{\\AA}}$, PL distance to label mean {reps[lab][1]:.2f}\n"
                           f"(closest of {n_lab} {LABEL_NAMES[lab].lower()} variants; median distance {reps[lab][3]:.2f})")
    ax0 = None
    for dim in range(3):
        ax = fig.add_subplot(gs[1, dim * 2:(dim + 1) * 2], sharex=ax0, sharey=ax0)
        ax0 = ax0 or ax
        t = grids[dim]
        for lab in (1, 0):
            m, lo, hi = curves[(key, lab)]
            ax.fill_between(t, lo[dim], hi[dim], color=COLORS[lab], alpha=0.2, lw=0)
            ax.plot(t, m[dim], color=COLORS[lab], lw=1.6, label=f"{LABEL_NAMES[lab]} mean")
            ax.plot(t, L[clouds[lab][5], dim, 0, :], color=COLORS[lab], lw=1.1, ls="--", label=f"{LABEL_NAMES[lab]} representative")
        fmt_x(ax)
        ax.set_title(DIM_NAMES[dim]); ax.set_xlabel(r"filtration scale $t$ ($\mathrm{\AA}$)")
        if dim == 0:
            ax.set_ylabel(r"$\lambda_1(t)$"); ax.legend(frameon=False, fontsize=6.5)
        else:
            ax.tick_params(labelleft=False)
    fig.suptitle(f"Representative C$\\alpha$ point clouds (PL closest to label mean) - {subtitle}", fontsize=11)
    return fig, clouds


def write_html(clouds, path, title, label_names=None):
    """plotly.js(CDN)로 두 대표 분자를 각각 3D 대화형으로 표시(회전/확대/범례 클릭). 인터넷 연결 필요. 창 너비가 좁으면 위아래로 배치."""
    figs = []
    names = label_names or LABEL_NAMES
    for lab in (1, 0):
        cl, gene, pos, wt, mut, _ = clouds[lab]
        traces = []
        copies = list(dict.fromkeys(cl["copy_ids"].tolist()))
        for j, c in enumerate(copies):
            m = cl["copy_ids"] == c
            p = cl["points"][m]
            traces.append(dict(type="scatter3d", mode="markers", name=f"{cl.get('legend_prefix', 'subunit')} {c}".strip(),
                               x=p[:, 0].round(2).tolist(), y=p[:, 1].round(2).tolist(), z=p[:, 2].round(2).tolist(),
                               text=[f"{cl['aa1s'][m][q]}{cl['resnums'][m][q]} ({c})" for q in range(int(m.sum()))],
                               marker=dict(size=4, color=cl.get('palette', {}).get(c, COPY_PALETTE[j % len(COPY_PALETTE)]), opacity=0.85)))
        xs, ys, zs = [], [], []
        for a_, b_ in backbone_segments(cl):
            xs += [float(a_[0]), float(b_[0]), None]; ys += [float(a_[1]), float(b_[1]), None]; zs += [float(a_[2]), float(b_[2]), None]
        traces.append(dict(type="scatter3d", mode="lines", name="backbone", x=xs, y=ys, z=zs,
                           line=dict(color="#999", width=2), hoverinfo="skip", showlegend=False))
        c0 = cl["points"][cl["center"]]
        traces.append(dict(type="scatter3d", mode="markers", name=f"{cl.get('center_label', 'variant site')} {wt}{pos}{mut}",
                           x=[float(c0[0])], y=[float(c0[1])], z=[float(c0[2])],
                           marker=dict(size=9, color="#e74c3c", symbol="diamond", line=dict(color="black", width=1))))
        layout = dict(title=f"{names[lab]}: {gene} {wt}{pos}{mut} ({len(cl['points'])} C-alpha)",
                      scene=dict(aspectmode="data", xaxis=dict(title="x (A)"), yaxis=dict(title="y (A)"), zaxis=dict(title="z (A)")),
                      margin=dict(l=0, r=0, t=50, b=0), legend=dict(orientation="h"))
        figs.append((traces, layout))
    divs = "".join(f"<div id='p{k}' style='flex:1 1 480px;min-width:480px;height:80vh'></div>" for k in range(len(figs)))
    calls = "".join(f"Plotly.newPlot('p{k}',{json.dumps(t)},{json.dumps(l)},{{responsive:true}});" for k, (t, l) in enumerate(figs))
    html = ("<!doctype html><html><head><meta charset='utf-8'><title>%s</title>"
            "<script src='https://cdn.jsdelivr.net/npm/plotly.js-dist-min'></script></head>"
            "<body style='margin:0;font-family:sans-serif'><h3 style='margin:8px 12px'>%s</h3>"
            "<div style='display:flex;flex-wrap:wrap'>%s</div><script>%s</script></body></html>") % (title, title, divs, calls)
    path.write_text(html, encoding="utf-8")


# ----------------------------------------------------------------------------- main
def main():
    recompute = "--recompute" in sys.argv
    d = np.load(PROC / "honest_features_r18.npz", allow_pickle=True)
    y_all, gene_all = d["y"].astype(int), d["gene"].astype(str)
    d0, d1, d2, npts, ok = build_diagrams(d, recompute)
    print(f"persistence diagram 확보: {ok.sum()}/{len(ok)}", flush=True)

    # 검증 1: 기존 저장 요약통계와 일치하는가
    from tda.persistence import summary_stats
    keys = ["count", "max_persistence", "mean_persistence", "total_persistence", "entropy"]
    dg_all = (d0, d1, d2)
    diffs = []
    for i in np.random.default_rng(1).choice(np.where(ok)[0], 300, replace=False):
        v = np.array([summary_stats(dg_all[dim][i])[k] for dim in range(3) for k in keys])
        diffs.append(np.abs(v - d["X_ph"][i, :15]).max())
    print(f"[검증] 재계산 요약통계 vs 저장 X_ph 최대 절대차(300개 표본): {max(diffs):.2e}", flush=True)

    keep = np.where(ok)[0]
    dgs = tuple(obj_array([dg_all[dim][i] for i in keep]) for dim in range(3))
    y, gene = y_all[keep], gene_all[keep]
    dd = {k: d[k][keep] for k in ("gene", "pos", "wt", "mut", "y")}
    L, grids = build_landscapes(dgs, [COMMON_GRID] * 3)
    for dim in range(3):  # 고정 x 범위 [X_LO, X_HI]가 persistence 구간을 얼마나 덮는지(clipping 없음 확인)
        allb = np.concatenate([g[:, 0] for g in dgs[dim] if len(g)]); alld = np.concatenate([g[:, 1] for g in dgs[dim] if len(g)])
        print(f"[x 범위 점검] H{dim}: birth 최소 {allb.min():.2f}, death 최대 {alld.max():.2f} Å; 범위 [{X_LO}, {X_HI}] 밖 구간 비율 "
              f"birth<{X_LO}: {np.mean(allb < X_LO) * 100:.2f}%, death>{X_HI}: {np.mean(alld > X_HI) * 100:.2f}%", flush=True)
    print(f"[검증] 내 landscape vs GUDHI Landscape 최대 절대차: {check_against_gudhi(dgs, grids, np.random.default_rng(2)):.2e}", flush=True)
    print(f"분석 대상 {len(y)}개 (병원성 {int((y == 1).sum())}, 양성 {int((y == 0).sum())}); 유전자별: " +
          ", ".join(f"{g} {int((gene == g).sum())}(병원성 {np.mean(y[gene == g]):.2f})" for g in GENE_ORDER), flush=True)

    rng = np.random.default_rng(SEED)
    clu = cluster_ids(dd)
    curves = mean_curves_with_ci(L[:, :, 0, :], y, gene, clu, rng)
    n_by = {1: int((y == 1).sum()), 0: int((y == 0).sum())}

    if "--skip-stats" not in sys.argv:
        # 통계표 -------------------------------------------------------------
        npk = npts[keep].astype(float)
        print("\n=== 국소 밀도(반경 18A 이내 Cα 수, n_points) ===")
        for g in GENE_ORDER:
            m = gene == g
            print(f"  {g:<6} 병원성 {npk[m & (y == 1)].mean():6.1f} ± {npk[m & (y == 1)].std():5.1f} | 양성 {npk[m & (y == 0)].mean():6.1f} ± {npk[m & (y == 0)].std():5.1f}")
        print(f"  전체   병원성 {npk[y == 1].mean():6.1f} | 양성 {npk[y == 0].mean():6.1f}")

        def area(Lx):
            return np.stack([np.trapezoid(Lx[:, dim, 0, :], grids[dim], axis=1) for dim in range(3)], axis=1)

        A_mut = area(L)
        # 대조: 변이 가중치를 야생형으로 되돌린 "환경만" persistence (치환 아미노산 부피 효과 제거)
        w0, w1, w2, _, ok_w = build_diagrams(d, recompute, mode="wt")
        assert ok_w[keep].all(), "WT 가중치 diagram 일부 실패"
        dgs_w = tuple(obj_array([(w0, w1, w2)[dim][i] for i in keep]) for dim in range(3))
        L_wt, _ = build_landscapes(dgs_w, grids)
        A_wt = area(L_wt)

        rows = []
        rows += auc_table(A_mut, y, gene, npk, rng, "variant weight (main)")
        rows += auc_table(A_wt, y, gene, npk, rng, "WT weight (environment only)")
        r_np = auc_table(np.stack([npk] * 3, axis=1), y, gene, npk, rng, "n_points alone (reference)")[0]
        r_np["dim"] = "n_points"
        rows.append(r_np)
        # 위치 단위 중복 제거: 같은 (유전자, 위치, 라벨) 변이들은 같은 point cloud를 공유 -> 평균으로 합쳐 독립성 완화
        gkeys = {}
        for i in range(len(y)):
            gkeys.setdefault((gene[i], int(dd["pos"][i]), int(y[i])), []).append(i)
        idx_groups = list(gkeys.values())
        A_d = np.stack([A_mut[g].mean(0) for g in idx_groups]); y_d = np.array([k[2] for k in gkeys]); gene_d = np.array([k[0] for k in gkeys])
        npk_d = np.array([npk[g].mean() for g in idx_groups])
        rows += auc_table(A_d, y_d, gene_d, npk_d, rng, "variant wt, position-level dedup")
        print(f"[위치 단위 중복 제거] 변이 {len(y)}개 -> (유전자,위치,라벨) 그룹 {len(y_d)}개 (병원성 {int((y_d == 1).sum())}, 양성 {int((y_d == 0).sum())})")
        print("\n=== λ1 아래 면적의 라벨 분리도 (AUC>0.5: 병원성이 더 큼). 층 안에서만 비교한 AUC를 쌍 수로 가중평균 ===")
        print_auc_rows(rows)
        with open(OUT / "pl_area_stats.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["setting", "dim", "mean_pathogenic", "mean_benign", "auc_pooled", "auc_gene_strat", "p_gene", "auc_gene_x_npts_strat", "p_gene_x_npts"] + [f"auc_{g}" for g in GENE_ORDER])
            for r in rows:
                w.writerow([r["label"], r["dim"], r["mean_path"], r["mean_benign"], r["pooled"], r["gene"], r["gene_p"], r["gene_npts"], r["gene_npts_p"]] +
                           [r["per_gene"].get(g, "") for g in GENE_ORDER])

    # 곡선 차이가 CI를 벗어나는 구간
    for name in ("pooled", "standardized"):
        m, lo, hi = curves[(name, "diff")]
        for dim in range(3):
            sig = (lo[dim] > 0) | (hi[dim] < 0)
            print(f"[{name:<12}] {DIM_NAMES[dim]:<16} 차이곡선 95% CI가 0을 벗어나는 격자 비율 {sig.mean():.2f}, 최대|Δλ1|={np.abs(m[dim]).max():.4f} (λ1 최대 평균 {max(curves[(name, 1)][0][dim].max(), curves[(name, 0)][0][dim].max()):.3f})")

    style()
    import matplotlib.pyplot as plt
    figs = {}
    figs["fig1_mean_PL_by_label"] = fig_mean_pl(curves, grids, n_by, "")
    figs["fig2_mean_PL_per_gene"] = fig_per_gene(L, grids, y, gene)

    all_mask = np.ones(len(y), dtype=bool)
    reps_pooled = pick_representatives(L, y, gene, all_mask)
    fig3, clouds3 = fig_representatives(dd, L, grids, curves, reps_pooled, "pooled", "pooled", "pooled over all genes (representatives chosen from raw label means)")
    figs["fig3_representatives_pooled"] = (fig3, clouds3)
    for lab in (1, 0):
        i = reps_pooled[lab][0]
        print(f"[대표 분자: 전체 풀링] {LABEL_NAMES[lab]} -> {dd['gene'][i]} {dd['wt'][i]}{dd['pos'][i]}{dd['mut'][i]} (거리 {reps_pooled[lab][1]:.3f}, 중앙값 {reps_pooled[lab][3]:.3f})")

    gene_for_rep = "KCNH2"
    msk = gene == gene_for_rep
    reps_g = pick_representatives(L, y, gene, msk)
    # 같은 유전자 내 평균 곡선을 대표 비교용으로 다시 계산(CI는 변이 단위 SE)
    sub = np.where(msk)[0]
    curves_g = {}
    for lab in (0, 1):
        x = L[sub[y[sub] == lab]][:, :, 0, :]
        mu, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
        curves_g[("gene", lab)] = (mu, mu - 1.96 * se, mu + 1.96 * se)
    fig4, clouds4 = fig_representatives(dd, L, grids, curves_g, reps_g, "gene", gene_for_rep, f"same protein ({gene_for_rep}) only")
    figs["fig4_representatives_KCNH2"] = (fig4, clouds4)
    for lab in (1, 0):
        i = reps_g[lab][0]
        print(f"[대표 분자: {gene_for_rep}만] {LABEL_NAMES[lab]} -> {dd['wt'][i]}{dd['pos'][i]}{dd['mut'][i]} (거리 {reps_g[lab][1]:.3f})")

    saved = []
    for name, f in figs.items():
        fig = f[0] if isinstance(f, tuple) else f
        for ext in ("png", "pdf"):
            p = OUT / f"{name}.{ext}"
            fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight")
            saved.append(p)
        if isinstance(f, tuple):
            html = OUT / f"{name}.html"
            write_html(f[1], html, f"{name} - PL-closest-to-mean representatives")
            saved.append(html)
    print("\n저장된 파일:")
    for p in saved:
        print("  ", p)

    if "--open" in sys.argv:
        for p in saved:
            if p.suffix in (".html", ".png") and ("fig3" in p.name or "fig1" in p.name or p.suffix == ".html"):
                os.startfile(p)  # noqa: S606 (Windows 기본 프로그램)
    if "--show" in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
