"""KCNH2 GNM/iid 섭동 robustness: 국소 좌표 특징(최근접 K개 Cα의 국소 좌표계 좌표)을 vanilla·PL과 같은 방식으로 비교.

gnm_robustness_ml.py와 같은 설계(학습은 깨끗한 구조, 평가는 test 변이의 특징을 섭동 구조에서 다시 계산, 같은 분할·같은 섭동 표본)이고,
ML 설정만 coords_quick.py와 같은 고정 설정이다(TPE 없음, 모든 특징에 같은 XGBoost 설정; 저장된 TPE 설정은 PL 격자가 fold마다 달라 좌표와 같은 조건이 아니다).
특징 세트: vanilla(5), 좌표(3K; K=37 -> 111개), 전체 PL(H0·H1·H2 λ1~λ3, t = -3..6 간격 0.25 -> 333개), vanilla + 좌표, vanilla + PL.
좌표 특징 (coords_quick.py와 같은 정의):
 - 국소 좌표계: 원점 = 변이 잔기 Cα, 같은 사슬의 앞뒤 잔기(±1, 안 되면 ±2, ±3) Cα로 축을 정함. 앞뒤 잔기가 없는 위치는 좌표가 결측(NaN).
 - 18 Å 이내 가까운 순 K개의 (x, y, z)를 거리 순으로 나열(K개 미만이면 NaN).
섭동에서의 좌표 특징:
 - fixed   : 원본에서 고른 K개 이웃(원본 거리 순서)을 고정하고, 섭동 좌표로 국소 좌표계와 좌표를 다시 계산한다. 잔기 정체·순서가 유지된다.
 - reselect: 섭동 구조에서 18 Å 이웃을 다시 고르고 섭동 거리 순으로 정렬한다(옛 실험과 같은 현실적 설정).
vanilla·PL의 섭동 처리는 gnm_robustness_ml.py와 같다(vanilla: 무게중심 거리는 섭동 좌표로, 이웃 수는 reselect에서만 다시 셈).
출력: results/gnm_robustness/KCNH2_coords_{draws,summary}.csv, KCNH2_coords_log.txt
사용법: python src/channel_ml/gnm_robustness_coords.py [--reps 5] [--n_rs 5] [--jobs 11] [--k 37] [--rhos 0.5 1.0 1.5] [--smoke]
"""
import argparse
import csv
import pathlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from channel_ml.gnm_robustness_ml import GENE, RADIUS, _init, _task  # noqa: E402

HP = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
TGRID = np.arange(-3, 6.01, 0.25)
MODELS = ["vanilla", "좌표", "PL", "vanilla + 좌표", "vanilla + PL"]


def frame(coords, ci_of, pos):
    for off in (1, 2, 3):
        if pos - off in ci_of and pos + off in ci_of:
            a, c, b = coords[ci_of[pos - off]], coords[ci_of[pos]], coords[ci_of[pos + off]]
            e1 = b - a; e1 = e1 / np.linalg.norm(e1)
            v = (a - c) + (b - c); v = v - (v @ e1) * e1
            if np.linalg.norm(v) < 1e-6:
                continue
            e2 = v / np.linalg.norm(v)
            return np.stack([e1, e2, np.cross(e1, e2)])
    return None


def coord_table(coords, ci_of, upos, K, mode, nb0):
    """위치별 (K, 3) 국소 좌표. mode fixed: nb0[pos](원본 이웃 인덱스, 원본 거리 순)을 그대로 사용. reselect: 섭동 구조에서 다시 고름."""
    out = {}
    for p in upos:
        ci = ci_of[p]; f = np.full((K, 3), np.nan); R = frame(coords, ci_of, p)
        if R is not None:
            if mode == "fixed":
                nb = nb0[p]
            else:
                dd = np.linalg.norm(coords - coords[ci], axis=1); o = np.argsort(dd); nb = o[(o != ci) & (dd[o] <= RADIUS)][:K]
            f[: len(nb)] = (coords[nb] - coords[ci]) @ R.T
        out[p] = f
    return out


def pl_matrix(dg):
    from channel_ml.pl import landscape_layers
    n = len(dg[0])
    return np.array([np.concatenate([landscape_layers(dg[k][i], TGRID, 3).ravel() for k in range(3)]) for i in range(n)])


def run(reps, n_rs, jobs, rhos, K, smoke):
    from sklearn.metrics import roc_auc_score
    from xgboost import XGBClassifier
    from channel_ml import data as D
    from channel_ml.ml_tpe import block_folds
    from tda.gnm import displacement_rmsd, sample_iid_fixed_scale
    sys.path.insert(0, str(SRC / "experiments"))
    import robustness_gnm as rg

    OUT = D.ROOT / "results" / "gnm_robustness"; OUT.mkdir(parents=True, exist_ok=True); lines = []

    def log(s=""):
        print(s, flush=True); lines.append(s)
    d = D.load_ion(GENE); y, n = d.y, len(d.y)
    h = np.load(D.PROC / "honest_features_r18.npz", allow_pickle=True); z = np.load(D.PROC / "ion_eda" / "diagrams.npz", allow_pickle=True)
    idx = np.where((h["gene"] == GENE) & z["ok"])[0]; wt, mut = h["wt"][idx], h["mut"][idx]
    ga = rg.GeneAssembly(GENE, rg.GENE_CONFIG[GENE]); coords, aa, ci_of, g = ga.coords, ga.aa1s, ga.center_index, ga.gnm
    N = len(coords); upos = sorted(set(int(p) for p in d.pos)); pidx = {p: i for i, p in enumerate(upos)}; vrow = np.array([pidx[int(p)] for p in d.pos])
    assert all(p in ci_of for p in upos) and all(aa[ci_of[int(p)]] == w_ for p, w_ in zip(d.pos, wt))
    sel0 = {p: np.where(np.linalg.norm(coords - coords[ci_of[p]], axis=1) <= RADIUS)[0] for p in upos}
    nb0 = {}
    for p in upos:
        ci = ci_of[p]; dd = np.linalg.norm(coords - coords[ci], axis=1); o = np.argsort(dd); nb0[p] = o[(o != ci) & (dd[o] <= RADIUS)][:K]
    items = [(int(p), str(m)) for p, m in zip(d.pos, mut)]
    log(f"# {GENE}: n={n} (병원성 {int(y.sum())}), N={N}, r_eff={g.r_eff:.1f}; 위치 {len(upos)}개; K={K} (좌표 {3 * K}개); reps={reps}, rho0={rhos}, XGB random_state 0..{n_rs - 1}, 작업 프로세스 {jobs}")

    ex = ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(aa, ci_of, sel0))
    chunk = max(20, n // (jobs * 4)); parts = [items[s:s + chunk] for s in range(0, n, chunk)]

    def perturbed_diagrams(c, mode):
        res = []
        for r in ex.map(_task, [(c, mode, p) for p in parts]):
            res += r
        obj = lambda k: D.obj_array([r[k] for r in res])  # noqa: E731
        return (obj(0), obj(1), obj(2)), np.array([r[3] for r in res])

    def feature_sets(cr, mode, van, dg):
        ct = coord_table(cr, ci_of, upos, K, mode, nb0)
        C = np.array([ct[p].ravel() for p in upos])[vrow]
        P = pl_matrix(dg)
        return {"vanilla": van, "좌표": C, "PL": P, "vanilla + 좌표": np.c_[van, C], "vanilla + PL": np.c_[van, P]}

    t0 = time.time()
    dg0, nn0 = perturbed_diagrams(coords, "fixed")
    assert (nn0 == d.vanilla[:, 1]).all()
    F0 = feature_sets(coords, "fixed", d.vanilla, d.diagrams)
    Fchk = feature_sets(coords, "fixed", d.vanilla, dg0)
    log(f"[정합성] 섭동 없이 다시 계산한 PL·좌표 특징과 저장 값의 최대 차이: PL {np.nanmax(np.abs(Fchk['PL'] - F0['PL'])):.2e}, 좌표 {np.nanmax(np.abs(Fchk['좌표'] - F0['좌표'])):.2e}; 좌표 결측 비율 {np.isnan(F0['좌표']).mean():.3f} ({time.time() - t0:.0f}s)")
    assert np.nanmax(np.abs(Fchk["PL"] - F0["PL"])) < 1e-6

    folds = block_folds(d.groups, y, np.arange(n), 4, 0)
    models = {}
    for f, (tr, te) in enumerate(folds):
        pw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        for m in MODELS:
            for rs in range(n_rs):
                models[(f, m, rs)] = XGBClassifier(scale_pos_weight=pw, n_jobs=jobs, random_state=rs, verbosity=0, **HP).fit(F0[m][tr], y[tr])

    def evaluate(F):
        res = {}
        for m in MODELS:
            aucs = []
            for rs in range(n_rs):
                oof = np.zeros(n)
                for f, (tr, te) in enumerate(folds):
                    oof[te] = models[(f, m, rs)].predict_proba(F[m][te])[:, 1]
                aucs.append(roc_auc_score(y, oof))
            res[m] = float(np.mean(aucs))
        return res
    clean = evaluate(F0)
    log("[기준선(섭동 없음)] pooled AUC (random_state 평균): " + ", ".join(f"{m} {clean[m]:.4f}" for m in MODELS))

    rows = []; cen_idx = np.array([ci_of[p] for p, _ in items])
    for ri, rho0 in enumerate(rhos):
        for rep in range(reps):
            seed = 1000 * ri + rep
            for kind in ("GNM", "iid"):
                delta = g.sample_fixed_scale(rho0, seed=seed) if kind == "GNM" else sample_iid_fixed_scale(N, rho0, seed=seed)
                cp = coords + delta; rmsd = displacement_rmsd(delta); cpen = cp.mean(0)
                for mode in ("fixed", "reselect"):
                    dg, nn = perturbed_diagrams(cp, mode)
                    van = d.vanilla.copy(); van[:, 0] = np.linalg.norm(cp[cen_idx] - cpen, axis=1)
                    if mode == "reselect":
                        van[:, 1] = nn
                    res = evaluate(feature_sets(cp, mode, van, dg))
                    for m in MODELS:
                        rows.append(dict(mode=mode, kind=kind, rho0=rho0, rep=rep, model=m, rmsd_all=rmsd, auc=res[m], auc_clean=clean[m], delta_auc=res[m] - clean[m]))
                    log(f"  rho0={rho0} rep={rep} {kind:<3} {mode:<8} RMSD={rmsd:.3f} | " + "  ".join(f"{m} {res[m]:.4f}" for m in MODELS) + f"  [{time.time() - t0:.0f}s]")
        with open(OUT / f"{GENE}_coords_draws.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)

    log("\n=== 요약: pooled AUC 평균 ± SD (구조 표본 reps개) / ΔAUC = 섭동 AUC − 기준선 ===")
    summ = [["mode", "kind", "rho0", "model", "auc_mean", "auc_sd", "delta_auc_mean", "delta_auc_sd", "clean_auc", "n_reps"]]
    for mode in ("fixed", "reselect"):
        log(f"\n[이웃 {mode}]")
        log(f"{'rho0':>5} {'종류':<4} | " + " | ".join(f"{m:<20}" for m in MODELS))
        for rho0 in rhos:
            for kind in ("GNM", "iid"):
                cells = []
                for m in MODELS:
                    a = np.array([r["auc"] for r in rows if (r["mode"], r["kind"], r["rho0"], r["model"]) == (mode, kind, rho0, m)])
                    dA = a - clean[m]; summ.append([mode, kind, rho0, m, a.mean(), a.std(), dA.mean(), dA.std(), clean[m], len(a)])
                    cells.append(f"{a.mean():.3f}±{a.std():.3f} ({dA.mean():+.3f})")
                log(f"{rho0:>5} {kind:<4} | " + " | ".join(f"{c:<20}" for c in cells))
    with open(OUT / f"{GENE}_coords_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerows(summ)
    (OUT / f"{GENE}_coords_log.txt").write_text("\n".join(lines), encoding="utf-8")
    ex.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--n_rs", type=int, default=5); ap.add_argument("--jobs", type=int, default=11)
    ap.add_argument("--k", type=int, default=37); ap.add_argument("--rhos", type=float, nargs="*", default=[0.5, 1.0, 1.5]); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(1 if a.smoke else a.reps, 2 if a.smoke else a.n_rs, a.jobs, [1.0] if a.smoke else a.rhos, a.k, a.smoke)
