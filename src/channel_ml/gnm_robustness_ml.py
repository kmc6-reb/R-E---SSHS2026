"""KCNH2: 깨끗한 구조로 학습한 모델이 GNM(고정 스케일)·iid 섭동 구조의 특징을 받을 때 AUC가 얼마나 떨어지는가 (vanilla / PL / vanilla + PL).

설계 (옛 robustness 실험과 같은 방식 + 현재 ML 파이프라인)
 - 학습은 항상 원본(섭동 없는) 구조의 특징으로만, 평가는 test 변이의 특징을 섭동 구조에서 다시 계산한다.
 - 분할·모델은 ml_seedloop.py와 같다: 바깥 4-fold 위치 블록 분할(시드 0), fold·특징별로 저장된 TPE 설정(results/ml_seedloop/KCNH2_best_params.json)을
   그대로 사용(재튜닝 없음), XGBoost random_state 0..N_RS-1은 평균. 섭동 없는 기준선은 ml_seedloop 결과와 일치해야 한다.
 - 섭동: 조립체 전체 노드에서 한 번 뽑은 하나의 "섭동된 구조"를 모든 test 변이가 공유한다. rho0 = 0.5/1.0/1.5 Å(전체 노드 기준 기대 제곱 RMSD),
   종류 = GNM(고정 스케일, docs/gnm/) / iid(같은 rho0). 구조 표본(reps)마다 다른 섭동.
 - 이웃 처리 두 가지(같은 섭동으로 둘 다 계산):
     fixed    원본에서 고른 18 Å 이웃 잔기를 고정(증명이 다루는 설정). vanilla의 이웃 수는 원본 값 그대로(상수), 무게중심 거리만 변한다.
     reselect 섭동 구조에서 18 Å 이웃을 다시 고름(옛 실험과 같은 현실적 설정, 증명 범위 밖). vanilla의 이웃 수도 다시 센다.
 - 변이 위치의 치환 아미노산 반지름 가중치와 비교 대상 잔기들의 가중치는 섭동 전후에 같다.
출력: results/gnm_robustness/KCNH2_draws.csv, KCNH2_summary.csv, KCNH2_log.txt
사용법: python src/channel_ml/gnm_robustness_ml.py [--reps 5] [--n_rs 5] [--jobs 11] [--rhos 0.5 1.0 1.5] [--smoke]
"""
import argparse
import csv
import json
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
from tda.persistence import compute_persistence  # noqa: E402
from tda.residue_properties import residue_radius  # noqa: E402

RADIUS = 18.0
GENE = "KCNH2"
_G = {}


def _init(aa, center_index, sel0):
    _G["r2"] = np.array([residue_radius(a) ** 2 for a in aa]); _G["ci"] = center_index; _G["sel0"] = sel0


def _task(args):
    """(섭동 좌표, 이웃 모드, [(pos, mut), ...]) -> [(d0, d1, d2, 이웃 수), ...]"""
    coords, mode, items = args
    out = []; empty = np.zeros((0, 2))
    for pos, mut in items:
        ci = _G["ci"][pos]
        dist = np.linalg.norm(coords - coords[ci], axis=1)
        within = dist <= RADIUS
        sel = _G["sel0"][pos] if mode == "fixed" else np.where(within)[0]
        w = _G["r2"][sel].copy(); w[np.where(sel == ci)[0]] = residue_radius(mut) ** 2
        try:
            dg = compute_persistence(coords[sel], max_dim=2, weights=w)
            out.append((dg[0], dg[1], dg[2], int(within.sum() - 1)))
        except Exception:  # noqa: BLE001
            out.append((empty, empty, empty, int(within.sum() - 1)))
    return out


def run(reps, n_rs, jobs, rhos, smoke):
    from sklearn.metrics import roc_auc_score
    from xgboost import XGBClassifier
    from channel_ml import data as D
    from channel_ml.ml_tpe import MODELS, block_folds
    from channel_ml.pl import Bank
    from tda.gnm import displacement_rmsd, sample_iid_fixed_scale
    sys.path.insert(0, str(SRC / "experiments"))
    import robustness_gnm as rg

    OUT = D.ROOT / "results" / "gnm_robustness"; OUT.mkdir(parents=True, exist_ok=True); lines = []

    def log(s=""):
        print(s, flush=True); lines.append(s)
    d = D.load_ion(GENE); y, n = d.y, len(d.y)
    h = np.load(D.PROC / "honest_features_r18.npz", allow_pickle=True); z = np.load(D.PROC / "ion_eda" / "diagrams.npz", allow_pickle=True)
    idx = np.where((h["gene"] == GENE) & z["ok"])[0]; wt, mut = h["wt"][idx], h["mut"][idx]
    assert (h["pos"][idx].astype(int) == d.pos).all() and np.allclose(h["X_b"][idx], d.vanilla)

    ga = rg.GeneAssembly(GENE, rg.GENE_CONFIG[GENE]); coords, aa, ci_of, g = ga.coords, ga.aa1s, ga.center_index, ga.gnm
    N = len(coords); upos = sorted(set(int(p) for p in d.pos))
    assert all(p in ci_of for p in upos) and all(aa[ci_of[int(p)]] == w_ for p, w_ in zip(d.pos, wt))
    sel0 = {p: np.where(np.linalg.norm(coords - coords[ci_of[p]], axis=1) <= RADIUS)[0] for p in upos}
    items = [(int(p), str(m)) for p, m in zip(d.pos, mut)]
    log(f"# {GENE}: n={n} (병원성 {int(y.sum())}), 노드 N={N}, 사용 모드 {len(g.eigenvalues)}, 0-모드 {g.n_zero}, r_eff={g.r_eff:.1f}; 위치 {len(upos)}개; "
        f"reps={reps}, rho0={rhos}, XGB random_state 0..{n_rs - 1}, 작업 프로세스 {jobs}")

    ex = ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(aa, ci_of, sel0))
    chunk = max(20, n // (jobs * 4))
    parts = [items[s:s + chunk] for s in range(0, n, chunk)]

    def perturbed_diagrams(c, mode):
        res = []
        for r in ex.map(_task, [(c, mode, p) for p in parts]):
            res += r
        obj = lambda k: D.obj_array([r[k] for r in res])  # noqa: E731
        return (obj(0), obj(1), obj(2)), np.array([r[3] for r in res])

    # --- 정합성: 섭동 없는 좌표로 다시 계산한 값이 저장된 다이어그램·vanilla 특징과 같은가
    t0 = time.time(); k = 120
    dg_chk, nn_chk = perturbed_diagrams(coords, "fixed")
    diff = max(float(np.abs(a - b).max()) if a.shape == b.shape else 9e9 for dim in range(3) for a, b in zip(dg_chk[dim][:k], d.diagrams[dim][:k]))
    cen = coords.mean(0); cd = np.array([np.linalg.norm(coords[ci_of[p]] - cen) for p, _ in items])
    log(f"[정합성] 저장 다이어그램 대비 최대 차이(처음 {k}개) {diff:.2e}; 무게중심 거리 최대 차이 {np.abs(cd - d.vanilla[:, 0]).max():.2e}; "
        f"이웃 수 불일치 {int((nn_chk != d.vanilla[:, 1]).sum())}개 ({time.time() - t0:.0f}s, 전체 {n}개 계산)")
    assert diff < 1e-6 and np.abs(cd - d.vanilla[:, 0]).max() < 1e-6 and (nn_chk == d.vanilla[:, 1]).all()

    # --- 모델: ml_seedloop과 같은 분할, 저장된 설정으로 깨끗한 특징에 학습
    folds = block_folds(d.groups, y, np.arange(n), 4, 0)
    pj = json.load(open(D.ROOT / "results" / "ml_seedloop" / f"{GENE}_best_params.json", encoding="utf-8"))
    cfg = {}
    for r in pj:
        gr = r["grid"]
        if gr is not None:
            gr = dict(layers=gr["layers"], step=gr["step"], **{k_: (tuple(gr[k_]) if gr[k_] is not None else None) for k_ in ("h0", "h1", "h2")})
        cfg[(r["fold"], r["model"])] = (gr, r["xgb"])
    bank0 = Bank(d.diagrams)

    def feats(m, gr, bank, van):
        return van if m == "vanilla" else (bank.mat(gr) if m == "PL" else np.c_[bank.mat(gr), van])
    models = {}
    for f, (tr, te) in enumerate(folds):
        pw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        for m in MODELS:
            gr, hp = cfg[(f, m)]; X = feats(m, gr, bank0, d.vanilla)
            for rs in range(n_rs):
                models[(f, m, rs)] = XGBClassifier(scale_pos_weight=pw, n_jobs=1, random_state=rs, verbosity=0, **hp).fit(X[tr], y[tr])

    def evaluate(bank, van):
        res = {}
        for m in MODELS:
            Xte = {f: feats(m, cfg[(f, m)][0], bank, van)[te] for f, (tr, te) in enumerate(folds)}
            aucs = []
            for rs in range(n_rs):
                oof = np.zeros(n)
                for f, (tr, te) in enumerate(folds):
                    oof[te] = models[(f, m, rs)].predict_proba(Xte[f])[:, 1]
                aucs.append(roc_auc_score(y, oof))
            res[m] = float(np.mean(aucs))
        return res
    clean = evaluate(bank0, d.vanilla)
    log("[기준선(섭동 없음)] pooled AUC (random_state 평균): " + ", ".join(f"{m} {clean[m]:.4f}" for m in MODELS))
    try:
        sl = {r["model"]: float(r["auc_mean_or_diff"]) for r in csv.DictReader(open(D.ROOT / "results" / "ml_seedloop" / f"{GENE}.csv", encoding="utf-8")) if r["model"] in MODELS}
        log("[ml_seedloop 결과(random_state 0..9 평균)] " + ", ".join(f"{m} {sl[m]:.4f}" for m in MODELS))
    except Exception:  # noqa: BLE001
        pass

    rows = []
    cen_idx = np.array([ci_of[p] for p, _ in items])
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
                    res = evaluate(Bank(dg), van)
                    for m in MODELS:
                        rows.append(dict(mode=mode, kind=kind, rho0=rho0, rep=rep, model=m, rmsd_all=rmsd, auc=res[m], auc_clean=clean[m], delta_auc=res[m] - clean[m]))
                    log(f"  rho0={rho0} rep={rep} {kind:<3} {mode:<8} RMSD={rmsd:.3f} | " + "  ".join(f"{m} {res[m]:.4f}" for m in MODELS) + f"  [{time.time() - t0:.0f}s]")
        with open(OUT / f"{GENE}_draws.csv", "w", newline="", encoding="utf-8") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)

    log("\n=== 요약: pooled AUC 평균 ± SD (구조 표본 reps개) / ΔAUC = 섭동 AUC − 기준선 ===")
    summ = [["mode", "kind", "rho0", "model", "auc_mean", "auc_sd", "delta_auc_mean", "delta_auc_sd", "clean_auc", "n_reps"]]
    for mode in ("fixed", "reselect"):
        log(f"\n[이웃 {mode}]")
        log(f"{'rho0':>5} {'종류':<4} | " + " | ".join(f"{m:<22}" for m in MODELS))
        for rho0 in rhos:
            for kind in ("GNM", "iid"):
                cells = []
                for m in MODELS:
                    a = np.array([r["auc"] for r in rows if (r["mode"], r["kind"], r["rho0"], r["model"]) == (mode, kind, rho0, m)])
                    dA = a - clean[m]
                    summ.append([mode, kind, rho0, m, a.mean(), a.std(), dA.mean(), dA.std(), clean[m], len(a)])
                    cells.append(f"{a.mean():.4f}±{a.std():.4f} ({dA.mean():+.4f})")
                log(f"{rho0:>5} {kind:<4} | " + " | ".join(f"{c:<22}" for c in cells))
        for rho0 in rhos:
            parts_ = []
            for m in MODELS:
                gnm_ = np.array([r["auc"] for r in rows if (r["mode"], r["kind"], r["rho0"], r["model"]) == (mode, "GNM", rho0, m)])
                iid_ = np.array([r["auc"] for r in rows if (r["mode"], r["kind"], r["rho0"], r["model"]) == (mode, "iid", rho0, m)])
                parts_.append(f"{m} {np.mean(gnm_ - iid_):+.4f}")
            log(f"  GNM − iid (rho0={rho0}): " + ", ".join(parts_))
    with open(OUT / f"{GENE}_summary.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(summ)
    (OUT / f"{GENE}_log.txt").write_text("\n".join(lines), encoding="utf-8")
    ex.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--n_rs", type=int, default=5); ap.add_argument("--jobs", type=int, default=11)
    ap.add_argument("--rhos", type=float, nargs="*", default=[0.5, 1.0, 1.5]); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(1 if a.smoke else a.reps, 2 if a.smoke else a.n_rs, a.jobs, [1.0] if a.smoke else a.rhos, a.smoke)
