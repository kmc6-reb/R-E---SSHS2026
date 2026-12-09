"""빠른 점검(KCNH2, 시드 1개, 튜닝 없음): PL을 세 차원(H0·H1·H2) 모두 쓰는 대신 한 차원만 쓰면 성능과 GNM robustness가 어떻게 달라지는가.

 - PL 특징: 차원별 λ1~λ3, t = -3..6 간격 0.25 (차원당 111개). 세트 = H0만 / H1만 / H2만 / 전체(333개).
 - baseline = vanilla 5 + 좌표 111(K=37). baseline 단독과 baseline + PL(각 세트)도 함께 본다.
 - 분할: ml_seedloop과 같은 바깥 4-fold 위치 블록(시드 0). XGBoost 고정 설정, random_state 0 한 번. pooled AUC.
 - robustness: gnm_robustness_coords2.py와 같은 방식(학습은 깨끗한 특징, 평가는 섭동 구조에서 다시 계산), GNM만, 이웃 재선택만, rho0 0.5/1.0/1.5 Å, 구조 표본 3개.
주의: EDA(라벨별 평균 ± SD)에서 KCNH2의 차이가 가장 큰 차원은 H1이다. 차원을 라벨을 본 EDA로 고르는 것은 선택 편향이 있으므로 세 차원을 모두 보고한다.
출력: results/pl_dim_quick/KCNH2.csv, KCNH2_log.txt      사용법: python src/channel_ml/pl_dim_quick.py
"""
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(SRC / "experiments"))
from channel_ml.gnm_robustness_ml import _init, _task  # noqa: E402

HP = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
T = np.arange(-3, 6.01, 0.25)
PLSETS = {"H0": (0,), "H1": (1,), "H2": (2,), "전체": (0, 1, 2)}
NAME, RHOS, REPS, JOBS = "KCNH2", (0.5, 1.0, 1.5), 3, 11


def main():
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from xgboost import XGBClassifier
    from channel_ml import data as D
    from channel_ml.coord_feat import coord_matrix, load_structure
    from channel_ml.ml_tpe import block_folds
    from channel_ml.pl import landscape_layers
    import robustness_gnm as rg
    OUT = D.ROOT / "results" / "pl_dim_quick"; OUT.mkdir(parents=True, exist_ok=True); lines = []

    def log(s=""):
        print(s, flush=True); lines.append(s)
    d = D.load(NAME); y, n = d.y, len(d.y)
    coords, aa, ci_of, _, _ = load_structure(NAME); g = rg.GeneAssembly(NAME, rg.GENE_CONFIG[NAME]).gnm
    h = np.load(D.PROC / "honest_features_r18.npz", allow_pickle=True); zz = np.load(D.PROC / "ion_eda" / "diagrams.npz", allow_pickle=True)
    mut = h["mut"][np.where((h["gene"] == NAME) & zz["ok"])[0]]; items = [(int(p), str(m)) for p, m in zip(d.pos, mut)]
    cen_idx = np.array([ci_of[p] for p, _ in items])
    ex = ProcessPoolExecutor(max_workers=JOBS, initializer=_init, initargs=(aa, ci_of, {}))
    parts = [items[s:s + 110] for s in range(0, n, 110)]

    def diagrams(c):
        res = []
        for r in ex.map(_task, [(c, "reselect", p) for p in parts]):
            res += r
        return tuple(D.obj_array([r[k] for r in res]) for k in range(3)), np.array([r[3] for r in res])

    def features(dg, van, c):
        P = [np.array([landscape_layers(x, T, 3).ravel() for x in dg[k]]) for k in range(3)]
        base = np.c_[van, coord_matrix(d.pos, c, ci_of, 37)]
        F = {"baseline": base}
        for nm, dims in PLSETS.items():
            X = np.concatenate([P[k] for k in dims], axis=1)
            F[f"PL({nm})"] = X; F[f"baseline + PL({nm})"] = np.c_[base, X]
        return F
    F0 = features(d.diagrams, d.vanilla, coords); models = list(F0)
    folds = block_folds(d.groups, y, np.arange(n), 4, 0); fit = {}
    for f, (tr, te) in enumerate(folds):
        pw = float((y[tr] == 0).sum() / (y[tr] == 1).sum())
        for m in models:
            fit[(f, m)] = XGBClassifier(scale_pos_weight=pw, n_jobs=JOBS, random_state=0, verbosity=0, **HP).fit(F0[m][tr], y[tr])

    def evaluate(F):
        out = {}
        for m in models:
            oof = np.zeros(n)
            for f, (tr, te) in enumerate(folds):
                oof[te] = fit[(f, m)].predict_proba(F[m][te])[:, 1]
            out[m] = roc_auc_score(y, oof)
        return out
    clean = evaluate(F0); t0 = time.time()
    log(f"# {NAME}: n={n}; 고정 XGBoost 설정, random_state 0, 바깥 4-fold 블록 분할(시드 0); GNM, 이웃 재선택, 구조 표본 {REPS}개")
    log("[섭동 없음] " + ", ".join(f"{m} {clean[m]:.4f}" for m in models))
    rows = [dict(model=m, n_features=F0[m].shape[1], rho0=0.0, rep=-1, auc=clean[m]) for m in models]
    for ri, rho0 in enumerate(RHOS):
        for rep in range(REPS):
            cp = coords + g.sample_fixed_scale(rho0, seed=1000 * ri + rep)
            dg, nn = diagrams(cp); van = d.vanilla.copy(); van[:, 0] = np.linalg.norm(cp[cen_idx] - cp.mean(0), axis=1); van[:, 1] = nn
            res = evaluate(features(dg, van, cp))
            rows += [dict(model=m, n_features=F0[m].shape[1], rho0=rho0, rep=rep, auc=res[m]) for m in models]
            log(f"  rho0={rho0} rep={rep} [{time.time() - t0:.0f}s] " + "  ".join(f"{m} {res[m]:.3f}" for m in models))
    R = pd.DataFrame(rows); R.to_csv(OUT / f"{NAME}.csv", index=False, encoding="utf-8-sig")
    log("\n=== 요약: AUC 평균 (괄호 = 섭동 없음 대비 변화) ===")
    log(f"{'특징':<22}{'개수':>5} | {'섭동 없음':>8} | " + " | ".join(f"rho0={r}" + " " * 9 for r in RHOS))
    for m in models:
        cells = []
        for r in RHOS:
            a = R[(R.model == m) & (R.rho0 == r)].auc
            cells.append(f"{a.mean():.3f} ({a.mean() - clean[m]:+.3f})")
        log(f"{m:<22}{F0[m].shape[1]:>5} | {clean[m]:>8.3f} | " + " | ".join(cells))
    log("\n=== baseline 대비 이득 (baseline + PL(·) − baseline) ===")
    for nm in PLSETS:
        m = f"baseline + PL({nm})"; cells = [f"{clean[m] - clean['baseline']:+.3f}"]
        for r in RHOS:
            a = R[(R.model == m) & (R.rho0 == r)].auc.values - R[(R.model == "baseline") & (R.rho0 == r)].auc.values
            cells.append(f"{a.mean():+.3f} ± {a.std():.3f}")
        log(f"PL({nm}): 섭동 없음 {cells[0]} | " + " | ".join(f"rho0={r}: {c}" for r, c in zip(RHOS, cells[1:])))
    (OUT / f"{NAME}_log.txt").write_text("\n".join(lines), encoding="utf-8"); ex.shutdown()


if __name__ == "__main__":
    main()
