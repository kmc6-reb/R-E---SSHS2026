"""정식 조건: baseline(= vanilla + 좌표) 대 baseline + PL(H1만, 격자 고정). 성능(10시드)과 GNM robustness를 한 번에 돌린다.

 - PL(H1) = H1의 λ1~λ3를 t = -3..6 Å, 간격 0.25 Å에서 읽은 111개. 차원과 격자를 고정했으므로 TPE는 XGBoost 하이퍼파라미터만 고른다.
   (H1을 고른 근거는 라벨별 EDA와 빠른 점검 pl_dim_quick.py다. 라벨을 본 선택이라 선택 편향이 있을 수 있다.)
 - baseline = vanilla 5 + 좌표 111(K=37). 설정은 ml_seedloop_coords.py가 저장한 fold별 TPE 결과를 그대로 다시 쓴다(같은 분할·같은 특징이라 재튜닝하지 않음).
 - 분할·TPE: ml_seedloop.py와 같다(바깥 4-fold 블록 분할 시드 0, 안쪽 3-fold x 2, TPE 40회(앞 10회 무작위), n_jobs 3, 목적함수 random_state 0).
 - 성능: random_state 0..9의 pooled AUC 평균 ± SD, 위치 블록 부트스트랩 95% CI(300회).
 - robustness: 학습은 깨끗한 특징, 평가는 test 변이 특징을 GNM 섭동 구조에서 다시 계산. GNM만, 이웃 재선택만, rho0 0.5/1.0/1.5 Å, 구조 표본 5개, random_state 0..9 평균.
출력: results/h1_formal/{데이터}.csv, _best_params.json, _oof.npz, _robust_draws.csv, _robust_summary.csv, _log.txt
사용법: python src/channel_ml/h1_formal.py [KCNH2] [--trials 40] [--n_rs 10] [--reps 5] [--jobs 3] [--workers 11]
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
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(SRC / "experiments"))
from channel_ml.gnm_robustness_ml import _init, _task  # noqa: E402

T = np.arange(-3, 6.01, 0.25)
MODELS = ["baseline", "baseline + PL(H1)"]
SPLIT_SEED = 0


def run(name, n_trials, n_rs, reps, jobs, workers, rhos):
    import optuna
    from sklearn.metrics import average_precision_score, roc_auc_score
    from xgboost import XGBClassifier
    from channel_ml import data as D
    from channel_ml.coord_feat import K_DEFAULT, coord_matrix, load_structure
    from channel_ml.ml_tpe import INNER_REPS, N_BOOT, N_STARTUP, Replay, block_folds, fit_score, suggest_model
    from channel_ml.pl import landscape_layers
    from tda.gnm import GNMModel, displacement_rmsd
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OUT = D.ROOT / "results" / "h1_formal"; OUT.mkdir(parents=True, exist_ok=True); lines = []

    def log(s=""):
        print(s, flush=True); lines.append(s); (OUT / f"{name}_log.txt").write_text("\n".join(lines), encoding="utf-8")
    d = D.load(name); y, n, groups = d.y, len(d.y), d.groups
    coords, aa, ci_of, _, _ = load_structure(name); K = K_DEFAULT

    def h1(dg1):
        return np.array([landscape_layers(x, T, 3).ravel() for x in dg1])

    def feats(base, P):
        return {"baseline": base, "baseline + PL(H1)": np.c_[base, P]}
    F0 = feats(np.c_[d.vanilla, coord_matrix(d.pos, coords, ci_of, K)], h1(d.diagrams[1]))
    log(f"# {name}: n={n} (라벨1 {int(y.sum())}), 블록 {len(np.unique(groups))}개; baseline {F0['baseline'].shape[1]}개, PL(H1) {F0['baseline + PL(H1)'].shape[1] - F0['baseline'].shape[1]}개; "
        f"TPE {n_trials}회(하이퍼파라미터만), random_state 0..{n_rs - 1}")
    folds = block_folds(groups, y, np.arange(n), 4, SPLIT_SEED)
    prev = json.load(open(D.ROOT / "results" / "ml_seedloop_coords" / f"{name}_best_params.json", encoding="utf-8"))
    hp = {(r["fold"], "baseline"): r["xgb"] for r in prev if r["model"] == "baseline"}; params = []; t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        inner = []
        for rr in range(INNER_REPS):
            inner += block_folds(groups, y, tr, 3, 1000 + 10 * SPLIT_SEED + f + 100 * rr)
        X = F0["baseline + PL(H1)"]

        def objective(trial):
            h = suggest_model(trial); v = []
            for a, b in inner:
                if len(np.unique(y[b])) < 2 or len(np.unique(y[a])) < 2:
                    continue
                v.append(roc_auc_score(y[b], fit_score(h, X[a], y[a], X[b])))
            return float(np.mean(v)) if v else 0.5
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 * SPLIT_SEED + f, n_startup_trials=N_STARTUP))
        study.optimize(objective, n_trials=n_trials, n_jobs=jobs)
        hp[(f, "baseline + PL(H1)")] = suggest_model(Replay(study.best_trial.params))
        params.append(dict(dataset=name, fold=f, model="baseline + PL(H1)", inner_score=study.best_trial.value, xgb=hp[(f, "baseline + PL(H1)")]))
        params.append(dict(dataset=name, fold=f, model="baseline", source="ml_seedloop_coords", xgb=hp[(f, "baseline")]))
        log(f"  fold {f} 튜닝 완료 ({time.time() - t0:.0f}s), 안쪽 점수 {study.best_trial.value:.3f}")
    (OUT / f"{name}_best_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")

    models = {}
    for f, (tr, te) in enumerate(folds):
        pw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        for m in MODELS:
            for rs in range(n_rs):
                models[(f, m, rs)] = XGBClassifier(scale_pos_weight=pw, n_jobs=workers, random_state=rs, verbosity=0, **hp[(f, m)]).fit(F0[m][tr], y[tr])

    def predict(F):
        oof = {m: np.zeros((n_rs, n)) for m in MODELS}
        for m in MODELS:
            for rs in range(n_rs):
                for f, (tr, te) in enumerate(folds):
                    oof[m][rs, te] = models[(f, m, rs)].predict_proba(F[m][te])[:, 1]
        return oof
    oof = predict(F0)
    np.savez_compressed(OUT / f"{name}_oof.npz", y=y, pos=d.pos, baseline=oof["baseline"], baseline_PL_H1=oof["baseline + PL(H1)"])
    auc = {m: np.array([roc_auc_score(y, oof[m][rs]) for rs in range(n_rs)]) for m in MODELS}
    pr = {m: np.array([average_precision_score(y, oof[m][rs]) for rs in range(n_rs)]) for m in MODELS}
    ug = np.unique(groups); gi = np.searchsorted(ug, groups); brng = np.random.default_rng(123); bo = {m: [] for m in MODELS}
    for _ in range(N_BOOT):
        w = brng.multinomial(len(ug), np.ones(len(ug)) / len(ug))[gi]
        for m in MODELS:
            bo[m].append(np.mean([roc_auc_score(y, oof[m][rs], sample_weight=w) for rs in range(n_rs)]))
    bo = {m: np.array(v) for m, v in bo.items()}; rows = []
    log(f"\n=== 성능: pooled AUC, random_state 0..{n_rs - 1} 평균 ± SD [블록 부트스트랩 95% CI] | PR-AUC ===")
    for m in MODELS:
        lo, hi = np.percentile(bo[m], [2.5, 97.5])
        log(f"  {m:<20}{auc[m].mean():.4f} ± {auc[m].std():.4f} [{lo:.3f}, {hi:.3f}] | PR-AUC {pr[m].mean():.3f} ± {pr[m].std():.3f}")
        rows.append([name, m, auc[m].mean(), auc[m].std(), lo, hi, pr[m].mean(), n_rs])
    dd = auc[MODELS[1]] - auc[MODELS[0]]; lo, hi = np.percentile(bo[MODELS[1]] - bo[MODELS[0]], [2.5, 97.5])
    log(f"  baseline + PL(H1) − baseline: {dd.mean():+.4f} ± {dd.std():.4f} [{lo:+.3f}, {hi:+.3f}] ({int((dd > 0).sum())}/{n_rs})")
    rows.append([name, "diff", dd.mean(), dd.std(), lo, hi, "", n_rs])
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w_ = csv.writer(fh); w_.writerow(["dataset", "model", "auc_mean_or_diff", "sd_over_random_state", "ci_low", "ci_high", "pr_auc_mean", "n_random_states"]); w_.writerows(rows)

    # ---------------- robustness (GNM, 이웃 재선택)
    if name == "Kir2.1":
        g = GNMModel(coords, cutoff=7.5)
        z = np.load(D.PROC / "dms_eda" / "kir21_ml_diagrams.npz", allow_pickle=True); mut = np.array([k.split("_")[1] for k in z["key"][z["ok"]]])
    else:
        import robustness_gnm as rg
        g = rg.GeneAssembly(name, rg.GENE_CONFIG[name]).gnm
        h = np.load(D.PROC / "honest_features_r18.npz", allow_pickle=True); zz = np.load(D.PROC / "ion_eda" / "diagrams.npz", allow_pickle=True)
        mut = h["mut"][np.where((h["gene"] == name) & zz["ok"])[0]]
    items = [(int(p), str(m)) for p, m in zip(d.pos, mut)]; cen_idx = np.array([ci_of[p] for p, _ in items])
    ex = ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(aa, ci_of, {}))
    parts = [items[s:s + 110] for s in range(0, n, 110)]

    def diagrams(c):
        res = []
        for r in ex.map(_task, [(c, "reselect", p) for p in parts]):
            res += r
        return D.obj_array([r[1] for r in res]), np.array([r[3] for r in res])
    dg1, nn = diagrams(coords)
    chk = float(np.abs(h1(dg1) - h1(d.diagrams[1])).max())
    log(f"\n[정합성] 섭동 없이 다시 계산한 PL(H1)과 저장 값의 최대 차이 {chk:.2e}; 이웃 수 불일치 {int((nn != d.vanilla[:, 1]).sum())}개")
    assert chk < 1e-6 and (nn == d.vanilla[:, 1]).all()
    clean = {m: float(auc[m].mean()) for m in MODELS}; draws = []; t0 = time.time()
    log(f"=== robustness: GNM, 이웃 재선택, 구조 표본 {reps}개 ===")
    for ri, rho0 in enumerate(rhos):
        for rep in range(reps):
            delta = g.sample_fixed_scale(rho0, seed=1000 * ri + rep); cp = coords + delta
            dg1, nn = diagrams(cp); van = d.vanilla.copy(); van[:, 0] = np.linalg.norm(cp[cen_idx] - cp.mean(0), axis=1); van[:, 1] = nn
            o = predict(feats(np.c_[van, coord_matrix(d.pos, cp, ci_of, K)], h1(dg1)))
            a = {m: float(np.mean([roc_auc_score(y, o[m][rs]) for rs in range(n_rs)])) for m in MODELS}
            for m in MODELS:
                draws.append(dict(rho0=rho0, rep=rep, model=m, rmsd_all=displacement_rmsd(delta), auc=a[m], auc_clean=clean[m], delta_auc=a[m] - clean[m]))
            log(f"  rho0={rho0} rep={rep} | " + "  ".join(f"{m} {a[m]:.4f}" for m in MODELS) + f" | 차이 {a[MODELS[1]] - a[MODELS[0]]:+.4f} [{time.time() - t0:.0f}s]")
        with open(OUT / f"{name}_robust_draws.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(draws[0])); w_.writeheader(); w_.writerows(draws)
    summ = [["rho0", "model", "auc_mean", "auc_sd", "delta_auc_mean", "delta_auc_sd", "clean_auc", "gain_mean", "gain_sd"]]
    log(f"\n=== robustness 요약: AUC 평균 ± SD (섭동 − 섭동 없음) | 이득 = baseline + PL(H1) − baseline (섭동 없음 {clean[MODELS[1]] - clean[MODELS[0]]:+.4f}) ===")
    for rho0 in rhos:
        A = {m: np.array([r["auc"] for r in draws if r["rho0"] == rho0 and r["model"] == m]) for m in MODELS}; gain = A[MODELS[1]] - A[MODELS[0]]
        for m in MODELS:
            summ.append([rho0, m, A[m].mean(), A[m].std(), (A[m] - clean[m]).mean(), (A[m] - clean[m]).std(), clean[m], gain.mean(), gain.std()])
        log(f"  rho0={rho0}: " + " | ".join(f"{m} {A[m].mean():.4f}±{A[m].std():.4f} ({(A[m] - clean[m]).mean():+.4f})" for m in MODELS) + f" | 이득 {gain.mean():+.4f} ± {gain.std():.4f}")
    with open(OUT / f"{name}_robust_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerows(summ)
    ex.shutdown(); log("완료")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="KCNH2"); ap.add_argument("--trials", type=int, default=40); ap.add_argument("--n_rs", type=int, default=10)
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--jobs", type=int, default=3); ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--rhos", type=float, nargs="*", default=[0.5, 1.0, 1.5])
    a = ap.parse_args(); run(a.name, a.trials, a.n_rs, a.reps, a.jobs, a.workers, a.rhos)
