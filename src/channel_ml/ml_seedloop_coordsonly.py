"""coords(= 국소 좌표만, vanilla 없음) 대 coords + PL, ml_seedloop.py와 같은 방식(분할 고정, fold·특징별 TPE, XGBoost random_state 0..9 반복).

 - coords          = 국소 좌표 3K개(K=37, 111개; coord_feat.py)만. vanilla 특징은 쓰지 않는다. XGBoost 하이퍼파라미터만 TPE로 튜닝.
 - coords + PL     = coords + PL 격자 특징. 격자(층 수·간격·차원별 구간)와 하이퍼파라미터를 TPE로 튜닝(ml_tpe.py와 같은 탐색 공간).
 - 분할·TPE 설정은 ml_seedloop.py와 같다: 바깥 4-fold = block_folds(seed 0), 안쪽 3-fold x 2, TPE 40회(앞 10회 무작위), 튜닝 목적함수는 random_state 0.
 - 보고: random_state 0..9마다 4 fold의 out-of-fold 예측을 모은 pooled AUC의 평균 ± SD(ddof=0), 위치 블록 부트스트랩 95% CI(300회), PR-AUC.
출력: results/ml_seedloop_coordsonly/{데이터}.csv, _log.txt, _best_params.json, _oof.npz
사용법: python src/channel_ml/ml_seedloop_coordsonly.py --datasets KCNH2 [--trials 40] [--n_rs 10] [--jobs 3] [--k 37]
"""
import argparse
import csv
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import optuna
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from channel_ml import data as D  # noqa: E402
from channel_ml.coord_feat import coord_matrix, load_structure  # noqa: E402
from channel_ml.ml_tpe import INNER_REPS, N_BOOT, N_STARTUP, Replay, block_folds, fit_score, suggest_grid, suggest_model  # noqa: E402
from channel_ml.pl import Bank  # noqa: E402

OUT = D.ROOT / "results" / "ml_seedloop_coordsonly"
SPLIT_SEED = 0
MODELS = ["coords", "coords + PL"]


def fit_rs(hp, Xtr, ytr, Xte, rs):
    pw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    return XGBClassifier(scale_pos_weight=pw, n_jobs=1, random_state=rs, verbosity=0, **hp).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def jsonable(g):
    return None if g is None else {k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items()}


def run(name, n_trials, n_rs, jobs, K):
    d = D.load(name); y, groups = d.y, d.groups
    coords, aa, ci_of, _, _ = load_structure(name)
    C = coord_matrix(d.pos, coords, ci_of, K); base = C
    bank = Bank(d.diagrams); allidx = np.arange(len(y)); log = []

    def say(s=""):
        print(s, flush=True); log.append(s)
    say(f"# {name}: n={len(y)} (라벨1 {int(y.sum())}, {y.mean() * 100:.1f}%), 블록 {len(np.unique(groups))}개; coords = 좌표 {3 * K} (K={K}, 좌표 결측 {np.isnan(C).mean() * 100:.1f}%); "
        f"분할 고정(바깥 4-fold, 시드 {SPLIT_SEED}), TPE {n_trials}회/특징, random_state 0..{n_rs - 1}")

    def feats(m, g):
        return base if m == "coords" else np.c_[bank.mat(g), base]
    folds = block_folds(groups, y, allidx, 4, SPLIT_SEED)
    best = {m: [] for m in MODELS}; params_json = []; t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        assert not set(groups[tr]) & set(groups[te])
        inner = []
        for rr in range(INNER_REPS):
            inner += block_folds(groups, y, tr, 3, 1000 + 10 * SPLIT_SEED + f + 100 * rr)
        for m in MODELS:
            def objective(trial, m=m):
                g = suggest_grid(trial) if m != "coords" else None
                hp = suggest_model(trial); X = feats(m, g); v = []
                for a, b in inner:
                    if len(np.unique(y[b])) < 2 or len(np.unique(y[a])) < 2:
                        continue
                    v.append(roc_auc_score(y[b], fit_score(hp, X[a], y[a], X[b])))
                return float(np.mean(v)) if v else 0.5
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 * SPLIT_SEED + f, n_startup_trials=N_STARTUP))
            study.optimize(objective, n_trials=n_trials, n_jobs=jobs)
            bt = study.best_trial
            g = suggest_grid(Replay(bt.params)) if m != "coords" else None
            hp = suggest_model(Replay(bt.params))
            best[m].append((tr, te, g, hp, bt.value))
            params_json.append(dict(dataset=name, split_seed=SPLIT_SEED, fold=f, model=m, K=K, inner_score=bt.value, grid=jsonable(g), xgb=hp, n_train=int(len(tr)), n_test=int(len(te))))
        say(f"  fold {f} 튜닝 완료 ({time.time() - t0:.0f}s)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}_best_params.json").write_text(json.dumps(params_json, ensure_ascii=False, indent=1), encoding="utf-8")
    oof = {m: np.zeros((n_rs, len(y))) for m in MODELS}
    for rs in range(n_rs):
        for m in MODELS:
            for tr, te, g, hp, _ in best[m]:
                X = feats(m, g); oof[m][rs, te] = fit_rs(hp, X[tr], y[tr], X[te], rs)
    np.savez_compressed(OUT / f"{name}_oof.npz", y=y, pos=d.pos, **{m.replace(" ", "").replace("+", "_"): oof[m] for m in MODELS})
    auc = {m: np.array([roc_auc_score(y, oof[m][rs]) for rs in range(n_rs)]) for m in MODELS}
    pr = {m: np.array([average_precision_score(y, oof[m][rs]) for rs in range(n_rs)]) for m in MODELS}
    ug = np.unique(groups); gi = np.searchsorted(ug, groups); brng = np.random.default_rng(123); bo = {m: [] for m in MODELS}
    for _ in range(N_BOOT):
        cnt = brng.multinomial(len(ug), np.ones(len(ug)) / len(ug)); w = cnt[gi]
        for m in MODELS:
            bo[m].append(np.mean([roc_auc_score(y, oof[m][rs], sample_weight=w) for rs in range(n_rs)]))
    bo = {m: np.array(v) for m, v in bo.items()}
    rows = []
    say(f"\n=== pooled AUC: random_state 0..{n_rs - 1} 평균 ± SD (ddof=0) [블록 부트스트랩 95% CI] | PR-AUC | 선택 설정에 무작위가 켜진 fold 수 ===")
    for m in MODELS:
        lo, hi = np.percentile(bo[m], [2.5, 97.5])
        on = sum(1 for _, _, _, hp, _ in best[m] if hp["subsample"] < 1 or hp["colsample_bytree"] < 1)
        say(f"  {m:<16}{auc[m].mean():.4f} ± {auc[m].std():.4f} [{lo:.3f}, {hi:.3f}] (범위 {auc[m].min():.4f}~{auc[m].max():.4f}) | PR-AUC {pr[m].mean():.3f} ± {pr[m].std():.3f} | 무작위 켜짐 {on}/4")
        rows.append([name, m, auc[m].mean(), auc[m].std(), lo, hi, auc[m].min(), auc[m].max(), pr[m].mean(), pr[m].std(), len(y), int(y.sum()), n_rs])
    dd = auc["coords + PL"] - auc["coords"]; db = bo["coords + PL"] - bo["coords"]; lo, hi = np.percentile(db, [2.5, 97.5])
    say(f"\n  coords + PL − coords: {dd.mean():+.4f} ± {dd.std():.4f} [{lo:+.3f}, {hi:+.3f}] ({int((dd > 0).sum())}/{n_rs})")
    rows.append([name, "diff coords + PL - coords", dd.mean(), dd.std(), lo, hi, dd.min(), dd.max(), "", "", len(y), int(y.sum()), n_rs])
    say("\n=== 안쪽 TPE 점수 평균(튜닝 때 본 값) ===")
    for m in MODELS:
        say(f"  {m:<16}{np.mean([b[4] for b in best[m]]):.3f}")
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "model", "auc_mean_or_diff", "sd_over_random_state", "ci_low", "ci_high", "min", "max", "pr_auc_mean", "pr_auc_sd", "n", "n_label1", "n_random_states"])
        w.writerows(rows)
    (OUT / f"{name}_log.txt").write_text("\n".join(log), encoding="utf-8")
    say(f"\n저장: {OUT / (name + '.csv')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["KCNH2", "RYR2", "Kir2.1"]); ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--n_rs", type=int, default=10); ap.add_argument("--jobs", type=int, default=3); ap.add_argument("--k", type=int, default=37)
    a = ap.parse_args()
    for nm in a.datasets:
        run(nm, a.trials, a.n_rs, a.jobs, a.k)
