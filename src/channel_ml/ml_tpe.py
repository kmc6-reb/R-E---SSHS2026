"""vanilla / PL / vanilla + PL 세 가지 특징을 XGBoost로 학습하고, 셋 모두 Optuna TPE로 하이퍼파라미터를 튜닝해 성능을 비교한다.

대상: KCNQ1, KCNH2, SCN5A, RYR2, Kir2.1. 모델: XGBoost만.
 - vanilla  = 위상 없는 단순 구조 특징 5개(구 baseline B): 조립체 무게중심까지 거리, 반경 18 Å 이웃 수, 부피·소수성·전하 변화량.
 - PL       = persistence landscape 격자값. 튜닝이 격자(층 수 λ1~λ3, 간격 0.25/0.5/1 Å, H0/H1/H2 각각 사용 여부·구간)도 함께 고른다.
 - vanilla + PL = 둘을 이어붙인 특징.
검증(중첩 위치 블록 CV)
 - 바깥: 위치 블록(pos//20)을 시드마다 무작위로 섞어 4개 fold에 배정(각 fold에 두 클래스가 충분히 들어가도록 재시도) x N_SEED회. 바깥 test는 튜닝에 쓰지 않는다.
 - 안쪽: 바깥 train의 블록을 3개 fold로 무작위 배정 x INNER_REPS(2)회, 평균 AUC를 TPE 목적 함수로 사용.
 - 튜닝: 세 특징 모두 바깥 fold마다 TPE N_TRIALS(40)회(앞 10회는 무작위). XGBoost = n_estimators 50~600, max_depth 2~8, learning_rate 0.01~0.3(log),
   subsample 0.5~1, colsample_bytree 0.3~1, min_child_weight 1~20(log), reg_lambda 0.1~100(log), reg_alpha 1e-3~10(log), gamma 0~5.
 - 선택한 설정으로 바깥 train 전체를 다시 학습해 바깥 test를 예측 -> 분할 시드마다 out-of-fold 예측을 모아 pooled AUC. 보고 = 시드 평균 ± 시드 간 SD(ddof=0),
   위치 블록 부트스트랩 95% CI(300회). TPE는 좋은 설정을 효율적으로 찾는 확률적 탐색이며 전역 최적을 보장하지 않는다.
출력: results/ml/{데이터}.csv, results/ml/{데이터}_log.txt (--summary로 전체 표를 합쳐 본다)
사용법: python src/channel_ml/ml_tpe.py [--datasets Kir2.1 KCNH2 ...] [--seeds 3] [--trials 40] [--jobs 12]
        python src/channel_ml/ml_tpe.py --summary
"""
import argparse
import csv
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
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from channel_ml import data as D  # noqa: E402
from channel_ml.pl import Bank, DIMS, FINE  # noqa: E402

OUT = D.ROOT / "results" / "ml"
MODELS = ["vanilla", "PL", "vanilla + PL"]
INNER_REPS, N_BOOT, N_STARTUP = 2, 300, 10


# ------------------------------------------------------------------------------ 분할
def block_folds(groups, y, idx, k, seed):
    """idx 안의 위치 블록을 무작위로 섞어 k개 fold에 배정. 각 test fold에 소수 클래스가 최소 2개(가능하면 전체의 1/(2k) 이상) 들어가는 배정을 고른다."""
    ub = np.unique(groups[idx]); minority = min((y[idx] == 1).sum(), (y[idx] == 0).sum())
    need = max(2, min(minority // (2 * k), 30))
    best, best_score = None, -1
    for attempt in range(300):
        rng = np.random.default_rng(seed * 100003 + attempt)
        order = rng.permutation(ub); fo = {b: i % k for i, b in enumerate(order)}
        fid = np.array([fo[b] for b in groups[idx]])
        folds = [(idx[fid != j], idx[fid == j]) for j in range(k)]
        score = min(min((y[te] == 1).sum(), (y[te] == 0).sum()) for _, te in folds)
        if score > best_score:
            best, best_score = folds, score
        if score >= need:
            break
    return best


# ------------------------------------------------------------------------------ 탐색 공간
def suggest_grid(trial):
    layers = trial.suggest_int("layers", 1, 3); step = trial.suggest_categorical("step", [0.25, 0.5, 1.0])
    use = [trial.suggest_categorical(f"use_h{d}", [True, False]) for d in range(3)]
    if not any(use):
        use[1] = True
    lo = [trial.suggest_categorical("h0_lo", [-4.0, -3.0, -2.0, -1.0, 0.0]), trial.suggest_categorical("h1_lo", [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0]),
          trial.suggest_categorical("h2_lo", [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])]
    w = [trial.suggest_categorical("h0_w", [1.0, 2.0, 3.0, 4.0, 5.0]), trial.suggest_categorical("h1_w", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
         trial.suggest_categorical("h2_w", [1.0, 2.0, 3.0, 4.0, 5.0])]
    g = dict(layers=layers, step=step)
    for d, key in enumerate(DIMS):
        g[key] = (lo[d], min(lo[d] + w[d], FINE[key][1])) if use[d] else None
    return g


def suggest_model(trial):
    return dict(n_estimators=trial.suggest_int("n_estimators", 50, 600), max_depth=trial.suggest_int("max_depth", 2, 8),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True), subsample=trial.suggest_float("subsample", 0.5, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0), min_child_weight=trial.suggest_float("min_child_weight", 1, 20, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 0.1, 100, log=True), reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                gamma=trial.suggest_float("gamma", 0.0, 5.0))


class Replay:
    """best_trial.params로 suggest_* 호출을 재생해 선택된 격자·모델 설정을 복원한다."""
    def __init__(self, p): self.p = p
    def suggest_int(self, n, lo, hi, **k): return self.p[n]
    def suggest_float(self, n, lo, hi, **k): return self.p[n]
    def suggest_categorical(self, n, c): return self.p[n]


def fit_score(hp, Xtr, ytr, Xte):
    pw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))     # 다수 클래스 가중치를 낮춰 균형을 맞춤
    return XGBClassifier(scale_pos_weight=pw, n_jobs=1, random_state=0, verbosity=0, **hp).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


# ------------------------------------------------------------------------------ 한 데이터셋
def run(name, n_seed, n_trials, jobs):
    d = D.load(name); y, groups, B = d.y, d.groups, d.vanilla
    bank = Bank(d.diagrams); allidx = np.arange(len(y)); log = []

    def say(s=""):
        print(s, flush=True); log.append(s)
    say(f"# {name}: n={len(y)} (양성 라벨 {int(y.sum())}, {y.mean() * 100:.1f}%), 위치 {len(np.unique(d.pos))}개, 블록 {len(np.unique(groups))}개; "
        f"TPE {n_trials}회/특징, 안쪽 3-fold x {INNER_REPS}회, 바깥 4-fold x {n_seed}회")

    def feats(m, g):
        return B if m == "vanilla" else (bank.mat(g) if m == "PL" else np.c_[bank.mat(g), B])
    oof = {m: [dict(idx=[], score=[]) for _ in range(n_seed)] for m in MODELS}; best_log = []; t0 = time.time()
    for r in range(n_seed):
        for f, (tr, te) in enumerate(block_folds(groups, y, allidx, 4, r)):
            assert not set(groups[tr]) & set(groups[te])
            inner = []
            for rr in range(INNER_REPS):
                inner += block_folds(groups, y, tr, 3, 1000 + 10 * r + f + 100 * rr)
            for m in MODELS:
                def objective(trial, m=m):
                    g = suggest_grid(trial) if m != "vanilla" else None
                    hp = suggest_model(trial); X = feats(m, g); v = []
                    for a, b in inner:
                        if len(np.unique(y[b])) < 2 or len(np.unique(y[a])) < 2:
                            continue
                        v.append(roc_auc_score(y[b], fit_score(hp, X[a], y[a], X[b])))
                    return float(np.mean(v)) if v else 0.5
                study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 * r + f, n_startup_trials=N_STARTUP))
                study.optimize(objective, n_trials=n_trials, n_jobs=jobs)
                bt = study.best_trial
                g = suggest_grid(Replay(bt.params)) if m != "vanilla" else None
                hp = suggest_model(Replay(bt.params))
                q = oof[m][r]; q["idx"].append(te); q["score"].append(fit_score(hp, feats(m, g)[tr], y[tr], feats(m, g)[te]))
                best_log.append((m, bt.value, g, hp))
            say(f"  분할 시드 {r} fold {f} 완료 ({time.time() - t0:.0f}s)")
    for m in MODELS:
        for r in range(n_seed):
            oof[m][r] = {k: np.concatenate(v) for k, v in oof[m][r].items()}

    def pooled(q): return roc_auc_score(y[q["idx"]], q["score"])
    ug = np.unique(groups); gi = np.searchsorted(ug, groups); brng = np.random.default_rng(123); bo = {m: [] for m in MODELS}
    for _ in range(N_BOOT):
        cnt = brng.multinomial(len(ug), np.ones(len(ug)) / len(ug))
        for m in MODELS:
            bo[m].append(np.mean([roc_auc_score(y[q["idx"]], q["score"], sample_weight=cnt[gi[q["idx"]]]) for q in oof[m]]))
    bo = {m: np.array(v) for m, v in bo.items()}
    rows = []
    say("\n=== pooled AUC (분할 시드 평균 ± 시드 간 SD) [블록 부트스트랩 95% CI] | PR-AUC | 안쪽 TPE 점수(낙관 편향 = 안쪽 − 바깥) ===")
    for m in MODELS:
        pa = np.array([pooled(q) for q in oof[m]]); lo, hi = np.percentile(bo[m], [2.5, 97.5])
        pr = float(np.mean([average_precision_score(y[q["idx"]], q["score"]) for q in oof[m]]))
        inn = float(np.mean([b[1] for b in best_log if b[0] == m]))
        say(f"  {m:<14}{pa.mean():.3f} ± {pa.std():.3f} [{lo:.2f}, {hi:.2f}] | PR-AUC {pr:.3f} (기준 {y.mean():.2f}) | 안쪽 {inn:.3f} (차이 {inn - pa.mean():+.3f})")
        rows.append([name, m, pa.mean(), pa.std(), lo, hi, pr, inn, len(y), int(y.sum())])
    say("\n=== 모델 간 차이 (pooled AUC, 반복 평균 [블록 부트스트랩 95% CI]; 양수 시드 수) ===")
    for a_, b_ in (("vanilla + PL", "vanilla"), ("PL", "vanilla"), ("vanilla + PL", "PL")):
        dr = np.array([pooled(oof[a_][r]) - pooled(oof[b_][r]) for r in range(n_seed)]); db = bo[a_] - bo[b_]
        lo, hi = np.percentile(db, [2.5, 97.5])
        say(f"  {a_} − {b_}: {dr.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] ({int((dr > 0).sum())}/{n_seed})")
        rows.append([name, f"diff {a_} - {b_}", dr.mean(), dr.std(), lo, hi, "", "", len(y), int(y.sum())])
    say("\n=== TPE가 선택한 PL 격자 (바깥 fold 단위) ===")
    for m in ("PL", "vanilla + PL"):
        gs = [b[2] for b in best_log if b[0] == m]
        say(f"  {m:<14}층 수 {{1: {sum(g['layers'] == 1 for g in gs)}, 2: {sum(g['layers'] == 2 for g in gs)}, 3: {sum(g['layers'] == 3 for g in gs)}}} | "
            f"간격 {{0.25: {sum(g['step'] == 0.25 for g in gs)}, 0.5: {sum(g['step'] == 0.5 for g in gs)}, 1.0: {sum(g['step'] == 1.0 for g in gs)}}} | "
            + ", ".join(f"H{k} 사용 {sum(g[f'h{k}'] is not None for g in gs)}/{len(gs)}" for k in range(3)))
    say("\n=== 선택된 XGBoost 하이퍼파라미터 (바깥 fold 중앙값 [최소~최대]) ===")
    for m in MODELS:
        hs = [b[3] for b in best_log if b[0] == m]
        say(f"  {m:<14}" + ", ".join(f"{k} {np.median([h[k] for h in hs]):.3g} [{min(h[k] for h in hs):.3g}~{max(h[k] for h in hs):.3g}]"
                                    for k in ("n_estimators", "max_depth", "learning_rate", "min_child_weight", "reg_lambda")))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["dataset", "model", "pooled_auc_or_diff", "sd", "ci_low", "ci_high", "pr_auc", "inner_score", "n", "n_label1"]); w.writerows(rows)
    (OUT / f"{name}_log.txt").write_text("\n".join(log), encoding="utf-8")
    say(f"\n저장: {OUT / (name + '.csv')}")


def summary():
    import pandas as pd
    fs = [OUT / f"{n}.csv" for n in D.DATASETS if (OUT / f"{n}.csv").exists()]
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    pd.set_option("display.width", 200)
    for n in df.dataset.unique():
        s = df[df.dataset == n]
        print(f"\n[{n}] n={int(s.n.iloc[0])}, 라벨1 {int(s.n_label1.iloc[0])}")
        for _, r in s.iterrows():
            tag = f"{r.pooled_auc_or_diff:+.3f}" if r.model.startswith("diff") else f"{r.pooled_auc_or_diff:.3f}"
            print(f"  {r.model:<28}{tag}  [{r.ci_low:.3f}, {r.ci_high:.3f}]")
    df.to_csv(OUT / "summary_all.csv", index=False)
    print("\n저장:", OUT / "summary_all.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(D.DATASETS)); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--trials", type=int, default=40); ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    else:
        for nm in a.datasets:
            run(nm, a.seeds, a.trials, a.jobs)
