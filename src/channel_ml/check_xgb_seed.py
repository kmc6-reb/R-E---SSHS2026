"""XGBoost random_state / n_jobs 동작 확인 (sklearn 내장 breast_cancer 데이터, 수십 초).

확인 항목
 A. subsample=colsample_bytree=1(무작위 끔): random_state를 바꿔도 예측이 같은가
 B. 무작위 켬(0.6/0.6): random_state 0~9에 따른 AUC 변동
 C. 같은 random_state 재실행 / 반복문 순서를 바꿔도 seed별 결과가 같은가
 D. random_state 미지정 == random_state=0 인가
 E. numpy RandomState 객체를 넘기면 반복마다 값이 달라지는가
 F. n_jobs=1 vs 4: 어떤 설정에서 결과가 달라지는가
사용법: python src/channel_ml/check_xgb_seed.py
"""
import numpy as np
import xgboost
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

X, y = load_breast_cancer(return_X_y=True)
folds = list(StratifiedKFold(4, shuffle=True, random_state=0).split(X, y))


def pooled(n_jobs=1, **kw):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.1, n_jobs=n_jobs, verbosity=0, **kw).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


auc = lambda p: roc_auc_score(y, p)  # noqa: E731
R = dict(subsample=0.6, colsample_bytree=0.6)
print("xgboost", xgboost.__version__, "| 데이터: breast_cancer", X.shape)
pa = [pooled(subsample=1.0, colsample_bytree=1.0, random_state=s) for s in range(4)]
print("A. 무작위 끔, random_state 0~3 예측 모두 동일?", all(np.array_equal(pa[0], q) for q in pa[1:]))
pb = {s: pooled(random_state=s, **R) for s in range(10)}
au = [auc(pb[s]) for s in range(10)]
print("B. 무작위 켬(0.6/0.6) random_state 0~9 AUC:", [round(a, 4) for a in au])
print(f"   평균 {np.mean(au):.4f}  SD {np.std(au):.4f}  범위 {min(au):.4f}~{max(au):.4f}")
print("C1. random_state=3 재실행 동일?", np.array_equal(pooled(random_state=3, **R), pb[3]))
order = [7, 2, 5, 3, 0]
res = {s: pooled(random_state=s, **R) for s in order}
print("C2. 순서를 바꿔 반복문으로 돌려도 seed별 결과 동일?", all(np.array_equal(res[s], pb[s]) for s in order))
pn = pooled(**R)
print("D. 미지정 == random_state=0 ?", np.array_equal(pn, pb[0]), "| 재실행도 동일?", np.array_equal(pn, pooled(**R)))
rs = np.random.RandomState(0); e = []
for _ in range(4):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.1, n_jobs=1, verbosity=0, random_state=rs, **R).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    e.append(round(auc(p), 4))
print("E. RandomState 객체를 계속 넘기면 반복별 AUC:", e)
for name, kw in [("무작위 끔(1.0/1.0)", dict(subsample=1.0, colsample_bytree=1.0)), ("subsample만 0.6", dict(subsample=0.6, colsample_bytree=1.0)),
                 ("colsample만 0.6", dict(subsample=1.0, colsample_bytree=0.6)), ("둘 다 0.6", R)]:
    p1, p4 = pooled(1, random_state=0, **kw), pooled(4, random_state=0, **kw)
    print(f"F. {name:<18} n_jobs 1 vs 4 예측 동일? {np.array_equal(p1, p4)}  (AUC {auc(p1):.4f} vs {auc(p4):.4f})")
