"""빠른 점검(시드 1개, 튜닝 없음): Kir2.1에서 수명이 가장 긴 H1 바 k개의 (birth, death) 좌표만 특징으로 넣으면 어떤가.

특징 구성 (변이 하나당):
 - top-k 좌표: H1 바를 수명(death - birth) 내림차순으로 정렬해 앞의 k개를 [b1, d1, b2, d2, ...]로 나열. 바가 k개보다 적으면 0으로 채운다.
 - top-k 좌표+수명: 위에 각 바의 수명을 더해 [b1, d1, d1-b1, ...].
 - H1 PL(비교용): H1 λ1~λ3를 t = -3..6, 간격 0.25에서 읽은 값(111개).
평가: ml_seedloop과 같은 바깥 4-fold 위치 블록 분할(block_folds, 시드 0), pooled AUC. XGBoost는 모든 특징 세트에 같은 고정 설정, random_state 0 한 번.
주의: TPE 튜닝한 본 실험(vanilla 0.722, PL 0.746, vanilla + PL 0.747)과는 설정이 달라 직접 비교하지 않는다. 이 스크립트 안의 행끼리만 비교한다.
사용법: python src/channel_ml/kir21_top2_quick.py      출력: results/kir21_top2/quick.csv
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from channel_ml import data as D  # noqa: E402
from channel_ml.ml_tpe import block_folds  # noqa: E402
from channel_ml.pl import landscape_layers  # noqa: E402

HP = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)


def topk(dg, k, with_pers):
    out = np.zeros((k, 3 if with_pers else 2))
    if len(dg):
        o = np.argsort(-(dg[:, 1] - dg[:, 0]))[:k]
        b, d = dg[o, 0], dg[o, 1]
        out[: len(o)] = np.c_[b, d, d - b] if with_pers else np.c_[b, d]
    return out.ravel()


def main():
    d = D.load("Kir2.1"); y = d.y; h1 = d.diagrams[1]
    t = np.arange(-3, 6.01, 0.25)
    F = {"vanilla": d.vanilla}
    for k in (1, 2, 3, 5, 10):
        F[f"top-{k} 좌표"] = np.array([topk(g, k, False) for g in h1])
    F["top-2 좌표+수명"] = np.array([topk(g, 2, True) for g in h1])
    F["H1 PL (λ1~λ3 격자)"] = np.array([landscape_layers(g, t, 3).ravel() for g in h1])
    for nm in ("top-2 좌표", "top-2 좌표+수명", "H1 PL (λ1~λ3 격자)"):
        F[f"vanilla + {nm}"] = np.c_[d.vanilla, F[nm]]
    folds = block_folds(d.groups, y, np.arange(len(y)), 4, 0)
    rows = []
    for nm, X in F.items():
        p = np.zeros(len(y))
        for tr, te in folds:
            pw = float((y[tr] == 0).sum() / (y[tr] == 1).sum())
            p[te] = XGBClassifier(scale_pos_weight=pw, n_jobs=4, random_state=0, verbosity=0, **HP).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        rows.append(dict(features=nm, n_features=X.shape[1], auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p)))
        print(f"{nm:<32} 특징 {X.shape[1]:>3}개  pooled AUC {rows[-1]['auc']:.4f}  PR-AUC {rows[-1]['pr_auc']:.4f}", flush=True)
    out = D.ROOT / "results" / "kir21_top2"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "quick.csv", index=False)


if __name__ == "__main__":
    main()
