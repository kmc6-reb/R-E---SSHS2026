"""빠른 점검(시드 1개, 튜닝 없음): 국소 Cα 좌표를 직접 특징으로 넣으면 PL과 비교해 어떤가 (비위상 국소 환경 대조군 B안).

좌표 특징 (변이 위치마다 한 번 계산, 같은 위치의 변이는 값이 같다):
 - 국소 좌표계: 원점 = 변이 잔기 Cα(x_i). 같은 사슬의 앞뒤 잔기 Cα(x_{i-1}, x_{i+1})로 축을 정한다.
     e1 = (x_{i+1} - x_{i-1}) 정규화,  e2 = ((x_{i-1} - x_i) + (x_{i+1} - x_i))에서 e1 성분을 뺀 뒤 정규화,  e3 = e1 x e2.
   앞뒤 잔기가 구조에 없으면 ±2, ±3 잔기로 대체하고, 그래도 없으면 그 위치의 좌표 특징은 결측(NaN)으로 둔다.
 - 조립체 전체에서 x_i에 가까운 순으로 K개 Cα(자기 자신 제외, 다른 서브유닛 포함)를 골라 국소 좌표 (x, y, z)를 거리 순으로 나열 -> 3K개.
   18 Å 밖의 점은 쓰지 않고, K개보다 적으면 NaN으로 채운다.
 - "좌표+반지름": 위에 각 점의 잔기 반지름(Å)을 더해 4K개.
비교 대상: vanilla(5개), H1 PL(λ1~λ3, t = -3..6, 간격 0.25, 111개), 전체 PL(H0·H1·H2, 333개).
평가: ml_seedloop과 같은 바깥 4-fold 위치 블록 분할(시드 0), pooled AUC. XGBoost 고정 설정, random_state 0 한 번.
주의: TPE 튜닝한 본 실험과는 설정이 달라 이 스크립트 안의 행끼리만 비교한다.
사용법: python src/channel_ml/coords_quick.py [KCNH2] [--k 40]      출력: results/coords_quick/{데이터}_k{K}.csv
"""
import argparse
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
from channel_ml.tda_example_plot import assembly  # noqa: E402
from tda.residue_properties import residue_radius  # noqa: E402

HP = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
RADIUS = 18.0


def local_frame(xyz, cidx, pos):
    for off in (1, 2, 3):
        if pos - off in cidx and pos + off in cidx:
            a, c, b = xyz[cidx[pos - off]], xyz[cidx[pos]], xyz[cidx[pos + off]]
            e1 = b - a; e1 /= np.linalg.norm(e1)
            v = (a - c) + (b - c); v -= (v @ e1) * e1
            if np.linalg.norm(v) < 1e-6:
                continue
            e2 = v / np.linalg.norm(v)
            return np.stack([e1, e2, np.cross(e1, e2)]), off
    return None, None


def coord_features(name, positions, K):
    xyz, aa, cidx = assembly(name)
    out = {}; n_fallback = n_missing = 0; npts = []
    for p in positions:
        ci = cidx[p]; d = np.linalg.norm(xyz - xyz[ci], axis=1)
        order = np.argsort(d); order = order[(order != ci) & (d[order] <= RADIUS)][:K]
        R, off = local_frame(xyz, cidx, p)
        f = np.full((K, 4), np.nan); npts.append(len(order))
        if R is None:
            n_missing += 1
        else:
            n_fallback += off > 1
            f[: len(order), :3] = (xyz[order] - xyz[ci]) @ R.T
            f[: len(order), 3] = [residue_radius(aa[j]) for j in order]
        out[p] = f
    print(f"위치 {len(positions)}개: 좌표계 대체(±2, ±3) {n_fallback}개, 좌표계 없음 {n_missing}개; 18 Å 안의 점이 K={K}개 미만인 위치 {int((np.array(npts) < K).sum())}개", flush=True)
    return out


def main(name, K):
    d = D.load(name); y = d.y; t = np.arange(-3, 6.01, 0.25)
    cf = coord_features(name, sorted(set(int(p) for p in d.pos)), K)
    C4 = np.array([cf[int(p)] for p in d.pos])
    F = {"vanilla": d.vanilla,
         f"좌표 (최근접 {K}개)": C4[:, :, :3].reshape(len(y), -1),
         f"좌표+반지름 (최근접 {K}개)": C4.reshape(len(y), -1),
         "H1 PL (λ1~λ3)": np.array([landscape_layers(g, t, 3).ravel() for g in d.diagrams[1]]),
         "전체 PL (H0·H1·H2, λ1~λ3)": np.array([np.concatenate([landscape_layers(d.diagrams[k][i], t, 3).ravel() for k in range(3)]) for i in range(len(y))])}
    co, pl = f"좌표 (최근접 {K}개)", "전체 PL (H0·H1·H2, λ1~λ3)"
    F[f"vanilla + 좌표"] = np.c_[d.vanilla, F[co]]
    F[f"vanilla + 전체 PL"] = np.c_[d.vanilla, F[pl]]
    F[f"좌표 + 전체 PL"] = np.c_[F[co], F[pl]]
    F[f"vanilla + 좌표 + 전체 PL"] = np.c_[d.vanilla, F[co], F[pl]]
    folds = block_folds(d.groups, y, np.arange(len(y)), 4, 0)
    rows = []
    print(f"# {name}: n={len(y)} (라벨1 {int(y.sum())}), 위치 {len(set(d.pos))}개, 블록 {len(set(d.groups))}개", flush=True)
    for nm, X in F.items():
        p = np.zeros(len(y))
        for tr, te in folds:
            pw = float((y[tr] == 0).sum() / (y[tr] == 1).sum())
            p[te] = XGBClassifier(scale_pos_weight=pw, n_jobs=6, random_state=0, verbosity=0, **HP).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        rows.append(dict(features=nm, n_features=X.shape[1], auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p)))
        print(f"{nm:<34} 특징 {X.shape[1]:>3}개  pooled AUC {rows[-1]['auc']:.4f}  PR-AUC {rows[-1]['pr_auc']:.4f}", flush=True)
    out = D.ROOT / "results" / "coords_quick"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"{name}_k{K}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name", nargs="?", default="KCNH2"); ap.add_argument("--k", type=int, default=40)
    a = ap.parse_args(); main(a.name, a.k)
