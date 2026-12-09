"""진단: 섭동을 줬는데 'vanilla + 좌표' 모델의 AUC가 오르는 현상(RYR2)이 어디서 오는가.

모델(원본 구조에서만 학습, 고정 XGB 설정, random_state 0..N_RS-1 평균): vanilla / 좌표 / vanilla + 좌표.
평가 조건(test 변이의 특징만 섭동 구조에서 다시 계산, 이웃 재선택):
  - 섭동 크기: 아주 작은 값(0.05) → 연속성 확인
  - 섭동 대상: 둘 다 / 좌표 특징만 / vanilla 특징(무게중심 거리·이웃 수)만
  - 섭동 종류: GNM(고정 스케일), iid
출력: results/gnm_rise_diag/{데이터}_summary.csv, _log.txt
사용법: python src/channel_ml/gnm_rise_diag.py RYR2 [--reps 5] [--n_rs 10]
"""
import argparse
import csv
import pathlib
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(SRC / "experiments"))

HP = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
RADIUS = 18.0
MODELS = ["vanilla", "좌표", "vanilla + 좌표"]
# (라벨, 종류, rho0, 섭동 대상)
CONDS = [("작은 섭동 GNM 0.05", "GNM", 0.05, "both"), ("작은 섭동 iid 0.05", "iid", 0.05, "both"),
         ("GNM 1.2 둘 다", "GNM", 1.2, "both"), ("GNM 1.2 좌표만", "GNM", 1.2, "coords"), ("GNM 1.2 vanilla만", "GNM", 1.2, "van"),
         ("iid 0.5 둘 다", "iid", 0.5, "both"), ("iid 0.5 좌표만", "iid", 0.5, "coords"), ("iid 0.5 vanilla만", "iid", 0.5, "van")]


def run(name, reps, n_rs, jobs=11):
    from sklearn.metrics import roc_auc_score
    from xgboost import XGBClassifier
    from channel_ml import data as D
    from channel_ml.coord_feat import K_DEFAULT, coord_matrix, load_structure
    from channel_ml.ml_tpe import block_folds
    from tda.gnm import GNMModel, displacement_rmsd, sample_iid_fixed_scale
    import robustness_gnm as rg

    OUT = D.ROOT / "results" / "gnm_rise_diag"; OUT.mkdir(parents=True, exist_ok=True); lines = []

    def log(s=""):
        print(s, flush=True); lines.append(s)
    d = D.load(name); y, n = d.y, len(d.y)
    coords, aa, ci_of, _, _ = load_structure(name); N = len(coords)
    if name == "Kir2.1":
        g = GNMModel(coords, cutoff=7.5)
    else:
        ga = rg.GeneAssembly(name, rg.GENE_CONFIG[name]); g = ga.gnm
        assert np.allclose(ga.coords, coords)
    K = K_DEFAULT
    cen_idx = np.array([ci_of[int(p)] for p in d.pos])

    def vanilla_from(c):
        van = d.vanilla.copy()
        van[:, 0] = np.linalg.norm(c[cen_idx] - c.mean(0), axis=1)
        van[:, 1] = [int((np.linalg.norm(c - c[i], axis=1) <= RADIUS).sum()) for i in cen_idx]
        return van
    van0 = vanilla_from(coords)
    log(f"[정합성] 섭동 없이 다시 계산한 vanilla와 저장 값의 최대 차이: 거리 {np.abs(van0[:, 0] - d.vanilla[:, 0]).max():.2e}, 이웃 수 {np.abs(van0[:, 1] - d.vanilla[:, 1]).max():.0f}")
    crd0 = coord_matrix(d.pos, coords, ci_of, K)
    F0 = {"vanilla": d.vanilla, "좌표": crd0, "vanilla + 좌표": np.c_[d.vanilla, crd0]}
    folds = block_folds(d.groups, y, np.arange(n), 4, 0)
    models = {}
    for f, (tr, te) in enumerate(folds):
        pw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        for m in MODELS:
            for rs in range(n_rs):
                models[(f, m, rs)] = XGBClassifier(scale_pos_weight=pw, n_jobs=jobs, random_state=rs, verbosity=0, **HP).fit(F0[m][tr], y[tr])

    def evaluate(F):
        out = {}
        for m in MODELS:
            aucs = []
            for rs in range(n_rs):
                oof = np.zeros(n)
                for f, (tr, te) in enumerate(folds):
                    oof[te] = models[(f, m, rs)].predict_proba(F[m][te])[:, 1]
                aucs.append(roc_auc_score(y, oof))
            out[m] = float(np.mean(aucs))
        return out
    clean = evaluate(F0)
    log(f"# {name}: n={n}, N={N}, reps={reps}, random_state 0..{n_rs - 1}, 고정 XGB 설정, 이웃 재선택\n[섭동 없음] " + ", ".join(f"{m} {clean[m]:.4f}" for m in MODELS))

    rows = []; t0 = time.time()
    for ci, (label, kind, rho0, which) in enumerate(CONDS):
        res_list = []
        for rep in range(reps):
            seed = 1000 * (ci + 7) + rep
            delta = g.sample_fixed_scale(rho0, seed=seed) if kind == "GNM" else sample_iid_fixed_scale(N, rho0, seed=seed)
            cp = coords + delta
            van = vanilla_from(cp) if which in ("both", "van") else d.vanilla
            crd = coord_matrix(d.pos, cp, ci_of, K) if which in ("both", "coords") else crd0
            r = evaluate({"vanilla": van, "좌표": crd, "vanilla + 좌표": np.c_[van, crd]})
            res_list.append(r)
            for m in MODELS:
                rows.append(dict(label=label, kind=kind, rho0=rho0, which=which, rep=rep, model=m, auc=r[m], delta=r[m] - clean[m], rmsd=displacement_rmsd(delta)))
        cells = "  ".join(f"{m} {np.mean([r[m] for r in res_list]) - clean[m]:+.4f}±{np.std([r[m] for r in res_list]):.4f}" for m in MODELS)
        log(f"  {label:<20} | ΔAUC(섭동−기준) {cells}  [{time.time() - t0:.0f}s]")
    with open(OUT / f"{name}_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT / f"{name}_log.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--n_rs", type=int, default=10)
    a = ap.parse_args(); run(a.name, a.reps, a.n_rs)
