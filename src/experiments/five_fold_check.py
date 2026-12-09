"""PH/B/PH+B 5-fold 검증.

robustness_gnm.py는 GroupKFold 5개 중 fold 0 하나만 써서 "매칭 기준선에서는 B가
PH+B보다 낫다"는 결과가 나왔는데, 이게 fold를 어떻게 나누느냐에 따른 노이즈인지
아니면 진짜 안정적인 패턴인지 5-fold 전부 돌려서 확인한다.

동시에 계산한 honest 특징(X_ph, X_b, y, gene/pos/wt/mut, radius=18, 유전자 one-hot
없음)을 캐시로 저장해 이후 데이터 효율성/cross-gene 실험에서 재사용한다
(PH 재계산은 비용이 크므로 한 번만 계산).
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import robustness_gnm as rg  # noqa: E402  (같은 폴더의 GeneAssembly/GENE_CONFIG 재사용)

CACHE_PATH = pathlib.Path(__file__).resolve().parents[2] / "data" / "processed" / "honest_features_r18.npz"


def build_or_load_features():
    if CACHE_PATH.exists():
        print(f"캐시 로드: {CACHE_PATH}", flush=True)
        d = np.load(CACHE_PATH, allow_pickle=True)
        return d["X_ph"], d["X_b"], d["y"], d["gene"], d["pos"], d["wt"], d["mut"]

    print("=== 유전자별 조립체 + GNM 준비 (특징 캐시 없음, 새로 계산) ===", flush=True)
    genes = rg.build_all_genes()

    all_ph, all_b, all_y = [], [], []
    all_variants_flat = []
    for gene, ga in genes.items():
        variants = rg.load_labeled_variants(gene)
        print(f"  [{gene}] 특징 계산 중 (변이 {len(variants)}개)...", flush=True)
        ph, b, y = ga.features_for_variants(variants, ga.coords, progress_label="feat")
        if ph is None:
            continue
        all_ph.append(ph); all_b.append(b); all_y.append(y)
        for pos, wt, mut, label in variants:
            idx = ga.center_index.get(pos)
            if idx is None or ga.aa1s[idx] != wt:
                continue
            dists = np.linalg.norm(ga.coords - ga.coords[idx], axis=1)
            if (dists <= rg.RADIUS).sum() < 4:
                continue
            all_variants_flat.append((gene, pos, wt, mut))

    X_ph = np.concatenate(all_ph); X_b = np.concatenate(all_b); y = np.concatenate(all_y)
    gene_arr = np.array([v[0] for v in all_variants_flat])
    pos_arr = np.array([v[1] for v in all_variants_flat])
    wt_arr = np.array([v[2] for v in all_variants_flat])
    mut_arr = np.array([v[3] for v in all_variants_flat])
    assert len(gene_arr) == len(y), f"{len(gene_arr)} vs {len(y)}"

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_PATH, X_ph=X_ph, X_b=X_b, y=y, gene=gene_arr, pos=pos_arr, wt=wt_arr, mut=mut_arr)
    print(f"캐시 저장: {CACHE_PATH}", flush=True)
    return X_ph, X_b, y, gene_arr, pos_arr, wt_arr, mut_arr


if __name__ == "__main__":
    X_ph, X_b, y, gene_arr, pos_arr, wt_arr, mut_arr = build_or_load_features()
    X_combo = np.concatenate([X_ph, X_b], axis=1)
    group_keys = np.array([f"{g}_{int(p) // 20}" for g, p in zip(gene_arr, pos_arr)])

    cv = GroupKFold(n_splits=5)
    print(f"\n=== 5-fold 검증 (n={len(y)}) ===", flush=True)
    fold_aucs = {"PH": [], "B": [], "PH+B": []}
    for fold_i, (train_idx, test_idx) in enumerate(cv.split(X_ph, y, group_keys)):
        for name, X in [("PH", X_ph), ("B", X_b), ("PH+B", X_combo)]:
            clf = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0, n_jobs=1)
            clf.fit(X[train_idx], y[train_idx])
            auc = roc_auc_score(y[test_idx], clf.predict_proba(X[test_idx])[:, 1])
            fold_aucs[name].append(auc)
            print(f"  fold {fold_i}: {name} AUC={auc:.3f} (train={len(train_idx)}, test={len(test_idx)})", flush=True)

    print("\n=== 5-fold 요약 (평균±표준편차) ===", flush=True)
    for name in ["PH", "B", "PH+B"]:
        vals = fold_aucs[name]
        print(f"  {name}: {np.mean(vals):.3f} ± {np.std(vals):.3f}  (folds: {[f'{v:.3f}' for v in vals]})", flush=True)

    ph_b_wins = sum(1 for a, b in zip(fold_aucs["PH+B"], fold_aucs["B"]) if a > b)
    print(f"\nPH+B가 B를 이긴 fold 수: {ph_b_wins}/5", flush=True)
