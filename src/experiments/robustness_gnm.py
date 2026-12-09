"""GNM(열적 유동) 기반 구조 섭동에 대한 PH/baseline B의 robustness 1차 평가.

설계(docs/gnm/GNM_TDA_연구_파이프라인_2_Calpha_only_260828_171121.pdf의 Section 13을 우리 변이-병원성 분류
과제에 맞게 적용 — Bahar et al. 1997 GNM):
  1. 원본(섭동 없는) 데이터로 학습(train fold)
  2. held-out test fold를 원본 구조 그대로도 평가(RMSD=0 baseline)
  3. 같은 test fold를 GNM-consistent 섭동 구조(RMSD 0.5/1.0/1.5A)에서 재계산해 평가
  4. 대조군: 상관없는 iid Gaussian noise(동일 RMSD)로도 동일하게 평가
  5. "TDA가 더 robust하다" = GNM/iid 섭동에서 PH의 성능 하락(ΔAUC)이 baseline B보다 작은가

유전자 one-hot 등 라벨-소스 지름길 특징은 쓰지 않는다(이전에 발견한 confound 문제).

주의(2026-11-05): 이 스크립트는 옛 특징(PH 요약통계, 섭동 구조에서 18 Å 이웃 재선택, 표본마다 RMSD 정확 재조정)을 쓰는
기록용이다. docs/gnm/ 의 PL 안정성 증명이 보장하는 설정(원본 이웃 고정, 고정 스케일 가우시안)과 다르다.
PL 강건성은 src/channel_ml/gnm_pl_stability.py 로 측정한다.

개선판(2차): 1차 실행이 진행 상황을 전혀 안 보여주는 채로 3시간 넘게 걸려 원인을 재계산해보니
replicate 2회 x rmsd 3단계 x (GNM/iid) x 유전자 4개마다 test fold 전체를 매번 재계산하는
구조라 총 PH 계산이 약 69,000회에 달했음. 아래로 개선:
  - print(flush=True)로 실시간 진행 상황 출력
  - 변이별 PH 계산을 ThreadPoolExecutor로 병렬화 (GUDHI C++ 코어가 GIL을 놓는 구간에서 실이득)
  - replicate 2회 -> 1회 (1차 평가 목적엔 충분)
  - 섭동 평가용 test fold를 유전자당 최대 TEST_SUBSAMPLE_CAP개로 "한 번만" 고정 서브샘플링
    (모든 조건에서 동일 변이 집합을 써서 공정한 paired 비교 + 연산량 절감)
"""
from __future__ import annotations

import concurrent.futures
import os
import pathlib
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from data_pipeline.variant_dataset import load_labeled_variants  # noqa: E402
from tda.assembly import load_assembly  # noqa: E402
from tda.gnm import GNMModel, sample_iid_gaussian_perturbation  # noqa: E402
from tda.persistence import compute_persistence, summary_stats  # noqa: E402
from tda.residue_properties import residue_radius, volume_change, hydrophobicity_change, charge_change  # noqa: E402

RAW_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw"
RADIUS = 18.0
STAT_KEYS = ["count", "max_persistence", "mean_persistence", "total_persistence", "entropy"]
N_WORKERS = min(8, os.cpu_count() or 4)
TEST_SUBSAMPLE_CAP = 600
PROGRESS_EVERY = 500

GENE_CONFIG = {
    "KCNQ1": {"mode": "assembly", "pdb": "6UZZ", "ref_chain": "A", "explicit_chains": ("A", "C", "E", "G"), "n_modes": None},
    "KCNH2": {"mode": "assembly", "pdb": "5VA2", "ref_chain": "A", "explicit_chains": None, "n_modes": None},
    "SCN5A": {"mode": "monomer", "pdb": "AF-Q14524", "chain": "A", "n_modes": None},
    "RYR2": {"mode": "assembly", "pdb": "7U9R", "ext": "cif", "ref_chain": "A", "explicit_chains": ("A", "B", "C", "D"), "n_modes": 300},
}


def _stats_vector(diagrams: dict) -> np.ndarray:
    vec = []
    for dim in (0, 1, 2):
        s = summary_stats(diagrams[dim])
        vec.extend(s[k] for k in STAT_KEYS)
    return np.array(vec, dtype=np.float64)


def _compute_one_variant(args):
    pos, wt, mut, label, coords, centroid, aa1s, center_idx = args
    center_coord = coords[center_idx]
    dists = np.linalg.norm(coords - center_coord, axis=1)
    mask = dists <= RADIUS
    if mask.sum() < 4:
        return None
    weights = np.array(
        [residue_radius(mut if i == center_idx else aa) ** 2 for i, aa in zip(np.where(mask)[0], aa1s[mask])]
    )
    points = coords[mask]
    try:
        diagrams = compute_persistence(points, max_dim=2, weights=weights)
    except Exception:  # noqa: BLE001
        return None
    ph_vec = np.concatenate(
        [_stats_vector(diagrams), [volume_change(wt, mut), hydrophobicity_change(wt, mut), charge_change(wt, mut), mask.sum()]]
    )
    n_neighbors = int(mask.sum() - 1)
    b_vec = np.array(
        [np.linalg.norm(center_coord - centroid), n_neighbors, volume_change(wt, mut), hydrophobicity_change(wt, mut), charge_change(wt, mut)]
    )
    return ph_vec, b_vec, label


class GeneAssembly:
    """유전자 하나의 조립체 좌표/라벨/변이 인덱스와 GNM 모델을 한 번만 준비해 재사용."""

    def __init__(self, gene: str, cfg: dict):
        self.gene = gene
        pdb_path = RAW_DIR / f"{cfg['pdb']}.{cfg.get('ext', 'pdb')}"
        if cfg["mode"] == "assembly":
            explicit = list(cfg["explicit_chains"]) if cfg["explicit_chains"] else None
            assembly = load_assembly(pdb_path, cfg["ref_chain"], explicit)
            self.center_copy = cfg["ref_chain"] if explicit else f"{cfg['ref_chain']}0"
        else:
            assembly = load_assembly(pdb_path, cfg["chain"], [cfg["chain"]])
            self.center_copy = cfg["chain"]
        self.copy_ids = np.array([a[0] for a in assembly])
        self.resnums = np.array([a[1] for a in assembly])
        self.aa1s = np.array([a[2] for a in assembly])
        self.coords = np.stack([a[3] for a in assembly])
        self.center_index = {
            resnum: i for i, (c, resnum) in enumerate(zip(self.copy_ids, self.resnums)) if c == self.center_copy
        }
        print(f"  [{gene}] 조립체 원자 수={len(self.coords)}, GNM 고유분해 중...", flush=True)
        self.gnm = GNMModel(self.coords, cutoff=7.5, n_modes=cfg.get("n_modes"))
        print(f"  [{gene}] 완료 (0-모드={self.gnm.n_zero}, 사용 모드 수={len(self.gnm.eigenvalues)})", flush=True)

    def features_for_variants(self, variants, coords: np.ndarray, progress_label: str = ""):
        """coords(원본 또는 섭동된 좌표)로 variants=[(pos,wt,mut,label),...]의 PH/B 특징 계산.
        ThreadPoolExecutor로 변이별 계산을 병렬화."""
        centroid = coords.mean(axis=0)
        tasks = []
        for pos, wt, mut, lb in variants:
            idx = self.center_index.get(pos)
            if idx is None or self.aa1s[idx] != wt:
                continue
            tasks.append((pos, wt, mut, lb, coords, centroid, self.aa1s, idx))

        ph_feats, b_feats, labels = [], [], []
        done = 0
        total = len(tasks)
        with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            for result in ex.map(_compute_one_variant, tasks):
                done += 1
                if progress_label and done % PROGRESS_EVERY == 0:
                    print(f"    [{self.gene}/{progress_label}] {done}/{total} 처리...", flush=True)
                if result is None:
                    continue
                ph_vec, b_vec, lb = result
                ph_feats.append(ph_vec); b_feats.append(b_vec); labels.append(lb)
        if not ph_feats:
            return None, None, None
        return np.stack(ph_feats), np.stack(b_feats), np.array(labels)


def build_all_genes():
    genes = {}
    for gene, cfg in GENE_CONFIG.items():
        genes[gene] = GeneAssembly(gene, cfg)
    return genes


if __name__ == "__main__":
    print(f"(병렬 워커 수: {N_WORKERS})", flush=True)
    print("=== 유전자별 조립체 + GNM 준비 ===", flush=True)
    genes = build_all_genes()

    print("\n=== 원본(RMSD=0) 특징으로 train/test 분리 및 학습 ===", flush=True)
    all_ph, all_b, all_y = [], [], []
    variant_lists = {}
    for gene, ga in genes.items():
        variants = load_labeled_variants(gene)
        variant_lists[gene] = variants
        print(f"  [{gene}] 원본 특징 계산 중 (변이 {len(variants)}개)...", flush=True)
        ph, b, y = ga.features_for_variants(variants, ga.coords, progress_label="baseline")
        if ph is None:
            continue
        all_ph.append(ph); all_b.append(b); all_y.append(y)
    X_ph = np.concatenate(all_ph); X_b = np.concatenate(all_b); y = np.concatenate(all_y)

    all_variants_flat = []  # (gene, pos, wt, mut, label), X_ph/X_b/y와 행 순서가 정확히 일치
    for gene, ga in genes.items():
        for pos, wt, mut, label in variant_lists[gene]:
            idx = ga.center_index.get(pos)
            if idx is None or ga.aa1s[idx] != wt:
                continue
            dists = np.linalg.norm(ga.coords - ga.coords[idx], axis=1)
            if (dists <= RADIUS).sum() < 4:
                continue
            all_variants_flat.append((gene, pos, wt, mut, label))
    genes_arr = np.array([v[0] for v in all_variants_flat])
    pos_arr = np.array([v[1] for v in all_variants_flat])
    assert len(genes_arr) == len(y), f"{len(genes_arr)} vs {len(y)}"
    group_keys = np.array([f"{g}_{p // 20}" for g, p in zip(genes_arr, pos_arr)])

    cv = GroupKFold(n_splits=5)
    splits = list(cv.split(X_ph, y, group_keys))
    train_idx, test_idx = splits[0]
    print(f"train n={len(train_idx)}, test n={len(test_idx)}", flush=True)

    X_combo = np.concatenate([X_ph, X_b], axis=1)
    models = {}
    for name, X in [("PH", X_ph), ("B", X_b), ("PH+B", X_combo)]:
        clf = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0, n_jobs=1)
        clf.fit(X[train_idx], y[train_idx])
        base_auc = roc_auc_score(y[test_idx], clf.predict_proba(X[test_idx])[:, 1])
        models[name] = clf
        print(f"  [{name}] RMSD=0(원본) test AUC={base_auc:.3f}", flush=True)

    print("\n=== GNM 섭동 vs iid Gaussian 대조군 ===", flush=True)
    # position만으로 재매칭하면 한 위치에 변이가 여러 개(MAVE 포화돌연변이 등)인 유전자에서
    # 엉뚱하게 부풀려지는 버그가 있었음 -> (gene,pos,wt,mut,label) 전체 식별자를 그대로 들고 감
    test_variants = [all_variants_flat[i] for i in test_idx]

    # 유전자별로 test fold를 최대 TEST_SUBSAMPLE_CAP개로 "한 번만" 고정 서브샘플링
    # (모든 rmsd/replicate/섭동종류 조건에서 동일 변이 집합 사용 -> 공정한 paired 비교 + 연산량 절감)
    rng_sub = np.random.default_rng(42)
    by_gene: dict[str, list[tuple]] = {}
    for gene, pos, wt, mut, label in test_variants:
        by_gene.setdefault(gene, []).append((pos, wt, mut, label))
    test_variants_by_gene: dict[str, list[tuple]] = {}
    for g, vs in by_gene.items():
        if len(vs) > TEST_SUBSAMPLE_CAP:
            sampled = rng_sub.choice(len(vs), size=TEST_SUBSAMPLE_CAP, replace=False)
            vs = [vs[i] for i in sampled]
            print(f"  [{g}] test fold {len(by_gene[g])}개 -> {TEST_SUBSAMPLE_CAP}개로 서브샘플링", flush=True)
        test_variants_by_gene[g] = vs

    print("\n=== 매칭된 서브샘플 기준선(RMSD=0, GNM/iid와 동일 n) 재계산 ===", flush=True)
    per_gene_matched_feats = {}
    for gene, ga in genes.items():
        gene_test_variants = test_variants_by_gene.get(gene, [])
        if not gene_test_variants:
            continue
        ph_m, b_m, y_m = ga.features_for_variants(gene_test_variants, ga.coords)
        per_gene_matched_feats[gene] = (ph_m, b_m, y_m)
    _ph_all = np.concatenate([v[0] for v in per_gene_matched_feats.values() if v[0] is not None])
    _b_all = np.concatenate([v[1] for v in per_gene_matched_feats.values() if v[1] is not None])
    _y_all = np.concatenate([v[2] for v in per_gene_matched_feats.values() if v[2] is not None])
    _combo_all = np.concatenate([_ph_all, _b_all], axis=1)
    matched_baseline_auc = {}
    matched_baseline_n = len(_y_all)
    for name, X in [("PH", _ph_all), ("B", _b_all), ("PH+B", _combo_all)]:
        proba = models[name].predict_proba(X)[:, 1]
        auc = roc_auc_score(_y_all, proba)
        matched_baseline_auc[name] = auc
        print(f"  [매칭 RMSD=0] {name}: AUC={auc:.3f} (n={matched_baseline_n})", flush=True)

    rmsd_levels = [0.5, 1.0, 1.5]
    n_replicates = 3  # 병렬화+서브샘플링으로 빨라진 만큼 늘려서 분산(표준편차)까지 확인

    results = {name: {rmsd: [] for rmsd in rmsd_levels} for name in models}
    results_iid = {name: {rmsd: [] for rmsd in rmsd_levels} for name in models}

    for rmsd in rmsd_levels:
        for rep in range(n_replicates):
            seed = int(rmsd * 1000) + rep
            per_gene_gnm_feats = {}
            per_gene_iid_feats = {}
            for gene, ga in genes.items():
                gene_test_variants = test_variants_by_gene.get(gene, [])
                if not gene_test_variants:
                    continue
                delta_gnm = ga.gnm.sample(rmsd, seed=seed)
                coords_gnm = ga.coords + delta_gnm
                delta_iid = sample_iid_gaussian_perturbation(ga.coords, rmsd, seed=seed)
                coords_iid = ga.coords + delta_iid

                print(f"  [rmsd={rmsd} rep={rep} {gene}] GNM/iid 특징 재계산 중 (n={len(gene_test_variants)})...", flush=True)
                ph_g, b_g, y_g = ga.features_for_variants(gene_test_variants, coords_gnm)
                ph_i, b_i, y_i = ga.features_for_variants(gene_test_variants, coords_iid)
                per_gene_gnm_feats[gene] = (ph_g, b_g, y_g)
                per_gene_iid_feats[gene] = (ph_i, b_i, y_i)

            for tag, per_gene_feats, store in [("GNM", per_gene_gnm_feats, results), ("iid", per_gene_iid_feats, results_iid)]:
                ph_all = np.concatenate([v[0] for v in per_gene_feats.values() if v[0] is not None])
                b_all = np.concatenate([v[1] for v in per_gene_feats.values() if v[1] is not None])
                y_all = np.concatenate([v[2] for v in per_gene_feats.values() if v[2] is not None])
                combo_all = np.concatenate([ph_all, b_all], axis=1)
                for name, X in [("PH", ph_all), ("B", b_all), ("PH+B", combo_all)]:
                    proba = models[name].predict_proba(X)[:, 1]
                    auc = roc_auc_score(y_all, proba)
                    store[name][rmsd].append(auc)
                    print(f"    [{tag} rmsd={rmsd} rep={rep}] {name}: AUC={auc:.3f} (n={len(y_all)})", flush=True)

    print("\n\n=== Robustness 요약: AUC 평균±표준편차(RMSD별), GNM vs iid, 매칭 기준선 대비 하락폭 ===", flush=True)
    for name in models:
        base = matched_baseline_auc[name]
        print(f"\n-- {name} -- (매칭 기준선 RMSD=0: {base:.3f}, n={matched_baseline_n})", flush=True)
        for rmsd in rmsd_levels:
            gnm_vals, iid_vals = results[name][rmsd], results_iid[name][rmsd]
            gnm_mean, gnm_std = np.mean(gnm_vals), np.std(gnm_vals)
            iid_mean, iid_std = np.mean(iid_vals), np.std(iid_vals)
            print(
                f"  rmsd={rmsd}: GNM AUC={gnm_mean:.3f}±{gnm_std:.3f} (하락={base-gnm_mean:+.3f})  "
                f"iid AUC={iid_mean:.3f}±{iid_std:.3f} (하락={base-iid_mean:+.3f})  "
                f"차이 GNM-iid={gnm_mean-iid_mean:+.3f}",
                flush=True,
            )
