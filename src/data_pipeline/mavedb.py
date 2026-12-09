"""MaveDB(다중변이효과분석, MAVE) 점수 CSV를 (position, wt, mut, label) 형식으로 변환.

ClinVar/gnomAD보다 훨씬 크고(수만 개), 임상 추론이 아니라 실제 세포에서 측정한
기능 점수(예: 세포 표면 트래피킹 %)를 쓴다는 점에서 라벨 신뢰도도 더 높다.
"""
from __future__ import annotations

import csv
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from data_pipeline.clinvar_parse import parse_missense  # noqa: E402

# 유전자별 (CSV 경로, normal 상한/하한, abnormal 상한) — 공식 scoreCalibrations 기준
# KCNH2: score는 "wild-type 대비 %". Normal=(58,153) 배타구간, Loss of function=score<58 (둘 다 배타)
MAVE_CONFIG = {
    "KCNH2": {
        "csv": "KCNH2_dms_scores.csv",
        "score_col": "score",
        "normal_range": (58.0, 153.0),
        "abnormal_max": 58.0,
    },
}


HIGH_CONFIDENCE_EVIDENCE = {"pathogenic very strong", "pathogenic strong", "benign strong"}


def load_mave_variants(
    gene: str,
    raw_dir: str | pathlib.Path,
    seed: int = 0,
    max_per_class: int | None = None,
    high_confidence_only: bool = False,
):
    """(position, wt, mut, label) 목록. label: 1=abnormal(병원성 계열), 0=normal(양성 계열).

    max_per_class를 주면 클래스별로 무작위 하위표본 추출(계산량 제한용).
    high_confidence_only=True면 score 임계값 근처 애매한 변이("supporting"/"moderate"
    증거강도)를 빼고, MaveDB 자체 LLR 기반 "strong/very strong" 등급만 사용 —
    포화 돌연변이 특유의 회색지대(경계값 근처) 문제를 줄여 더 쉬운/깨끗한 라벨만 남긴다.
    """
    cfg = MAVE_CONFIG[gene]
    csv_path = pathlib.Path(raw_dir) / "mavedb" / cfg["csv"]

    pathogenic, benign = [], []
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hgvs_pro = row.get("hgvs_pro", "")
            if not hgvs_pro or hgvs_pro == "NA":
                continue
            parsed = parse_missense(hgvs_pro)
            if not parsed:
                continue
            wt, pos, mut = parsed

            score_str = row.get(cfg["score_col"], "")
            if not score_str or score_str in ("NA", ""):
                continue
            score = float(score_str)

            if high_confidence_only and row.get("LLR_evidence_strength", "") not in HIGH_CONFIDENCE_EVIDENCE:
                continue

            lo, hi = cfg["normal_range"]
            if lo < score < hi:
                benign.append((pos, wt, mut, 0))
            elif score < cfg["abnormal_max"]:
                pathogenic.append((pos, wt, mut, 1))
            # 그 외(gain-of-function 등 회색지대)는 제외

    rng = random.Random(seed)
    if max_per_class is not None:
        if len(pathogenic) > max_per_class:
            pathogenic = rng.sample(pathogenic, max_per_class)
        if len(benign) > max_per_class:
            benign = rng.sample(benign, max_per_class)

    return pathogenic + benign


if __name__ == "__main__":
    raw_dir = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw"
    variants = load_mave_variants("KCNH2", raw_dir)
    n_path = sum(1 for v in variants if v[3] == 1)
    n_benign = sum(1 for v in variants if v[3] == 0)
    print(f"KCNH2 MAVE: 전체 {len(variants)}개 (병원성계열 {n_path} / 양성계열 {n_benign})")
