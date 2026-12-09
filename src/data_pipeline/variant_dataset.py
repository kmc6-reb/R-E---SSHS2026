"""라벨링된 미스센스 변이 목록을 (ClinVar + gnomAD) 공통으로 불러오는 유틸.

build_variant_features.py(TDA 파이프라인)와 baseline 스크립트들이 정확히 동일한
변이 집합을 쓰도록 이 함수 하나로 통일한다.
"""
from __future__ import annotations

import csv
import pathlib

from data_pipeline.clinvar_parse import parse_missense, binary_label
from data_pipeline.transcript_mapping import get_position_correction
from data_pipeline.uniprot import GENE_UNIPROT, fetch_canonical_sequence
from data_pipeline.mavedb import load_mave_variants, MAVE_CONFIG

RAW_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw"

# MaveDB에 대규모(수만 개) 실측 기능검사 데이터가 있는 유전자는 ClinVar/gnomAD 대신
# 이걸 우선 사용 (임상 추론보다 신뢰도 높고 양이 압도적으로 많음). 계산량 제한을 위해
# 클래스별 상한을 둔다.
MAVE_MAX_PER_CLASS = {"KCNH2": None}


def load_labeled_variants(gene: str) -> list[tuple[int, str, str, int]]:
    """(position, wt_aa1, mut_aa1, label) 목록. label: 1=pathogenic(또는 기능이상), 0=benign(또는 정상).

    ClinVar/gnomAD는 유전자별 RefSeq 전사체 번호를 쓰는데, SCN5A처럼 UniProt canonical과
    1개 잔기 삽입/결실(isoform 차이)이 있는 경우 그 이후 모든 위치가 밀린다.
    `transcript_mapping`으로 두 소스 모두 UniProt 번호로 보정한다 (실측 결과 gnomAD도
    동일한 보정이 필요했음 — ClinVar만 보정하면 안 됨).
    """
    if gene in MAVE_CONFIG:
        return load_mave_variants(
            gene, RAW_DIR, max_per_class=MAVE_MAX_PER_CLASS.get(gene), high_confidence_only=True
        )

    csv_path = RAW_DIR / "clinvar" / f"{gene}_clinvar.csv"
    with csv_path.open(encoding="utf-8-sig") as f:
        clinvar_rows = [(r["title"], binary_label(r["clinical_significance"])) for r in csv.DictReader(f)]

    gnomad_path = RAW_DIR / "gnomad" / f"{gene}_gnomad_common_missense.csv"
    gnomad_rows = []
    if gnomad_path.exists():
        with gnomad_path.open(encoding="utf-8-sig") as f:
            gnomad_rows = [(r["title"], 0) for r in csv.DictReader(f)]

    uniprot_seq = fetch_canonical_sequence(GENE_UNIPROT[gene], RAW_DIR / "uniprot")
    correction = get_position_correction(gene, uniprot_seq, RAW_DIR / "refseq")

    seen: set[tuple[int, str]] = set()
    out = []
    for title, label in clinvar_rows + gnomad_rows:
        parsed = parse_missense(title)
        if not parsed or label is None:
            continue
        wt, pos, mut = parsed
        if correction is not None:
            pos = correction.get(pos, pos)
        if (pos, mut) in seen:
            continue
        seen.add((pos, mut))
        out.append((pos, wt, mut, label))
    return out
