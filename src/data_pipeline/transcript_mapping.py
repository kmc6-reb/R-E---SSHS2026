"""ClinVar가 쓰는 RefSeq 전사체 단백질 번호를 UniProt canonical 번호로 보정.

SCN5A는 UniProt(Q14524, 2016aa)와 ClinVar가 쓰는 NM_000335.5(단백질 NP_000326.2,
isoform b, 2015aa) 사이에 잔기 1077 부근에 1개 아미노산 삽입/결실(Q1077del류
polymorphism)이 있어, 그 이후 모든 위치가 1씩 밀린다. 정렬로 정확한 보정 매핑을 구한다.
"""
from __future__ import annotations

import pathlib

import requests
from Bio import Align

NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# 유전자별로 ClinVar가 참조하는 RefSeq 단백질 accession (title의 NM_...에 대응)
GENE_REFSEQ_PROTEIN = {
    "SCN5A": "NP_000326.2",  # NM_000335.5
}


def fetch_refseq_protein(accession: str) -> str:
    resp = requests.get(
        NCBI_EFETCH, params={"db": "protein", "id": accession, "rettype": "fasta", "retmode": "text"}, timeout=30
    )
    resp.raise_for_status()
    return "".join(line.strip() for line in resp.text.splitlines() if not line.startswith(">"))


def build_refseq_to_uniprot_map(refseq_seq: str, uniprot_seq: str) -> dict[int, int]:
    """RefSeq 1-indexed 위치 -> UniProt 1-indexed 위치. 정렬 컬럼에서 아미노산이
    정확히 일치하는 위치만 포함(불일치/gap 제외)."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.match_score = 2
    aligner.mismatch_score = -1

    alignment = aligner.align(uniprot_seq, refseq_seq)[0]
    a_uni, a_ref = alignment[0], alignment[1]

    mapping: dict[int, int] = {}
    uni_pos, ref_pos = 0, 0
    for u, r in zip(a_uni, a_ref):
        if u != "-":
            uni_pos += 1
        if r != "-":
            ref_pos += 1
        if u != "-" and r != "-" and u == r:
            mapping[ref_pos] = uni_pos
    return mapping


def get_position_correction(gene: str, uniprot_seq: str, cache_dir: str | pathlib.Path) -> dict[int, int] | None:
    if gene not in GENE_REFSEQ_PROTEIN:
        return None
    cache_path = pathlib.Path(cache_dir) / f"{gene}_refseq_protein.fasta"
    if cache_path.exists():
        refseq_seq = "".join(l.strip() for l in cache_path.read_text().splitlines() if not l.startswith(">"))
    else:
        refseq_seq = fetch_refseq_protein(GENE_REFSEQ_PROTEIN[gene])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(f">{GENE_REFSEQ_PROTEIN[gene]}\n{refseq_seq}\n")
    return build_refseq_to_uniprot_map(refseq_seq, uniprot_seq)
