"""실험에 쓴 공개 데이터를 모두 data/raw/에 받는다.

사용(저장소 최상위에서):  python scripts/download_data.py
이미 받은 파일은 건너뛴다. ClinVar, gnomAD는 받는 날에 따라 내용이 달라질 수 있다(README 2절 참고).
"""
import csv
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_pipeline.download import fetch_pdb, fetch_cif, fetch_alphafold  # noqa: E402
from data_pipeline.clinvar import fetch_gene_variants  # noqa: E402
from data_pipeline.gnomad import fetch_common_missense  # noqa: E402
from data_pipeline.uniprot import fetch_canonical_sequence  # noqa: E402
from data_pipeline.transcript_mapping import fetch_refseq_protein, GENE_REFSEQ_PROTEIN  # noqa: E402
from channel_ml.data import download_kir21  # noqa: E402

RAW = ROOT / "data" / "raw"
GENES = ("KCNQ1", "KCNH2", "SCN5A", "RYR2")
UNIPROT = {"KCNQ1": "P51787", "KCNH2": "Q12809", "SCN5A": "Q14524", "RYR2": "Q92736"}


def step(name):
    print(f"\n== {name}", flush=True)


def main():
    step("구조 (RCSB PDB, AlphaFold DB)")
    for pid in ("5VA2", "6UZZ"):
        print(fetch_pdb(pid, RAW))
    print(fetch_cif("7U9R", RAW))
    print(fetch_alphafold("Q14524", RAW))

    step("서열 (UniProt, RefSeq)")
    for g, acc in UNIPROT.items():
        fetch_canonical_sequence(acc, cache_dir=RAW / "uniprot"); print(g, acc)
    for g, acc in GENE_REFSEQ_PROTEIN.items():
        p = RAW / "refseq" / f"{g}_refseq_protein.fasta"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f">{acc}\n{fetch_refseq_protein(acc)}\n")
        print(p)

    step("병원성 라벨 (ClinVar)")
    for g in GENES:
        p = RAW / "clinvar" / f"{g}_clinvar.csv"
        if not p.exists():
            fetch_gene_variants(g, p)

    step("양성 대용 라벨 (gnomAD v4)")
    (RAW / "gnomad").mkdir(parents=True, exist_ok=True)
    for g in GENES:
        p = RAW / "gnomad" / f"{g}_gnomad_common_missense.csv"
        if p.exists():
            continue
        rows = fetch_common_missense(g)
        with p.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["gene", "title", "hgvsp", "af"]); w.writeheader(); w.writerows(rows)
        print(g, len(rows))

    step("KCNH2 기능검사 (MaveDB urn:mavedb:00001231-a-2)")
    p = RAW / "mavedb" / "KCNH2_dms_scores.csv"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        url = "https://api.mavedb.org/api/v1/score-sets/urn:mavedb:00001231-a-2/scores"
        p.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120).read())
    print(p)

    step("Kir2.1 구조·DMS (RCSB 7ZDZ, MaveDB urn:mavedb:00000660-a-1, UniProt)")
    download_kir21(); print(RAW / "dms")
    print("\n완료")


if __name__ == "__main__":
    main()
