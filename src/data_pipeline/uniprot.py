"""UniProt REST API에서 canonical 아미노산 서열을 가져온다."""
from __future__ import annotations

import pathlib

import requests

UNIPROT_FASTA_URL = "https://rest.uniprot.org/uniprotkb/{accession}.fasta"


def fetch_canonical_sequence(accession: str, cache_dir: str | pathlib.Path | None = None) -> str:
    if cache_dir is not None:
        cache_path = pathlib.Path(cache_dir) / f"{accession}.fasta"
        if cache_path.exists():
            return _parse_fasta(cache_path.read_text())

    resp = requests.get(UNIPROT_FASTA_URL.format(accession=accession), timeout=30)
    resp.raise_for_status()
    text = resp.text
    if cache_dir is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text)
    return _parse_fasta(text)


def _parse_fasta(text: str) -> str:
    lines = text.strip().splitlines()
    return "".join(line.strip() for line in lines if not line.startswith(">"))


# 채널병증 유전자의 canonical UniProt accession
GENE_UNIPROT = {
    "KCNQ1": "P51787",
    "KCNH2": "Q12809",
    "SCN5A": "Q14524",
    "RYR2": "Q92736",
    "BRCA1": "P38398",
    "CFTR": "P13569",
    "PTEN": "P60484",
}


if __name__ == "__main__":
    cache_dir = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "uniprot"
    for gene, acc in GENE_UNIPROT.items():
        seq = fetch_canonical_sequence(acc, cache_dir)
        print(f"{gene} ({acc}): {len(seq)} aa")
