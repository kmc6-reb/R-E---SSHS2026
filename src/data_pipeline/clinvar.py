"""NCBI ClinVar E-utilities를 이용한 유전자별 변이/임상 분류 목록 수집.

esearch로 gene 기준 ClinVar UID를 조회한 뒤, esummary로 임상적 유의성(clinical
significance), 단백질 변화(protein change), 분자적 결과(molecular consequence)를 가져온다.
"""
from __future__ import annotations

import csv
import pathlib
import time

import requests

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _esearch_clinvar_ids(gene: str, page_size: int = 9999) -> list[str]:
    """NCBI esearch는 한 번 호출당 retmax 상한(보통 10000)이 있어, 전체를 받으려면
    retstart로 페이지네이션해야 한다(안 하면 큰 유전자에서 조용히 일부만 누락됨 —
    BRCA1(14,046개)에서 실제로 10,000개만 받아지는 문제를 겪고 나서 추가)."""
    base_params = {"db": "clinvar", "term": f"{gene}[gene] AND single_gene[prop]", "retmode": "json"}
    resp = requests.get(f"{EUTILS_BASE}/esearch.fcgi", params={**base_params, "retmax": 0}, timeout=30)
    resp.raise_for_status()
    total = int(resp.json()["esearchresult"]["count"])

    ids: list[str] = []
    retstart = 0
    while retstart < total:
        resp = requests.get(
            f"{EUTILS_BASE}/esearch.fcgi",
            params={**base_params, "retmax": page_size, "retstart": retstart},
            timeout=30,
        )
        resp.raise_for_status()
        ids.extend(resp.json()["esearchresult"]["idlist"])
        retstart += page_size
        time.sleep(0.34)
    return ids


def _esummary_batch(ids: list[str]) -> dict:
    params = {"db": "clinvar", "id": ",".join(ids), "retmode": "json"}
    resp = requests.get(f"{EUTILS_BASE}/esummary.fcgi", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()["result"]


def fetch_gene_variants(gene: str, out_csv: str | pathlib.Path, batch_size: int = 200) -> int:
    """지정 유전자의 ClinVar 변이 목록을 조회해 CSV로 저장. 반환값은 저장된 행 수."""
    ids = _esearch_clinvar_ids(gene)
    print(f"[{gene}] ClinVar UID {len(ids)}개 조회됨")

    rows = []
    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        result = _esummary_batch(batch)
        for uid in batch:
            entry = result.get(uid)
            if not entry:
                continue
            germline = entry.get("germline_classification", {}) or {}
            variation_set = entry.get("variation_set", [{}])
            v0 = variation_set[0] if variation_set else {}
            rows.append(
                {
                    "gene": gene,
                    "clinvar_uid": uid,
                    "title": entry.get("title", ""),
                    "clinical_significance": germline.get("description", ""),
                    "review_status": germline.get("review_status", ""),
                    "protein_change": entry.get("protein_change", ""),
                    "variation_name": v0.get("variation_name", ""),
                    "molecular_consequence": ",".join(entry.get("molecular_consequence_list", []) or []),
                }
            )
        time.sleep(0.34)  # NCBI rate limit (<=3 req/s without API key)

    out_path = pathlib.Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "gene",
                "clinvar_uid",
                "title",
                "clinical_significance",
                "review_status",
                "protein_change",
                "variation_name",
                "molecular_consequence",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"[{gene}] {len(rows)}행 저장: {out_path}")
    return len(rows)


if __name__ == "__main__":
    out_dir = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "clinvar"
    for gene in ("KCNQ1", "KCNH2", "SCN5A"):
        fetch_gene_variants(gene, out_dir / f"{gene}_clinvar.csv")
