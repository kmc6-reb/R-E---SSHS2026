"""gnomAD GraphQL API에서 유전자의 인구집단 미스센스 변이(+대립유전자빈도)를 가져온다.

ClinVar의 benign/likely benign 미스센스 라벨이 극히 적은 문제(ascertainment bias)를
보완하기 위해, 일반 인구집단에서 흔하게 관찰되는 변이는 고침투성 우성 채널병증을
유발할 가능성이 낮다는 전제(ACMG BS1과 동일한 논리)로 benign proxy label로 사용한다.
"""
from __future__ import annotations

import csv
import pathlib

import requests

GNOMAD_API = "https://gnomad.broadinstitute.org/api"

_QUERY = """
query VariantsInGene($geneSymbol: String!, $referenceGenome: ReferenceGenomeId!) {
  gene(gene_symbol: $geneSymbol, reference_genome: $referenceGenome) {
    variants(dataset: gnomad_r4) {
      hgvsp
      consequence
      exome { af ac an }
      genome { af ac an }
    }
  }
}
"""


def fetch_common_missense(gene: str, af_threshold: float = 0.00001) -> list[dict]:
    resp = requests.post(
        GNOMAD_API,
        json={"query": _QUERY, "variables": {"geneSymbol": gene, "referenceGenome": "GRCh38"}},
        timeout=60,
    )
    resp.raise_for_status()
    variants = resp.json()["data"]["gene"]["variants"]

    rows = []
    for v in variants:
        if v["consequence"] != "missense_variant" or not v["hgvsp"]:
            continue
        exome_af = (v["exome"] or {}).get("af") or 0
        genome_af = (v["genome"] or {}).get("af") or 0
        af = max(exome_af, genome_af)
        if af > af_threshold:
            rows.append({"gene": gene, "title": f"({gene}):c. ({v['hgvsp']})", "hgvsp": v["hgvsp"], "af": af})
    return rows


if __name__ == "__main__":
    out_dir = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "gnomad"
    out_dir.mkdir(parents=True, exist_ok=True)
    for gene in ("KCNQ1", "KCNH2", "SCN5A"):
        rows = fetch_common_missense(gene)
        out_path = out_dir / f"{gene}_gnomad_common_missense.csv"
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["gene", "title", "hgvsp", "af"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{gene}: AF>0.0001 미스센스 {len(rows)}개 저장 -> {out_path}")
