"""PDB / AlphaFold DB 구조 다운로드 유틸리티.

- fetch_pdb: RCSB PDB에서 실험 구조(.pdb) 다운로드
- fetch_alphafold: AlphaFold DB에서 UniProt accession 기준 예측 구조(.pdb) 다운로드
"""
from __future__ import annotations

import pathlib

import requests

RCSB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"
ALPHAFOLD_API_URL = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"


def _download(url: str, out_path: pathlib.Path) -> pathlib.Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return out_path
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)
    return out_path


def fetch_pdb(pdb_id: str, out_dir: str | pathlib.Path) -> pathlib.Path:
    pdb_id = pdb_id.upper()
    url = RCSB_URL.format(pdb_id=pdb_id)
    out_path = pathlib.Path(out_dir) / f"{pdb_id}.pdb"
    return _download(url, out_path)


def fetch_cif(pdb_id: str, out_dir: str | pathlib.Path) -> pathlib.Path:
    """mmCIF 형식 다운로드. 최근(2023+) 5자리 확장 PDB ID(예: 10MR)는 legacy .pdb가
    없는 경우가 있어 cif가 더 안전하다."""
    pdb_id = pdb_id.upper()
    url = f"https://files.rcsb.org/download/{pdb_id}.cif"
    out_path = pathlib.Path(out_dir) / f"{pdb_id}.cif"
    return _download(url, out_path)


def fetch_alphafold(uniprot_id: str, out_dir: str | pathlib.Path) -> pathlib.Path:
    """AlphaFold DB 예측 API로 최신 모델 버전의 pdbUrl을 조회한 뒤 다운로드.

    모델 버전(v1~v6...)이 주기적으로 갱신되므로 URL을 하드코딩하지 않고 API로 조회한다.
    """
    uniprot_id = uniprot_id.upper()
    out_path = pathlib.Path(out_dir) / f"AF-{uniprot_id}.pdb"
    if out_path.exists():
        return out_path

    api_url = ALPHAFOLD_API_URL.format(uniprot_id=uniprot_id)
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    entries = resp.json()
    if not entries:
        raise ValueError(f"No AlphaFold prediction found for {uniprot_id}")
    pdb_url = entries[0]["pdbUrl"]
    return _download(pdb_url, out_path)


if __name__ == "__main__":
    # 도메인 확정 단백질 sanity check: 인간 프리온 단백질(PrP, UniProt P04156), PDB 1QLX(인간 PrP NMR 구조)
    raw_dir = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw"
    p1 = fetch_pdb("1QLX", raw_dir)
    print("downloaded:", p1)
    p2 = fetch_alphafold("P04156", raw_dir)
    print("downloaded:", p2)
