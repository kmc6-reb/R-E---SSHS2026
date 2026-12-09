"""실제 생물학적 조립체(biological assembly, 예: 4량체 이온채널) 단위의 Cα 좌표 로더.

AlphaFold DB 단일 서브유닛 예측 구조는 KCNQ1/KCNH2처럼 "서브유닛 여러 개가 모여야
비로소 pore가 생기는" 채널에서는 진짜 pore 형태를 담지 못한다 (구멍 자체가 존재하지
않는 조각 1개). 이 모듈은 두 가지 방식으로 진짜 4량체 좌표를 만든다:

  1) KCNQ1(6UZZ)처럼 cryo-EM 좌표 파일에 이미 여러 개의 동일 서브유닛 체인이
     명시적으로 들어있는 경우 -> 그 체인들을 그대로 모음 (explicit_chains).
  2) KCNH2(5VA2)처럼 비대칭단위(ASU)에 체인 1개만 있고, 나머지는 REMARK 350의
     BIOMT 회전/이동 행렬로 생성해야 하는 경우 -> 행렬을 파싱해 좌표에 적용
     (generate_from_biomt).
"""
from __future__ import annotations

import pathlib

import numpy as np
from Bio.PDB import PDBParser, MMCIFParser

from tda.residue_properties import THREE_TO_ONE

_pdb_parser = PDBParser(QUIET=True)
_cif_parser = MMCIFParser(QUIET=True)


def _get_structure(path: str | pathlib.Path):
    """RYR2처럼 원자 수가 legacy PDB 형식 한계(99,999)를 넘는 초대형 구조는 mmCIF로만
    받을 수 있어, 확장자로 파서를 자동 선택한다."""
    path = pathlib.Path(path)
    parser = _cif_parser if path.suffix.lower() == ".cif" else _pdb_parser
    return parser.get_structure("s", str(path))


def parse_biomt(pdb_path: str | pathlib.Path) -> list[np.ndarray]:
    """REMARK 350 BIOMT1/2/3 행렬들을 (4,4) 동차좌표 변환행렬 리스트로 파싱."""
    rows: dict[int, list[list[float]]] = {}
    with open(pdb_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("REMARK 350   BIOMT"):
                continue
            axis = int(line[18])  # 1/2/3
            mat_id = int(line[19:24])
            vals = [float(x) for x in line[24:].split()]
            rows.setdefault(mat_id, [None, None, None])[axis - 1] = vals

    transforms = []
    for mat_id in sorted(rows):
        r = rows[mat_id]
        M = np.eye(4)
        for i in range(3):
            M[i, :3] = r[i][:3]
            M[i, 3] = r[i][3]
        transforms.append(M)
    return transforms


def _residues_ca(chain) -> list[tuple[int, str, np.ndarray]]:
    out = []
    for res in chain:
        if res.id[0] == " " and res.resname in THREE_TO_ONE and "CA" in res:
            out.append((res.id[1], THREE_TO_ONE[res.resname], res["CA"].get_coord()))
    return out


def load_assembly(
    pdb_path: str | pathlib.Path,
    ref_chain_id: str,
    explicit_chains: list[str] | None = None,
) -> list[tuple[str, int, str, np.ndarray]]:
    """전체 조립체의 Cα 목록을 (copy_id, resnum, aa1, coord)로 반환.

    explicit_chains가 주어지면 그 체인들을 그대로 모으고(KCNQ1류),
    None이면 ref_chain_id 하나에 BIOMT 변환을 적용해 대칭 복제본을 생성한다(KCNH2류).
    """
    structure = _get_structure(pdb_path)
    model = list(structure)[0]

    out: list[tuple[str, int, str, np.ndarray]] = []

    if explicit_chains:
        for cid in explicit_chains:
            for resnum, aa1, coord in _residues_ca(model[cid]):
                out.append((cid, resnum, aa1, coord))
        return out

    transforms = parse_biomt(pdb_path)
    ref_residues = _residues_ca(model[ref_chain_id])
    for copy_idx, M in enumerate(transforms):
        R, t = M[:3, :3], M[:3, 3]
        for resnum, aa1, coord in ref_residues:
            new_coord = R @ coord + t
            out.append((f"{ref_chain_id}{copy_idx}", resnum, aa1, new_coord))
    return out
