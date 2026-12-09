"""아미노산 물리화학적 성질 테이블 (변이 가중치 PH에 사용).

부피(volume)는 Zamyatnin(1972) 잔기 부피(Å^3)를 사용하고, 이를 구 부피 공식으로
환산한 반지름을 element-specific/weighted alpha complex의 가중치로 사용한다.
"""
from __future__ import annotations

import math

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()}

# Zamyatnin (1972) residue volume, Å^3
VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}

# Kyte-Doolittle 소수성
HYDROPHOBICITY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# 생리적 pH 기준 전하 (근사)
CHARGE = {aa: 0 for aa in VOLUME}
CHARGE.update({"D": -1, "E": -1, "K": 1, "R": 1, "H": 0.1})


def residue_radius(aa1: str) -> float:
    """잔기 부피를 구(sphere)로 근사했을 때의 반지름 (Å)."""
    v = VOLUME.get(aa1.upper(), 130.0)  # 알 수 없는 잔기는 평균 부피로 대체
    return (3 * v / (4 * math.pi)) ** (1 / 3)


# 기존 weighted alpha complex는 residue_radius(aa1)**2 (부피 정보)만 가중치로 쓴다.
# chem_weight는 여기에 소수성/전하까지 더해, filtration 자체가 화학정보를 반영하게 한다.
# radius^2 스케일(대략 4~15 Å^2)에 맞춰 LAMBDA_H/LAMBDA_C를 잡았다(같은 자릿수 영향력).
LAMBDA_H = 1.0
LAMBDA_C = 5.0


def chem_weight(aa1: str, lambda_h: float = LAMBDA_H, lambda_c: float = LAMBDA_C) -> float:
    """부피(반지름^2) + 소수성 + 전하를 합친 weighted alpha complex 가중치."""
    aa1 = aa1.upper()
    return residue_radius(aa1) ** 2 + lambda_h * HYDROPHOBICITY.get(aa1, 0.0) + lambda_c * CHARGE.get(aa1, 0.0)


def volume_change(wt_aa1: str, mut_aa1: str) -> float:
    return VOLUME.get(mut_aa1.upper(), 130.0) - VOLUME.get(wt_aa1.upper(), 130.0)


def hydrophobicity_change(wt_aa1: str, mut_aa1: str) -> float:
    return HYDROPHOBICITY.get(mut_aa1.upper(), 0.0) - HYDROPHOBICITY.get(wt_aa1.upper(), 0.0)


def charge_change(wt_aa1: str, mut_aa1: str) -> float:
    return CHARGE.get(mut_aa1.upper(), 0.0) - CHARGE.get(wt_aa1.upper(), 0.0)


AROMATIC = {"F", "W", "Y", "H"}
