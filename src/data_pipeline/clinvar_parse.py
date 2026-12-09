"""ClinVar title의 HGVS 단백질 표기(p.Met1Ile)를 파싱해 미스센스 변이만 추출."""
from __future__ import annotations

import re
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tda.residue_properties import THREE_TO_ONE  # noqa: E402

_MISSENSE_RE = re.compile(r"p\.([A-Za-z]{3})(\d+)([A-Za-z]{3})\b")

# 이진 분류용 레이블 매핑: 병원성 계열 -> 1, 양성 계열 -> 0, 그 외(VUS 등) -> None
_LABEL_MAP = {
    "Pathogenic": 1,
    "Likely pathogenic": 1,
    "Pathogenic/Likely pathogenic": 1,
    "Benign": 0,
    "Likely benign": 0,
    "Benign/Likely benign": 0,
}


def parse_missense(title: str) -> tuple[str, int, str] | None:
    """title에서 미스센스 변이(p.Met1Ile 형태)를 파싱. 실패 시 None.

    Ter(정지코돈), fs(프레임시프트), del/dup 등은 이 함수의 대상이 아니므로 None 반환.
    """
    m = _MISSENSE_RE.search(title)
    if not m:
        return None
    wt3, pos, mut3 = m.group(1).upper(), int(m.group(2)), m.group(3).upper()
    if wt3 == "Ter" or mut3 == "Ter" or wt3 not in THREE_TO_ONE or mut3 not in THREE_TO_ONE:
        return None
    return THREE_TO_ONE[wt3], pos, THREE_TO_ONE[mut3]


def binary_label(clinical_significance: str) -> int | None:
    return _LABEL_MAP.get(clinical_significance.strip())


if __name__ == "__main__":
    import csv

    gene = sys.argv[1] if len(sys.argv) > 1 else "KCNQ1"
    path = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "clinvar" / f"{gene}_clinvar.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    parsed, labeled = 0, 0
    for r in rows:
        variant = parse_missense(r["title"])
        label = binary_label(r["clinical_significance"])
        if variant:
            parsed += 1
        if variant and label is not None:
            labeled += 1
    print(f"{gene}: 전체 {len(rows)} / 미스센스 파싱 성공 {parsed} / 미스센스+이진 레이블 {labeled}")
