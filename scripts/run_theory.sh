#!/bin/sh
# 3장·4장 정리의 수치 확인. 저장소 루트에서: sh scripts/run_theory.sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTHONIOENCODING=utf-8

# 공개 데이터 받기(이미 받은 파일은 건너뜀)와 diagram 캐시 만들기(없을 때만)
$PY scripts/download_data.py
[ -f data/processed/ion_eda/diagrams.npz ] || $PY src/experiments/ion_eda_pl.py
# 3.1 정리 3.2의 수치
$PY theory/ch3_circle_cube/thm32_values.py
# 5.5 Table 5: pore loop 정리의 실제 구조 확인 (정리 3.3, 3.4, 3.5)
$PY theory/ch3_pore_loop/tetramer_check.py
$PY theory/ch3_pore_loop/tetramer_cert2.py
$PY theory/ch3_pore_loop/tetramer_robust.py
$PY theory/ch3_pore_loop/tetramer_coords.py
# 4장: 정리 4.1·따름정리 4.1의 수치, 정리 4.3과 보조정리 4.2의 KCNH2 수치(4.2.2절, 보충자료 S8)
$PY theory/ch4_stability/toggle_det.py
$PY theory/ch4_stability/theoremB_F.py
$PY theory/ch4_stability/rigid_compare.py
