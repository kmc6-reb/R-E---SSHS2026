#!/bin/sh
# 5.6.4절: KCNH2 좌표 단독 대 PL 단독 (보충자료 S14, Table S5·S6, Fig 5)
# 저장소 루트에서 실행: sh scripts/run_564.sh   (Windows는 Git Bash)
# rho0마다 따로 실행하면 구조 표본 r의 섭동 시드가 r이 되어 모든 rho0가 같은 섭동 방향을 공유한다(보고서와 같은 설계).
# 단, 0.5/1.0/1.5 Å는 보고서에서 한 번에 실행한 값(시드 1000*i + r)을 썼으므로 같은 방식으로 실행한다.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
JOBS=${JOBS:-11}
export PYTHONIOENCODING=utf-8

# 공개 데이터 받기(이미 받은 파일은 건너뜀)와 diagram 캐시 만들기(없을 때만)
$PY scripts/download_data.py
[ -f data/processed/ion_eda/diagrams.npz ] || $PY src/experiments/ion_eda_pl.py
$PY src/channel_ml/gnm_robustness_cp_acc.py KCNH2 --fixed_hp --reps 20 --jobs $JOBS --rhos 0.5 1.0 1.5
for r in 0.1 0.2 0.3 0.4 0.6 0.7 0.8 0.9 1.1 1.2 1.3 1.4 2.0 2.5 3.0 3.5 4.0 4.5 5.0 5.5 6.0 6.5; do
  $PY src/channel_ml/gnm_robustness_cp_acc.py KCNH2 --fixed_hp --reps 20 --jobs $JOBS --rhos $r --tag _r$(echo $r | tr -d .)
done
$PY scripts/summarize_564.py
