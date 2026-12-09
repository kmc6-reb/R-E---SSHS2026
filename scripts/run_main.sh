#!/bin/sh
# 본문 5장의 주 결과(5.2–5.6.3)와 보충자료 실험. 저장소 루트에서: sh scripts/run_main.sh
# 오래 걸리는 단계는 README의 소요 시간을 참고해 필요한 줄만 골라 실행해도 된다.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTHONIOENCODING=utf-8

# 공개 데이터 받기(이미 받은 파일은 건너뜀)와 diagram 캐시 만들기(없을 때만)
$PY scripts/download_data.py
[ -f data/processed/ion_eda/diagrams.npz ] || $PY src/experiments/ion_eda_pl.py

# 5.2 그림 (Fig 3, Fig 4, 보충자료 S15, S16)
$PY src/channel_ml/tda_figure.py KCNH2 RYR2 Kir2.1
$PY src/channel_ml/eda_plot.py

# 5.4 Table 4: baseline(기본 feature + 좌표) 대비 PL의 기여도
$PY src/channel_ml/ml_seedloop_coords.py --datasets KCNH2 SCN5A RYR2 Kir2.1
# 보충자료 S18(Table S9), S21(KCNQ1): 기본 feature 5개(vanilla) 대비
$PY src/channel_ml/ml_seedloop.py --datasets KCNH2 SCN5A RYR2 Kir2.1 KCNQ1

# 5.6.3 Table S4와 보충자료 S20 Table S12: 섭동 아래 기여도 (TPE 설정 재사용)
for d in KCNH2 Kir2.1 RYR2; do $PY src/channel_ml/gnm_robustness_coords2.py $d --reps 5; done
# 보충자료 S20 마지막 문단: 좌표만 대비 좌표 + PL
$PY src/channel_ml/ml_seedloop_coordsonly.py --datasets KCNH2
$PY src/channel_ml/gnm_robustness_coordsonly.py KCNH2 --reps 5

# 보충자료 S10, S13, S19: H1 고정 정식 실험과 빠른 비교
$PY src/channel_ml/h1_formal.py KCNH2
$PY src/channel_ml/pl_dim_quick.py
for d in KCNH2 RYR2 Kir2.1; do $PY src/channel_ml/coords_quick.py $d --k 37; done
$PY src/channel_ml/kir21_top2_quick.py

# 보충자료 S12 Table S3, S7.2: 섭동 크기, PL 변화와 상계 비교
$PY src/channel_ml/gnm_local_rmsd.py KCNH2
$PY src/channel_ml/gnm_pl_stability.py --datasets Kir2.1 KCNH2

# 보고서 그림 (Fig 5, Fig S1)
$PY src/channel_ml/paper_figs.py
