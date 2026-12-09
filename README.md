# 심장 이온 채널 변이의 국소 구조에서 persistence landscape(PL)의 loop 판정·섭동 안정성·예측 기여

2026 R&E 보고서의 실험과 정리의 수치 확인을 재현하는 코드와 데이터이다.
아래 명령은 모두 **저장소 루트**(이 README가 있는 폴더)에서 실행한다. 스크립트는 자기 위치에서 루트를 찾으므로 폴더 구조를 바꾸지 않는다.

## 1. 환경

- 실험 환경: Windows 11, Python 3.14.2, CPU 12스레드. GPU는 쓰지 않는다.
- 설치:

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1   /  macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt
```

- `scripts/*.sh`는 POSIX 셸 스크립트이다. Windows에서는 Git Bash로 `sh scripts/run_main.sh`처럼 실행하거나, 스크립트 안의 명령을 한 줄씩 실행한다.
  다른 파이썬을 쓰려면 `PY=.venv/Scripts/python.exe sh scripts/run_main.sh`처럼 `PY`를 지정한다.
- 콘솔에 한글과 Å이 깨지면 `PYTHONIOENCODING=utf-8`을 설정한다(스크립트는 이미 설정함).

## 2. 데이터

원본 데이터는 모두 공개 데이터베이스의 것이므로 저장소에 넣지 않고, 아래 명령으로 각 출처에서 직접 받는다(약 25 MB, 5분 안팎).

```bash
python scripts/download_data.py
```

저장소에는 변이 목록과 라벨을 고정한 `data/processed/honest_features_r18.npz`(1.5 MB)만 들어 있다.
ClinVar는 계속 갱신되어 다시 받으면 변이가 늘어나므로(2026-12-09에 받으면 유전자마다 약 3~5% 증가), 보고서의 변이 집합은 이 파일로 고정한다.
2026-12-09에 다시 받아 비교한 결과, ClinVar를 제외한 구조·서열·gnomAD·MaveDB 점수 파일은 보고서에 쓴 파일과 바이트 단위로 같았다
(Kir2.1의 MaveDB 메타데이터 `kir21_surface_meta.json`만 설명 항목이 달라졌고, 쓰는 값인 표적 서열은 같다).

| 데이터 | 파일 | 출처 | 받은 날 |
|---|---|---|---|
| KCNH2 구조 | `data/raw/5VA2.pdb` | RCSB PDB 5VA2 | 2026-09-17 |
| RYR2 구조 | `data/raw/7U9R.cif` | RCSB PDB 7U9R | 2026-09-17 |
| KCNQ1 구조(보류 데이터) | `data/raw/6UZZ.pdb` | RCSB PDB 6UZZ | 2026-09-17 |
| SCN5A 구조 | `data/raw/AF-Q14524.pdb` | AlphaFold DB, UniProt Q14524 | 2026-09-17 |
| Kir2.1 구조·DMS | `data/raw/dms/` | RCSB PDB 7ZDZ, MaveDB `urn:mavedb:00000660-a-1`(표면발현), UniProt P63252·P35561 | 2026-10-14 |
| KCNH2 기능검사 | `data/raw/mavedb/KCNH2_dms_scores.csv` | MaveDB `urn:mavedb:00001231-a-2` | 2026-09-17 |
| 병원성 라벨 | `data/raw/clinvar/{유전자}_clinvar.csv` | NCBI ClinVar (E-utilities) | 2026-09-17 |
| 양성 대용 라벨 | `data/raw/gnomad/{유전자}_gnomad_common_missense.csv` | gnomAD v4 (`gnomad_r4`, AF > 0.0001 missense) | 2026-09-17 |
| 서열 | `data/raw/uniprot/`, `data/raw/refseq/` | UniProt, NCBI RefSeq | 2026-09-17 |

데이터를 받은 뒤 persistence diagram 캐시를 한 번 만든다. 실험 코드는 이 캐시를 읽는다.

```bash
python src/experiments/ion_eda_pl.py    # data/processed/ion_eda/diagrams.npz (이온 채널 4종)
```

| 파일 | 내용 | 만드는 방법 |
|---|---|---|
| `data/processed/honest_features_r18.npz` | 이온 채널 4종의 변이 목록, 라벨, 기본 feature 5개 | 저장소에 포함. 지우고 `python src/experiments/five_fold_check.py`를 실행하면 그날의 ClinVar로 새로 만든다(변이 집합이 달라짐) |
| `data/processed/ion_eda/diagrams.npz` | 이온 채널 4종의 persistence diagram | 위 명령 |
| `data/processed/dms_eda/kir21_ml_diagrams.npz` | Kir2.1 변이 목록, 라벨, diagram | 아무 Kir2.1 실험을 처음 실행할 때 `src/channel_ml/data.py`가 자동으로 만든다 |

데이터의 이용 조건은 각 출처를 따른다. 구조는 RCSB PDB(CC0)와 AlphaFold DB(CC BY 4.0), 서열은 UniProt(CC BY 4.0)과 NCBI RefSeq,
라벨은 NCBI ClinVar와 gnomAD, 기능검사 점수는 MaveDB의 공개 데이터이며, 연구에 쓸 때는 각 데이터베이스와 원 논문을 인용한다.

## 3. 폴더 구조

```
src/channel_ml/     실험 코드(데이터 로더, PL, 좌표 feature, 학습, GNM 섭동, 그림)
src/tda/            조립체 로더, GNM, persistence 계산, 잔기 성질
src/data_pipeline/  ClinVar, gnomAD, MaveDB, UniProt 수집과 파싱
src/experiments/    캐시 생성 스크립트(five_fold_check.py, ion_eda_pl.py)와 공용 설정(robustness_gnm.py)
theory/             3장·4장 정리의 수치 확인
scripts/            데이터 다운로드(download_data.py), 보고서 순서대로 묶은 실행 스크립트, 5.6.4절 합산 스크립트
results/            실행 결과가 쓰이는 곳. 미리 들어 있는 *_best_params.json은 TPE로 고른 설정이다
reference/          results/에 미리 넣은 설정과 보고서 당시의 요약 csv의 사본(덮어써져도 비교할 수 있게)
docs/paper/figs/    paper_figs.py가 보고서 그림을 쓰는 곳
```

## 4. 실행 순서와 보고서 대응

소요 시간은 위 환경에서 잰 대략의 값이다.

### 4.1 3장·4장 정리의 수치 (`sh scripts/run_theory.sh`)

| 보고서 | 명령 | 시간 |
|---|---|---|
| 3.1절 정리 3.2의 수치(n = 100에서 1.60%, 2.35%, n = 80에서 8.4%) | `python theory/ch3_circle_cube/thm32_values.py` | 1초 |
| 보충자료 S1 셋째 항의 핵심 부등식(구간 산술) | `python theory/ch3_circle_cube/unified_T3_check.py` | 수 분 |
| 3.1절 원 클래스의 모의실험 | `python theory/ch3_circle_cube/mc_s.py 0.37`, `circle_check.py` | 수 분 |
| 5.5절 Table 5: pore loop 정리의 실제 구조 확인(정리 3.3) | `python theory/ch3_pore_loop/tetramer_cert2.py` | 약 2분 |
| Table 5의 인증 반경 h*(정리 3.4) | `python theory/ch3_pore_loop/tetramer_robust.py` | 수 분 |
| Table 5의 좌표가 loop를 결정 못 하는 위치(정리 3.5) | `python theory/ch3_pore_loop/tetramer_coords.py` | 수 분 |
| 축·대칭 상수(보충자료 S5) | `python theory/ch3_pore_loop/tetramer_check.py` | 약 2분 |
| 4.1절 따름정리 4.1, 이웃 간격 중앙값 0.0044 Å | `python theory/ch4_stability/toggle_det.py` | 약 2분 |
| 4.2.2절 정리 4.3과 보조정리 4.2의 KCNH2 수치(보충자료 S8.3–S8.4) | `python theory/ch4_stability/theoremB_F.py` | 수 분 |
| 보충자료 S8.5 국소 좌표계의 회전 | `python theory/ch4_stability/rigid_compare.py` | 수 분 |
| 보충자료 S7.2 정리 4.2 상계와 실측 PL 변화 | `python src/channel_ml/gnm_pl_stability.py --datasets Kir2.1 KCNH2` | 약 1시간 |

### 4.2 5장 실험 (`sh scripts/run_main.sh`)

| 보고서 | 명령 | 시간 |
|---|---|---|
| Fig 3, 보충자료 S16(Fig S6, S7) | `python src/channel_ml/tda_figure.py KCNH2 RYR2 Kir2.1` | 수 분 |
| Fig 4, 보충자료 S15(Fig S2–S5, Table S7) | `python src/channel_ml/eda_plot.py` | 수 분 |
| **5.4절 Table 4**: baseline 대비 PL의 기여도 | `python src/channel_ml/ml_seedloop_coords.py --datasets KCNH2 SCN5A RYR2 Kir2.1` | 데이터당 1–2시간 |
| 보충자료 S18(Table S9), S21(KCNQ1) | `python src/channel_ml/ml_seedloop.py --datasets KCNH2 SCN5A RYR2 Kir2.1 KCNQ1` | 데이터당 1–3시간 |
| **5.6.3절**, 보충자료 S13(Table S4, Fig S1), S20(Table S12) | `python src/channel_ml/gnm_robustness_coords2.py {KCNH2, Kir2.1, RYR2} --reps 5` | 데이터당 수 시간 |
| 보충자료 S20 마지막 문단(좌표만 대비) | `ml_seedloop_coordsonly.py --datasets KCNH2` 후 `gnm_robustness_coordsonly.py KCNH2 --reps 5` | 수 시간 |
| 보충자료 S10(H1 고정 정식 실험) | `python src/channel_ml/h1_formal.py KCNH2` | 약 1시간 |
| 보충자료 S13 차원별, S19(Table S10, S11) | `pl_dim_quick.py`, `coords_quick.py {데이터} --k 37`, `kir21_top2_quick.py` | 각 수십 분 |
| 보충자료 S12(Table S3) | `python src/channel_ml/gnm_local_rmsd.py KCNH2` | 수 분 |
| Fig 5, Fig S1 | `python src/channel_ml/paper_figs.py` (아래 5.6.4절 실행 뒤) | 1분 |

### 4.3 5.6.4절 좌표 단독 대 PL 단독 (`sh scripts/run_564.sh`)

본문의 주 결과("열적 범위 0.2–1.5 Å에서 PL의 AUC 하락폭이 좌표보다 평균 0.016 작다")와 보충자료 S14(Table S5, S6)를 만든다.
ρ₀ 25개를 하나씩 실행하며 ρ₀ 하나에 30–70분(작업 프로세스 11개), 모두 합쳐 약 하루 걸린다. 마지막에 `scripts/summarize_564.py`가 결과를 합쳐 다음을 출력한다.

```
차이 > 0인 rho0: 15/15, 신뢰구간이 0을 제외: 10/15
주 결과: 열적 범위 0.2-1.5 (14개): AUC 차이 +0.0158 [+0.0066, +0.0249], 하락폭 차이 +0.0163 [+0.0071, +0.0254]
0.2 이상 전체(스트레스 시험 포함): AUC 차이 +0.0137 [+0.0057, +0.0223], ...
```

ρ₀ 0.5, 1.0, 1.5 Å는 보고서에서 한 번에 실행한 값을 썼으므로(섭동 시드 1000·i + r) `run_564.sh`도 그렇게 실행한다. 나머지 ρ₀는 따로 실행해 시드가 r이다.

## 5. 재현성에 관한 주의

- **TPE로 고른 설정**: 하이퍼파라미터와 PL 격자는 Optuna TPE(40회, 병렬 3)로 골랐고, 그 결과를 `results/ml_seedloop*/{데이터}_best_params.json`에 넣어 두었다.
  섭동 실험(5.6절)은 이 파일을 읽어 재튜닝 없이 쓰므로, 이 파일을 그대로 두면 보고서와 같은 설정으로 실행된다.
  `ml_seedloop*.py`를 다시 실행하면 이 파일을 덮어쓰며, 병렬 TPE는 실행마다 시행 순서가 달라질 수 있어 고른 설정과 AUC가 조금 달라질 수 있다. 원래 파일은 `reference/`에 있다.
- **XGBoost**: random_state 0–9의 평균을 보고하며, 같은 설정과 시드에서는 결과가 같다.
- **GNM 섭동**: `src/tda/gnm.py`의 `sample_fixed_scale(rho0, seed)`가 시드로 정해지므로 같은 시드에서 같은 섭동 구조가 나온다.
- **부트스트랩**: 블록 부트스트랩(300회)과 구조 표본 부트스트랩(10,000회)은 rng 시드 0으로 고정했다.
- **수치 인증**: 5.5절의 정리 조건 확인과 4장의 수치는 부동소수점 계산이며 구간 산술로 인증하지 않았다(보충자료 S1의 셋째 항 부등식만 구간 산술).
- 보충자료 S17(치환 정보 대조)과 S22(이온 채널 밖의 예비 탐색)는 본문보다 앞선 설정의 실험으로, 그 코드는 이 저장소에 포함하지 않았다.
