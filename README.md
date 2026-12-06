# Airport Infrastructure Analytics · 공항 인프라 분석

> 군 공항 이전과 종전부지 재개발 전략의 데이터 기반 분석
> Data-driven analysis of military airport relocation and former-site redevelopment

[![CI](https://github.com/DongsooJung/airport-infrastructure-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/DongsooJung/airport-infrastructure-analytics/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Coverage](https://img.shields.io/badge/coverage-%E2%89%A590%25%20gated-brightgreen?style=flat-square)](.github/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

## 개요 · Overview

국내 군 공항 이전은 대규모 도시개발 기회를 만듭니다(종전부지가 100만㎡를 넘기도 함). 현행 계획은 주변 부동산 가치·교통망·토지이용에 대한 공간적 파급효과를 과소평가합니다. 본 저장소는 이중차분(DID)·헤도닉·네트워크 분석·시나리오 시뮬레이션을 결합한 정량 프레임워크를 제공합니다.

Military airport relocations in South Korea create large urban development opportunities (former sites often exceed 1M㎡). Current planning underestimates spatial spillover effects on property values, transport networks, and land use. This repository provides a quantitative framework combining DID, hedonic modeling, network analysis, and scenario simulation.

## 문제와 접근 · Problem & Approach

1. **이중차분 / Difference-in-Differences (DID)** — 부동산 가치 영향 추정 (`did.py`)
2. **헤도닉 / Hedonic Model** — 공간 시차로 소음노출 가치평가
3. **네트워크 분석 / Network Analysis** — 이전 후 접근성 변화
4. **시나리오 / Scenario Simulation** — 종전부지 최적 토지이용 혼합

## 구현 현황 · Implementation Status

| 기능 | 메서드 | 상태 | 검증 |
|------|--------|------|------|
| TWFE DID (클러스터 SE) | `DIDAnalysis.run_twfe` | ✅ | 참 효과 −0.05 복원 |
| Event Study (지역별 처리시점, 사전추세 F 검정) | `run_event_study` | ✅ | 사전 계수 ≈ 0, 사후 −0.05 |
| 평행추세 검정 (선형 차등추세) | `test_parallel_trends` | ✅ | 위반 주입 시 검출 |
| Callaway-Sant'Anna (never / not-yet-treated) | `run_callaway_santanna` | ✅ | 단일시점에서 손계산 2×2와 일치, 이질 효과에서 참값 복원 |
| Goodman-Bacon 분해 | `goodman_bacon_decomposition` | ✅ | Σw = 1, Σw·β = TWFE (오차 10⁻¹⁰) |
| 합성통제 + placebo 순열 검정 | `run_synthetic_control` | ✅ | 볼록결합 가중치 복원, p = 1/31 |
| 시각화 5종 | `visualization.py` | ✅ | 스모크 테스트 |
| 실데이터 로더 · 행정경계 | `load_panel`, `load_boundary_geo` | ✅ | 데이터는 저장소 비공개 |
| 공간 DID · 헤도닉 · 네트워크 · 시나리오 | — | 🗺 로드맵 | — |

## 추론 보정 검증 · Calibration (몬테카를로)

| 설정 | 측정 | 결과 |
|------|------|------|
| CS, 코호트 3개·지역 50개, 300회 | 95% CI 포함률 | 95.3% (not-yet 94.7%) |
| CS, 평행추세 참 | 사전추세 검정 거짓 기각률 (명목 5%) | 2.3% |
| TWFE 이벤트스터디, 처리지역 15개 | 사전추세 거짓 기각률 | 7% |
| TWFE 이벤트스터디, 처리지역 5개 | 사전추세 거짓 기각률 | 27% ⚠️ |

처리 클러스터가 적으면 클러스터 표준오차가 과소추정됩니다 (MacKinnon & Webb 2017). 처리지역이 10개 미만이면 `run_event_study`가 경고를 남기며, 수원처럼 처리지역이 한 곳이면 합성통제를 주 결과로 쓰십시오.

## 빠른 예시 · Example

```python
from airport_di import DIDAnalysis, load_staggered_panel

panel = load_staggered_panel()                     # 처리시점 3개, 동태적·이질적 효과
did = DIDAnalysis(panel, outcome="outcome", time_col="period")
print(did.run_twfe().summary())                    # 편향됨
print(did.run_callaway_santanna().summary())       # 참값 복원
did.goodman_bacon_decomposition()                  # TWFE가 어떤 비교로 만들어졌는지
```

## 연구 배경 · Research Background

서울공항 활주로 재포장·격납고 PM을 수행한 **공군 시설장교** 실무 경험과 도시 공간경제 박사 연구를 결합해 개발되었습니다.

Developed from direct experience as a ROKAF Civil Engineering Officer (runway repaving and hangar PM at Seoul Air Base), combined with doctoral research on urban spatial economics.

## 방법 · Methods

```
처치군 Treatment: 공항 경계 5km 버퍼 내 부동산
대조군 Control:   소음 등고선 밖 비교가능 부동산
시점 Time:        발표 전 → 이전 결정 후 → 완공 후

DID 추정량: δ = (Ȳ_처치,후 − Ȳ_처치,전) − (Ȳ_대조,후 − Ȳ_대조,전)
공간 DID:   파급효과 반영을 위해 공간 가중행렬 결합
```

## 프로젝트 구조 · Repository Structure

```
airport-infrastructure-analytics/
├── src/airport_di/
│   ├── data_loader.py          # 실거래·소음·경계 데이터 로더
│   ├── did.py                  # TWFE·이벤트스터디·CS·Bacon·합성통제
│   └── visualization.py        # 시계열·이벤트스터디·합성통제·placebo·거리반응
├── notebooks/
│   └── 01_suwon_did_analysis.ipynb   # 방법론 검증 (실행 결과 포함)
├── data/README.md
├── docs/ARCHITECTURE.md
├── tests/                      # 49개 테스트, 커버리지 90% 미만이면 CI 실패
├── pyproject.toml
└── LICENSE
```

## 빠른 시작 · Quick Start

```bash
git clone https://github.com/DongsooJung/airport-infrastructure-analytics.git
cd airport-infrastructure-analytics
pip install -e ".[dev]"          # 지도 기능은 ".[dev,geo]"
pytest --cov --cov-fail-under=90
jupyter notebook notebooks/01_suwon_did_analysis.ipynb
```

## 참고문헌 · References

- Abadie, A., Diamond, A., & Hainmueller, J. (2010). Synthetic control methods. *JASA*, 105(490), 493–505.
- Callaway, B., & Sant'Anna, P. H. C. (2021). Difference-in-differences with multiple time periods. *J. Econometrics*, 225(2), 200–230.
- Goodman-Bacon, A. (2021). Difference-in-differences with variation in treatment timing. *J. Econometrics*, 225(2), 254–277.
- MacKinnon, J. G., & Webb, M. D. (2017). Wild bootstrap inference for wildly different cluster sizes. *J. Applied Econometrics*, 32(2), 233–254.
- Sun, L., & Abraham, S. (2021). Estimating dynamic treatment effects in event studies. *J. Econometrics*, 225(2), 175–199.
- Nelson, J.P. (2004). Meta-analysis of airport noise and hedonic property values.
- Pope, D.G. & Pope, J.C. (2015). When Walmart comes to town: Always low housing prices?
- 국방부. 군 시설 이전 계획.

## 라이선스 · License

MIT License

## 저자 · Author

**정동수 (Dongsoo Jung)** — 공군 시설장교(예) · 서울대학교 박사과정 · 스마트도시공학
