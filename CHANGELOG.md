# Changelog

[Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식과 [유의적 버전](https://semver.org/lang/ko/)을 따릅니다.

## [0.2.0] - 2026-12-03

### Added
- `run_callaway_santanna`: Callaway & Sant'Anna (2021) ATT(g,t), never/not-yet-treated 통제,
  단순·이벤트스터디 집계, 영향함수 표준오차(소표본 보정, t 분포), 본페로니 사전추세 검정.
- `goodman_bacon_decomposition`: TWFE 계수의 2×2 DID 가중 분해 (Σw = 1, Σw·β = TWFE).
- `run_synthetic_control`: ADH (2010) 합성통제, 공변량 매칭, placebo-in-space 순열 p.
- `load_staggered_panel`: 처리시점·효과가 이질적인 검증용 합성 패널.
- `load_panel`(parquet + 필수 열 검증), `load_boundary_geo`(SGIS 경계 필터, geopandas 선택 의존).
- 시각화 5종 구현 (시계열, 이벤트스터디, 합성통제, placebo, 거리-반응 LOWESS).
- `pyproject.toml` 패키징(`airport-di`), ruff, 커버리지 90% 게이트, wheel 빌드 검사 CI.
- 몬테카를로 보정 검증 결과와 실행된 노트북.
- `publish.yml`: GitHub 릴리스 발행 시 테스트 → 태그·버전 일치 검사 → PyPI Trusted Publishing 배포.

### Changed
- `run_event_study`: 지역별 처리시점, 사후 평균 ATT의 SE·CI·p (t, 자유도 G−1),
  사전계수 결합 F 검정, 공변량 반영, 처리지역 10개 미만 경고.
- `post` 열도 0/1 검증, 공변량 열 존재 검증.
- geopandas 를 선택 의존성(`[geo]`)으로 분리해 코어 설치를 가볍게 함.

## [0.1.0] - 2026-11-25

- 최초 공개: TWFE, 이벤트스터디, 평행추세 검정, 합성 패널.
