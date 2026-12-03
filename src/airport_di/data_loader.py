"""
패널 데이터 로더

수원·광주·대구 등 군공항 사례별 패널 데이터를 통합 형식으로 로드한다.

데이터 소스:
    - MOLIT 실거래가 (아파트 매매)
    - KB 시세 / 부동산원 매매가격지수
    - 통계청 인구·경제총조사 (시군구 단위)
    - SGIS 행정경계 (V-World)
    - 항공기 소음도 (환경부 항공기소음포털)

패널 구조:
    columns: [region_code, year_month, treatment, post,
              outcome_vars..., covariates...]
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    import geopandas as gpd

logger = logging.getLogger(__name__)

CaseStudy = Literal["suwon", "gwangju", "daegu", "gimpo", "synthetic"]

PANEL_REQUIRED_COLUMNS = ("region_code", "year_month", "treatment", "post")


@dataclass
class CaseConfig:
    """사례별 분석 설정."""

    name: str
    treatment_regions: list[str]      # 처리집단 시군구 코드
    control_regions: list[str]        # 통제집단 시군구 코드
    treatment_year: Optional[int]     # 정책 발효 연도 (거리 기반 설계면 None)
    pre_window: int = 5               # 사전 관측 기간 (연)
    post_window: int = 5              # 사후 관측 기간 (연)
    spatial_buffer_km: float = 5.0    # 공간 영향권 반경


# ----------------------------------------------------------------------
# 사례 설정 (참조용)
# ----------------------------------------------------------------------
CASE_CONFIGS: dict[str, CaseConfig] = {
    "suwon": CaseConfig(
        name="수원 군공항 이전",
        treatment_regions=["41110", "41115"],   # 수원시 영통/팔달
        control_regions=["41210", "41220"],     # 광명/안양 (유사 도시)
        treatment_year=2025,
        spatial_buffer_km=5.0,
    ),
    "gwangju": CaseConfig(
        name="광주 군공항 이전",
        treatment_regions=["29170"],            # 광산구
        control_regions=["29110", "29140"],
        treatment_year=2024,
    ),
    "daegu": CaseConfig(
        name="대구 군공항 이전",
        treatment_regions=["27170"],            # 동구
        control_regions=["27200", "27230"],
        treatment_year=2023,
    ),
    "gimpo": CaseConfig(
        name="김포공항 소음권",
        treatment_regions=["41280"],            # 김포시
        control_regions=["41290", "41360"],
        treatment_year=None,                    # 시점이 아닌 거리 기반
    ),
}


def load_panel(
    case: CaseStudy = "suwon",
    data_dir: str = "data/processed",
) -> pd.DataFrame:
    """
    사례별 정제된 패널 데이터 로드.

    `{data_dir}/{case}_panel.parquet` 를 읽는다 (parquet 엔진: ``pip install pyarrow``).
    case='synthetic' 이면 :func:`load_synthetic_panel` 결과를 돌려준다.

    Returns:
        long-format 패널 DataFrame. 필수 열:
            - region_code: str
            - year_month: 기간 (정렬 가능한 값)
            - treatment: 0/1
            - post: 0/1
        그 밖에 outcome(예: log_price_per_sqm)과 공변량.

    Raises:
        FileNotFoundError: parquet 파일이 없을 때
        ValueError: 필수 열이 빠졌을 때
    """
    if case == "synthetic":
        return load_synthetic_panel()

    path = Path(data_dir) / f"{case}_panel.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 가 없습니다. data/README.md 의 수집 절차로 패널을 만들거나, "
            "case='synthetic' 또는 load_synthetic_panel() 로 방법론을 먼저 검증하세요."
        )
    df = pd.read_parquet(path)
    missing = [c for c in PANEL_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} 에 필수 열이 없습니다: {missing}")
    df["region_code"] = df["region_code"].astype(str)
    logger.info("%s 패널 로드: %d행, 지역 %d개", case, len(df), df["region_code"].nunique())
    return df


def load_synthetic_panel(
    n_treated: int = 1,
    n_control: int = 30,
    pre_periods: int = 60,
    post_periods: int = 24,
    treatment_effect: float = -0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """
    처리시점이 하나인 인공 패널 (DID·합성통제 검증용).

    Returns:
        ['region_code', 'period', 'treatment', 'post', 'outcome'] 컬럼

    DGP (평행추세 만족):
        outcome_it = unit_fe_i + common_trend_t + season_t
                     + effect·(treat_i × post_t) + ε_it
    처리는 period >= pre_periods 부터 적용된다.
    """
    rng = np.random.default_rng(seed)
    n_units = n_treated + n_control
    total_periods = pre_periods + post_periods
    periods = np.arange(total_periods)

    # 공통 시간 추세 + 계절성 (처리·통제 동일 → 평행추세)
    common_trend = 0.002 * periods
    season = 0.01 * np.sin(2 * np.pi * periods / 12.0)

    rows = []
    for u in range(n_units):
        is_treated = 1 if u < n_treated else 0
        unit_fe = rng.normal(0.0, 0.1)         # 단위 고정효과
        base = 5.0 + unit_fe                    # log 가격 수준 가정
        noise = rng.normal(0.0, 0.02, total_periods)

        post = (periods >= pre_periods).astype(int)
        effect = treatment_effect * is_treated * post

        outcome = base + common_trend + season + effect + noise

        region_code = f"T{u:03d}" if is_treated else f"C{u:03d}"
        for t in range(total_periods):
            rows.append({
                "region_code": region_code,
                "period": int(periods[t]),
                "treatment": is_treated,
                "post": int(post[t]),
                "outcome": float(outcome[t]),
            })

    df = pd.DataFrame(rows)
    logger.info(
        "합성 패널: 처리 %d · 통제 %d · 기간 %d (사전 %d/사후 %d), 효과=%.3f",
        n_treated, n_control, total_periods, pre_periods, post_periods,
        treatment_effect,
    )
    return df


def load_staggered_panel(
    cohorts: Optional[dict[int, int]] = None,
    n_never: int = 20,
    n_periods: int = 20,
    base_effect: float = -0.05,
    effect_growth: float = -0.01,
    cohort_heterogeneity: float = -0.03,
    noise_sd: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """
    처리시점이 지역마다 다른(staggered) 인공 패널.

    처리효과는 노출기간에 따라 커지고(동태적 효과), 일찍 처리된 코호트일수록 크다.
    이런 이질성에서 TWFE 는 이미 처리된 집단을 통제로 쓰는 비교 때문에 편향되며,
    Callaway-Sant'Anna 는 참값을 복원한다 (Goodman-Bacon 2021).

    효과:  τ_it = base_effect + effect_growth·(t − g_i) + cohort_heterogeneity·rank(g_i)
           (t ≥ g_i 일 때, rank 는 가장 이른 코호트가 0)

    Args:
        cohorts: {처리시작 기간: 지역 수}. 기본 {6: 10, 10: 10, 14: 10}
        n_never: 끝까지 처리되지 않는 통제 지역 수

    Returns:
        ['region_code', 'period', 'treatment', 'post', 'cohort', 'outcome',
         'true_effect'] 컬럼. cohort 는 처리시작 기간(미처리는 -1),
        post 는 각 지역 자신의 처리 여부(t ≥ g_i)다.
    """
    cohorts = cohorts or {6: 10, 10: 10, 14: 10}
    rng = np.random.default_rng(seed)
    periods = np.arange(n_periods)
    common = 0.003 * periods + 0.01 * np.sin(2 * np.pi * periods / 12.0)
    order = {g: r for r, g in enumerate(sorted(cohorts))}

    rows = []
    unit = 0
    groups = [(g, n) for g, n in sorted(cohorts.items())] + [(None, n_never)]
    for g, n in groups:
        for _ in range(n):
            fe = rng.normal(5.0, 0.1)
            eps = rng.normal(0.0, noise_sd, n_periods)
            if g is None:
                post = np.zeros(n_periods, dtype=int)
                tau = np.zeros(n_periods)
            else:
                post = (periods >= g).astype(int)
                tau = post * (base_effect + effect_growth * (periods - g)
                              + cohort_heterogeneity * order[g])
            y = fe + common + tau + eps
            code = f"U{unit:03d}"
            for t in periods:
                rows.append({
                    "region_code": code,
                    "period": int(t),
                    "treatment": int(g is not None),
                    "post": int(post[t]),
                    "cohort": -1 if g is None else int(g),
                    "outcome": float(y[t]),
                    "true_effect": float(tau[t]),
                })
            unit += 1
    return pd.DataFrame(rows)


def load_boundary_geo(
    case: CaseStudy,
    path: str = "data/raw/sgis_sigungu.gpkg",
    code_col: str = "SIG_CD",
) -> gpd.GeoDataFrame:
    """사례별 처리·통제 지역 행정경계.

    SGIS/V-World 시군구 경계 파일(gpkg·shp·geojson)을 읽어 사례의 처리·통제
    시군구만 남기고 ``role`` 열('treatment' | 'control')을 붙인다.
    geopandas 가 필요하다: ``pip install "airport-di[geo]"``.

    Args:
        case: 사례 이름 (CASE_CONFIGS 키)
        path: 시군구 경계 파일 경로
        code_col: 시군구 코드 열 이름 (SGIS 기본 'SIG_CD')
    """
    if case not in CASE_CONFIGS:
        raise ValueError(f"경계가 정의된 사례가 아닙니다: {case} (가능: {list(CASE_CONFIGS)})")
    try:
        import geopandas as gpd
    except ImportError as err:
        raise ImportError(
            'load_boundary_geo 에는 geopandas 가 필요합니다: pip install "airport-di[geo]"'
        ) from err

    cfg = CASE_CONFIGS[case]
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} 가 없습니다. data/README.md 의 경계 수집 절차를 참고하세요.")
    gdf = gpd.read_file(path)
    if code_col not in gdf.columns:
        raise ValueError(f"{path} 에 '{code_col}' 열이 없습니다. code_col 을 지정하세요.")
    codes = gdf[code_col].astype(str)
    role = np.where(codes.isin(cfg.treatment_regions), "treatment",
                    np.where(codes.isin(cfg.control_regions), "control", ""))
    out = gdf.assign(region_code=codes, role=role)
    out = out[out["role"] != ""].reset_index(drop=True)
    expected = set(cfg.treatment_regions) | set(cfg.control_regions)
    found = set(out["region_code"])
    if expected - found:
        logger.warning("경계 파일에 없는 시군구 코드: %s", sorted(expected - found))
    return out
