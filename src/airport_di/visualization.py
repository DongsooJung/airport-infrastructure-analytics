"""DID 분석 전용 시각화.

모든 함수는 matplotlib Axes 를 돌려주며, ax 를 넘기면 그 위에 그린다.
"""
from __future__ import annotations

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

COLORS = {
    "treated": "#e74c3c",      # 빨강 (처리집단)
    "control": "#3498db",      # 파랑 (통제집단)
    "synthetic": "#f39c12",    # 주황 (합성통제)
    "ci": "#bdc3c7",           # 회색 (신뢰구간)
    "treatment_line": "#2c3e50",
}


def _axes(ax: Optional[plt.Axes], figsize=(10, 5)) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_outcome_timeseries(
    df: pd.DataFrame,
    outcome: str,
    unit_col: str = "region_code",
    time_col: str = "year_month",
    treat_col: str = "treatment",
    treatment_year=None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    처리·통제 집단 outcome 평균 시계열 비교.

    빨간 실선: 처리집단 평균, 파란 실선: 통제집단 평균, 점선: 처리시점.
    unit_col 은 호출 측 일관성을 위해 받지만, 평균은 관측 단위 전체로 계산한다.
    """
    missing = {outcome, time_col, treat_col} - set(df.columns)
    if missing:
        raise ValueError(f"누락 컬럼: {missing}")
    ax = _axes(ax)
    means = df.groupby([time_col, treat_col])[outcome].mean().unstack(treat_col)
    for flag, name in [(1, "treated"), (0, "control")]:
        if flag in means.columns:
            label = "처리집단 평균" if flag == 1 else "통제집단 평균"
            ax.plot(means.index, means[flag], color=COLORS[name], lw=2, label=label)
    if treatment_year is not None:
        ax.axvline(treatment_year, color=COLORS["treatment_line"], ls="--", lw=1,
                   label="처리시점")
    ax.set_xlabel(time_col)
    ax.set_ylabel(outcome)
    ax.legend()
    return ax


def plot_event_study(
    event_coefs: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    title: str = "Event Study: 동태적 처리효과",
) -> plt.Axes:
    """
    Event Study 계수 그림.

    Args:
        event_coefs: ['event_time', 'coef'] 와 ['ci_low', 'ci_high'] 또는 ['se'] 열.
            :meth:`DIDAnalysis.run_event_study` 와 :meth:`run_callaway_santanna` 의
            ``raw_result['event_study']`` 를 그대로 넘길 수 있다.
    """
    if not {"event_time", "coef"} <= set(event_coefs.columns):
        raise ValueError("event_coefs 에 'event_time', 'coef' 열이 필요합니다.")
    es = event_coefs.sort_values("event_time")
    if {"ci_low", "ci_high"} <= set(es.columns):
        lo, hi = es["ci_low"], es["ci_high"]
    elif "se" in es.columns:
        lo, hi = es["coef"] - 1.96 * es["se"], es["coef"] + 1.96 * es["se"]
    else:
        raise ValueError("신뢰구간 열('ci_low','ci_high') 또는 'se' 열이 필요합니다.")
    ax = _axes(ax)
    x = es["event_time"].to_numpy()
    y = es["coef"].to_numpy()
    yerr = np.vstack([y - lo.to_numpy(), hi.to_numpy() - y])
    pre = x < 0
    ax.errorbar(x[pre], y[pre], yerr=yerr[:, pre], fmt="o", color=COLORS["control"],
                ecolor=COLORS["ci"], capsize=3, label="처리 전")
    ax.errorbar(x[~pre], y[~pre], yerr=yerr[:, ~pre], fmt="o", color=COLORS["treated"],
                ecolor=COLORS["ci"], capsize=3, label="처리 후")
    ax.axvline(-0.5, color=COLORS["treatment_line"], ls="--", lw=1)
    ax.axhline(0, color="black", ls=":", lw=1)
    ax.set_xlabel("처리시점 대비 기간 (event time)")
    ax.set_ylabel("계수 (95% CI)")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_synthetic_control(
    treated_path: pd.Series,
    synthetic_path: pd.Series,
    treatment_period,
    title: str = "합성통제법 — 실제 vs 합성",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    합성통제 vs 실제 처리지역 outcome 비교. 처리시점 이후 두 경로의 차이가 처리효과다.

    :meth:`DIDAnalysis.run_synthetic_control` 의 raw_result 에서
    'treated_path', 'synthetic_path', 'treatment_time' 을 넘기면 된다.
    """
    if len(treated_path) != len(synthetic_path):
        raise ValueError("treated_path 와 synthetic_path 의 길이가 다릅니다.")
    ax = _axes(ax)
    ax.plot(treated_path.index, treated_path.to_numpy(), color=COLORS["treated"], lw=2,
            label="실제 처리지역")
    ax.plot(synthetic_path.index, synthetic_path.to_numpy(), color=COLORS["synthetic"],
            lw=2, ls="--", label="합성통제")
    ax.axvline(treatment_period, color=COLORS["treatment_line"], ls="--", lw=1,
               label="처리시점")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_placebo_test(
    placebo_gaps: pd.DataFrame,
    treated_gap: pd.Series,
    ax: Optional[plt.Axes] = None,
    treatment_period=None,
) -> plt.Axes:
    """
    합성통제 placebo 검정 — 각 통제지역을 가짜 처리지역으로 합성한 gap(회색)과
    실제 처리지역 gap(빨강)을 겹쳐 그린다. 실제 gap 이 placebo 분포 밖이면 효과가 뚜렷하다.

    raw_result 의 'placebo_gaps', 'gap', 'treatment_time' 을 넘기면 된다.
    """
    ax = _axes(ax)
    for col in placebo_gaps.columns:
        ax.plot(placebo_gaps.index, placebo_gaps[col].to_numpy(), color=COLORS["ci"],
                lw=0.8, alpha=0.8)
    ax.plot(treated_gap.index, treated_gap.to_numpy(), color=COLORS["treated"], lw=2.2,
            label="실제 처리지역")
    if len(placebo_gaps.columns):
        ax.plot([], [], color=COLORS["ci"], lw=0.8, label=f"placebo ({placebo_gaps.shape[1]})")
    ax.axhline(0, color="black", ls=":", lw=1)
    if treatment_period is not None:
        ax.axvline(treatment_period, color=COLORS["treatment_line"], ls="--", lw=1)
    ax.set_ylabel("실제 − 합성 (gap)")
    ax.set_title("Placebo-in-space 검정")
    ax.legend()
    return ax


def plot_dose_response(
    df: pd.DataFrame,
    distance_col: str = "dist_to_airport_km",
    outcome: str = "log_price",
    ax: Optional[plt.Axes] = None,
    n_bins: int = 10,
    lowess_frac: float = 0.3,
) -> plt.Axes:
    """
    공항까지 거리에 따른 outcome 변화 (dose-response 곡선).

    거리 분위 구간별 평균(점, 크기는 관측 수)과 전체 관측의 LOWESS 평활선을 그린다.
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess

    missing = {distance_col, outcome} - set(df.columns)
    if missing:
        raise ValueError(f"누락 컬럼: {missing}")
    data = df[[distance_col, outcome]].dropna()
    if len(data) < 3:
        raise ValueError("관측이 3개 이상 필요합니다.")
    ax = _axes(ax)
    bins = pd.qcut(data[distance_col], q=min(n_bins, data[distance_col].nunique()),
                   duplicates="drop")
    grouped = data.groupby(bins, observed=True).agg(
        dist=(distance_col, "mean"), y=(outcome, "mean"), n=(outcome, "size"))
    ax.scatter(grouped["dist"], grouped["y"], s=20 + 80 * grouped["n"] / grouped["n"].max(),
               color=COLORS["control"], zorder=3, label="거리 구간 평균")
    smooth = lowess(data[outcome], data[distance_col], frac=lowess_frac)
    ax.plot(smooth[:, 0], smooth[:, 1], color=COLORS["treated"], lw=2, label="LOWESS")
    ax.set_xlabel(distance_col)
    ax.set_ylabel(outcome)
    ax.legend()
    return ax
