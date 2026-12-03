"""
이중차분(DID) 추정기 — statsmodels·scipy 기반 직접 구현

5가지 추정 방식을 통합 인터페이스로 지원:
    1. Two-way Fixed Effects (TWFE)     - 표준 DID
    2. Event Study                       - 처리시점 기준 동태적 효과 (지역별 처리시점 허용)
    3. Goodman-Bacon Decomposition       - TWFE 계수의 2×2 DID 가중평균 분해
    4. Callaway-Sant'Anna (CS)           - 이질적 처리시점, 영향함수 기반 추론
    5. Synthetic Control                  - 단일 처리지역, placebo 순열 추론

이론:
    - Card & Krueger (1994), AER
    - Goodman-Bacon (2021), JoE
    - Callaway & Sant'Anna (2021), JoE
    - Abadie, Diamond & Hainmueller (2010), JASA
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

logger = logging.getLogger(__name__)

EstimatorType = Literal["twfe", "event_study", "did_cs", "synthetic_control"]


def _wald_test(coefs: np.ndarray, cov: np.ndarray) -> tuple[float, int, float]:
    """H0: coefs = 0 결합 Wald 검정 (pinv 사용). 반환 (통계량, 자유도, p)."""
    if len(coefs) == 0:
        return float("nan"), 0, float("nan")
    rank = int(np.linalg.matrix_rank(cov))
    if rank == 0:
        return float("nan"), 0, float("nan")
    stat = float(coefs @ np.linalg.pinv(cov) @ coefs)
    return stat, rank, float(stats.chi2.sf(stat, rank))


def _simplex_weights(X1: np.ndarray, X0: np.ndarray) -> np.ndarray:
    """min ||X1 − X0 w||²  s.t. w ≥ 0, Σw = 1  (SLSQP)."""
    k = X0.shape[1]
    w0 = np.full(k, 1.0 / k)

    def obj(w):
        r = X1 - X0 @ w
        return r @ r, -2.0 * X0.T @ r

    res = optimize.minimize(
        obj, w0, jac=True, method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones_like(w)}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


# ======================================================================
# 결과 컨테이너
# ======================================================================
@dataclass
class DIDResult:
    """DID 추정 결과."""

    estimator: EstimatorType
    att: float                         # 평균 처리효과 (ATT)
    att_se: float                      # 표준오차
    att_ci: tuple[float, float]        # 95% 신뢰구간
    p_value: float
    n_treated: int
    n_control: int
    n_periods: int
    pre_trend_pvalue: Optional[float] = None  # 평행 추세 검정
    raw_result: object = None

    def summary(self) -> str:
        """결과 요약 문자열."""
        lines = [
            f"=== DID 추정 ({self.estimator}) ===",
            f"ATT = {self.att:+.4f}  (SE={self.att_se:.4f}, p={self.p_value:.4f})",
        ]
        if np.isfinite(self.att_ci[0]):
            lines.append(f"95% CI = [{self.att_ci[0]:+.4f}, {self.att_ci[1]:+.4f}]")
        lines.append(f"처리={self.n_treated} · 통제={self.n_control} · 기간={self.n_periods}")
        if self.pre_trend_pvalue is not None:
            verdict = "통과" if self.pre_trend_pvalue > 0.05 else "위반 의심"
            lines.append(
                f"평행추세 검정 p={self.pre_trend_pvalue:.4f} ({verdict})"
            )
        return "\n".join(lines)


# ======================================================================
# 메인 클래스
# ======================================================================
class DIDAnalysis:
    """
    이중차분 분석 통합 인터페이스.

    Example:
        >>> from airport_di import DIDAnalysis, load_panel
        >>> panel = load_panel("suwon")
        >>> did = DIDAnalysis(
        ...     panel,
        ...     outcome="log_price_per_sqm",
        ...     unit_col="region_code",
        ...     time_col="year_month",
        ...     treat_col="treatment",
        ...     post_col="post",
        ... )
        >>> result = did.run_twfe()
        >>> result.summary()
    """

    def __init__(
        self,
        df: pd.DataFrame,
        outcome: str,
        unit_col: str = "region_code",
        time_col: str = "year_month",
        treat_col: str = "treatment",
        post_col: str = "post",
        covariates: Optional[list[str]] = None,
    ):
        self.df = df
        self.outcome = outcome
        self.unit_col = unit_col
        self.time_col = time_col
        self.treat_col = treat_col
        self.post_col = post_col
        self.covariates = covariates or []

        self._validate()

    # ------------------------------------------------------------------
    def run_twfe(self, cluster_se: bool = True) -> DIDResult:
        """
        표준 Two-way Fixed Effects DID.

        모형: y_it = α_i + γ_t + δ·(treat_i × post_t) + X_it β + ε_it

        Args:
            cluster_se: True면 unit 수준 클러스터 표준오차

        Returns:
            DIDResult (att = δ 추정치)
        """
        df = self.df.copy()
        df["_did"] = df[self.treat_col] * df[self.post_col]

        # 엔티티·시간 더미 (TWFE) — statsmodels OLS로 구현 (linearmodels 불필요)
        entity_d = pd.get_dummies(df[self.unit_col], prefix="u", drop_first=True)
        time_d = pd.get_dummies(df[self.time_col], prefix="t", drop_first=True)

        X_parts = [df[["_did"]]]
        if self.covariates:
            X_parts.append(df[self.covariates])
        X_parts.extend([entity_d, time_d])
        X = pd.concat(X_parts, axis=1).astype(float)
        X = sm.add_constant(X, has_constant="add")
        y = df[self.outcome].astype(float)

        if cluster_se:
            groups = df[self.unit_col]
            res = sm.OLS(y, X).fit(
                cov_type="cluster", cov_kwds={"groups": groups}
            )
        else:
            res = sm.OLS(y, X).fit(cov_type="HC1")

        att = float(res.params["_did"])
        se = float(res.bse["_did"])
        p = float(res.pvalues["_did"])
        ci_low, ci_high = res.conf_int().loc["_did"].tolist()

        n_treated = int(df.loc[df[self.treat_col] == 1, self.unit_col].nunique())
        n_control = int(df.loc[df[self.treat_col] == 0, self.unit_col].nunique())
        n_periods = int(df[self.time_col].nunique())

        return DIDResult(
            estimator="twfe",
            att=att,
            att_se=se,
            att_ci=(float(ci_low), float(ci_high)),
            p_value=p,
            n_treated=n_treated,
            n_control=n_control,
            n_periods=n_periods,
            raw_result=res,
        )

    def run_event_study(
        self,
        leads: int = 4,
        lags: int = 8,
    ) -> DIDResult:
        """
        Event Study DID — 처리시점(τ=0) 기준 동태적 효과 추정.

        모형: y_it = α_i + γ_t + Σ_τ δ_τ·1[t − T_i = τ] + ε_it   (τ = −1 기준)

        처리시점 T_i 는 처리집단 각 지역에서 post 가 처음 1이 되는 시점이다
        (지역마다 달라도 된다). 양 끝 event-time 은 [−leads, lags] 로 묶는다(binning).
        표준오차는 지역 클러스터 기준이다.

        주의: 처리시점이 지역마다 다르고 효과가 이질적이면 TWFE 이벤트스터디 계수는
        오염될 수 있다(Sun & Abraham 2021). 그 경우 :meth:`run_callaway_santanna` 의
        ``raw_result['event_study']`` 를 사용하라.

        Returns:
            DIDResult
                att: 사후 계수(τ ≥ 0) 평균, att_se: 그 평균의 클러스터 SE (t, 자유도 G−1)
                pre_trend_pvalue: 사전 계수(τ ≤ −2) 결합 검정 p (F, 분모 자유도 G−1)
                raw_result['event_study']: event_time, coef, se, ci_low, ci_high
        """
        df = self.df.copy()
        time_vals = np.sort(df[self.time_col].unique())
        time_to_idx = {t: i for i, t in enumerate(time_vals)}
        df["_t"] = df[self.time_col].map(time_to_idx)

        treated = df[(df[self.treat_col] == 1) & (df[self.post_col] == 1)]
        if treated.empty:
            raise ValueError("post==1 인 처리집단 관측이 없어 처리시점을 정의할 수 없습니다.")
        first = treated.groupby(self.unit_col)["_t"].min()
        df["_Ti"] = df[self.unit_col].map(first)
        is_treated_unit = df["_Ti"].notna()
        df["_et_clip"] = (df["_t"] - df["_Ti"]).clip(-leads, lags)

        et_values = [e for e in range(-leads, lags + 1) if e != -1]
        for e in et_values:
            df[f"_et_{e}"] = ((df["_et_clip"] == e) & is_treated_unit).astype(float)

        entity_d = pd.get_dummies(df[self.unit_col], prefix="u", drop_first=True)
        time_d = pd.get_dummies(df[self.time_col], prefix="t", drop_first=True)
        et_cols = [f"_et_{e}" for e in et_values]
        X_parts = [df[et_cols]]
        if self.covariates:
            X_parts.append(df[self.covariates])
        X = pd.concat([*X_parts, entity_d, time_d], axis=1).astype(float)
        X = sm.add_constant(X, has_constant="add")
        y = df[self.outcome].astype(float)
        res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df[self.unit_col]})

        ci = res.conf_int()
        rows = []
        for e in range(-leads, lags + 1):
            if e == -1:
                rows.append({"event_time": e, "coef": 0.0, "se": 0.0,
                             "ci_low": 0.0, "ci_high": 0.0})
                continue
            col = f"_et_{e}"
            rows.append({
                "event_time": e,
                "coef": float(res.params[col]),
                "se": float(res.bse[col]),
                "ci_low": float(ci.loc[col, 0]),
                "ci_high": float(ci.loc[col, 1]),
            })
        es_df = pd.DataFrame(rows).sort_values("event_time").reset_index(drop=True)

        cov = res.cov_params()
        n_clusters = int(df[self.unit_col].nunique())
        dof = max(n_clusters - 1, 1)                    # 클러스터 소표본 자유도 G−1
        post_cols = [f"_et_{e}" for e in range(0, lags + 1)]
        a = np.full(len(post_cols), 1.0 / len(post_cols))
        att = float(a @ res.params[post_cols].to_numpy())
        se = float(np.sqrt(a @ cov.loc[post_cols, post_cols].to_numpy() @ a))
        tcrit = float(stats.t.ppf(0.975, dof))
        att_ci = (att - tcrit * se, att + tcrit * se)
        p = float(2 * stats.t.sf(abs(att / se), dof)) if se > 0 else float("nan")

        pre_cols = [f"_et_{e}" for e in range(-leads, -1)]
        wald, q, _ = _wald_test(res.params[pre_cols].to_numpy(),
                                cov.loc[pre_cols, pre_cols].to_numpy())
        pre_p = float(stats.f.sf(wald / q, q, dof)) if q > 0 else float("nan")

        n_treated_units = int(first.size)
        if n_treated_units < 10:
            logger.warning(
                "처리 지역이 %d개뿐입니다. 처리 클러스터가 적으면 클러스터 SE가 과소추정되어 "
                "검정이 과대기각됩니다 (MacKinnon & Webb 2017). 합성통제·순열 추론을 함께 보세요.",
                n_treated_units)

        return DIDResult(
            estimator="event_study",
            att=att,
            att_se=se,
            att_ci=att_ci,
            p_value=p,
            n_treated=n_treated_units,
            n_control=int(df.loc[~is_treated_unit, self.unit_col].nunique()),
            n_periods=len(time_vals),
            pre_trend_pvalue=pre_p,
            raw_result={"event_study": es_df, "model": res,
                        "few_treated_clusters": n_treated_units < 10},
        )

    # ------------------------------------------------------------------
    def _wide_panel(self) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """균형 패널을 (단위 × 기간) 행렬로. 반환 (Y, 기간값, 처리시작 인덱스 G)."""
        Y = self.df.pivot_table(index=self.unit_col, columns=self.time_col,
                                values=self.outcome, aggfunc="mean")
        if Y.isna().to_numpy().any():
            raise ValueError("균형 패널이 필요합니다 (모든 지역이 모든 기간에 관측되어야 함).")
        dup = self.df.duplicated([self.unit_col, self.time_col]).any()
        if dup:
            raise ValueError(f"({self.unit_col}, {self.time_col}) 조합이 중복됩니다.")
        times = Y.columns.to_numpy()
        D = (self.df[self.treat_col] * self.df[self.post_col]).to_numpy()
        dmat = (pd.Series(D, index=pd.MultiIndex.from_arrays(
            [self.df[self.unit_col], self.df[self.time_col]]))
            .unstack().reindex(index=Y.index, columns=Y.columns).to_numpy())
        if np.any(np.diff(dmat, axis=1) < 0):
            raise ValueError("처리는 흡수적(한번 처리되면 계속 처리)이어야 합니다.")
        treated_any = dmat.max(axis=1) > 0
        G = np.where(treated_any, dmat.argmax(axis=1), np.inf)
        return Y, times, G

    def run_callaway_santanna(
        self,
        control_group: Literal["never_treated", "not_yet_treated"] = "never_treated",
    ) -> DIDResult:
        """
        Callaway & Sant'Anna (2021) 이질적 처리시점 DID (공변량 없는 무조건부 추정).

        처리 코호트 g(처리시작 기간)와 시점 t 마다
            ATT(g,t) = E[Y_t − Y_b | G=g] − E[Y_t − Y_b | C]
        를 계산한다. 기준시점 b 는 사후(t ≥ g)면 g−1, 사전(t < g)이면 t−1(varying base).
        통제집단 C 는 never-treated 또는 not-yet-treated(G > max(t, b), G ≠ g).

        추론은 지역 단위 영향함수(influence function)와 t 분포로 한다
        (자유도 = 관련 처리 지역 수 − 1).
        코호트당 처리 지역이 1개면 처리집단 분산이 0이 되어 SE가 과소추정되니
        :meth:`run_synthetic_control` 을 쓰라.

        Returns:
            DIDResult
                att: 단순 집계 ATT (사후 셀을 코호트 크기로 가중평균)
                pre_trend_pvalue: 사전 event-time 집계 계수 t 검정 p (본페로니 보정)
                raw_result['att_gt']: g, t, event_time, att, se, n_treated, n_control, post
                raw_result['event_study']: event_time 별 집계 coef, se, ci_low, ci_high
        """
        if control_group not in ("never_treated", "not_yet_treated"):
            raise ValueError("control_group 은 'never_treated' 또는 'not_yet_treated' 입니다.")
        if self.covariates:
            logger.warning("run_callaway_santanna 는 공변량을 사용하지 않습니다 (무조건부 추정).")

        Y, times, G = self._wide_panel()
        Yv = Y.to_numpy(dtype=float)
        n, T = Yv.shape
        if np.any(G == 0):
            logger.warning("첫 기간부터 처리된 지역 %d개는 사전기간이 없어 제외합니다.",
                           int(np.sum(G == 0)))
        cohorts = sorted(int(g) for g in np.unique(G[np.isfinite(G) & (G > 0)]))
        if not cohorts:
            raise ValueError("사전기간이 있는 처리 코호트가 없습니다.")
        if control_group == "never_treated" and not np.any(np.isinf(G)):
            raise ValueError(
                "never-treated 지역이 없습니다. control_group='not_yet_treated' 를 쓰세요.")

        cells, psis = [], []
        used_treated = np.zeros(n, dtype=bool)      # 사후 셀에 실제로 쓰인 처리 지역
        used_control = np.zeros(n, dtype=bool)      # 어떤 셀에서든 통제로 쓰인 지역
        for g in cohorts:
            in_g = G == g
            n_g = int(in_g.sum())
            for t in range(T):
                b = g - 1 if t >= g else t - 1
                if b < 0 or t == b:
                    continue
                if control_group == "never_treated":
                    in_c = np.isinf(G)
                else:
                    in_c = (G > max(t, b)) & (G != g)
                n_c = int(in_c.sum())
                if n_c == 0:
                    continue
                if t >= g:
                    used_treated |= in_g
                used_control |= in_c
                dy = Yv[:, t] - Yv[:, b]
                m_g, m_c = dy[in_g].mean(), dy[in_c].mean()
                # 영향함수. √(n_k/(n_k−1)) 은 표본분산(ddof=1)에 맞춘 소표본 보정이다.
                psi = np.zeros(n)
                psi[in_g] = (n / n_g) * (dy[in_g] - m_g) * np.sqrt(n_g / max(n_g - 1, 1))
                psi[in_c] -= (n / n_c) * (dy[in_c] - m_c) * np.sqrt(n_c / max(n_c - 1, 1))
                cells.append({
                    "g": times[g], "t": times[t], "event_time": t - g,
                    "att": m_g - m_c, "se": float(np.sqrt(psi @ psi) / n),
                    "n_treated": n_g, "n_control": n_c, "post": t >= g,
                })
                psis.append(psi)

        att_gt = pd.DataFrame(cells)
        Psi = np.column_stack(psis)

        cohort_of_cell = att_gt["g"].to_numpy()
        size_of_cohort = dict(zip(att_gt["g"], att_gt["n_treated"]))

        def aggregate(mask: np.ndarray) -> tuple[float, float, int]:
            """코호트 크기 가중 집계. 반환 (계수, SE, t 자유도 = 관련 처리 지역 수 − 1)."""
            w = np.where(mask, att_gt["n_treated"].to_numpy(dtype=float), 0.0)
            w = w / w.sum()
            psi_agg = Psi @ w
            n_units = sum(size_of_cohort[g] for g in set(cohort_of_cell[mask]))
            return (float(w @ att_gt["att"].to_numpy()),
                    float(np.sqrt(psi_agg @ psi_agg) / n), max(n_units - 1, 1))

        def t_inference(coef, se_, dof):
            tc = float(stats.t.ppf(0.975, dof))
            p_ = float(2 * stats.t.sf(abs(coef / se_), dof)) if se_ > 0 else float("nan")
            return (coef - tc * se_, coef + tc * se_), p_

        post = att_gt["post"].to_numpy()
        if not post.any():
            raise ValueError(
                "추정 가능한 사후 ATT(g,t) 셀이 없습니다 (사후 시점에 통제 지역이 없음).")
        att, se, dof = aggregate(post)
        att_ci, p = t_inference(att, se, dof)

        es_rows = []
        for e in sorted(att_gt["event_time"].unique()):
            coef, se_e, dof_e = aggregate((att_gt["event_time"] == e).to_numpy())
            (lo, hi), p_e = t_inference(coef, se_e, dof_e)
            es_rows.append({"event_time": int(e), "coef": coef, "se": se_e,
                            "ci_low": lo, "ci_high": hi, "p_value": p_e})
        es_df = pd.DataFrame(es_rows)

        # 사전추세: 사전 event-time 집계 계수별 t 검정에 본페로니 보정.
        # (셀 수가 지역 수에 비해 많으면 결합 Wald 검정의 공분산 역행렬이 불안정해 과대기각한다.)
        pre_es = es_df[es_df["event_time"] < 0]
        pre_p = float("nan")
        if len(pre_es):
            pre_p = float(min(1.0, len(pre_es) * pre_es["p_value"].min()))

        return DIDResult(
            estimator="did_cs",
            att=att,
            att_se=se,
            att_ci=att_ci,
            p_value=p,
            n_treated=int(used_treated.sum()),
            n_control=int(used_control.sum()),
            n_periods=T,
            pre_trend_pvalue=pre_p,
            raw_result={"att_gt": att_gt, "event_study": es_df,
                        "control_group": control_group},
        )

    def run_synthetic_control(
        self,
        treated_unit: str,
        donor_pool: Optional[list[str]] = None,
        predictor_vars: Optional[list[str]] = None,
        placebo: bool = True,
    ) -> DIDResult:
        """
        Abadie, Diamond & Hainmueller (2010) 합성통제법.

        사전기간 결과변수 경로(와 선택한 공변량의 사전기간 평균)를 가장 잘 재현하는
        통제 지역의 볼록결합(w ≥ 0, Σw = 1)으로 처리 지역을 합성하고,
        사후기간 실제 − 합성 차이(gap)의 평균을 ATT 로 본다.

        추론은 placebo-in-space 순열 검정이다. 각 통제 지역을 가짜 처리지역으로 놓고
        사후/사전 RMSPE 비율을 구해, 실제 처리지역 비율의 순위로 p 값을 계산한다.
        이 방법은 표준오차를 만들지 않으므로 att_se·att_ci 는 NaN 이다.

        Args:
            treated_unit: 처리 지역 코드
            donor_pool: 후보 통제 지역 (기본: treatment==0 인 모든 지역)
            predictor_vars: 매칭에 추가할 공변량 (사전기간 평균, 표준화 후 사용)
            placebo: True 면 placebo 순열 검정 수행

        Returns:
            DIDResult (raw_result: weights, treated_path, synthetic_path, gap,
            pre_rmspe, post_rmspe, placebo_gaps, rmspe_ratios, treatment_time)
        """
        Y = self.df.pivot_table(index=self.time_col, columns=self.unit_col,
                                values=self.outcome, aggfunc="mean").sort_index()
        if treated_unit not in Y.columns:
            raise ValueError(f"처리 지역 '{treated_unit}' 이 데이터에 없습니다.")
        if donor_pool is None:
            controls = self.df.loc[self.df[self.treat_col] == 0, self.unit_col].unique()
            donor_pool = [u for u in Y.columns if u in set(controls)]
        donor_pool = [u for u in donor_pool if u != treated_unit]
        missing = set(donor_pool) - set(Y.columns)
        if missing:
            raise ValueError(f"데이터에 없는 통제 지역: {sorted(missing)}")
        ever_treated = set(self.df.loc[self.df[self.treat_col] == 1, self.unit_col])
        contaminated = sorted(set(donor_pool) & ever_treated)
        if contaminated:
            raise ValueError(
                f"처리집단 지역은 donor 로 쓸 수 없습니다 (사후 결과가 합성 경로를 오염): "
                f"{contaminated}")
        if len(donor_pool) < 2:
            raise ValueError("통제 지역(donor)이 2개 이상 필요합니다.")
        if Y[[treated_unit, *donor_pool]].isna().to_numpy().any():
            raise ValueError("합성통제에는 처리·통제 지역의 균형 패널이 필요합니다.")

        tr_rows = self.df[(self.df[self.unit_col] == treated_unit) & (self.df[self.post_col] == 1)]
        if tr_rows.empty:
            raise ValueError("처리 지역에 post==1 기간이 없습니다.")
        t0 = tr_rows[self.time_col].min()
        pre = Y.index < t0
        if pre.sum() < 2:
            raise ValueError("사전기간이 2기간 이상 필요합니다.")

        def features(unit_cols: list[str]) -> np.ndarray:
            parts = [Y.loc[pre, unit_cols].to_numpy()]
            if predictor_vars:
                pre_df = self.df[self.df[self.time_col] < t0]
                means = pre_df.groupby(self.unit_col)[predictor_vars].mean()
                parts.append(means.loc[unit_cols].to_numpy().T)
            return np.vstack(parts)

        all_units = [treated_unit, *donor_pool]
        F = features(all_units)
        scale = F.std(axis=1, keepdims=True)
        scale[scale == 0] = 1.0
        F = F / scale

        def fit_unit(j: int, pool_idx: list[int]):
            w = _simplex_weights(F[:, j], F[:, pool_idx])
            synth = Y[[all_units[k] for k in pool_idx]].to_numpy() @ w
            gap = Y[all_units[j]].to_numpy() - synth
            pre_rmspe = float(np.sqrt(np.mean(gap[pre] ** 2)))
            post_rmspe = float(np.sqrt(np.mean(gap[~pre] ** 2)))
            return w, synth, gap, pre_rmspe, post_rmspe

        donors_idx = list(range(1, len(all_units)))
        w, synth, gap, pre_rmspe, post_rmspe = fit_unit(0, donors_idx)
        att = float(gap[~pre].mean())
        ratio_treated = post_rmspe / max(pre_rmspe, 1e-12)

        placebo_gaps = pd.DataFrame(index=Y.index)
        ratios = {treated_unit: ratio_treated}
        p_value = float("nan")
        if placebo:
            for j in donors_idx:
                pool = [k for k in donors_idx if k != j]
                _, _, g_j, pre_j, post_j = fit_unit(j, pool)
                placebo_gaps[all_units[j]] = g_j
                ratios[all_units[j]] = post_j / max(pre_j, 1e-12)
            r = np.array(list(ratios.values()))
            p_value = float(np.mean(r >= ratio_treated))

        return DIDResult(
            estimator="synthetic_control",
            att=att,
            att_se=float("nan"),
            att_ci=(float("nan"), float("nan")),
            p_value=p_value,
            n_treated=1,
            n_control=len(donor_pool),
            n_periods=len(Y),
            raw_result={
                "weights": pd.Series(w, index=donor_pool, name="weight").sort_values(
                    ascending=False),
                "treated_path": Y[treated_unit],
                "synthetic_path": pd.Series(synth, index=Y.index, name="synthetic"),
                "gap": pd.Series(gap, index=Y.index, name="gap"),
                "pre_rmspe": pre_rmspe,
                "post_rmspe": post_rmspe,
                "placebo_gaps": placebo_gaps,
                "rmspe_ratios": pd.Series(ratios, name="post_pre_rmspe_ratio"),
                "treatment_time": t0,
            },
        )

    # ------------------------------------------------------------------
    def test_parallel_trends(self) -> dict:
        """
        평행 추세 가정 검정.

        사전 기간(pre-treatment)에 처리·통제 집단 outcome 추세가
        통계적으로 유사한지 검증.

        Returns:
            {'F_stat': float, 'p_value': float, 'pass': bool}
        """
        df = self.df.copy()
        pre = df[df[self.post_col] == 0].copy()
        if pre[self.treat_col].nunique() < 2:
            raise ValueError("사전 기간에 처리·통제 집단이 모두 필요합니다.")

        # 시간 추세 변수
        time_vals = np.sort(pre[self.time_col].unique())
        time_to_idx = {t: i for i, t in enumerate(time_vals)}
        pre["_trend"] = pre[self.time_col].map(time_to_idx).astype(float)
        pre["_treat_x_trend"] = pre[self.treat_col] * pre["_trend"]

        X = pre[[self.treat_col, "_trend", "_treat_x_trend"]].astype(float)
        X = sm.add_constant(X, has_constant="add")
        y = pre[self.outcome].astype(float)
        res = sm.OLS(y, X).fit(
            cov_type="cluster", cov_kwds={"groups": pre[self.unit_col]}
        )

        # 상호작용 계수 = 0 (추세 평행) 검정
        f_test = res.f_test("_treat_x_trend = 0")
        f_stat = float(np.asarray(f_test.fvalue).ravel()[0])
        p_value = float(f_test.pvalue)

        return {
            "F_stat": f_stat,
            "p_value": p_value,
            "pass": bool(p_value > 0.05),
        }

    def goodman_bacon_decomposition(self) -> pd.DataFrame:
        """
        Goodman-Bacon (2021): TWFE DID 계수를 모든 2×2 DID 의 가중평균으로 분해.

        균형 패널, 흡수적 이진 처리, 공변량 없음을 가정한다. 이때
        Σ weight = 1, Σ weight·beta = TWFE 계수 가 정확히 성립한다.

        비교 유형:
            - 'treated_vs_never'          : 처리 코호트 vs 미처리
            - 'earlier_vs_later_control'  : 이른 코호트(처리) vs 아직 처리 전인 늦은 코호트
            - 'later_vs_earlier_treated'  : 늦은 코호트(처리) vs 이미 처리된 이른 코호트
                                            (효과가 시간에 따라 변하면 편향의 원천)

        Returns:
            ['comparison_type', 'treated', 'control', 'weight', 'beta'] DataFrame
        """
        if self.covariates:
            logger.warning("Goodman-Bacon 분해는 공변량을 무시합니다 (공변량 없는 TWFE 기준).")
        Y, times, G = self._wide_panel()
        Yv = Y.to_numpy(dtype=float)
        n, T = Yv.shape
        t_idx = np.arange(T)

        D = (t_idx[None, :] >= G[:, None]).astype(float)
        Dd = D - D.mean(axis=1, keepdims=True) - D.mean(axis=0, keepdims=True) + D.mean()
        V_D = float(np.mean(Dd ** 2))
        if V_D <= 0:
            raise ValueError("처리 변동이 없어 분해할 수 없습니다.")

        groups = {}
        for g in np.unique(G):
            members = G == g
            groups[g] = {
                "share": members.mean(),
                "Dbar": float(np.mean(t_idx >= g)) if np.isfinite(g) else 0.0,
                "Y": Yv[members],
            }

        def ybar(g, lo, hi):
            return float(groups[g]["Y"][:, lo:hi].mean())

        def label(g):
            return "never" if np.isinf(g) else str(times[int(g)])

        rows = []
        timing = sorted(g for g in groups if np.isfinite(g))
        never = [g for g in groups if np.isinf(g)]
        for k in timing:
            gk = int(k)
            nk, Dk = groups[k]["share"], groups[k]["Dbar"]
            for u in never:
                nu = groups[u]["share"]
                nku = nk / (nk + nu)
                w = (nk + nu) ** 2 * nku * (1 - nku) * Dk * (1 - Dk) / V_D
                if w > 0:
                    beta = ((ybar(k, gk, T) - ybar(k, 0, gk))
                            - (ybar(u, gk, T) - ybar(u, 0, gk)))
                    rows.append(("treated_vs_never", label(k), label(u), w, beta))
        for i, k in enumerate(timing):
            for late in timing[i + 1:]:
                gk, gl = int(k), int(late)
                nk, nl = groups[k]["share"], groups[late]["share"]
                Dk, Dl = groups[k]["Dbar"], groups[late]["Dbar"]
                nkl = nk / (nk + nl)
                if Dl < 1:
                    w_k = (((nk + nl) * (1 - Dl)) ** 2 * nkl * (1 - nkl)
                           * ((Dk - Dl) / (1 - Dl)) * ((1 - Dk) / (1 - Dl)) / V_D)
                    if w_k > 0:
                        beta_k = ((ybar(k, gk, gl) - ybar(k, 0, gk))
                                  - (ybar(late, gk, gl) - ybar(late, 0, gk)))
                        rows.append(("earlier_vs_later_control", label(k), label(late),
                                     w_k, beta_k))
                if Dk > 0:
                    w_l = (((nk + nl) * Dk) ** 2 * nkl * (1 - nkl)
                           * (Dl / Dk) * ((Dk - Dl) / Dk) / V_D)
                    if w_l > 0:
                        beta_l = ((ybar(late, gl, T) - ybar(late, gk, gl))
                                  - (ybar(k, gl, T) - ybar(k, gk, gl)))
                        rows.append(("later_vs_earlier_treated", label(late), label(k),
                                     w_l, beta_l))

        return pd.DataFrame(rows, columns=["comparison_type", "treated", "control",
                                           "weight", "beta"])

    # ------------------------------------------------------------------
    def _validate(self) -> None:
        """입력 검증."""
        required = {self.outcome, self.unit_col, self.time_col,
                    self.treat_col, self.post_col, *self.covariates}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"누락 컬럼: {missing}")
        for col in (self.treat_col, self.post_col):
            if not self.df[col].isin([0, 1]).all():
                raise ValueError(f"{col}는 0/1 더미여야 합니다.")
