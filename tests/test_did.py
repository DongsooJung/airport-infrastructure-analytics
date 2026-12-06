"""DID 추정기 단위 테스트.

참값이 알려진 합성 패널과 수학적 항등식으로 검증한다.
    - 단일 처리시점: TWFE·이벤트스터디·CS 가 효과 −0.05 를 복원, CS 는 손계산 2×2 DID 와 일치
    - 처리시점 이질 + 동태적 효과: TWFE 는 편향, CS 는 참값 복원
    - Goodman-Bacon: Σ weight = 1, Σ weight·beta = TWFE 계수 (정확한 항등식)
    - 합성통제: 볼록결합으로 만든 처리지역의 가중치 복원, placebo 순열 p
"""
import numpy as np
import pandas as pd
import pytest

import airport_di
from airport_di.data_loader import load_staggered_panel, load_synthetic_panel
from airport_di.did import DIDAnalysis, DIDResult

TRUE_EFFECT = -0.05


@pytest.fixture
def synthetic_panel():
    """treatment_effect=-0.05의 합성 패널."""
    return load_synthetic_panel(
        n_treated=5, n_control=30, pre_periods=60, post_periods=24,
        treatment_effect=TRUE_EFFECT, seed=42,
    )


def make_did(panel):
    return DIDAnalysis(
        panel,
        outcome="outcome",
        unit_col="region_code",
        time_col="period",
        treat_col="treatment",
        post_col="post",
    )


# ----------------------------------------------------------------------
# 합성 패널
# ----------------------------------------------------------------------
class TestSyntheticPanel:
    def test_columns(self, synthetic_panel):
        for c in ["region_code", "period", "treatment", "post", "outcome"]:
            assert c in synthetic_panel.columns

    def test_treatment_binary(self, synthetic_panel):
        assert set(synthetic_panel["treatment"].unique()) <= {0, 1}

    def test_post_only_after_threshold(self, synthetic_panel):
        # post==1 은 period>=60 에서만
        assert (synthetic_panel.loc[synthetic_panel["post"] == 1, "period"] >= 60).all()

    def test_reproducible(self):
        a = load_synthetic_panel(seed=1)
        b = load_synthetic_panel(seed=1)
        pd.testing.assert_frame_equal(a, b)


# ----------------------------------------------------------------------
# TWFE
# ----------------------------------------------------------------------
class TestTWFE:
    def test_recovers_known_effect(self, synthetic_panel):
        """합성 데이터에서 처리효과 -0.05를 ±0.01 오차로 추정."""
        did = make_did(synthetic_panel)
        res = did.run_twfe()
        assert abs(res.att - TRUE_EFFECT) < 0.01
        assert res.p_value < 0.05

    def test_result_structure(self, synthetic_panel):
        did = make_did(synthetic_panel)
        res = did.run_twfe()
        assert isinstance(res, DIDResult)
        assert res.estimator == "twfe"
        assert res.n_treated == 5
        assert res.n_control == 30
        assert res.att_ci[0] <= res.att <= res.att_ci[1]

    def test_summary_runs(self, synthetic_panel):
        did = make_did(synthetic_panel)
        res = did.run_twfe()
        s = res.summary()
        assert "ATT" in s and "twfe" in s

    def test_clustered_se_differs_from_iid(self, synthetic_panel):
        did = make_did(synthetic_panel)
        res_cluster = did.run_twfe(cluster_se=True)
        res_iid = did.run_twfe(cluster_se=False)
        # 두 방식의 점추정은 같고 SE는 다름
        assert res_cluster.att == pytest.approx(res_iid.att, rel=1e-9)
        assert res_cluster.att_se != pytest.approx(res_iid.att_se, rel=1e-6)


# ----------------------------------------------------------------------
# Event Study
# ----------------------------------------------------------------------
class TestEventStudy:
    def test_pre_treatment_coefs_near_zero(self, synthetic_panel):
        """처리 이전(event_time<0) 계수는 0 근처 (평행 추세)."""
        did = make_did(synthetic_panel)
        res = did.run_event_study(leads=4, lags=8)
        es = res.raw_result["event_study"]
        pre = es[es["event_time"] < 0]
        assert pre["coef"].abs().max() < 0.02

    def test_post_treatment_negative(self, synthetic_panel):
        """처리 이후(event_time>=0) 계수는 음수 효과를 반영."""
        did = make_did(synthetic_panel)
        res = did.run_event_study(leads=4, lags=8)
        es = res.raw_result["event_study"]
        post = es[es["event_time"] >= 0]
        assert post["coef"].mean() < 0
        assert abs(res.att - TRUE_EFFECT) < 0.02


# ----------------------------------------------------------------------
# 평행추세 검정
# ----------------------------------------------------------------------
class TestParallelTrends:
    def test_parallel_trends_pass(self, synthetic_panel):
        """평행추세를 만족하는 DGP → 검정 통과 (p>0.05)."""
        did = make_did(synthetic_panel)
        result = did.test_parallel_trends()
        assert "p_value" in result and "pass" in result
        assert result["pass"] is True

    def test_parallel_trends_detects_violation(self):
        """처리집단에 사전 추세를 주입하면 검정이 위반을 감지."""
        panel = load_synthetic_panel(
            n_treated=5, n_control=30, pre_periods=60, post_periods=24,
            treatment_effect=-0.05, seed=42,
        )
        # 처리집단에 사전기간 차등 추세 주입
        mask = panel["treatment"] == 1
        panel.loc[mask, "outcome"] += 0.01 * panel.loc[mask, "period"]
        did = make_did(panel)
        result = did.test_parallel_trends()
        assert result["pass"] is False


# ----------------------------------------------------------------------
# 입력 검증
# ----------------------------------------------------------------------
class TestValidation:
    def test_missing_column_raises(self, synthetic_panel):
        with pytest.raises(ValueError):
            DIDAnalysis(synthetic_panel, outcome="nonexistent")

    def test_non_binary_treatment_raises(self, synthetic_panel):
        bad = synthetic_panel.copy()
        bad["treatment"] = 2
        with pytest.raises(ValueError):
            make_did(bad)


# ----------------------------------------------------------------------
# 처리시점이 다른 패널
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def staggered():
    df = load_staggered_panel(seed=42)
    truth = df.loc[(df["treatment"] == 1) & (df["post"] == 1), "true_effect"].mean()
    return df, truth


def make_stag(df):
    return DIDAnalysis(df, outcome="outcome", time_col="period")


def test_public_api():
    assert airport_di.__version__ == "0.2.0"
    for name in ["DIDAnalysis", "DIDResult", "load_panel", "load_staggered_panel",
                 "load_synthetic_panel", "load_boundary_geo", "CASE_CONFIGS"]:
        assert hasattr(airport_di, name)


class TestStaggeredPanel:
    def test_structure(self, staggered):
        df, _ = staggered
        assert {"cohort", "true_effect"} <= set(df.columns)
        assert sorted(df.loc[df.cohort >= 0, "cohort"].unique()) == [6, 10, 14]
        assert (df.loc[df["post"] == 0, "true_effect"] == 0).all()
        assert (df.loc[df.cohort == -1, "post"] == 0).all()

    def test_post_is_unit_specific(self, staggered):
        df, _ = staggered
        treated = df[df.cohort >= 0]
        assert ((treated["period"] >= treated["cohort"]) == (treated["post"] == 1)).all()


class TestCallawaySantAnna:
    def test_recovers_truth_where_twfe_is_biased(self, staggered):
        df, truth = staggered
        did = make_stag(df)
        cs = did.run_callaway_santanna()
        twfe = did.run_twfe()
        assert cs.att == pytest.approx(truth, abs=0.005)
        assert cs.att_ci[0] <= truth <= cs.att_ci[1]
        assert abs(twfe.att - truth) > 0.008          # 이미 처리된 집단을 통제로 쓴 편향
        assert cs.estimator == "did_cs" and cs.p_value < 0.05

    def test_not_yet_treated(self, staggered):
        df, truth = staggered
        cs = make_stag(df).run_callaway_santanna(control_group="not_yet_treated")
        assert cs.att == pytest.approx(truth, abs=0.005)
        assert cs.raw_result["control_group"] == "not_yet_treated"

    def test_event_study_tracks_true_dynamics(self, staggered):
        df, _ = staggered
        es = make_stag(df).run_callaway_santanna().raw_result["event_study"]
        treated = df[df.cohort >= 0].assign(e=lambda d: d.period - d.cohort)
        true_es = treated.groupby("e")["true_effect"].mean()
        merged = es.set_index("event_time").join(true_es.rename("truth"))
        assert np.all(np.abs(merged["coef"] - merged["truth"]) < 0.02)
        assert {"se", "ci_low", "ci_high", "p_value"} <= set(es.columns)

    def test_matches_manual_2x2_with_single_timing(self, synthetic_panel):
        cs = make_did(synthetic_panel).run_callaway_santanna()
        wide = synthetic_panel.pivot(index="region_code", columns="period", values="outcome")
        treated = wide.index.str.startswith("T")
        diffs = wide.loc[:, 60:].sub(wide[59], axis=0)
        manual = (diffs[treated].mean() - diffs[~treated].mean()).mean()
        assert cs.att == pytest.approx(manual, abs=1e-12)
        assert abs(cs.att - TRUE_EFFECT) < 0.01

    def test_att_gt_table(self, staggered):
        att_gt = make_stag(staggered[0]).run_callaway_santanna().raw_result["att_gt"]
        assert {"g", "t", "event_time", "att", "se", "n_treated", "n_control",
                "post"} <= set(att_gt.columns)
        assert set(att_gt["g"]) == {6, 10, 14}
        assert (att_gt["se"] > 0).all()

    def test_pre_trend_passes_and_detects_violation(self, staggered):
        df, _ = staggered
        assert make_stag(df).run_callaway_santanna().pre_trend_pvalue > 0.05
        bad = df.copy()
        late = bad["cohort"] == 14
        bad.loc[late, "outcome"] += 0.02 * bad.loc[late, "period"]   # 처리 전 차등추세
        assert make_stag(bad).run_callaway_santanna().pre_trend_pvalue < 0.01

    def test_input_errors(self, staggered):
        df, _ = staggered
        with pytest.raises(ValueError):
            make_stag(df).run_callaway_santanna(control_group="everyone")
        with pytest.raises(ValueError, match="never-treated"):
            make_stag(df[df.cohort >= 0]).run_callaway_santanna()
        with pytest.raises(ValueError, match="균형"):
            make_stag(df.iloc[1:]).run_callaway_santanna()
        bad = df.copy()
        bad.loc[(bad.cohort == 6) & (bad.period == 15), "post"] = 0      # 처리 해제
        with pytest.raises(ValueError, match="흡수"):
            make_stag(bad).run_callaway_santanna()

    def test_sample_counts_reflect_cells_used(self, staggered):
        df, _ = staggered
        all_treated = df[df.cohort >= 0]                      # never-treated 없음
        cs = make_stag(all_treated).run_callaway_santanna(control_group="not_yet_treated")
        # 마지막 코호트(14기)는 사후에 아직 처리 안 된 통제가 없어 사후 셀이 없다
        assert cs.n_treated == 20
        assert cs.n_control > 0
        assert set(cs.raw_result["att_gt"].query("post")["g"]) == {6, 10}
        never = make_stag(df).run_callaway_santanna()
        assert never.n_treated == 30 and never.n_control == 20

    def test_no_post_cells_raises(self, staggered):
        df, _ = staggered
        last_only = df[df.cohort == 14]
        with pytest.raises(ValueError):
            make_stag(last_only).run_callaway_santanna(control_group="not_yet_treated")

    def test_always_treated_units_are_dropped(self, staggered, caplog):
        df, truth = staggered
        always = df[df.region_code == "U000"].assign(region_code="ALWAYS", post=1)
        cs = make_stag(pd.concat([df, always])).run_callaway_santanna()
        assert "제외" in caplog.text
        assert cs.att == pytest.approx(truth, abs=0.005)


class TestGoodmanBacon:
    def test_decomposition_identity(self, staggered):
        did = make_stag(staggered[0])
        table = did.goodman_bacon_decomposition()
        twfe = did.run_twfe().att
        assert table["weight"].sum() == pytest.approx(1.0, abs=1e-10)
        assert (table["weight"] * table["beta"]).sum() == pytest.approx(twfe, abs=1e-10)
        assert set(table["comparison_type"]) == {
            "treated_vs_never", "earlier_vs_later_control", "later_vs_earlier_treated"}
        assert (table["weight"] > 0).all()

    def test_forbidden_comparisons_carry_bias(self, staggered):
        df, truth = staggered
        table = make_stag(df).goodman_bacon_decomposition()
        forbidden = table[table["comparison_type"] == "later_vs_earlier_treated"]
        # 동태적 효과가 커지면 이미 처리된 통제의 변화가 차감되어 효과가 과소추정된다
        assert (forbidden["beta"] > truth).all()

    def test_single_timing_is_one_comparison(self, synthetic_panel):
        did = make_did(synthetic_panel)
        table = did.goodman_bacon_decomposition()
        assert len(table) == 1
        assert table["weight"].iloc[0] == pytest.approx(1.0)
        assert table["beta"].iloc[0] == pytest.approx(did.run_twfe().att, abs=1e-10)

    def test_no_treatment_variation(self, synthetic_panel):
        panel = synthetic_panel.assign(treatment=0)
        with pytest.raises(ValueError):
            make_did(panel).goodman_bacon_decomposition()


@pytest.fixture(scope="module")
def sc_panel():
    return load_synthetic_panel(n_treated=1, n_control=30, treatment_effect=-0.05, seed=42)


class TestSyntheticControl:
    def test_recovers_effect(self, sc_panel):
        res = make_did(sc_panel).run_synthetic_control("T000")
        assert res.estimator == "synthetic_control"
        assert res.att == pytest.approx(-0.05, abs=0.01)
        w = res.raw_result["weights"]
        assert w.sum() == pytest.approx(1.0) and (w >= 0).all()
        assert res.n_treated == 1 and res.n_control == 30
        assert np.isnan(res.att_se)
        assert "CI" not in res.summary()

    def test_placebo_p_value_is_rank_based(self, sc_panel):
        res = make_did(sc_panel).run_synthetic_control("T000")
        ratios = res.raw_result["rmspe_ratios"]
        assert len(ratios) == 31
        assert res.p_value == pytest.approx(np.mean(ratios >= ratios["T000"]))
        assert res.p_value == pytest.approx(1 / 31)       # 실제 처리지역이 가장 극단
        assert res.raw_result["placebo_gaps"].shape == (84, 30)

    def test_recovers_convex_weights(self, sc_panel):
        panel = sc_panel.copy()
        wide = panel.pivot(index="period", columns="region_code", values="outcome")
        fake = 0.7 * wide["C001"] + 0.3 * wide["C002"]
        fake.loc[60:] -= 0.1
        mask = panel.region_code == "T000"
        panel.loc[mask, "outcome"] = panel.loc[mask, "period"].map(fake).to_numpy()
        res = make_did(panel).run_synthetic_control("T000", placebo=False)
        w = res.raw_result["weights"]
        assert w["C001"] == pytest.approx(0.7, abs=0.02)
        assert w["C002"] == pytest.approx(0.3, abs=0.02)
        assert res.raw_result["pre_rmspe"] < 1e-3
        assert res.att == pytest.approx(-0.1, abs=1e-3)
        assert np.isnan(res.p_value)

    def test_predictor_vars(self, sc_panel):
        panel = sc_panel.assign(pop=lambda d: d["outcome"] * 2)
        did = DIDAnalysis(panel, outcome="outcome", time_col="period", covariates=["pop"])
        res = did.run_synthetic_control("T000", donor_pool=[f"C{i:03d}" for i in range(1, 11)],
                                        predictor_vars=["pop"], placebo=False)
        assert res.n_control == 10
        assert res.att == pytest.approx(-0.05, abs=0.02)

    def test_input_errors(self, sc_panel):
        did = make_did(sc_panel)
        with pytest.raises(ValueError):
            did.run_synthetic_control("NOPE")
        with pytest.raises(ValueError):
            did.run_synthetic_control("T000", donor_pool=["C001"])
        with pytest.raises(ValueError):
            did.run_synthetic_control("T000", donor_pool=["C001", "ZZZ"])
        never_post = sc_panel.assign(post=np.where(sc_panel.region_code == "T000", 0,
                                                   sc_panel["post"]))
        with pytest.raises(ValueError, match="post"):
            make_did(never_post).run_synthetic_control("T000")
        early = sc_panel.assign(post=np.where(sc_panel.region_code == "T000", 1,
                                              sc_panel["post"]))
        with pytest.raises(ValueError, match="사전기간"):
            make_did(early).run_synthetic_control("T000")
        two_treated = load_synthetic_panel(n_treated=2, n_control=10, seed=1)
        with pytest.raises(ValueError, match="donor"):
            make_did(two_treated).run_synthetic_control("T000", donor_pool=["T001", "C002", "C003"])
        unbalanced = sc_panel[~((sc_panel.region_code == "C005") & (sc_panel.period == 3))]
        with pytest.raises(ValueError, match="균형"):
            make_did(unbalanced).run_synthetic_control("T000")


class TestEventStudyExtended:
    def test_inference_fields(self, synthetic_panel):
        res = make_did(synthetic_panel).run_event_study(leads=4, lags=8)
        assert res.att_se > 0 and res.att_ci[0] < res.att < res.att_ci[1]
        assert res.p_value < 0.05
        assert 0.0 <= res.pre_trend_pvalue <= 1.0
        assert "se" in res.raw_result["event_study"].columns

    def test_few_treated_clusters_flag(self, synthetic_panel, caplog):
        res = make_did(synthetic_panel).run_event_study()
        assert res.raw_result["few_treated_clusters"] is True
        assert "MacKinnon" in caplog.text

    def test_unit_specific_timing(self, staggered):
        res = make_stag(staggered[0]).run_event_study(leads=3, lags=3)
        assert res.n_treated == 30 and res.n_control == 20
        assert res.raw_result["few_treated_clusters"] is False
        es = res.raw_result["event_study"]
        assert es.loc[es.event_time == 0, "coef"].iloc[0] < -0.05

    def test_covariates_and_validation(self, synthetic_panel):
        panel = synthetic_panel.assign(x=np.random.default_rng(0).normal(size=len(synthetic_panel)))
        res = DIDAnalysis(panel, "outcome", time_col="period", covariates=["x"]).run_event_study()
        assert abs(res.att - TRUE_EFFECT) < 0.02
        with pytest.raises(ValueError):
            DIDAnalysis(panel, "outcome", time_col="period", covariates=["missing"])
        with pytest.raises(ValueError):
            make_did(panel.assign(post=0)).run_event_study()
        with pytest.raises(ValueError):
            make_did(panel.assign(post=2))
