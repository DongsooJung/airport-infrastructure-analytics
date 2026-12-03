"""시각화와 데이터 로더 테스트."""
import sys
import types

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from airport_di import visualization as viz  # noqa: E402
from airport_di.data_loader import (  # noqa: E402
    CASE_CONFIGS,
    load_boundary_geo,
    load_panel,
    load_synthetic_panel,
)
from airport_di.did import DIDAnalysis  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def panel():
    return load_synthetic_panel(n_treated=1, n_control=12, pre_periods=24, post_periods=12)


@pytest.fixture(scope="module")
def sc_result(panel):
    return DIDAnalysis(panel, "outcome", time_col="period").run_synthetic_control("T000")


# ----------------------------------------------------------------------
# 시각화
# ----------------------------------------------------------------------
class TestVisualization:
    def test_outcome_timeseries(self, panel):
        ax = viz.plot_outcome_timeseries(panel, "outcome", time_col="period", treatment_year=24)
        assert len(ax.get_lines()) == 3                  # 처리·통제 평균 + 처리시점
        with pytest.raises(ValueError):
            viz.plot_outcome_timeseries(panel, "missing", time_col="period")

    def test_event_study_accepts_ci_or_se(self, panel):
        es = DIDAnalysis(panel, "outcome", time_col="period").run_event_study(
            leads=3, lags=3).raw_result["event_study"]
        ax = viz.plot_event_study(es)
        assert ax.get_title().startswith("Event Study")
        _, ax2 = plt.subplots()
        assert viz.plot_event_study(es[["event_time", "coef", "se"]], ax=ax2) is ax2
        with pytest.raises(ValueError):
            viz.plot_event_study(es[["event_time", "coef"]])
        with pytest.raises(ValueError):
            viz.plot_event_study(es[["coef"]])

    def test_synthetic_control_and_placebo(self, sc_result):
        r = sc_result.raw_result
        ax = viz.plot_synthetic_control(r["treated_path"], r["synthetic_path"],
                                        r["treatment_time"])
        assert len(ax.get_lines()) == 3
        with pytest.raises(ValueError):
            viz.plot_synthetic_control(r["treated_path"], r["synthetic_path"].iloc[:-1], 24)
        ax = viz.plot_placebo_test(r["placebo_gaps"], r["gap"],
                                   treatment_period=r["treatment_time"])
        # placebo 12 + 실제 1 + 범례용 1 + 0선 + 처리시점
        assert len(ax.get_lines()) == 12 + 1 + 1 + 2

    def test_dose_response(self):
        rng = np.random.default_rng(0)
        dist = rng.uniform(0, 20, 400)
        df = pd.DataFrame({"dist_to_airport_km": dist,
                           "log_price": 5 + 0.02 * dist + rng.normal(0, 0.05, 400)})
        ax = viz.plot_dose_response(df, n_bins=8)
        smooth = ax.get_lines()[0].get_ydata()
        assert smooth[-1] > smooth[0]                    # 멀어질수록 가격 상승
        with pytest.raises(ValueError):
            viz.plot_dose_response(df, outcome="missing")
        with pytest.raises(ValueError):
            viz.plot_dose_response(df.head(2))


# ----------------------------------------------------------------------
# 데이터 로더
# ----------------------------------------------------------------------
class TestLoadPanel:
    def test_synthetic(self):
        assert {"region_code", "period", "outcome"} <= set(load_panel("synthetic").columns)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="synthetic"):
            load_panel("suwon", data_dir=str(tmp_path))

    def test_reads_and_validates(self, tmp_path, monkeypatch):
        (tmp_path / "suwon_panel.parquet").write_bytes(b"")
        good = pd.DataFrame({"region_code": [41110], "year_month": [202401],
                             "treatment": [1], "post": [0], "y": [1.0]})
        monkeypatch.setattr(pd, "read_parquet", lambda p: good.copy())
        out = load_panel("suwon", data_dir=str(tmp_path))
        assert out["region_code"].iloc[0] == "41110"
        monkeypatch.setattr(pd, "read_parquet", lambda p: good.drop(columns="post"))
        with pytest.raises(ValueError, match="post"):
            load_panel("suwon", data_dir=str(tmp_path))


class TestLoadBoundaryGeo:
    def test_unknown_case(self):
        with pytest.raises(ValueError):
            load_boundary_geo("synthetic")

    def test_requires_geopandas(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "geopandas", None)
        with pytest.raises(ImportError, match="geo"):
            load_boundary_geo("suwon")

    def test_filters_case_regions(self, tmp_path, monkeypatch, caplog):
        path = tmp_path / "sig.gpkg"
        path.write_bytes(b"")
        table = pd.DataFrame({"SIG_CD": ["41110", "41210", "11110", "41220"],
                              "geometry": [None] * 4})
        fake = types.SimpleNamespace(read_file=lambda p: table.copy())
        monkeypatch.setitem(sys.modules, "geopandas", fake)
        out = load_boundary_geo("suwon", path=str(path))
        assert dict(zip(out.region_code, out.role)) == {
            "41110": "treatment", "41210": "control", "41220": "control"}
        assert "41115" in caplog.text                    # 경계 파일에 없는 코드 경고
        with pytest.raises(ValueError, match="code_col"):
            load_boundary_geo("suwon", path=str(path), code_col="ADM_CD")
        with pytest.raises(FileNotFoundError):
            load_boundary_geo("suwon", path=str(tmp_path / "none.gpkg"))

    def test_case_configs(self):
        assert CASE_CONFIGS["gimpo"].treatment_year is None
        assert CASE_CONFIGS["suwon"].treatment_year == 2025
