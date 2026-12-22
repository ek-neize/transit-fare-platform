"""Run after the pipeline:  python -m pytest -q"""
import duckdb
import numpy as np
import pandas as pd
import pytest
from src import config as c, warehouse
from src.drift import psi
from src.forecast import FEATURES, add_features, wape
from src.scenario import baseline, load_elasticity, simulate


@pytest.fixture
def con():
    k = duckdb.connect(str(c.DB), read_only=True); yield k; k.close()


def test_wape_by_hand():
    assert wape([100, 100], [90, 120]) == pytest.approx(.15)


def test_psi_is_zero_for_same_data_and_large_for_a_shift():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < .001 and psi(x, x + 1) > .25


def test_no_raw_card_number_in_the_warehouse(con):
    keys = con.execute("SELECT card_key FROM dim_card").df().card_key
    assert keys.str.fullmatch("[0-9a-f]{64}").all()
    names = con.execute("SELECT column_name FROM information_schema.columns").df().column_name
    assert "card_number" not in set(names)


def test_grain_one_row_per_tap(con):
    n, u = con.execute("SELECT count(*), count(DISTINCT tap_id) FROM fact_fare_transactions").fetchone()
    assert n == u


def test_every_fact_row_finds_its_dimensions(con):
    lost = con.execute("""SELECT count(*) FROM fact_fare_transactions f LEFT JOIN dim_card k USING (card_key)
        LEFT JOIN dim_route r USING (route_id) LEFT JOIN dim_date d USING (date)
        WHERE k.card_key IS NULL OR r.route_id IS NULL OR d.date IS NULL""").fetchone()[0]
    assert lost == 0


def test_reloading_a_month_changes_nothing(tmp_path, monkeypatch):
    copy = tmp_path / "copy.duckdb"; copy.write_bytes(c.DB.read_bytes())
    k = duckdb.connect(str(copy)); q = "SELECT count(*), sum(fare_paid) FROM fact_fare_transactions"
    before = k.execute(q).fetchone(); warehouse.load_month(k, "2026-03")
    assert k.execute(q).fetchone() == before; k.close()


def test_quality_gate_stops_a_bad_file(tmp_path, monkeypatch):
    copy = tmp_path / "copy.duckdb"; copy.write_bytes(c.DB.read_bytes())
    bad = pd.read_parquet(c.RAW / "taps_2026-03.parquet"); bad.loc[bad.index[::10], "fare_paid"] = -5
    bad.to_parquet(tmp_path / "taps_2026-03.parquet"); monkeypatch.setattr(c, "RAW", tmp_path)
    k = duckdb.connect(str(copy))
    with pytest.raises(warehouse.QualityGateError): warehouse.load_month(k, "2026-03")
    k.close()


def test_features_do_not_peek_at_the_future(con):
    """Scramble one week. No feature for that same week may change."""
    df = con.execute("SELECT * FROM mart_route_day").df(); week = pd.Timestamp("2026-06-01")
    other = df.copy(); m = other.date >= week
    other.loc[m, "taps"] = 1; other.loc[m, "service_reduction"] = .9
    pick = lambda d: d[d.week == week].sort_values(["route_id", "date"])[FEATURES].to_numpy(float)
    np.testing.assert_allclose(pick(add_features(df)), pick(add_features(other)))


def test_scenario_makes_sense():
    b, e = baseline(), load_elasticity()
    same = simulate(b, e); assert np.allclose(same.revenue, same.revenue_expected)
    for f in (-.1, .1):
        d = simulate(b, e, f, .2)
        assert (d.revenue_low <= d.revenue_expected).all() and (d.revenue_expected <= d.revenue_high).all()
    assert simulate(b, e, 0, .3).taps_expected.sum() < b.taps.sum()
