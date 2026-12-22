"""Executive app. Run:  streamlit run app.py"""
import json
import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st
from src import config as c
from src.scenario import baseline, load_elasticity, simulate

st.set_page_config(page_title="Transit fare & service impact", layout="wide")
COLORS = {"METRO": "#1F5FA8", "RAIL": "#D9822B", "SUBURB": "#4B8B5A"}
NAMES = {k: v["name"] for k, v in c.AGENCIES.items()}


@st.cache_data
def table(sql):
    con = duckdb.connect(str(c.DB), read_only=True); df = con.execute(sql).df(); con.close(); return df


@st.cache_data
def scenario_inputs(): return baseline(), load_elasticity()


def result(name): return json.loads((c.RESULTS / f"{name}.json").read_text())


st.title("Transit fare & service impact")
st.caption("Synthetic data, fictional agencies. No real riders, cards or operators.")
what_if, usage, settle, health = st.tabs(["What-if simulator", "Fare-card usage", "Agency settlement", "Model health"])

with what_if:
    base, el = scenario_inputs()
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        agency = st.selectbox("Agency", ["All agencies", *NAMES], format_func=lambda a: NAMES.get(a, a))
        fare = st.slider("Fare change", -15, 15, 5, format="%d%%") / 100
        cut = st.slider("Service reduction", 0, 60, 0, format="%d%%") / 100
        weeks = st.slider("Duration in weeks", 1, 26, 4)
    d = simulate(base if agency == "All agencies" else base[base.agency_id == agency], el, fare, cut)
    r0, r1 = d.revenue.sum() * weeks, d.revenue_expected.sum() * weeks
    lo, hi = d.revenue_low.sum() * weeks, d.revenue_high.sum() * weeks
    t0, t1 = d.taps.sum() * weeks, d.taps_expected.sum() * weeks
    with right:
        a, b = st.columns(2)
        a.metric("Projected fare revenue", f"${r1:,.0f}", f"{r1 / r0 - 1:+.1%} vs today")
        b.metric("Projected taps", f"{t1:,.0f}", f"{t1 / t0 - 1:+.1%} vs today")
        st.write(f"Revenue change is likely between **{lo / r0 - 1:+.1%}** and **{hi / r0 - 1:+.1%}** "
                 "(every segment at the low or high end of its 95% interval, so a cautious range).")
        s = d.groupby("segment")[["taps", "taps_expected"]].sum()
        s = ((s.taps_expected / s.taps - 1) * 100).round(1).rename("change").reset_index()
        fig = px.bar(s, x="change", y="segment", orientation="h", text="change", labels={"change": "Change in taps, %", "segment": ""},
                     title="Who changes behaviour most", color_discrete_sequence=["#1F5FA8"])
        fig.update_traces(texttemplate="%{text:+.1f}%"); fig.update_layout(height=320)
        st.plotly_chart(fig, width="stretch")
    st.caption("Assumes behaviour seen in +6% to +10% fare rises holds here. Larger changes are extrapolation.")

with usage:
    u = table("SELECT date_trunc('week', date)::DATE AS week, agency_id, sum(taps) AS taps FROM mart_route_day GROUP BY ALL ORDER BY 1")
    fig = px.line(u, x="week", y="taps", color="agency_id", color_discrete_map=COLORS, title="Weekly taps by agency",
                  labels={"week": "", "taps": "Taps", "agency_id": ""})
    fig.update_yaxes(rangemode="tozero"); st.plotly_chart(fig, width="stretch")
    k = table("""SELECT month, sum(capped_cards) / sum(active_cards) * 100 AS pct FROM mart_card_usage
                 WHERE agency_id = 'METRO' GROUP BY 1 ORDER BY 1""")
    fig = px.bar(k, x="month", y="pct", title="Metro cards that reached the monthly fare cap", labels={"month": "", "pct": "% of active cards"},
                 color_discrete_sequence=["#1F5FA8"])
    st.plotly_chart(fig, width="stretch")

with settle:
    months = table("SELECT DISTINCT month FROM mart_settlement ORDER BY 1 DESC").month
    m = st.selectbox("Month", months, format_func=lambda x: pd.Timestamp(x).strftime("%B %Y"))
    s = table("SELECT * FROM mart_settlement"); s = s[s.month == m].drop(columns="month")
    s["agency_id"] = s.agency_id.map(NAMES)
    cols = {"agency_id": "Agency", "taps": "Taps", "gross_fare_value": "Gross fare value", "collected_from_riders": "Collected from riders",
            "transfer_reimbursement": "Transfer reimbursement", "fare_cap_discount": "Fare-cap discount",
            "processing_fee": "Processing fee", "net_settlement": "Net settlement"}
    s = s[list(cols)].rename(columns=cols)
    money = {x: st.column_config.NumberColumn(format="dollar") for x in list(cols.values())[2:]}
    st.dataframe(s, hide_index=True, width="stretch", column_config=money | {"Taps": st.column_config.NumberColumn(format="localized")})
    st.caption("Gross fare value = collected + transfer reimbursement + fare-cap discount. The pipeline stops if this does not balance. "
               "The 4% processing fee is illustrative.")

with health:
    f, dr = result("forecast"), result("drift")
    st.metric("Forecast error on 17 unseen weeks (WAPE)", f"{f['test_wape']['lightgbm']:.1%}",
              f"{-f['reduction_vs_best_baseline']:.0%} vs Holt-Winters ({f['test_wape']['holt_winters']:.1%})", delta_color="inverse")
    pick = st.radio("Drift test", ["slide", "step", "none"], horizontal=True,
                    format_func={"slide": "4% of riders lost weekly", "step": "30% lost overnight", "none": "No shock"}.get)
    w = pd.DataFrame(dr["scenarios"][pick]["weeks"]).rename(columns={"frozen_wape": "Never retrained", "monitored_wape": "Monitored"})
    fig = px.line(w, x="week", y=["Never retrained", "Monitored"], title="Weekly forecast error", labels={"value": "WAPE", "week": "", "variable": ""},
                  color_discrete_sequence=["#8A8F98", "#1F5FA8"])
    fig.add_hline(y=dr["alarm_threshold"], line_dash="dash", annotation_text="alarm threshold")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero"); st.plotly_chart(fig, width="stretch")
    st.dataframe(table("SELECT batch_month, raw_rows, quarantined_rows, status FROM quality_log ORDER BY 1 DESC"), hide_index=True, width="stretch")
