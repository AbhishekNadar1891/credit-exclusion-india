"""Streamlit dashboard. Reads ONLY aggregated outputs in reports/ — never raw microdata —
so it is safe to deploy publicly (e.g. Streamlit Community Cloud).

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

REPORTS = Path(os.getenv("REPORTS_DIR", Path(__file__).resolve().parents[1] / "reports"))

st.set_page_config(page_title="Credit exclusion in India", layout="wide")


def load_csv(rel: str) -> pd.DataFrame | None:
    p = REPORTS / rel
    return pd.read_csv(p) if p.exists() else None


def load_json(rel: str) -> dict | None:
    p = REPORTS / rel
    return json.loads(p.read_text()) if p.exists() else None


st.title("Who depends on informal credit in India?")
st.caption(
    "Household-level analysis of NSS AIDIS (All India Debt & Investment Survey) microdata. "
    "A household is *informal-dependent* if most of its outstanding cash debt is owed to "
    "moneylenders, landlords, traders, relatives or other non-institutional lenders. "
    "All population figures use survey weights."
)

head = load_json("insights/headline.json")
if head is None:
    st.warning("No reports yet — run `make pipeline` first.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Households with a cash loan", f"{head['share_indebted']:.0%}")
c2.metric("…of which informal-dependent", f"{head['share_informal_dependent_among_indebted']:.0%}")
c3.metric(
    "Est. informal-dependent households", f"{head['est_informal_dependent_households'] / 1e7:.1f} crore"
)
mp = head.get("moneylender_premium_pp")
c4.metric("Moneylender premium vs banks", f"+{mp:.0f} pp" if mp == mp and mp is not None else "n/a")

tab1, tab2, tab3, tab4 = st.tabs(["Where", "Cost of informality", "Model", "Monitoring"])

with tab1:
    by_state = load_csv("insights/by_state.csv")
    if by_state is not None:
        st.subheader("Informal-credit dependence among indebted households, by state")
        s = by_state.dropna(subset=["share_informal_dependent"]).set_index("state")
        st.bar_chart(s["share_informal_dependent"].sort_values(ascending=False), horizontal=True, height=600)
        st.caption("States with fewer than 50 indebted sampled households are hidden.")
    col_a, col_b = st.columns(2)
    for col, name, title in [(col_a, "by_sector", "By sector"), (col_b, "by_hh_type", "By household type")]:
        t = load_csv(f"insights/{name}.csv")
        if t is not None:
            col.subheader(title)
            col.dataframe(t, hide_index=True, use_container_width=True)

with tab2:
    prem = load_csv("insights/informality_premium.csv")
    rates = load_csv("insights/interest_by_lender.csv")
    st.subheader("Interest-rate premium over banks for comparable loans")
    st.caption(
        "Weighted least squares on interest-bearing loans, controlling for purpose, tenure, "
        "security, loan size, household consumption quintile, sector and state. "
        "95% CIs clustered by village/block."
    )
    if prem is not None:
        st.bar_chart(prem.set_index("lender_group")["premium_pp_vs_bank"], horizontal=True)
        st.dataframe(prem, hide_index=True, use_container_width=True)
    if rates is not None:
        st.subheader("Raw interest rates by lender type")
        st.dataframe(rates, hide_index=True, use_container_width=True)

with tab3:
    metrics = load_json("metrics.json")
    if metrics:
        st.subheader("Model comparison (held-out villages/blocks)")
        m = pd.DataFrame(metrics).T
        cols = [c for c in ["roc_auc", "pr_auc", "brier", "f1", "threshold", "roc_auc_weighted"] if c in m]
        st.dataframe(m[cols].astype(float).round(3), use_container_width=True)
    imp = load_csv("feature_importance.csv")
    if imp is not None:
        st.subheader("What drives informal dependence (mean |SHAP|)")
        st.bar_chart(imp.set_index(imp.columns[0]).iloc[:15, 0], horizontal=True)
    fair = load_csv("fairness.csv")
    if fair is not None:
        st.subheader("Fairness audit")
        st.caption("Religion and social group are not model inputs; this checks for proxy effects.")
        st.dataframe(fair, hide_index=True, use_container_width=True)

with tab4:
    drift = load_json("drift/drift_report.json")
    decision = load_json("retrain_decision.json")
    if drift:
        st.subheader(f"Drift check: {drift['verdict']}")
        st.write(f"Reference `{drift['reference']}` vs current `{drift['current']}`")
        st.dataframe(pd.DataFrame(drift["features"]), hide_index=True, use_container_width=True)
    if decision:
        st.subheader("Last retraining decision")
        st.json(decision)
    if not (drift or decision):
        st.info("Run `make drift` / `make retrain` to populate this tab.")
