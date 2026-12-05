import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def test_dashboard_without_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert any("No reports yet" in w.value for w in at.warning)


def test_dashboard_renders_reports(tmp_path, monkeypatch):
    ins = tmp_path / "insights"
    ins.mkdir()
    (ins / "headline.json").write_text(
        json.dumps(
            {
                "share_indebted": 0.35,
                "share_informal_dependent_among_indebted": 0.3,
                "est_informal_dependent_households": 2.5e7,
                "moneylender_premium_pp": 22.0,
            }
        )
    )
    pd.DataFrame({"state": ["Bihar", "Kerala"], "share_informal_dependent": [0.4, 0.1]}).to_csv(
        ins / "by_state.csv", index=False
    )
    pd.DataFrame({"lender_group": ["moneylender"], "premium_pp_vs_bank": [22.0]}).to_csv(
        ins / "informality_premium.csv", index=False
    )
    (tmp_path / "metrics.json").write_text(json.dumps({"logistic": {"roc_auc": 0.8, "pr_auc": 0.6}}))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert at.metric[0].value == "35%"
