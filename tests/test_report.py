"""Rendering the dashboard, Markdown report and README block from a small summary."""
import json

from src import report

SUMMARY = {
    "generated_at": "2026-12-03 12:00 UTC",
    "versions": {"tfx": "1.15.1", "ml-metadata": "1.15.0"},
    "data": {"splits": {"train (Feb-Sep)": {"rows": 10, "months": ["Feb"], "purchase_rate": 0.1},
                        "new batch (Oct-Dec)": {"rows": 5, "months": ["Nov"], "purchase_rate": 0.2}}},
    "inventory": {"artifacts": {"Schema": 2}, "executions": {"SchemaGen": 1}, "contexts": 2},
    "changes": [{"feature": "Month", "change": "domain", "before": "7 values",
                 "after": "12 values", "reason": "Months are a closed set | test"}],
    "iterations": [
        {"label": "Iteration 1: inferred schema", "schema_version": "v1 inferred", "schema_id": 4,
         "environment": "none", "iteration": 1, "drift": [],
         "anomalies": [{"feature": "Month", "severity": "ERROR", "short": "Unexpected string values",
                        "description": "Nov, Oct"}]},
        {"label": "Iteration 2: curated schema", "schema_version": "v2 curated", "schema_id": 9,
         "environment": "SERVING", "iteration": 2, "anomalies": [],
         "drift": [{"feature": "VisitorType", "measure": "L_INFTY", "value": 0.05,
                    "threshold": 0.1, "flagged": False}]},
    ],
    "training_validation": {"train": [], "eval": []},
    "model": {"slices": [{"slice": "Overall", "metrics": {"auc": 0.9, "example_count": 2000.0}},
                         {"slice": "VisitorType = Other", "metrics": {"auc": 0.8}}]},
    "lineage_check": {"trainer_schema_ids": [9], "curated_schema_id": 9, "inferred_schema_id": 4,
                      "passed": True},
    "questions": [{"q": "Which schema?", "a": "Schema <9>"}],
    "mermaid": 'flowchart LR\n  a1(["Schema 1"]) --> e2["Trainer 2"]',
}


def test_readme_block_replaces_only_between_markers():
    text = "intro\n" + report.README_START + "\nold\n" + report.README_END + "\noutro\n"
    new = report.update_readme(text, report.readme_block(SUMMARY))
    assert new.startswith("intro\n") and new.endswith("\noutro\n") and "old" not in new
    assert new.count(report.README_START) == 1
    assert report.update_readme(new, report.readme_block(SUMMARY)) == new
    assert "```mermaid" in new and "passed" in new


def test_markdown_report_escapes_pipes():
    md = report.markdown_report(SUMMARY)
    assert "closed set \\| test" in md
    assert "| VisitorType | L_INFTY | 0.050 | 0.100 | no |" in md
    assert "| Overall | 2,000 | 0.900 |" in md


def test_dashboard_html_escapes_and_contains_sections(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("x\n" + report.README_START + "\n" + report.README_END + "\n")
    paths = report.write_all(SUMMARY, tmp_path / "reports", readme)
    page = paths["dashboard"].read_text()
    assert "Schema &lt;9&gt;" in page
    assert '<pre class="mermaid">' in page and "--&gt;" in page
    assert "Two schemas, one new batch" in page
    assert json.loads(paths["summary"].read_text())["lineage_check"]["passed"] is True
