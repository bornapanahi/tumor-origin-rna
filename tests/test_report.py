"""Tests for the study report builder.

Most tests use the committed evaluation outputs in ``reports/results`` (real results,
read-only here). Tests that need broken inputs copy them to a temporary directory.
"""

from __future__ import annotations

import json
import re
import shutil
import stat
import sys
from pathlib import Path

import pytest

from tumor_origin import DISCLAIMER
from tumor_origin.cli import main
from tumor_origin.report import (
    FIGURES,
    REQUIRED_SECTIONS,
    ROBUSTNESS_SECTIONS,
    SECTION_HEADLINE,
    ReportError,
    class_count_table,
    figure_html,
    filter_rows,
    find_browser,
    html_to_pdf,
    load_template,
    parse_markdown_tables,
    render_report,
    report_values,
    seed_tiers,
    table_html,
    tuned_params_table,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
FIGS = ROOT / "reports" / "figures"


def _load() -> tuple[dict[str, object], dict[str, object], str]:
    summary = json.loads((RESULTS / "summary.json").read_text())
    expl = json.loads((RESULTS / "explanations.json").read_text())
    md = (RESULTS / "summary.md").read_text()
    return summary, expl, md


def _load_rob() -> tuple[dict[str, object], str]:
    rob = json.loads((RESULTS / "robustness.json").read_text())
    md = (RESULTS / "robustness.md").read_text()
    return rob, md


@pytest.fixture
def results_copy(tmp_path: Path) -> Path:
    dst = tmp_path / "results"
    shutil.copytree(RESULTS, dst)
    return dst


def test_parse_markdown_tables_basic() -> None:
    md = "# A\n\ntext\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\n## B\n| p |\n|:---:|\n| q |\n| r |\n"
    tables = parse_markdown_tables(md)
    assert tables == {"A": [["x", "y"], ["1", "2"]], "B": [["p"], ["q"], ["r"]]}


def test_parse_keeps_first_table_per_heading() -> None:
    md = "# A\n| a |\n|---|\n| 1 |\n\nmid\n\n| b |\n|---|\n| 2 |\n"
    assert parse_markdown_tables(md)["A"] == [["a"], ["1"]]


def test_real_summary_has_all_sections() -> None:
    _, _, md = _load()
    tables = parse_markdown_tables(md)
    for s in REQUIRED_SECTIONS:
        assert s in tables
    # header + 6 models
    assert len(tables[SECTION_HEADLINE]) == 7


def test_filter_rows_keeps_header() -> None:
    t = [["m", "v"], ["a", "1"], ["b", "2"]]
    assert filter_rows(t, 0, ["b"]) == [["m", "v"], ["b", "2"]]


def test_table_html_escapes_and_marks_numbers() -> None:
    out = table_html([["h<1>", "n"], ["`code` & x", "0.5 [0.1, 0.9]"]], caption="c")
    assert "h&lt;1&gt;" in out
    assert "<code>code</code> &amp; x" in out
    assert '<td class="num">0.5 [0.1, 0.9]</td>' in out
    assert "<caption>c</caption>" in out
    with pytest.raises(ReportError):
        table_html([])


def test_figure_html_embed_and_link(tmp_path: Path) -> None:
    png = FIGS / f"{FIGURES[0]}.png"
    assert figure_html(png).startswith('<img src="data:image/png;base64,')
    assert png.as_posix() in figure_html(png, embed=False)
    with pytest.raises(ReportError, match="figure not found"):
        figure_html(tmp_path / "missing.png")


def test_quoted_metrics_appear_verbatim_in_results_md() -> None:
    summary, expl, md = _load()
    rob, rob_md = _load_rob()
    values = report_values(summary, expl, rob)
    assert values.metrics, "no metrics quoted"
    for key, v in values.metrics.items():
        assert v in md or v in rob_md, f"{key}={v} not in summary.md or robustness.md"


def test_real_robustness_has_all_sections() -> None:
    _, rob_md = _load_rob()
    tables = parse_markdown_tables(rob_md)
    for s in ROBUSTNESS_SECTIONS:
        assert s in tables


def test_seed_tiers_split_only_where_every_seed_agrees() -> None:
    seeds = {
        "per_model": {"a": {"mean": 1.0}, "b": {"mean": 2.0}, "c": {"mean": 3.0}},
        "log_loss_by_seed": {
            "1": {"a": 1.0, "b": 2.0, "c": 3.0},
            "2": {"a": 1.5, "b": 1.4, "c": 3.0},
        },
    }
    # a and b swap in seed 2, but both always beat c
    assert seed_tiers(seeds) == [["a", "b"], ["c"]]


def test_facts_match_summary_json() -> None:
    summary, expl, _ = _load()
    facts = report_values(summary, expl).facts
    data = summary["data"]
    assert isinstance(data, dict)
    assert facts["n_samples"] == f"{data['n_samples']:,}"
    assert facts["n_genes"] == f"{data['n_genes']:,}"
    assert facts["smallest_class"] == min(data["class_counts"], key=data["class_counts"].get)
    assert int(facts["min_errors"]) <= int(facts["max_errors"])


def test_template_has_no_hard_coded_results() -> None:
    """Result numbers must come from the placeholders, never typed into the template."""
    summary, expl, _ = _load()
    template = load_template().template
    rob, _ = _load_rob()
    for key, v in report_values(summary, expl, rob).metrics.items():
        # 1.0000 / 1.000 also appear in quoted prior work, and are not distinctive
        if v in {"1.0000", "1.000", "0.0000"}:
            continue
        if any(ch.isdigit() for ch in v) and len(v) >= 4:
            # standalone number only: "0.10" inside a DOI such as 10.1016 is not a result
            pattern = rf"(?<![\d.]){re.escape(v)}(?![\d])"
            assert re.search(pattern, template) is None, f"{key}={v} is hard-coded"


def test_render_report_contents() -> None:
    html = render_report(RESULTS, FIGS, embed_figures=False, commit="abc123")
    assert "${" not in html
    assert DISCLAIMER in html
    assert "molecular counterpart" in html
    assert "Masoud Mehrgardi" in html
    assert "calibrated, explainable" not in html.lower()
    assert "TRIPOD+AI checklist" in html
    assert "abc123" in html
    for stem in FIGURES:
        assert f"{stem}.png" in html
    # every TRIPOD+AI item number appears in the checklist table
    for item in ("1", "3c", "12g", "18f", "23b", "27c"):
        assert f"<tr><td>{item}</td>" in html
    # the headline table is copied cell by cell
    _, _, md = _load()
    for row in parse_markdown_tables(md)[SECTION_HEADLINE][1:]:
        for cell in row:
            assert cell in html


def test_render_rejects_stale_summary(results_copy: Path) -> None:
    path = results_copy / "summary.json"
    data = json.loads(path.read_text())
    data["models"]["logreg"]["log_loss"] = 0.5
    path.write_text(json.dumps(data))
    with pytest.raises(ReportError, match=r"do not appear in summary\.md"):
        render_report(results_copy, FIGS, embed_figures=False)


def test_render_rejects_missing_inputs(results_copy: Path, tmp_path: Path) -> None:
    (results_copy / "explanations.json").unlink()
    with pytest.raises(ReportError, match="missing"):
        render_report(results_copy, FIGS)


def test_render_requires_robustness_results(results_copy: Path) -> None:
    (results_copy / "robustness.json").unlink()
    with pytest.raises(ReportError, match="tumor-origin robustness"):
        render_report(results_copy, FIGS)


def test_render_rejects_stale_robustness(results_copy: Path) -> None:
    path = results_copy / "robustness.json"
    data = json.loads(path.read_text())
    data["permutation_null"]["auroc_macro_ovr"]["mean"] = 0.9123
    path.write_text(json.dumps(data))
    with pytest.raises(ReportError, match="stale results"):
        render_report(results_copy, FIGS, embed_figures=False)


def test_render_rejects_missing_section(results_copy: Path) -> None:
    md = results_copy / "summary.md"
    md.write_text(md.read_text().replace("## Per-class recall (sensitivity)", "## Renamed"))
    with pytest.raises(ReportError, match="lacks tables"):
        render_report(results_copy, FIGS, embed_figures=False)


def test_report_values_requires_primary_model() -> None:
    summary, expl, _ = _load()
    models = summary["models"]
    assert isinstance(models, dict)
    bad = {**summary, "models": {k: v for k, v in models.items() if k != "logreg"}}
    with pytest.raises(ReportError, match="primary model"):
        report_values(bad, expl)


def test_helper_tables() -> None:
    summary, _, _ = _load()
    counts = class_count_table(summary)
    assert counts[-1][0] == "Total"
    assert counts[-1][1] == "801"
    params = tuned_params_table(summary)
    assert params[0][0] == "Model"
    assert len(params) == 1 + len(summary["models"])  # type: ignore[arg-type]


def _fake_browser(tmp_path: Path, write: bool = True) -> Path:
    script = tmp_path / "fake-chrome"
    body = (
        "import sys\n"
        "for a in sys.argv[1:]:\n"
        "    if a.startswith('--print-to-pdf='):\n"
        + ("        open(a.split('=', 1)[1], 'wb').write(b'%PDF-1.4 fake')\n" if write else "")
        + "        pass\n"
    )
    script.write_text(f"#!{sys.executable}\n{body}")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


@pytest.mark.skipif(sys.platform == "win32", reason="shebang script")
def test_html_to_pdf_with_fake_browser(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text("<html></html>")
    out = html_to_pdf(html, tmp_path / "out" / "r.pdf", str(_fake_browser(tmp_path)))
    assert out.read_bytes().startswith(b"%PDF")


@pytest.mark.skipif(sys.platform == "win32", reason="shebang script")
def test_html_to_pdf_errors(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text("<html></html>")
    silent = _fake_browser(tmp_path, write=False)
    with pytest.raises(ReportError, match="did not write"):
        html_to_pdf(html, tmp_path / "r.pdf", str(silent))
    with pytest.raises(ReportError, match="PDF printing failed"):
        html_to_pdf(html, tmp_path / "r.pdf", str(tmp_path / "no-such-browser"))


def test_find_browser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = tmp_path / "mybrowser"
    exe.write_text("")
    assert find_browser(str(exe)) == str(exe)
    assert find_browser(str(tmp_path / "nope")) is None
    monkeypatch.setenv("REPORT_BROWSER", str(exe))
    assert find_browser() == str(exe)
    monkeypatch.delenv("REPORT_BROWSER")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert find_browser() is None


def test_cli_report_html(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "report.html"
    code = main(["report", "--output", str(out), "--no-embed"])
    assert code == 0
    assert out.is_file()
    assert "wrote" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform == "win32", reason="shebang script")
def test_cli_report_pdf(tmp_path: Path) -> None:
    out = tmp_path / "report.html"
    pdf = tmp_path / "report.pdf"
    browser = _fake_browser(tmp_path)
    args = ["report", "--output", str(out), "--no-embed", "--pdf", str(pdf)]
    assert main([*args, "--browser", str(browser)]) == 0
    assert pdf.is_file()
    # a browser that writes nothing is an error
    silent_dir = tmp_path / "silent"
    silent_dir.mkdir()
    silent = _fake_browser(silent_dir, write=False)
    assert main([*args, "--browser", str(silent)]) == 1


def test_cli_report_pdf_without_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("tumor_origin.report.find_browser", lambda explicit=None: None)
    code = main(["report", "--output", str(tmp_path / "r.html"), "--no-embed", "--pdf"])
    assert code == 2
    assert "no Chromium" in capsys.readouterr().err


def test_cli_report_missing_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["report", "--results-dir", str(tmp_path), "--output", str(tmp_path / "r.html")])
    assert code == 1
    assert "evaluate" in capsys.readouterr().err
