"""Reports draw their charts with no internet, and page_look screenshots
are never listed as deliverables.

    python tests/test_offline_report.py
"""
import asyncio
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FAILS = []


def check(name, ok):
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        FAILS.append(name)


def test_report_inlines_chartjs():
    from tools import report_tool
    md = "# Sales\n\n```chart\n" \
         '{"type":"bar","data":{"labels":["Jan","Feb"],"datasets":[{"label":"Revenue","data":[1,2]}]}}' \
         "\n```\n"
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.html")
        fn = report_tool.render_chart_report
        r = fn(markdown=md, output_path=out)
        if asyncio.iscoroutine(r):
            r = asyncio.run(r)
        ok = r.get("success") if isinstance(r, dict) else getattr(r, "success", False)
        check("report renders", bool(ok))
        doc = open(out, encoding="utf-8").read()
    check("no CDN / external script", "cdn.jsdelivr" not in doc and "<script src=" not in doc)
    check("Chart.js inlined", "Chart.js v4.4.0" in doc)
    check("datalabels inlined", "chartjs-plugin-datalabels v2.2.0" in doc)
    check("no placeholder left", "__CHARTJS__" not in doc and "__DATALABELS__" not in doc)
    check("scripts can't close early", doc.count("</script>") == doc.count("<script"))


def test_dashboard_loads_local_chartjs():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    page = open(os.path.join(root, "static", "index.html"), encoding="utf-8").read()
    check("dashboard has no jsDelivr", "cdn.jsdelivr" not in page)
    for f in ("chart.umd.js", "chartjs-plugin-datalabels.min.js"):
        check(f"dashboard loads /static/vendor/{f}",
              f"/static/vendor/{f}" in page and os.path.isfile(os.path.join(root, "static", "vendor", f)))


def test_page_look_shots_not_deliverables():
    from executor import _snapshot_workspace_files, _diff_workspace_files
    with tempfile.TemporaryDirectory() as d:
        before = _snapshot_workspace_files(d)
        os.makedirs(os.path.join(d, ".page_look"))
        open(os.path.join(d, ".page_look", "look-120000.png"), "wb").write(b"x")
        open(os.path.join(d, "sales_report.html"), "w").write("x")
        names = [os.path.basename(p) for p, _ in _diff_workspace_files(d, before)]
    check("report listed", names == ["sales_report.html"])
    check("page_look screenshot not listed", "look-120000.png" not in names)


if __name__ == "__main__":
    test_report_inlines_chartjs()
    test_dashboard_loads_local_chartjs()
    test_page_look_shots_not_deliverables()
    print("\nall passed" if not FAILS else f"\n{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)
