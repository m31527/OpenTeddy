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


def test_model_written_html_localized():
    from tools.offline_charts import localize_chart_scripts, localize_file
    page = ('<html><head>'
            '<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>'
            '<script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-datalabels@2.2.0"></script>'
            '</head><body><canvas id="c"></canvas><script>new Chart(c,{type:"bar"})</script></body></html>')
    out, n = localize_chart_scripts(page)
    check("CDN chart.js@4 + datalabels swapped", n == 2 and "cdn.jsdelivr" not in out)
    check("page's own script kept", 'new Chart(c,{type:"bar"})' in out)
    for url, want in [("https://cdn.jsdelivr.net/npm/chart.js", 1),
                      ("https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js", 1),
                      ("https://unpkg.com/chart.js@latest/dist/chart.umd.js", 1),
                      ("https://cdn.jsdelivr.net/npm/chart.js@2.9.4", 0),
                      ("https://cdnjs.cloudflare.com/ajax/libs/Chart.js/3.9.1/chart.min.js", 0),
                      ("https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns", 0),
                      ("/static/vendor/chart.umd.js", 0)]:
        check(f"{url[-45:]} -> {want}", localize_chart_scripts(f'<script src="{url}"></script>')[1] == want)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "r.html")
        open(f, "w").write(page)
        check("localize_file rewrites in place", localize_file(f) == 2
              and "cdn.jsdelivr" not in open(f).read())
        t = os.path.join(d, "r.txt"); open(t, "w").write(page)
        check("non-html left alone", localize_file(t) == 0)


def test_write_file_localizes_html():
    import config
    from tools import file_tool
    with tempfile.TemporaryDirectory() as d:
        old = getattr(config, "effective_workspace_dir")
        config.effective_workspace_dir = lambda: d
        try:
            page = '<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>'
            r = asyncio.run(file_tool.write_file(os.path.join(d, "x.html"), page))
            body = open(os.path.join(d, "x.html")).read()
        finally:
            config.effective_workspace_dir = old
    ok = r.get("success") if isinstance(r, dict) else False
    check("write_file ok", bool(ok))
    check("write_file inlined Chart.js", "cdn.jsdelivr" not in body and "Chart.js 4.4.0" in body)


def test_output_line_has_no_language_label():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(root, "orchestrator.py"), encoding="utf-8").read()
    i = src.index("你是任務結果產生器")
    check("summary prompt asks for bare 📎 line", "「📎 <relative/path.html>」" in src[i:]
          and "📎 產出：" not in src[i:i + 6000])


if __name__ == "__main__":
    test_report_inlines_chartjs()
    test_dashboard_loads_local_chartjs()
    test_page_look_shots_not_deliverables()
    test_model_written_html_localized()
    test_write_file_localizes_html()
    test_output_line_has_no_language_label()
    print("\nall passed" if not FAILS else f"\n{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)
