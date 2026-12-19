"""
Charts that work with no internet.

Chart.js 4.4.0 and chartjs-plugin-datalabels 2.2.0 (MIT) ship in
static/vendor/. render_chart_report inlines them into every report, and
localize_chart_scripts() swaps a CDN <script src> for the same file
inlined, for HTML the model writes itself. In the 12/19 Quick Start runs
on demo2 the model never called render_chart_report: it wrote its own
HTML, and 2 of 5 loaded Chart.js from jsDelivr, so the chart was blank
on a machine without internet.

Only Chart.js 4 (or an unversioned / "latest" URL) is swapped: a page
written for Chart.js 2 or 3 keeps its own URL, because 4 changed the API.
"""

from __future__ import annotations

import os
import re
from typing import Tuple

_VENDOR_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "static", "vendor")

CHARTJS = "chart.umd.js"
DATALABELS = "chartjs-plugin-datalabels.min.js"


def vendor_js(name: str) -> str:
    """Contents of static/vendor/<name>."""
    with open(os.path.join(_VENDOR_DIR, name), encoding="utf-8") as fh:
        return fh.read()


_SCRIPT_SRC = re.compile(
    r"""<script\b[^>]*?\bsrc\s*=\s*["']([^"']+)["'][^>]*>\s*</script\s*>""",
    re.IGNORECASE,
)


def _which(url: str) -> str:
    """CHARTJS / DATALABELS when the URL is a remote copy we can stand in
    for, else ""."""
    u = url.strip().lower()
    if not (u.startswith("http://") or u.startswith("https://") or u.startswith("//")):
        return ""                                   # already local
    if "chartjs-plugin-datalabels" in u:
        m = re.search(r"chartjs-plugin-datalabels[@/](\d+)", u)
        return DATALABELS if (not m or m.group(1) == "2") else ""
    if "chart.js" in u or "chart.umd" in u:
        m = re.search(r"chart\.js[@/](\d+)", u)
        if m and m.group(1) != "4":
            return ""                               # written for Chart.js 2/3
        return CHARTJS
    return ""


def localize_chart_scripts(html: str) -> Tuple[str, int]:
    """Replace CDN Chart.js / datalabels <script src> tags with the vendored
    files inlined. Returns (html, number of tags replaced)."""
    count = 0

    def _sub(m: "re.Match[str]") -> str:
        nonlocal count
        name = _which(m.group(1))
        if not name:
            return m.group(0)
        try:
            js = vendor_js(name)
        except OSError:
            return m.group(0)
        count += 1
        label = "Chart.js 4.4.0" if name == CHARTJS else "chartjs-plugin-datalabels 2.2.0"
        return (f"<script>/* {label} (MIT), inlined by OpenTeddy so this page "
                f"draws its charts offline */\n{js}\n</script>")

    out = _SCRIPT_SRC.sub(_sub, html)
    return out, count


def localize_file(path: str) -> int:
    """localize_chart_scripts() on an .html / .htm file in place. Returns
    the number of tags replaced; never raises."""
    if not path.lower().endswith((".html", ".htm")):
        return 0
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        out, n = localize_chart_scripts(text)
        if n:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(out)
        return n
    except Exception:  # noqa: BLE001
        return 0
