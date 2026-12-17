"""Score one Quick Start report against the true numbers in examples/sales_sample.csv.

Passes when all 8 monthly totals appear (as text or table), the top 3 products
are listed in order, and the page has a chart. A trend shown only as a chart
fails the month check: look at the chart by hand (see README.md here)."""
import json, re, sys, html
MONTHS = {"2026-01": 4580.0, "2026-02": 5148.7, "2026-03": 4791.2, "2026-04": 6081.4,
          "2026-05": 6626.2, "2026-06": 8198.7, "2026-07": 8437.6, "2026-08": 2392.0}
TOP3 = ["Teddy Classic", "Honey Jar", "Picnic Blanket"]

def nums(text):
    out = set()
    for n in re.findall(r"\d[\d,]*\.?\d*", text):
        try: out.add(round(float(n.replace(",", "")), 1))
        except ValueError: pass
    return out

path = sys.argv[1]
raw = open(path, encoding="utf-8", errors="replace").read()
text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
found = nums(raw)
months_ok = sum(1 for v in MONTHS.values() if round(v, 1) in found or round(v) in found)
pos = [text.find(p) for p in TOP3]
top3_ok = all(p >= 0 for p in pos) and pos == sorted(pos) and "Teddy Deluxe" not in text[:max(pos)+1] if all(p >= 0 for p in pos) else False
chart = bool(re.search(r"data:image/(png|svg)|<svg|\.png[\"']|new Chart\(|Plotly\.newPlot", raw))
print(json.dumps({"file": path, "bytes": len(raw), "months_correct": f"{months_ok}/8",
                  "top3_correct": top3_ok, "chart": chart,
                  "pass": months_ok == 8 and top3_ok and chart}))
