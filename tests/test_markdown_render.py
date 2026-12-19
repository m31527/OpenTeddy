"""Dashboard Markdown rendering (static/index.html renderMarkdown).

Runs the page's own escHtml → renderMarkdown code under node, so the
check exercises exactly what the browser runs. Skipped when node is not
installed.

    python tests/test_markdown_render.py
"""
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

START = "    function escHtml(s) {"
END = "      return out.join('\\n');\n    }\n"


def extract_js() -> str:
    a = HTML.index(START)
    b = HTML.index(END, a) + len(END)
    return HTML[a:b]


def render(cases: list[str]) -> list[str]:
    js = extract_js() + (
        "\nconst cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
        "process.stdout.write(JSON.stringify(cases.map(renderMarkdown)));\n"
    )
    r = subprocess.run(
        ["node", "-e", js], input=json.dumps(cases),
        capture_output=True, text=True, check=True,
    )
    return json.loads(r.stdout)


# The answer from the recorded demo: LaTeX arrows next to dollar amounts,
# and a table indented under a numbered item.
DEMO_ANSWER = """The sales analysis report has been successfully generated.

1.  **Monthly Revenue Trend (Jan–Aug 2026):**
    Revenue peaked in July at **$8,437.60**.
    *   Jan: $4,580.00 $\\rightarrow$ Feb: $5,148.70 $\\rightarrow$ Aug: $2,392.00

2.  **Top 3 Products by Revenue:**
    | Rank | Product | Total Revenue |
    | :--- | :--- | :--- |
    | 1 | Teddy Classic | $17,252.30 |
    | 2 | Honey Jar | $10,627.50 |
    | 3 | Picnic Blanket | $9,765.00 |"""

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("  ✓ " if ok else "  ✗ ") + name + ("" if ok else f"\n      {detail}"))
    if not ok:
        failures += 1


def main() -> int:
    if not shutil.which("node"):
        print("SKIP: node not installed")
        return 0

    demo, plain_table, money, unknown, code, text_cmd = render([
        DEMO_ANSWER,
        "| a | b |\n|---|--:|\n| 1 | 2 |",
        "Costs $5 and $10 today.",
        "Value $\\frac{1}{2}$ stays.",
        "```\n$\\rightarrow$\n```",
        "Growth $\\text{about } \\times 2$ here",
    ])

    print("A. LaTeX symbols")
    check("arrow becomes →", "Jan: $4,580.00 → Feb: $5,148.70 → Aug" in demo, demo)
    check("no raw \\rightarrow left", "rightarrow" not in demo, demo)
    check("dollar amounts untouched", money == "<p>Costs $5 and $10 today.</p>", money)
    check("unknown command left as written", "$\\frac{1}{2}$" in unknown, unknown)
    check("code block left as written", "$\\rightarrow$" in code, code)
    check("\\text{} and \\times", "about ×2" in text_cmd or "about × 2" in text_cmd, text_cmd)

    print("B. Tables")
    check("indented table under a list item renders", demo.count("<table") == 1, demo)
    check("table has 3 body rows", demo.count("<tr>") == 4, demo)
    check("no raw pipes left", "|" not in demo, demo)
    check("header text kept before the table",
          demo.index("Top 3 Products") < demo.index("<table"), demo)
    check("money in cells kept", "$17,252.30" in demo, demo)
    check("plain table still renders with alignment",
          "<table" in plain_table and 'text-align:right' in plain_table, plain_table)

    print()
    print("FAIL" if failures else "PASS", f"({failures} failed)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
