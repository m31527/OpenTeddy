# Third-party notices

OpenTeddy's own source code is released under the MIT License. This file
lists third-party content that is **bundled in this repository** or that
OpenTeddy's optional add-ons download, and the license each one keeps. It
gathers notices that were previously only in the README; nothing here
changes any license.

## Bundled in this repository

| Bundled artifact | Source | Upstream license |
|---|---|---|
| `cyber_skills/index.json` (indexed 755-workflow catalogue) | [mukul975/Anthropic-Cybersecurity-Skills](https://github.com/mukul975/Anthropic-Cybersecurity-Skills) (754 entries) + [mvanhorn/last30days-skill](https://github.com/mvanhorn/last30days-skill) (1 entry) | Apache 2.0 + MIT |
| `static/vendor/chart.umd.js`, `static/vendor/chartjs-plugin-datalabels.min.js` — loaded by the dashboard and inlined into reports from `render_chart_report` | [Chart.js](https://github.com/chartjs/Chart.js) v4.4.0 and [chartjs-plugin-datalabels](https://github.com/chartjs/chartjs-plugin-datalabels) v2.2.0, unmodified from their npm packages | MIT (license texts in `static/vendor/LICENSE-*.md`) |
| `tools/doc_to_markdown.py` — a wrapper around [microsoft/markitdown](https://github.com/microsoft/markitdown) (installed from PyPI, not vendored) | upstream PyPI package | MIT (markitdown) — the wrapper itself is OpenTeddy code |

`cyber_skills/index.json` is a **derivative work** — see
[`cyber_skills/README.md`](cyber_skills/README.md) for attribution. Every
indexed entry carries `source_repo` + `upstream_url` fields so any single
workflow can be traced back to its origin. Refer to the upstream
repositories for the full license text and NOTICE files.

## Optional add-ons (downloaded by you, not bundled)

| Add-on | Model / software | License | Where it's described |
|---|---|---|---|
| Voice (`contrib/voice/`) | SenseVoiceSmall, CosyVoice and related models | See the table in [`contrib/voice/README.md`](contrib/voice/README.md) | contrib/voice/README.md |
| Pointing (`contrib/locateanything/`) | [nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B) | [NVIDIA License](https://huggingface.co/nvidia/LocateAnything-3B/blob/main/LICENSE) — non-commercial; the server refuses to start until you accept it | [README.full.md](README.full.md#optional-nvidia-locateanything-for-pointing-install-it-yourself) |
| Local models via Ollama / vLLM | Gemma, Qwen and any model you pull | Each model's own license | the model's page |

Python dependencies in `requirements.txt` are installed from PyPI under
their own licenses.

## Commercial components

The signed desktop build, cloud sync and premium skill packs are offered
under separate commercial terms and are not covered by the MIT License of
the open-source core.
