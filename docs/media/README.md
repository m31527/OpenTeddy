# Media

Images and short clips used by the README, releases and the website. Keep
files small (PNG/WebP under ~1 MB, clips under ~10 MB — prefer GitHub video
attachments or a video link for anything longer) so clones stay fast.

| File | What | Made with |
|---|---|---|
| `social-preview.png` | GitHub social preview, 1280×640 | `python3 scripts/make_social_preview.py . docs/media/social-preview.png` |
| `demo-local-data-analysis.gif` | Demo 1, dashboard: local-only session, CSV attached, English request → answer and HTML report with chart (22 s, real run on a DGX Spark, qwen3.6:35b + gemma4:e4b, 2026-12-19) | Claude in Chrome GIF recorder against a fresh test install |

To use the social preview: Repository **Settings → General → Social preview → Edit → Upload an image** (needs admin).

## Demos to record

Only real recordings of real runs. No customer data, logged-in company
accounts, API keys or private messages on screen. 20–60 s each, English
captions; open on the result, not the install.

| Demo | Steps | What must be visible |
|---|---|---|
| 1. Local data analysis | Settings → Local only → `./openteddy run --local-only "Analyze ~/OpenTeddy/examples/sales_sample.csv …"` → open the HTML | The real chart and report, and that no cloud model was called |
| 2. Browser automation | Pair a dedicated test Chrome profile → research a public, non-logged-in page → save the result | Tool steps and the saved file; no purchases or posts |
| 3. Self-growing skill | Hybrid mode → run a similar task three times → skill appears as `TESTING` → promoted to `ACTIVE` → run again | The skill call, the result, and the fewer model calls on the last run. If it can't be reproduced, say why instead of faking it |
