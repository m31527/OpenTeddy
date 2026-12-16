# Contributing to OpenTeddy

Thanks for helping. OpenTeddy is a small project, so focused issues and PRs
go a long way. 中文也可以——issue 和 PR 用中文或英文都歡迎。

## Ways to help

- **Report a bug** — especially "it said it was done but nothing was
  produced", a model setup that confused you, or install trouble on your
  hardware. Use the [bug report template](https://github.com/m31527/OpenTeddy/issues/new/choose).
- **Share a skill idea or a skill** — a recurring task OpenTeddy should be
  good at, or a Python skill you wrote. Use the *Skill idea* template.
- **Improve docs** — anything in the [Quick Start](README.md#quick-start)
  that didn't work for you as written is a bug.
- **Code** — look for issues labelled `good first issue`, or open an issue
  first for anything larger than a small fix so we can agree on the shape.

## Development setup

```bash
git clone https://github.com/m31527/OpenTeddy.git
cd OpenTeddy
python3 -m venv .venv            # Python 3.10+
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # local-only works with no keys
./run.sh                         # http://localhost:8000, auto-reloads on edit
```

You need [Ollama](https://ollama.com) with the default models
(`ollama pull gemma4:e2b` and `ollama pull qwen3.5:2b`) for real runs, or a
cloud key in *Full cloud* mode. More detail: [manual install](README.full.md#quick-start-manual).

## Tests

Tests in `tests/` are plain scripts — run the one(s) for the area you touch:

```bash
.venv/bin/python tests/test_engines.py
.venv/bin/python tests/test_<area>.py
```

Each prints its checks and exits non-zero on failure. The docstring at the
top of each file says what it covers and how to run it; some need Ollama or
a running server.

Behaviour changes to the agent loop should be measured, not eyeballed:

- `tests/eval/` — the delivery eval (does it *really* finish tasks; false
  success rate). See [tests/eval/README.md](tests/eval/README.md).
- `tests/bench/` — speed / token regression harness. See
  [tests/bench/README.md](tests/bench/README.md).

## Pull requests

- Branch from `main`; keep a PR to one change. `main` is linear-only, so the
  PR will be rebased or squashed, not merged with a merge commit.
- Say what changed and how you checked it (test output, eval numbers,
  screenshots for UI).
- UI colours and fonts come from the theme tokens in `static/index.html`
  (`:root`); please don't hard-code new colours.
- Don't commit secrets, `.env`, personal data, or files from
  `agent-workspace/`.
- Don't change licence gating (`license_check.py`, premium decorators) in a
  community PR.

## Skills

A skill is a plain Python function OpenTeddy can call instead of planning.
Generated skills start as `TESTING` and are promoted to `ACTIVE` after
successful runs. If you contribute one, include: what recurring task it
covers, its inputs/outputs, any outside service it calls, and a way to test
it without private data.

## Security issues

Please do not open a public issue for vulnerabilities — see
[SECURITY.md](SECURITY.md).

## License

By contributing you agree that your contribution is licensed under the
project's MIT License. Third-party content keeps its own license
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
