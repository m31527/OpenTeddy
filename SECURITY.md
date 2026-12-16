# Security Policy

OpenTeddy is an agent that runs shell commands, reads and writes files, and
can call APIs on the machine where it runs. Security reports are taken
seriously.

## Reporting a vulnerability

**Please do not open a public issue, discussion or PR for a vulnerability.**

Report it privately through GitHub:
**[Security → Report a vulnerability](https://github.com/m31527/OpenTeddy/security/advisories/new)**.

Please include:

- the version or commit you tested,
- how OpenTeddy was run (desktop app, `run.sh`, Docker, service; local-only,
  hybrid or full cloud),
- steps to reproduce and what an attacker gains,
- logs with tokens, keys, personal data and hostnames removed.

Never send real credentials, API keys or other people's data in a report.

You can expect an acknowledgement within 7 days. Please give us a reasonable
time to release a fix before disclosing publicly.

## Supported versions

Security fixes go into `main` and the next release. Please test against the
[latest release](https://github.com/m31527/OpenTeddy/releases/latest) or
current `main` before reporting.

## Scope notes

Things that are **by design** and documented, not vulnerabilities:

- An operator who binds OpenTeddy to `0.0.0.0` without a firewall, VPN or
  Tailscale exposes a tool-running agent to that network.
- Turning on auto-approve, or giving an agent a broad tool scope, lets the
  agent run those tools without asking.

Things we especially want to hear about: ways around the approval gate, the
destructive-command / destructive-SQL blocks, tool scope (`allowed_tools`),
credential substitution (`{{CRED:name}}`) or allowed domains, prompt
injection from web pages or files that leads to tool use, and cross-session
or cross-user data leaks.

See also the [security model](README.full.md#security-model).
