# CLAUDE.md — Claude Code Instructions (Miko-chan Manga Studio)

This repository is **Miko-chan Manga Studio v7.2.0** — a **100% Pure Rust** manga/manhwa/manhua translation studio (Axum server on `http://127.0.0.1:8000`, CUDA ONNX Runtime, `llama.cpp` + Ollama + Cloud LLM translation, single-file `web_studio.html` UI, and Chrome MV3 extension). Legacy Python was retired on 2026-12-04 (Git tag `legacy-python-v6`).

## Required Context Files

Read these before scanning source files:
1. **`AGENTS.md`** — primary agent guide, 7-crate map, commands, and non-negotiable invariants.
2. **`PROJECT_CONTEXT.md`** — full architecture, end-to-end pipeline, file-by-file module breakdown, `web_studio.html` line index, and known quirks.
3. **`docs/API_AND_CONFIG.md`** — complete Axum HTTP routes, CLI flags, `AppConfig` & `TextBlock` schemas, and SQLite WAL tables.
4. **`docs/RECENT_CHANGES.md`** — latest commits and changelog (prepend an entry here after shipping changes).

## Quick Guardrails

- **Build & verify (Windows PowerShell):**
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace` (131 passing, 1 opt-in test ignored)
  - `node crates/miko-server/tests/reliability-ui.cjs`
  - `cargo build --release -p miko-server`
- **Never commit secrets:** `config.json` is gitignored and holds live API keys.
- **`.bat` scripts:** strictly pure ASCII + CRLF.
- **Loopback proxy bypass:** keep `.no_proxy()` on local HTTP clients (`127.0.0.1`/`localhost`/`::1`) due to TUN/Fake-IP VPN.
- **Security:** preserve `PRIVILEGED_ENDPOINTS`, `reject_unc_path`, and `AllowedRoots` on all file/API routes.
