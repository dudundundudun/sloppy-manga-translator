# AGENTS.md — AI Agent Onboarding Guide (Miko-chan Manga Studio)

> **Read this first.** This repository is **Miko-chan Manga Studio v7.4.3** (`sloppy-manga-translator`) — a **100% Pure Rust** local desktop web studio + Chrome MV3 extension for automatic manga/manhwa/manhua OCR, bubble cleaning/inpainting, LLM translation, and comic typesetting.
> **Important:** Legacy Python (`server.py`, `ocr_engine.py`, `cleaner.py`, `translator.py`, `renderer.py`, FastAPI on port 5000) was **officially retired** on 2026-12-04 (archived in Git tag `legacy-python-v6`). Do **not** look for or reference Python runtime files.

---

## Documentation Map (Read Before Scanning Code)

| File | Purpose | When to read |
| :--- | :--- | :--- |
| `AGENTS.md` *(this file)* | Fast onboarding, build/test commands, invariants, crate map | Always first |
| `PROJECT_CONTEXT.md` | Full architecture, end-to-end pipeline, crate module map, `web_studio.html` line index, runtime assets, known quirks | Before modifying pipeline, Rust crates, or UI |
| `docs/API_AND_CONFIG.md` | All 83 Axum HTTP routes, security rules, CLI flags, `AppConfig`, `TextBlock`, SQLite schema | Before touching API routes, config, DB, or extension |
| `docs/RECENT_CHANGES.md` | Reverse-chronological technical changelog (Nov–Dec 2026) + update template | To see latest commits and record your own changes |
| `GGUF-модели для перевода манги.md` / `Локальные LLM для перевода манги.md` | Late-2026 local LLM & GGUF benchmarks for JA→EN/RU manga | Only when tuning local LLM catalog or defaults |

---

## Architecture at a Glance

- **Backend & Binary:** Rust workspace (`Cargo.toml`, edition 2021, 7 crates) compiling to `target/release/miko-studio-rs.exe`.
- **HTTP Server:** Axum 0.7 on `http://127.0.0.1:8000` (default). Serves SPA UI, REST APIs, and `/folder_stream` SSE live updates.
- **Frontend UI:** Single-file SPA `web_studio.html` (~20,040 lines, Vanilla HTML/CSS/JS). Loaded from disk at runtime if present, with compile-time fallback via `include_str!("../../../web_studio.html")` in `crates/miko-server/src/lib.rs`.
- **Chrome Extension:** `extension/` (Manifest V3, v7.4.3) talking to `http://127.0.0.1:8000` and launching studio via `manga-translator://` protocol.
- **ML Inference:** Dynamic ONNX Runtime (`models/ort_runtime/onnxruntime.dll`) with CUDA EP (fallback CPU/DirectML) running 6 `.onnx` models in `models/onnx/`.
- **LLM Translation:** OpenAI-compatible Cloud API (default `https://moduleapi.pro/v1`), built-in `llama-server.exe` manager (`tools/llama_cpp/` + `models/gguf/`), and Ollama (`http://127.0.0.1:11434`), with automatic Cloud+18+ phrase splitting, chapter prepass, Name Lock, Adult Canon, and post-translation QA linter.
- **Persistence:** SQLite WAL database at `.miko/miko_studio.db` (`translation_cache`, `glossary_entries`, `page_states`, `canon_overrides`, `cache_maintenance`), user config in `config.json` (gitignored), per-chapter manifests, and WebP clean disk cache.

### Workspace Crates (`crates/`)

| Crate | Role | Key Files |
| :--- | :--- | :--- |
| `miko-core` | Shared data models (`TextBlock`, `AppConfig`, `GlossaryEntry`, `CanonOverride`), SQLite WAL (`StudioDb`), security (`PRIVILEGED_ENDPOINTS`, `AllowedRoots`, loopback/UNC guards), target-language skip helpers | `models.rs`, `storage.rs`, `security.rs`, `lib.rs` |
| `miko-ort` | Dynamic `onnxruntime.dll` loader (`load-dynamic`), Windows CUDA DLL auto-discovery, ONNX model inventory & verification | `lib.rs` |
| `miko-ocr` | 3-stage detection (`RT-DETR-v2` + `YOLOv8` + `YOLO26s-seg`), tight-ink cropping, `manga-ocr-nar-small` Japanese OCR (`nar_vocabulary_6817.json`), reading-order DAG, hallucination/SFX/sigh/diagram-box filters | `pipeline.rs`, `languages.rs`, `strips.rs`, `detectors.rs`, `nar.rs`, `tight_ink.rs`, `filter.rs`, `reading_order.rs` |
| `miko-cleaner` | Hybrid bubble/text cleaning (`CLEAN_ALGO_VERSION = "rust_lama_v5"`): `comic_text_segmenter.onnx` + `anime_lama.onnx` + pure-Rust CV (Laplace-SOR, Hermite wall bridge, distance transform) + WebP disk cache | `engine.rs`, `lama.rs`, `segmenter.rs`, `cv.rs`, `cache.rs`, `disk_cache.rs` |
| `miko-translator` | Hybrid Cloud / `llama.cpp` / Ollama client, dynamic local mega-batching, `llama-server` process & Win32 Job Object manager, `ChapterAnalysis` prepass, `canon_en_adult.json`, `fandom_names.json`, QA linter, local model catalog | `client.rs`, `llamacpp.rs`, `local_models.rs`, `prompts.rs`, `chapter.rs`, `canon.rs`, `names.rs`, `readings.rs`, `qa_lint.rs` |
| `miko-renderer` | Pure-Rust `ab_glyph` comic typesetting: polygon/cavity-aware layout, role harmonization, auto-rescue pass, anamorphic condensing, comic syllabification, outline/halo painter | `engine.rs`, `layout.rs`, `typography.rs`, `painter.rs`, `transform.rs`, `lib.rs` |
| `miko-server` | Axum server & `miko-studio-rs` CLI binary: all 83 routes, folder batch orchestrator + SSE live monitor, page editor API, Hugging Face / Ollama / `llama.cpp` hub, ONNX bootstrapper, fonts, native Win32 dialogs | `lib.rs`, `main.rs`, `folder_job.rs`, `folder_index.rs`, `batch_plan.rs`, `job_progress.rs`, `page_store.rs`, `translation.rs`, `readings.rs`, `studio.rs`, `chapter_book.rs`, `web_jobs.rs`, `llm_hub.rs`, `bootstrap.rs`, `verification.rs`, `updates.rs`, `compat.rs`, `fonts.rs`, `win_dialog.rs` |

---

## Essential Commands (Windows PowerShell)

```powershell
# 1. Run full test suite (169 passing tests, 4 opt-in tests)
cargo test --workspace
node crates/miko-server/tests/reliability-ui.cjs

# Optional CPU benchmarks under PowerShell 7, see docs/BENCHMARKS.md
.\tools\benchmark_chapters.ps1

# 2. Strict lint check (must pass with 0 warnings before finishing Rust edits)
cargo clippy --workspace --all-targets -- -D warnings

# 3. Release build (outputs target/release/miko-studio-rs.exe)
cargo build --release -p miko-server

# 4. Smoke check binary + DB + fonts + ONNX inventory (no server start)
.\target\release\miko-studio-rs.exe --self-check

# 5. Verify SHA-256 and run all 6 ONNX models. Use --verify-onnx-cpu for CPU
# or --verify-onnx-cuda to reject fallback when checking Full packages.
.\target\release\miko-studio-rs.exe --verify-onnx

# 6. Launch studio locally (opens http://127.0.0.1:8000)
.\start_rust_studio.bat
# Or via PowerShell with optional rebuild:
.\run_rust_studio.ps1 -Rebuild -OpenBrowser
```

---

## Hard Rules & Non-Negotiable Invariants

1. **Zero Secrets in Git:** `config.json` contains real API keys (`unsloth_api_key`, `hf_token`) and is `.gitignore`d. Never commit `config.json` or copy real keys into docs, tests, or `config.example.json`.
2. **Windows `.bat` Format:** Every `.bat` file MUST use **pure ASCII characters only** and **`CRLF (\r\n)`** line endings.
3. **VPN / Fake-IP Proxy Safety:** User's machine runs a TUN/Fake-IP VPN (`198.18.x.x`). Local HTTP clients (`http_local`, `http_cloud_direct`, `LlamaCppManager`) MUST keep `.no_proxy()` for loopback (`127.0.0.1`, `localhost`, `::1`), while external cloud endpoints use standard proxy-aware `http_cloud`. `main.rs` also sets `NO_PROXY=127.0.0.1,localhost,::1`.
4. **Dual `web_studio.html` Serving:** In dev mode, `serve_ui` reads `web_studio.html` from disk; in standalone/portable builds, it falls back to `EMBEDDED_WEB_STUDIO_HTML` compiled into the binary. Always rebuild `miko-server` after editing `web_studio.html` if testing portable builds or embedded fallback.
5. **Security Middleware:** All routes in `PRIVILEGED_ENDPOINTS` (`crates/miko-core/src/security.rs`) enforce trusted `Host`, `Origin`, and `Referer` headers. All filesystem paths must pass `reject_unc_path` and `AllowedRoots` checks. Never weaken these guards.
6. **Hardware Target:** Windows 11, **NVIDIA RTX 5070 Ti (16 GB VRAM, CUDA 13)**, **32 GB RAM**. When changing local LLM or ONNX memory settings, keep 16 GB VRAM / 32 GB RAM constraints in mind (e.g., `folder_job.rs` frees ONNX VRAM before launching `llama-server`, and `llamacpp.rs` caps `--cache-ram 1024` + `-ctk q8_0 -ctv q8_0` + 10-min idle auto-unload).
7. **Target-Language Skip Parity:** Automatic OCR/batch flows skip text already in the target language (`is_text_already_in_target_lang`, e.g. English signage in EN mode), and `compute_clean_state_hash_opts` MUST stay in sync with `RustCleanerEngine`. Explicit manual user actions MUST set `bypass_target_lang_skip = true`.
8. **Page persistence:** Use `miko-server/src/page_store.rs` for revision checks, batch checkpoints and publication. Keep `expected_revision` tied to the displayed blocks. Never overwrite the manifest with an old copy or discard pending editor changes on a failed save. Validate every page in a group independently. Keep the editor's blocks paired with their revision when applying progress snapshots.
9. **Zero Clippy Warnings & Passing Tests:** Before concluding any Rust code task, run both `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace`.
10. **Model lifecycle:** Hold the manager's device lease across llama.cpp startup, requests and retries. Use the same queue for ONNX workers and model changes. In server workers use AppState::admit_onnx for the memory check under the device lease. Acquire it before engine locks. Check candidates in staging and retain rollback copies. Count ONNX readiness only from a matching checksum and successful execution report.

---

## Agent Maintenance Protocol

When you finish a meaningful feature, bugfix, architecture change, or config/API update:
1. Prepend a concise entry to `docs/RECENT_CHANGES.md` (date, commit hash if committed, summary, touched files, test count).
2. If you added/renamed HTTP routes, CLI flags, `AppConfig` fields, or DB tables, update `docs/API_AND_CONFIG.md`.
3. If you added a crate/module, changed the pipeline, or significantly shifted `web_studio.html` sections, update `PROJECT_CONTEXT.md` (and `AGENTS.md` if top-level invariants changed).
