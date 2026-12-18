# Прогресс оптимизации локальных LLM и VRAM (Miko-chan Manga Studio)

> Оборудование: Windows 11 x64, RTX 5070 Ti (16 ГБ VRAM, CUDA 13), 32 ГБ RAM, `llama-server.exe` build 13335.

## Общий статус — ВСЕ 4 ШАГА ЗАВЕРШЕНЫ (2026-12-18)

- [x] **Шаг 1.** Флаги `llama-server`, единая VLM-сессия без перезагрузки ради `mmproj`, Prefix Caching промптов *(завершён 2026-12-18)*
- [x] **Шаг 2.** Фазовый конвейер главы (OCR → весь перевод и вычитка → вся очистка и рендер) и умное управление VRAM *(завершён 2026-12-18)*
- [x] **Шаг 3.** Оптимизация памяти и выделенного CUDA-потока ONNX Runtime (`miko-ort`, `miko-cleaner`, `miko-server`) *(завершён 2026-12-18)*
- [x] **Шаг 4.** Телеметрия скорости (`cache_n`, `prompt_n`, `predicted_n`, `tok/s`) из `llama-server` в лог, отчёт главы и QA-инспектор + релизная сборка *(завершён 2026-12-18)*

---

## Итоговая сводка по шагам

### Шаг 1 — Флаги `llama-server`, единая VLM-сессия и Prefix Caching
- `crates/miko-translator/src/llamacpp.rs`: `--ctx-checkpoints 1`, `-b 2048 -ub 512/1024`, `--image-max-tokens 560`, авто-откат на `--no-mmproj-offload` при нехватке VRAM (при свободной RAM ≥ 4 ГБ), `VisionDemand` (`Off`/`Prefer`/`Required`), `projector_on_cpu`, защита `failed_projector`.
- `crates/miko-translator/src/{prompts,proofread,client}.rs`, `crates/miko-server/src/{folder_job,studio,llm_hub}.rs`: неизменный `system`-префикс на всю главу, вынос динамического контекста чанка в `user`, сохранение префикса в `proofread.rs`, `"cache_prompt": true`, единый VLM-старт без рестарта между переводом и вычиткой.

### Шаг 2 — Фазовый конвейер и умное управление VRAM
- `crates/miko-server/src/folder_job.rs`: `RenderBatchJob`, `render_and_publish_batch`, `should_defer_batch_render`, `sync_deferred_manifest_context`. Для глав с локальной LLM: OCR → все пачки перевода/вычитки подряд (с чекпоинтами и `rolling_context`) → единый проход очистки и вёрстки в Фазе 3.
- `crates/miko-translator/src/llamacpp.rs`, `crates/miko-server/src/folder_job.rs`: `should_release_onnx_for_reused_server` (не трогать ONNX при `>= 4 GiB` VRAM на уже работающем сервере) и автовыгрузка LLM в конце главы только при `< 1 GiB` VRAM.

### Шаг 3 — Память арены и выделенный CUDA-поток ONNX Runtime
- `crates/miko-ort/src/lib.rs`: `ArenaExtendStrategy::SameAsRequested`, `DirectML::with_memory_pattern(false)`, единый постоянный OS-поток `miko-onnx-worker` (`run_on_onnx_thread`, `drop_on_onnx_thread`), `cuda_shrink_run_options()` (`memory.enable_memory_arena_shrinkage = "gpu:0"`).
- `crates/miko-cleaner/src/{engine,lama,segmenter}.rs`, `crates/miko-server/src/{resources,folder_job,studio,compat,chapter_book,lib,bootstrap}.rs`: `CleanOptions::shrink_cuda_arena` на финальной странице фазы и в одиночных правках редактора; `AppState::with_ocr_engine` и `with_cleaner_engine` для 100% вызовов и выгрузок ONNX на одном потоке.

### Шаг 4 — Телеметрия скорости и Prefix-кэша
- `crates/miko-translator/src/{llamacpp,client,lib}.rs`: `LlamaInferenceStats`, `LlamaInferenceSummary`, `record_inference_response` из `timings` / `usage`.
- `crates/miko-server/src/folder_job.rs`, `web_studio.html`: `llm_perf` в `quality_run` и `/folder_report`, строка `[ИИ-скорость]` в логе и `TRANSLATION_REPORT.txt`, вывод скорости и % кэша промпта в QA-инспекторе главы.

### Финальные проверки
- `cargo clippy --workspace --all-targets -- -D warnings` — 0 предупреждений.
- `cargo test --workspace` — **230 passed**, 0 failed, 4 ignored (+7 новых тестов за 4 шага).
- `node crates/miko-server/tests/reliability-ui.cjs` — OK.
