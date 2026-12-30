# PROJECT_CONTEXT.md — Архитектура и технический справочник Miko-chan Manga Studio (v8.0.0 Pure Rust)

> **Актуальность:** 2026-12-26 · Версия `8.0.0` (`Cargo.toml` / `APP_VERSION_RS`) · 100% Pure Rust (без Python-рантайма; устаревшая Python-ветка v6.x заархивирована в Git-теге `legacy-python-v6`).
> **Быстрый старт для ИИ-агента:** начните с `AGENTS.md`, а для полного списка HTTP-эндпоинтов, CLI-флагов, `AppConfig` и таблиц SQLite откройте `docs/API_AND_CONFIG.md`. Хронология последних правок — в `docs/RECENT_CHANGES.md`.

---

## 1. Что это за программа

**Miko-chan Manga Studio (`sloppy-manga-translator`)** — локальная десктопная веб-студия и расширение для Chrome (Manifest V3) для автоматического перевода и интерактивного сканлейта японской манги (`ja`), корейской манхвы (`ko`) и китайской маньхуа (`zh`) на английский (`en`), русский (`ru`) и ромадзи (`romaji`).

Ключевые свойства системы:
- **Единый бинарник на Rust:** `target/release/miko-studio-rs.exe` (7 workspace-крейтов в `crates/`), запуск < 1 сек, встроенный HTTP/SSE-сервер Axum на `http://127.0.0.1:8000`.
- **Интерактивный SPA-интерфейс:** один файл `web_studio.html` (~32 000 строк, Vanilla HTML/CSS/JS) — минималистичная 2-вкладочная панель Мико (`💬 Чат` / `🧰 Инструменты`) с постоянной историей чатов и автопересказом главы, отдельное полноэкранное окно **«✨ Ретушь и снятие цензуры»** (`#retouch-studio-modal`: поиск полосок, умная и ручная кисти, отдельные режимы мозаики и ретуши, проверка маски перед запуском, Fast Anime-LaMa / Smart / ComfyUI + Fooocus Inpaint + авто-промпт WD14), история главы T01–T09 с ревизиями и экспортом, 6-фазные сценарии (`#miko-workflows`), адаптер ComfyUI (`#miko-comfyui`), 7-классовый визуальный QA (`#miko-qa`), редактор бабблов, ручная маска AI Redraw, слои и история, маски замазки, шрифты, инструменты главы (`#chapter-tools-modal`), канон 18+, live-монитор (SSE), 5-вкладочные настройки (`#settings-modal`) и менеджер локальных моделей.
- **Гибридный AI-перевод:** облачные OpenAI-совместимые модели (по умолчанию `https://moduleapi.pro/v1`) + встроенный управляемый `llama-server.exe` (GGUF на CUDA/CPU) + Ollama, с автоматическим разделением обычных и 18+ реплик, кэшированием в SQLite и авто-вычиткой QA-линтером.
- **Локальное компьютерное зрение на GPU (ONNX Runtime):** 6 обязательных моделей `.onnx` + опциональный нейросетевой детектор цензуры `censor_seg_yolo11m.onnx` в `models/onnx/` (детекция бабблов/текста, сегментация полигонов, японский OCR, сегментация штрихов текста, инпейнтинг Anime-LaMa, сегментация полос/мозаики цензуры) без зависимости от PyTorch/Python.

---

## 2. Целевое железо и ограничения окружения

- **ОС:** Windows 11 (x64). Оболочка в разработке — Windows PowerShell.
- **Видеокарта:** NVIDIA GeForce **RTX 5070 Ti (16 ГБ VRAM, Blackwell, CUDA 13)**.
- **ОЗУ:** **32 ГБ RAM** (критично учитывать при запуске тяжёлых GGUF >16 ГБ вроде плотной 31B Q6_K, которая частично выгружается в ОЗУ).
- **Сеть / VPN:** на ПК используется VPN в режиме TUN / Fake-IP (`198.18.x.x`).
  - `main.rs` принудительно выставляет `NO_PROXY=127.0.0.1,localhost,::1`.
  - В `miko-translator` локальные клиенты (`http_local`, `http_cloud_direct`, `LlamaCppManager`) собраны с `.no_proxy()`, чтобы `127.0.0.1` / `localhost` / `::1` не уходили в VPN-прокси, а внешнее облако (`http_cloud`) ходит через системную сеть/VPN.
- **`.bat` скрипты:** строго чистый **ASCII** и переводы строк **CRLF (`\r\n`)** (UTF-8 / кириллица ломают `cmd.exe`).
- **Секреты:** `config.json` содержит личные API-ключи (`unsloth_api_key`, `hf_token`) и находится в `.gitignore`. Шаблон без ключей — `config.example.json`.

---

## 3. Сквозной конвейер обработки главы (End-to-End Pipeline)

- В `pipeline.rs` повторное чтение исходных областей RT-DETR восстанавливает длинные надписи, пропущенные при объединении детекций. Дубль удаляется только при совпадающем тексте и вложенных областях разных типов. Фуригана коротких имён хранится в блоке и участвует в анализе главы. Оба варианта построения маски очистки используют одну проверку белой обводки перед обработкой полигона.
- У моделей с `--n-cpu-moe` автоподбор llama.cpp отключается. Коррекция выполняется по показаниям NVML и свободной ОЗУ. Статистика загрузок относится к сеансу, `quality_run` в манифесте относится к последнему запуску главы. Подробности в `docs/API_AND_CONFIG.md`.

Пакетный перевод папки выполняется в `crates/miko-server/src/folder_job.rs` (`translate_folder` -> фоновая async-задача) и транслирует живое состояние клиенту через `/folder_stream` (SSE) и `/folder_status`:

1. **Сканирование папки и прескан (`OCR` + `Pass 0`)**
   - `SourceOptions::resolve` задаёт направление чтения. Для японского и режима «Авто» по умолчанию RTL, для корейского и китайского LTR. Реальный распознаватель — японский NAR. Выбор KO или ZH сопровождается предупреждением. Порядок и язык входят в ключ предварительного OCR. Сохранённые ручные блоки используются в исходном порядке.
   - `miko-ocr::RustOcrEngine` на CUDA ONNX прогоняет страницы:
     - `rtdetr_v2_comic.onnx` (3 класса: `bubble`, `text_bubble`, `text_free`) + `yolo_bubble_det.onnx` + `yolo26s_seg.onnx` (полигоны чаш бабблов).
     - `fuse_detections` объединяет детекции, `merge_split_column_strips` склеивает разорванные колонки, `sort_detections_reading_order` сортирует по порядку чтения (`rtl`/`ltr`).
     - `verify_closed_bubble_cavity` и `find_enclosing_diagram_box` защищают диаграммы и рамки без полигона от ложного отсева.
     - `compute_tight_ink_bbox` + `has_meaningful_ink` обрезают кроп по чернилам; `manga_ocr_nar_small.onnx` (+ словарь `nar_vocabulary_6817.json`) распознаёт текст; `filter.rs` фильтрует галлюцинации, SFX, вздохи и служебный шум.
   - `ChapterAnalysis::build` (`miko-translator/src/chapter.rs`, < 5 мс, без LLM) анализирует всю главу:
     - Находит повторяющиеся имена в катакане, сопоставляет серию с базой фандомов (`assets/fandom_names.json`) и извлекает локальный «Паспорт героев главы» для авторской манги (`extract_chapter_character_profiles`: карточки `Имя(возраст)`, самопредставления, частые обращения с суффиксами, пометка `auto-lock:chapter-intro`) -> строит **Name Lock** и `character_profiles`.
     - Сопоставляет 18+ термины со встроенным каноном (`assets/canon_en_adult.json` + пользовательские оверрайды из SQLite `canon_overrides`).
     - Вычисляет плотность NSFW (`nsfw_line_ratio`, `nsfw_explicit_lines`) и формирует краткий `chapter_brief` (<= 600 символов).

2. **Разбиение на пачки, фазовый режим и управление VRAM**
   - `build_page_batch_ranges` (`batch_plan.rs`) делит страницы на пачки по `batch_pages` (до 100) с авто-слиянием/балансировкой мелких «хвостов» по 1–5 страниц.
   - Для глав с локальной LLM (`llama.cpp` / Ollama) или гибридной локальной вычиткой / 18+ разделением после prepass включается **фазовый конвейер** (`should_defer_batch_render`): все пачки сначала переводятся и вычитываются подряд с чекпоинтами `checkpoint_drafts` и синхронизацией `rolling_context`, а очистка ONNX и вёрстка всех страниц выполняются одним проходом в Фазе 3 — без выгрузки и перезагрузки GGUF между пачками.
   - При новом запуске или перезапуске `llama.cpp` (а также при остатке VRAM `< 4 GiB` на уже запущенном сервере) менеджер под общей блокировкой устройства выгружает простаивающие движки OCR и очистки на постоянном потоке `miko-onnx-worker`; при свободном запасе `>= 4 GiB` (`Pressure::Normal`) ONNX-движки остаются резидентными рядом с лёгкой LLM.
   - В конце главы автоматическая выгрузка `llama-server` выполняется только при критическом дефиците VRAM (`< 1 GiB`), чтобы при нормальном остатке модель оставалась горячей для редактора и следующей главы (10-минутный idle-watchdog и выгрузка по потребности в `admit_onnx` сохраняются).
   - Если сработала защита по памяти, `folder_job.rs` сохраняет полученные переводы и ожидающую вычитку, а уже полностью переведённые пачки из очереди Фазы 3 очищает и публикует. После прерываемого ожидания повторяются только недостающие реплики в той же локальной модели с сохранением привязки к страницам (лимит — два повтора на пачку).

3. **Гибридный перевод (`miko-translator/src/client.rs`)**
   - `AppConfig::translation_snapshot` исключает облачные настройки из профиля `local_only`. Для отдельных реплик, CLI, глав и ручных действий используются те же настройки разделения. Привязка ключа к адресату описана в [справочнике API](docs/API_AND_CONFIG.md).
   - В смешанном режиме `ChunkRunConfig::cloud_prompts` отделяет данные для облака при обычном, параллельном и фоновом переводе, дроблении, повторах и QA. Проверяются обе части прошлых пар и будущие реплики. Автоматические имена, полная сводка и подсказка из имени папки остаются локально. Фоновая пачка формируется только из разрешённых строк и сохраняет фильтрацию контекста при отключённом резервном маршруте.
   - `TextBlock.translation_local` сохраняет происхождение перевода, включая локальный резервный маршрут и вычитку. Кэш читает `model_id` вместе с текстом. `folder_job.rs` передаёт полный контекст локальной модели и отдельный список без локальных черновиков облаку. Для старых манифестов без отметки доступна только классификация по тексту. Гибридный режим не гарантирует распознавание всех приватных строк.
   - **Кэш и быстрые таблицы:** сначала проверяется SQLite `translation_cache` (ключ учитывает текст, язык, модель и хеш промпта), защита от переперевода текста уже на целевом языке (`is_text_already_in_target_lang`, если не задан `bypass_target_lang_skip`), и мгновенная таблица чистых стонов (`match_pure_moan_en` в `canon.rs`).
   - **Облачный путь:** параллельная отправка до 3 чанков одновременно (`http_cloud`, таймаут 90 с) + конвейерный prefetch следующей пачки в фоне, пока работает локальная модель. При цензуре (`content_filter` / `safety` / отказ / пустой ответ) — умное подробление на 8-фразные подчанки либо откат на локальную модель.
   - **Раздельный режим Cloud + 18+ (`preflight_nsfw_split`):** явные 18+ фразы сразу маршрутизируются на локальную модель, а обычные реплики — в облако (с откатом оставшихся на локальную, если облако упало или вернуло 502/отказ).
   - **Локальный путь (`llama.cpp` / Ollama):**
     - **Динамический мега-батчинг** (`partition_ranges_for_local_budget`): упаковывает всю пачку (~80–120 фраз) в минимальное число равномерных запросов с авто-делением пополам при переполнении контекста.
     - `LlamaCppManager` (`llamacpp.rs`) поднимает `tools/llama_cpp/llama-server.exe` с флагами `-ngl auto -fit on -fitt <llamacpp_reserve_mib> --fit-ctx 8192 -fa on -np 1 --jinja -c <ctx> -ctk q8_0 -ctv q8_0 --cache-ram <1024|1536|2048> --ctx-checkpoints <3|4> -b 2048 -ub 512/1024 --reasoning off --log-file logs/llama_server.log` (и `--image-max-tokens 560` при `mmproj`, с учётом доступной ОЗУ при размещении проектора и сохранением телеметрии `LlamaInferenceStats` из `timings`), привязывает процесс к Win32 Job Object (`KILL_ON_JOB_CLOSE`) и выгружает его через 10 мин простоя (`LLAMA_IDLE_UNLOAD_SECS = 600`).
     - Для Prefix Caching (`cache_prompt: true`) статический `system`-промпт фиксируется неизменным на всю главу (`prompts.rs`), динамический контекст чанка перенесён в `user`, а `proofread.rs` дописывает правила вычитки строго в хвост `system`. При включённой визуальной вычитке прогрев и перевод сразу стартуют с `mmproj` (`VisionDemand::Prefer`), исключая перезагрузку модели перед вычиткой.
     - Таймаут `http_local` — **900 секунд**.
   - **Post-QA Linter (`qa_lint.rs`):** проверяет каждую переведённую реплику на `NameDrift`, `CanonForbidden`, `GrammarAnchor`, `StyleBan`, `UntranslatedJp`; в режиме `fix_and_retry` исправляет по правилам и отправляет проблемные строки на точечный доперевод.
   - Анализ с `chapter_prepass` учитывает актуальные сохранённые страницы всей главы и результаты OCR даже при повторе отдельных файлов. Перед очередной пачкой восстанавливаются до 16 последних реплик. Фоновая подготовка наследует контекст с теми же правилами исключения локальных реплик.
   - Кэш SQLite для главы учитывает файл, версию исходника, блок, соседние исходные фразы, модель, профиль, промпт, сводку и словарь. Размер пакета и текущая позиция внутри запроса могут меняться. После перевода `page_store::checkpoint` сохраняет блоки до отрисовки. При остановке вычитки в `pending_review_ids` остаются необработанные идентификаторы. Запрос без полученного ответа может потребовать повторного вызова модели.

   - **Локальная вычитка** (`miko-translator/src/proofread.rs`, `folder_job.rs`, `studio.rs`) в режиме «Максимум» проверяет новые переводы перед очисткой. Порядок реплик сохраняется, ключ кэша учитывает позицию, контекст и маршрут. Кэш хранит черновики, манифест и состояние страницы содержат итог. При включённом `use_image_context` Gemma 4 31B IT и Gemma 4 26B-A4B получают JPEG через локальный llama.cpp с родным `mmproj` (`models/gguf/mmproj-gemma-4-31B-it-Q8_0.gguf` или `models/gguf/gemma-4-26B-A4B-Heretic-Stable.mmproj-q8_0.gguf` / `mmproj-gemma-4-26B-A4B-it-*.gguf`). Для MoE-моделей при активном `mmproj` авто-оффлоад добавляет `+1` слой в ОЗУ (`effective_n_cpu_moe_for_launch`) для запаса VRAM на 16 ГБ GPU.

4. **Очистка / инпейнтинг (`miko-cleaner`)**
   - `RustCleanerEngine` (`engine.rs`, `CLEAN_ALGO_VERSION = "rust_lama_v6"`):
     - Проверяет дисковый WebP-кэш по `compute_clean_state_hash_opts` (исключает удалённые/непереведённые/целеязыковые блоки).
     - Строит точную маску текста через `comic_text_segmenter.onnx` (`segmenter.rs`) + морфологию `cv.rs` + учёт `clean_bbox`, `text_bbox`, `bubble_polygon`, `mask_dilate` и ручных мазков `custom_mask_strokes`.
     - В зависимости от фона применяет быструю заливку, гармонический решатель Лапласа–Дирихле (`inpaint_laplace_sor`), восстановление стенок (`hermite_wall_bridge`) или нейросетевой инпейнтинг `anime_lama.onnx` (`lama.rs`).

5. **Вёрстка и отрисовка (`miko-renderer`)**
   - `RustRendererEngine` (`engine.rs`):
     - Классифицирует роль баббла (`BubbleTextRole`), подбирает целевой кегль страницы (`compute_page_target_base_fs`, ~20 px на 1650 px скане), гармонизирует кегли (`harmonize_page_roles`, с мягким запасом вверх для крупных просторных овалов через `dialogue_spacious_cap_fs`, защищено от паник на разворотах).
     - Строит маску полости в границах `blk.bbox`, запускает якорный решатель (`solve_bubble_layout_anchored`) с адаптивным горизонтальным сжатием, правилами комикс-типографики (`typography.rs`: запрет двойных мягких дефисов, корректный перенос 3-согласных кластеров, процедурные цензурные квадраты `■`) и авто-спасением при переполнении.
     - Рисует текст шрифтами из `fonts/` через `ab_glyph` (`painter.rs`) с адаптивным контрастным ореолом при касании тёмных стенок.

6. **Сохранение результатов**
   - Выходные папки сохраняют суффиксы `_EN`, `_RU`, `_ROMAJI`. Состояние главы хранится в `.translation_state.json`. Для записи `page_store.rs` блокирует файл `.translation_state.lock`, перечитывает состояние и проверяет ревизию. Долгие вызовы OCR, перевода и отрисовки выполняются за пределами этой блокировки.
   - Сохраняются до восьми предыдущих состояний блоков и оформления на страницу и последняя читаемая копия манифеста `.translation_state.json.bak`. Откат создаёт новую ревизию. Для старых страниц без отметки исходника полное сравнение доступно после следующей записи.
   - Для группы до восьми страниц временные изображения готовятся до блокировки. Если после очередной страницы прошло две секунды, группу закрывают досрочно. `publish_group` сверяет каждую ревизию и оригинал. Успешные страницы входят в один манифест, конфликтующие остаются без изменений. Полный JSON всё ещё читается и перезаписывается для каждой группы.
   - Манифест и файл изображения заменяются по отдельности. При сбое между заменами отметка изображения расходится с манифестом. Продолжение заново рисует страницу из сохранённых блоков. При изменении размера файла или точного времени записи оригинала требуется новое распознавание.
   - При возобновлении готовые страницы учитываются в анализе главы, а модель получает пропущенные реплики. Статус `partial` означает пропуски или ошибки при наличии обработанных страниц. Изображения без данных перевода отмечаются как непроверенные и сохраняются при обычном продолжении.

---

## 4. Карта крейтов и исходных файлов (`crates/`)

### `crates/miko-core` — общие модели, БД и безопасность
- `src/models.rs` — `TextBlock`, `MaskStroke`, `CleanBaseRef`, `RedrawLayerRef`, `SfxExclusionRect`, `RedrawCandidateKind`/`RedrawCandidateState`/`RedrawCandidate`, `SfxOutcome`/`SfxLayerItem`, `GlossaryEntry`, `CanonOverride`, `AppConfig`, `FolderJobState`, геометрия полигонов (`clip_polygon_to_rect`, `polygon_area_abs`, `normalize_clean_bbox`), хеши пикселей/цепочек слоёв/SFX и санитизация параметров, загрузка/сохранение `config.json`.
- `src/security.rs` (338) — `PRIVILEGED_ENDPOINTS`, проверка `Host`/`Origin`/`Referer`, `AllowedRoots`, `reject_unc_path`, `is_loopback_http_url`, `mask_api_key`.
- `src/atomic.rs` — подготовка соседнего временного файла, синхронизация и замена при сохранении.
- `src/storage.rs` — `StudioDb`, SQLite WAL. Таблица `cache_maintenance` хранит версию проверки переводов. `purge_refusal_cache` обрабатывает старые строки порциями по 512 и пропускает обработанную версию. Схема таблиц описана в `docs/API_AND_CONFIG.md`.
- `src/storage/migration.rs` проверяет SQLite вместе с WAL до записи, поддерживает переходы `0/1/2→3` (`user_version=3`, 14 таблиц и 9 AI-индексов) с комплектом `pre-ai-v0/v1/v2-<id>` и пробной миграцией. `src/storage/memory.rs` реализует таблицы `ai_series`, `ai_series_chapter`, `ai_fact`, `ai_fact_source`, 6 индексов `idx_ai_*`, безспойлерный поиск, обнаружение конфликтов ручных источников и расчёт сигнатуры R07. `src/storage/workflow.rs` реализует таблицы `ai_workflow`, `ai_step` и 3 индекса `idx_ai_workflow_*`/`idx_ai_step_*` (X13 идемпотентность). `src/storage/operations.rs` связывает намерение `ai_operation` и занятую запись `ai_device`, а также ведёт три отдельных FULL-WAL журнала: `miko_studio.exports.db` (`story_export`), `miko_studio.actions.db` (`ai_action_intent`) и `miko_studio.comfyui.db` (`comfy_intent`). Отдельное соединение FULL обязательно для запуска. Содержимое переписки исключено.
- `src/lib.rs` (149) — экспорты, `is_text_already_in_target_lang`, `is_translation_effectively_unchanged`.

### `crates/miko-ort` — ONNX Runtime
- `src/lib.rs` — динамический поиск и инициализация `onnxruntime.dll` (`ORT_DYLIB_PATH` -> `models/ort_runtime/`), авто-поиск CUDA DLL (`MIKO_CUDA_DLL_DIR`, `CUDA_PATH`, PyTorch `torch/lib`), `scan_onnx_inventory`, `verify_onnx_model`, выбор EP (`Cuda` с `ArenaExtendStrategy::SameAsRequested` + `Heuristic` -> `DirectMl` без memory pattern -> `Cpu`), выделенный постоянный поток `miko-onnx-worker` (`run_on_onnx_thread`, `drop_on_onnx_thread`) и сжатие CUDA-арены (`cuda_shrink_run_options`).

### `crates/miko-ocr` — детекция и распознавание текста
- `src/languages.rs` — приоритет словаря из `models/onnx`, затем из `models/manga-ocr-nar-small`, затем встроенного. `OcrCapabilities` показывает состав словаря и наличие файлов для интерфейса. Поле `japanese` отражает предварительную проверку.
- `src/strips.rs` — на длинных вертикальных страницах детекция идёт полосами высотой 1536–3072 пикселя с перекрытием 25 %. Координаты рамок и полигонов восстанавливаются в системе всей страницы. Совпадения между полосами удаляются по площади пересечения и расстоянию от среза. Сортировка и распознавание выполняются на целой странице.
- `src/detectors.rs` (876) — ONNX-обёртки `RtDetrDetector`, `YoloBubbleDetector`, `YoloSegDetector`, IoU и `fuse_detections`.
- `src/filter.rs` — `classify_filter_reason`, детекция галлюцинаций, SFX (`is_likely_sfx_text`, `should_skip_sfx_block`), вздохов (`is_pure_sigh_text`), нормализация римских цифр в японских классах (`normalize_school_roman_numerals`) и заиканий NAR (`sanitize_nar_stutter`).
- `src/pipeline.rs` (660) — `RustOcrEngine`, `OcrOptions`, `process_rgb_image`, слияние колонок, ручной OCR региона.
- `src/lib.rs` (625) — публичные реэкспорты и тесты.
- `src/tight_ink.rs` (549) — `compute_tight_ink_bbox`, `has_meaningful_ink`, `verify_closed_bubble_cavity`, `find_enclosing_diagram_box`.
- `src/preprocess.rs` (236) — кропинг, паддинг, препроцессинг под ViT/NAR.
- `src/nar.rs` (193) — `NarRecognizer` (`manga_ocr_nar_small.onnx` + `assets/nar_vocabulary_6817.json`).
- `src/reading_order.rs` (116) — total-order сортировка бабблов без float-паник (`sort_detections_reading_order`).

### `crates/miko-cleaner` — очистка, инпейнтинг, Smart-ретушь и отдельное увеличение
- `src/engine.rs` — `RustCleanerEngine`, `CleanOptions`, `CLEAN_ALGO_VERSION = "rust_lama_v6"`, логика масок, классификация фона баббла, интеграция с кэшем и LaMa, а также чистый расчёт кандидатов MA-11/MA-12 без публикации (`preview_redraw_mask_a`, `compute_redraw_candidate`, `RedrawMethod` Fast+Smart, `RedrawExecutor`, `RedrawTransform`, `R035Metrics`, строгое разделение `A`/`G`, `changed_outside_a == 0`).
- `src/lib.rs` — публичный API и 25 юнит-тестов (включая MA-11.2 и MA-12.1/12.2/12.4 тесты детектора кандидатов с отрицательными контролями, Smart-контуров/растра и тайлового увеличения).
- `src/cv.rs` — чистый Rust CV: морфология (`dilate_ellipse`, `erode_ellipse`), компоненты связности, L2 distance transform, `inpaint_laplace_sor`, `hermite_wall_bridge`, заливка полигонов, `detect_interior_holes`, `rasterize_redraw_mask_a`, `rasterize_explicit_mask_a`, `blend_candidate_strict_a` и оконный детектор визуальных кандидатов `detect_visual_candidates` (полосы, многотоновая мозаика с многофазным поиском, дефекты скана с отклонением рамок/клетки/штриховки/растра).
- `src/smart.rs` — MA-12.2 локальные Smart-режимы (`RemoveText`, `RestoreBg`, `ContinueLines`, `ReconstructOccluded`), анализ кольца `analyze_art_ring` (`ArtClass`), объяснимый `choose_smart_auto_profile` по проверенным локальным профилям (без Artist до MA-15), фазовый синтез растра/штриховки, продолжение контуров сплайнами Эрмита и метрики `compute_r035_metrics`.
- `src/upscale.rs` — MA-12.4 отдельное увеличение (`UpscaleMode`, `upscale_image_tiled`): эталон Lanczos3, отключаемая анти-рингинговая коррекция линий/мелкого текста, перекрывающиеся тайлы с обрезкой полей и проверка квот декодированного размера (`64 МП`, `16 384 px`) до выделения памяти.
- `src/censor_seg.rs` — опциональный нейросетевой детектор 2D-цензуры `CensorSegDetector` (`models/onnx/censor_seg_yolo11m.onnx`, YOLOv11m-seg: классы `Censor Bar` и `Pixelation`) с тайлингом `2×3` на высокоразрешённых страницах манги и кластеризацией соседних полосок (`cluster_nearby_censor_regions`, `gap <= 40 px`) в единую бинарную маску `mask_a` (рисунок между полосками = `0`).
- `src/lama.rs` — `AnimeLamaInpainter` (`anime_lama.onnx`, `inpaint_on_page`, `inpaint_crop_rgb`, `inpaint_candidate_crop` на независимом буфере с возвратом `(scale_x, scale_y)` для R03).
- `src/segmenter.rs` (281) — `NeuralStrokeSegmenter` (`comic_text_segmenter.onnx`).
- `src/cache.rs` (220+) — `compute_clean_state_hash_opts` и `compute_clean_state_hash_v2` (`v9-source-sfx-ordered`, включает `source_sha256` и `sfx_exclusion_hash`, обходит несовместимые старые v8-записи кэша; слои в кэш очистки не пишутся).
- `src/disk_cache.rs` — `CleanDiskCache`, до 240 WebP на диске, до 48 изображений и 128 МиБ RGB-буферов в оперативной памяти на экземпляр. `CleanPageResult.cleaned` и кэш используют общий `Arc<RgbImage>`. Большая страница может обслуживаться только с диска.

### `crates/miko-translator` — LLM-перевод, канон и QA
- `src/readings.rs` — чтения имён из примечаний `romaji=…`, транслитерация каны, локальные запросы для непрочитанных фрагментов с соседними репликами. Ответы с оставшимися кандзи отбрасываются. Для обычного пакетного режима `target_lang=romaji` предусмотрен отдельный промпт и проверка полноты перед сохранением результата.
- `src/client.rs` (3 400+) — `RustTranslator`, `TranslateBatchRequest/Result`, облачный/локальный роутинг, 3x параллельные облачные чанки, 8-фразное дробление при отказах, `partition_ranges_for_local_budget` (мега-батчинг), `call_llamacpp_chat`, `call_ollama_chat`, `verify_local_vision_pair`, `call_local_vision_prompt`, `EndpointCircuitBreaker`, `TranslateRunControl`.
- `src/client/chat.rs` — отдельный `RustTranslator::stream_chat` для свободного диалога и вопросов по сохранённому тексту. `LlamaCppManager::chat_runtime` под общей блокировкой устройства выбирает совместимый процесс. На том же адресе проверяются шаблон и бюджет, затем читается SSE. Для вопросов отдельная инструкция ограничивает ответ переданными фрагментами. JSON скрыт до проверки источников. Переводческие подсказки, кэш, изображения и инструменты в чате отключены. Облако и Ollama доступны обычному переводчику.
- `src/lib.rs` — экспорты, утилиты глоссария (Sakura/TSV/CSV/JSON-парсер `parse_glossary_file_content`), высокоуровневые тесты.
- `src/fast_dict.rs` — `FastDict` (`assets/fast_dict.json`, ~1 650+ фраз и SFX из кураторской таблицы и `nanoskript/jp-onomatopoeia`), мгновенный перевод однозначных коротких реплик и SFX без вызова LLM (с учётом пунктуации и приоритета пользовательского глоссария).
- `src/jmnedict.rs` — `JmnedictDb` (`assets/jmnedict_names.tsv.gz`, ~893 КБ gzip, 131K японских фамилий, имён и топонимов из `japanese-personal-name-dataset` + `EDRDG JMnedict 3.6.2`), контекстное авто-извлечение чтений (`auto-lock:jmnedict`).
- `src/llamacpp.rs` — `LlamaCppManager`, сканирование split-GGUF в `models/gguf/`, `VisionState`/`VisionPairInfo`/`inspect_vision_pair`/`record_vision_probe` (проверка пары GGUF+`mmproj` с инвалидацией по штампам файлов), сборка CLI-аргументов (`build_llama_server_args`), авто-откат неподдерживаемых флагов, Win32 Job Object, 10-минутный idle-watchdog.
- `src/llamacpp/admission.rs` — проверка открытой операции, запись исхода, ограничение после ошибки памяти и сверка. `src/client/local.rs` проверяет состояние внешнего Ollama без долгого захвата устройства. Для GGUF и Ollama он читает ответ до конца с ограничением размера, без перехода по редиректам. Прерванный запрос сохраняет запрет.
- `src/prompts.rs` — системные/пользовательские промпты, антицензурная обёртка, детектор диалоговых пар «Вопрос → Ответ» (`detect_direct_address_qa_hints`), компактные лимиты символов для узких бабблов (<=42), парсер плоского JSON, `is_refusal_response`, `kana_to_romaji`, `compute_translation_cache_key_with_prompts`.
- `src/local_models.rs` (825) — каталог `RECOMMENDED_LOCAL_MODELS`, `ModelFamily`, `inference_profile_for_model`, `assess_hardware_fit` (под 16 ГБ VRAM + 32 ГБ RAM), `recommended_n_cpu_moe`.
- `src/canon.rs` — `CanonDb`, загрузка `assets/canon_en_adult.json` (включая школьные шифры `C学`/`K校`/`D学`/`S学`), `merge_overrides`, `is_explicit_nsfw_line`, `match_pure_moan_en`.
- `src/qa_lint.rs` — `QaMode` (`Off` / `Fix` / `FixAndRetry`), `lint_pair`, детекция дрейфа имён (Левенштейн) и нарушений канона/грамматики.
- `src/names.rs` — `FandomDb` (`assets/fandom_names.json`), извлечение имён из катаканы со стоп-листом заимствований, `resolve_name_lock`, `extract_chapter_character_profiles` («Паспорт героев главы»).
- `src/chapter.rs` — `ChapterAnalysis::build` (включая `character_profiles`) и `chapter_brief`.
- `src/chapter/reading.rs` — `Index` над уже ограниченной областью. Соседние окна перекрываются. Сводки содержат точные выдержки. При перечитывании того же выбора переиспользуются узлы с прежним хешем. Ранжирование учитывает запрос, обзор главы и сверку глоссария, порядок отобранных фрагментов восстанавливается.

### `crates/miko-renderer` (5 458 строк) — вёрстка и шрифты
- `src/lib.rs` (1 475) — экспорты, `list_available_fonts`, `FontInfo`, интеграционные тесты.
- `src/typography.rs` (1 243) — `format_comic_typography`, переносы/дефисы без двойных мягких дефисов, слогоделение, `compact_scream_for_narrow_bubble`.
- `src/layout.rs` (1 107) — `solve_bubble_layout_anchored`, `classify_bubble_role`, `harmonize_page_roles`, `compute_page_target_base_fs`.
- `src/engine.rs` (900) — `RustRendererEngine`, построение маски полости, auto-rescue pass, процедурные глифы (включая цензурные квадраты).
- `src/painter.rs` (733) — `FontCache`, рендер `ab_glyph`, проверка контакта со стенкой (`check_text_lines_wall_contact`), обводка/ореол.

- `src/transform.rs` — проверка сводного слоя текста, обводки и подложки по маске полости, поворот относительно центра и перенос на страницу. Авторасширение использует однородный светлый фон и проверяет расстояние до соседних блоков.

### `crates/miko-server` — сервер, конвейер и хабы
- `src/ai.rs` — короткоживущие сеансы вкладок, локальный профиль с закрытым по умолчанию доступом к главе и сверка по явно показанной операции. В `src/lib.rs` дополнительная проверка источника документа для `/ai/`.
- `src/ai/chat.rs` — один диалог на сеанс и один текущий запрос. Только завершённые пары хранятся в памяти, содержимое не пишется в БД. Фоновая задача владеет вызовом модели, медленные вкладки получают последний снимок через `watch`. Отмена прекращает выдачу. После отправки запроса исполнитель ждёт завершения, при неизвестном исходе требуется сверка. `--no-ai-chat` отключает приём запросов чата. [Контракт и ограничения](docs/API_AND_CONFIG.md#сеанс-мико-локальный-чат-и-сверка-устройства).
- `src/ai/reading.rs` — выдача и проверка `snapshot_id` в пределах диалога вкладки. При смене источника создаётся новый диалог. Сервер отбирает до 48 фрагментов, сверяет 1–4 цитаты и сам строит адреса по странице и ID блока. Повторная проверка выполняется перед вызовом, при завершении и при выдаче ответа. `--no-ai-reading` оставляет только свободный чат.
- `src/ai/story.rs` и `src/ai/story/{editions,export,generation,auto}.rs` — изолированный Story T01–T09. Открывает ограниченный снимок после проверки владельца вкладки, отзывает область при смене контекста, генерирует с оконной обработкой длинных глав без истории диалога, сохраняет атомарные ревизии, ручные поколения и отдельные черновики при 409, сверяет отмену с публикацией и выдаёт счётчики фактического охвата. TXT/Markdown/JSON проходят одноразовое подтверждение, FULL-журнал экспорта, проверку свободного места и публикацию без перезаписи. `.miko/story` хранит версии и технические квитанции без текста в журнале вычислений. `after_translation` отключён по умолчанию, ключуется запуском и профилем и запускается только после `completed`.
- `src/ai/actions.rs` и `src/ai/actions/{registry,read}.rs` — закрытый реестр из 27 действий (MA-05 + MA-06 + MA-09 + `apply_redraw_layer` из MA-11 + `apply_sfx_outcome` и `export_upscaled_page` из MA-12), строгий парсер/валидатор команд без обхода ограничений, чтение статуса/отчёта/QA/поиска без записи, единое одноразовое подтверждение, FULL-журнал `miko_studio.actions.db`, жёсткое закрепление `local_only_locked` и откаты `--no-ai-actions` / `--no-ai-editorial` / `--no-ai-memory` / `--no-ai-layers` / `--no-ai-smart`.
- `src/ai/memory.rs` — сервис памяти произведения (`/ai/memory/{series_list,query,check,export}`): безспойлерный поиск по SQLite-индексам, сверка перемещённых/устаревших глав, экспорт JSON/Markdown, локальная передача фактов с сигнатурой R07 (`resolve_translation_memory`, без облака, с обходом `FastDict` для спорных терминов) и исполнители 7 подтверждаемых действий MA-05 (`memory_*`).
- `src/ai/redraw.rs`, `src/ai/artist.rs`, `src/ai/smart.rs`, `src/ai/sfx.rs`, `src/ai/upscale.rs` — серверные задания AI Redraw (единый контракт вариантов Fast + Smart + Artist через MA-14 ComfyUI с быстрым WD14 / Vision-подсказкой `/ai/redraw/artist/vision_hint`, авто-промптом WD14 на нестёртом кропе с белым списком тегов, бенчмарком R03.5 `/ai/redraw/benchmark` и подробным логированием `[Redraw]` / `[Redraw/ComfyUI]` / `[Redraw/Scan]` в `logs/miko_studio.log`), поиск/редактирование кандидатов (`/ai/redraw/candidates/{scan,update}`, объединяющий опциональный `YOLOv11m-seg` с попиксельным `seg_mask_b64` и CV-детектор), проверенные профили R03.5 с отсевом невыигрышных (`rejected_inferior`, `.miko/redraw_profiles.json`), ограниченная пакетная галерея (`/ai/redraw/gallery/{start,status,cancel}` с жёстким запретом D05), локализация звуков SFX (`/ai/sfx/preview` + `apply_sfx_outcome`), отдельное увеличение (`/ai/upscale/preview` с честным статусом `upscale_backends` / `realesrgan` + `export_upscaled_page` в `.miko/exports/`) и откаты `--no-ai-smart` / `--no-ai-comfyui`.
- `src/ai/workflows.rs` и `src/ai/workflows/{planner,runner}.rs` — полный 6-фазный координатор сценариев (MA-13 + MA-15.4, 10 маршрутов `/ai/workflows/*`, SQLite `user_version=3` `ai_workflow`/`ai_step`): 4 пресета, закрытые типы шагов MA-05, парсер текстового запроса из чата в единый канонический план (`plan_hash`, включая `use_artist` и `update_memory`), валидатор циклов/зависимостей/недоступных шагов, шаблоны `.miko/workflow_templates.json`, тайлинг длинных полос (`<= 2048 px`) и ограничение буфера 1 страницей, разрешённые факты памяти серии в фазе 2, слияние с активным `folder_job` и замок `local_only_locked` в фазе 3, пауза `waiting_choice` без GPU в фазе 4 (с возвратом к локальным Fast/Smart при отключении Artist во время паузы), 7-классовый визуальный QA и постраничный контроль X01/X03 в фазе 5 с сохранением `partial` по X11, однократная «История» + `memory_update_summary` (без автоизменения без MA-05) и отчёт `.miko/workflow_reports/wf_<id>.json` в фазе 6, `reconcile`, `resume` и `--no-ai-workflows`.
- `src/ai/comfyui.rs` и `src/ai/comfyui/{transport,graph}.rs` — выключаемый адаптер локального ComfyUI (MA-14, 8 маршрутов `/ai/comfyui/*`, FULL-журнал `.miko/miko_studio.comfyui.db`): строгий loopback HTTP + чистый RFC 6455 WS без редиректов/прокси/сетевых узлов, встроенный граф `sdxl_inpaint_v1` с независимым валидатором, нативным `1024×1024` Crop-and-Stitch, разбором ошибок `/history/{prompt_id}` (`extract_comfy_history_error`), опциональным автодетектом V1/V3-узлов (`DifferentialDiffusion`, `CLIPSetLastLayer(-2)`, Acly **Fooocus Inpaint** `INPAINT_LoadFooocusInpaint`/`INPAINT_ApplyFooocusInpaint`/`INPAINT_VAEEncodeInpaintConditioning` и **WD14 Tagger** `WD14Tagger|pysssss` + `clean_wd14_tags_for_decensor`), полярностью `LoadImage` (`1 − alpha`), дополнением до кратности 8 и `changed_outside_a == 0`, предпросмотром раскрытия, ожиданием чужой очереди `/queue` без `DeviceLease` (X04), калибровкой `.miko/comfyui_calibration.json`, адресной отменой только при доказанной поддержке (без общего `/interrupt` и `/free`), сверкой X06/X08/X09 и откатом `--no-ai-comfyui`.
- `src/redraw_store.rs` и `src/ai/layers.rs` — неизменяемое lossless PNG хранилище `.miko/redraw/` (закрепление основы `B`, слои, проверка цепочек и `missing_ref` vs `[]`, блокировка хвоста при `enabled=false`, однократная вставка готовых пикселей, единый композитор `prepare_page_canvas` для всех входов R01 без ONNX при наличии основы `B`, квоты/свободное место и безопасная двухфазная уборка `gc_redraw_artifacts_with`), 5 маршрутов `/ai/layers/{list,export,restore,recover,gc}` (с проверкой `scope.pages`) и откат `--no-ai-layers` с сохранением чтения/экспорта/отката.
- `src/page_store.rs` — сериализация записей главы, сохранение `clean_base`/`redraw_layers`/`sfx_exclusions`/`output_sha256` в манифесте и истории (включая закрепление основы `B` в предслоевой истории), проверка `source_sha256` под блокировкой, `OutputIntegrity` (восстановление подтверждённого `Incomplete` без модели и 409 при внешней подмене `TamperedConflict` даже при совпадающих размере и времени).
- `src/ai/editorial.rs` — чистый локальный расчёт редакторских черновиков (`/ai/editorial/draft`: 3 варианта, сокращение, грубый/естественный тон, сохранение обращений, вычитка), `dry_run` замены с исключениями (`/ai/editorial/preview_replace`) и предпросмотр/применение/откат глоссария (`/ai/editorial/preview_glossary`) с проверкой `glossary_digest`, `preview_id`, одноимённых персонажей и постраничных ревизий.
- `src/ai/vision.rs` — локальный Vision и определение говорящих (`/ai/vision/{verify,attach,list,remove,ask,story_observe}`): проверка пары GGUF+`mmproj` на различимых изображениях, валидация изображений до декодирования (magic bytes, габариты, снятие EXIF/XMP/tEXt), вложения `original`/`result`/`crop` в памяти сеанса с обратным преобразованием координат (`AttachmentTransform`), 4 вопроса по изображению с разделением `visible_facts`/`interpretations`, неопределённый статус говорящего + необязательная передача в MA-06, опциональные наблюдения для «Истории» (включая немые страницы, `.miko/story/visual_observations.json`) и откат `--no-ai-vision`.
- `src/ai/qa.rs` — объединённый 7-классовый отчёт о качестве (`/ai/qa/{report,check,ignore}` поверх `compat::chapter_qa_summary`, `compat::inspect_visual_pair_for_revision`, `folder_job::folder_report_summary`, `qa_lint` и `sort_detections_reading_order`): 4 текстово-геометрических + 3 детерминированных визуальных категории (`poor_cleaning`, `art_damage`, `seam_artifact`, тайлинг `<= 2048 px`, проверка `output_sha256`), опциональный пост-проход локального Vision (`include_vision`, строго `hypothesis`), разделение `fact`/`hypothesis`/`unavailable`, `no_findings_not_guarantee: true`, учёт намеренно сохранённых SFX и целеязыковых надписей, постраничная подгрузка, привязанное к ревизии и `output_sha256` игнорирование в памяти сеанса, проверка устаревания и откат `--no-ai-qa`.
- `src/device_process.rs` — в Windows сервер и вычислительный CLI резервируют одно системное событие. Только дочерняя проверка подготовленной установки наследует дескриптор. `src/main.rs` сначала проверяет занятость. Стенд запускается с `--base-dir <копия> --no-auto-setup --no-browser`.
- `src/readings.rs` — `POST /page_romaji` в редакторе с явным выбором локальной модели, учётом профиля, статуса и непрочитанных знаков. Облачная отправка через этот маршрут исключена.
- `src/translation.rs` — объединение разовых параметров с сохранёнными настройками, глоссарии и контекст, защита пропущенных блоков при очистке, ручной перевод и локальный VLM OCR. `studio::run_full_rgb_pipeline` обслуживает файл, веб-изображение и CLI. Файл и ручной блок могут получить контекст сохранённой главы.
- `src/batch_plan.rs` — планирование диапазонов и балансировка последних пачек.
- `src/folder_index.rs` — естественный порядок файлов, определение исходной и выходной папок, проверка готовности, полное и сокращённое представления списка.
- `src/job_progress.rs` — номера запусков и снимков, публикация через watch, ограниченные списки событий и логов. Студия получает последние 32 результата записи и читает блоки выбранной страницы по запросу.
- `src/folder_job.rs` — оркестратор пакетного перевода папки, конвейерный prefetch, `folder_control` (`switch_model`, `abort_request`, `skip_stage`, `pause_after_batch`, `toggle_cloud_only`), `/page_blocks`, `/translate_manual_region`, `/folder_inspect`, `/folder_report`, автоэкспорт книги и отключённая по умолчанию автогенерация Story после завершения главы.
- `src/chapter_book.rs` — загрузка книги, атомарный экспорт файлов, импорт, локальная вычитка черновика и буквальная замена. Импорт и замена перерисовывают изменённые страницы. Для общей смены шрифта `/folder_render` занимает слот главы и отрисовывает сохранённые переводы с проверкой версий без вызовов OCR и LLM.
- `src/chapter_book/snapshot.rs` — только чтение. Сопоставляет естественный порядок `folder_index::snapshot_names` с манифестом в обе стороны, проверяет каталог, язык, ревизии и отпечатки. Версия включает SHA-256 исходных файлов и данные страниц. Отдельно сверяются пары словаря. Восстановление, строгий импорт и запись книги остаются в прежних путях.
- `src/web_jobs.rs` — приём бинарных изображений и выдача результата по ID, обработка отмены и повторных запросов.
- `src/llm_hub.rs` — встроенный Hugging Face Hub (`/hf/inspect`, `/hf/download`, `/hf/cancel`, `/hf/import_ollama`), умный `/pull_model`, установка и управление `llama.cpp` (`/setup/install_llamacpp`, `/llamacpp/*`).
- `src/lib.rs` — `AppState`, `APP_VERSION_RS`, встроенные ассеты (`EMBEDDED_WEB_STUDIO_HTML` и маскоты), `local_security_middleware`, `/health`, `/models`, `/settings`, `/glossary`, `/canon/en`, `/prompt_preview`, `/test_prompt`, `/model_stack`, `build_router`.
- `src/bootstrap.rs` — установка ONNX, выбор профиля и режим проверки без скачивания. Для новой среды пробный запуск идёт в дочернем процессе, чтобы не использовать уже загруженную DLL.
- `src/verification.rs` — шесть обязательных файлов из `REQUIRED_ONNX_MODELS`, SHA-256 и реальный запуск на тестовом входе. Отчёт в `.miko/onnx-verification.json` привязан к размеру и времени изменения модели и DLL. Опрос интерфейса не запускает модели заново. Для проверки целостности при сохранённых метках файла нужна явная повторная проверка.
- `src/updates.rs` — место на диске, временный каталог и публикация файлов ONNX и GGUF с откатом в обратном порядке. Копии лежат в `.miko-backup/*.bak` рядом с заменёнными файлами. Для ручного восстановления закрой студию и верни комплект под исходными именами. Старый каталог движка сохраняется в `tools/llama_cpp.previous-*`.
- Очередь `LlamaCppManager` охватывает локальный запрос до чтения последнего ответа, включая повтор. Модель, контекст и проектор выбираются внутри очереди. OCR и очистка получают доступ через `acquire_device_blocking` в фоновых потоках. Прогрев, вычитка, замена и выгрузка используют тот же механизм. Освобождение OCR после предварительного прохода завершается до запроса на прогрев. Сторонние процессы и внешняя Ollama управляют своими ресурсами самостоятельно.
- `src/page_store.rs` — ревизии, история, проверки оригинала, контрольные точки и запись изображений.
- `src/studio.rs` — одиночный перевод и редактор (`/translate`, `/translate_page_file`, `/save_edited_page`, `/retranslate_single_block`, `/auto_diamond_wrap`, `/local_image`).
- `src/compat.rs` — диагностика (`/diagnostics/*`), отключённые маршруты `/ux_telemetry/*`, управление диском моделей (`/model_storage`, `/delete_model`), `/shorten_block_text`, `/folder_clean_noise`, `/chapter_qa_check`, `/chapter_qa_autofix`.
- `src/win_dialog.rs` — нативные Win32-диалоги выбора файлов/папок (работают и через дочерний CLI-вызов `try_run_cli_dialog_from_args`).
- `src/fonts.rs` — каталог, раздача, загрузка, удаление и автоустановка комикс-шрифтов (`/fonts/*`).
- `src/main.rs` — точка входа, парсинг CLI-флагов, резолв `base_dir`, запуск сервера или автономных CLI-режимов.
- `examples/chapter_bench.rs` и `tools/benchmark_chapters.ps1` — автономные прогоны 25, 100 и 300 страниц с правками, кэш и SQLite. Сравнение и команды в [протоколе](docs/BENCHMARKS.md). Windows CI задан в `.github/workflows/windows.yml`.
- `tests/server_tests.rs` — сквозные HTTP/API и security тесты.
- `tests/reliability.rs`, `tests/reliability-ui.cjs`, `tests/privacy.rs` — тесты сохранений, импорта, локальной вычитки, отчётов, редактора, расширения и маршрутов перевода.
- `tests/ma01.rs` … `tests/ma15.rs` — сеанс, сверка, изоляция запросов Мико, чтение (`tests/ma02/reading.rs`), «История» и экспорт (`tests/ma04/export.rs`), реестр действий, подтверждения, `run_id`-управление главой (`tests/ma05.rs`), редакторские предложения (`tests/ma06.rs`), Vision (`tests/ma07.rs`), 7 категорий QA (`tests/ma08.rs`), память произведения (`tests/ma09.rs`), слои, история и композиция (`tests/ma10.rs`), AI Redraw с ручной маской Fast (`tests/ma11.rs`), MA-12 кандидаты/отрицательные контроли/Smart/D05/3 исхода SFX/увеличение/профили/галерея/`--no-ai-smart` (`tests/ma12.rs`), MA-13 локальные сценарии/миграция v2→v3/чат=кнопки/пауза `waiting_choice`/X07/X11/X12/X13/reconcile/resume/`--no-ai-workflows` (`tests/ma13.rs`), MA-14 адаптер ComfyUI/loopback/редиректы/X04/X05/X06/X12/X13/X18/подмена выхода/старый сервер без адресной отмены/`--no-ai-comfyui` (`tests/ma14.rs`) и MA-15 Artist с/без Vision, бенчмарк R03.5/профили/Real-ESRGAN, 7-классовый визуальный QA и полный 6-фазный сценарий с отключением Artist во время паузы (`tests/ma15.rs`).

---

### Видеопамять и восстановление

- Вкладка «Мои модели» задаёт целевой запас llama.cpp. Менеджер сверяет его при повторном использовании процесса. Для MoE в автоматическом режиме и после дефицита памяти кэш экспертов GPU равен нулю, при ручной настройке — `clamp(4096 − резерв, 0, 2048)` МиБ. При цели 2048 МиБ перенос дополнительных слоёв возможен при 1792 МиБ и ниже с учётом свободной ОЗУ. При 1910 МиБ коррекции нет.
- `miko-translator/src/gpu.rs` проверяет соответствие GPU по UUID CUDA и NVML, физическую ОЗУ и доступный системный commit. `miko-server/src/resources.rs` снимает показатели раз в 2 с. Для допуска под блокировкой используются свежие замеры. Для управляемой загрузки GGUF тяжелее 8 ГиБ отсутствие идентификации или показаний блокирует переход. Путь и контекст проверяются по `/props`, режим KV — по принятым аргументам запуска.
- При запасе менее 4 ГиБ перед ONNX освобождается другой неактивный движок. Ниже 2 ГиБ перед ONNX можно выгрузить свободную модель llama.cpp. Ниже 1 ГиБ перед обработкой даётся до трёх секунд на освобождение памяти. В конце главы выгрузка выполняется при остатке ниже 1 ГиБ. Внешние процессы студия не завершает.
- До запуска фоновой задачи `folder_job.rs` записывает параметры главы в SQLite. После аварии интерфейс запрашивает подтверждение продолжения. Готовность страниц повторно проверяет `page_store`. Счётчик в диалоге показывает последний сохранённый прогресс.

## 5. Навигация по `web_studio.html` (около 32 000 строк)

Кнопка `#miko-open` на верхней панели открывает `#miko-panel`. Вкладка хранит секрет и диалог в памяти. Отдельный скрипт читает готовность при открытии и каждые четыре секунды до закрытия. Ответы приходят через `POST /ai/chat/stream`. Клиент сверяет ID и `seq`, после пропуска, обрыва или повторного открытия запрашивает снимок. Кнопка повтора создаёт новый запрос. Свернуть панель можно без отмены вычисления. Ввод в чате позволяет отложенной записи страницы завершиться. После конфликта версий печать в чате не повторяет отклонённое сохранение.

В `#miko-area` доступны «Без контекста», «Реплика», «Страница», «Глава». Для главы можно выбрать последнюю разрешённую страницу и исключения. Перед отправкой показываются охват, пропуски и состояние правок. Смена источника обнуляет ветку. Изменение сохранённых данных блокирует ссылки до перечитывания. При переходе `visitSource` проверяет черновик, читает блоки с `saved_only` во временный объект, сверяет цитату и ревизию, затем вызывает `selectPage` и ставит фокус в редакторе блока.

Чтобы не сканировать весь одностраничный файл целиком, используйте опорные диапазоны строк:

| Строки | Раздел | Что внутри |
| :--- | :--- | :--- |
| `7–5037` | Стили студии и Мико | Тёмная тема студии, `.topbar`, `.bento-left`, `.viewer-toolbar`, `.lm-*`, `#settings-modal`, `#chapter-tools-modal`, `.ai-route-segment`, `.model-clean-row`, `.model-row-menu`, `.adv-disclosure` |
| `5041–5176` | Верхняя панель (`topbar`) | 3-зонная шапка, пилюля статуса ИИ + селектор модели + поповер переключения режимов (`#topbar-ai-popover`), кнопки «Мико», «Глоссарий», «Текст главы», «Настройки» |
| `5177–5366` | Левая панель (`bento-left`) | Выбор папки, карточка Live-монитора (`#lm-stall-banner`, `#lm-rate-limit-banner`, `#lm-controls`, лента событий `#lm-events-wrap`), список страниц `.page-row`, запуск/пауза |
| `5367–5886` | Центральный холст, редактор и вспомогательные модалки | Сплиттеры, канвас просмотра/рисования, `#text-drawer`, кисть маски, попап кружка `#N`, `#qa-inspector-modal`, `#canon-editor-modal` |
| `5887–6920` | Окно настроек (`#settings-modal`) | 5 вкладок: `Перевод и ИИ` (`tab-ai`), `Мои модели` (`tab-models`), `Стиль текста` (`tab-prompts`), `Шрифт и очистка` (`tab-font`), `Студия и система` (`tab-ui` + свёрнутая диагностика) |
| `6921–7096` | Инструменты главы (`#chapter-tools-modal`) | Отдельное модальное окно без сайдбара настроек с 2 вкладками: `Глоссарий и замена` (`tab-glossary`) и `Текст главы` (`tab-book`) |
| `7097–12289` | Состояние, настройки, модели и операции главы | `resetUiSettingsToDefaults`, `syncAiRoutingCardsUi`, `switchSettingsTab`, `openChapterToolsModal`, `loadDiagnosticsPanel`, `loadGlossaryPanel`, `runFolderFindReplace`, `loadModelStorageAndStacks` |
| `12290–16234` | Сохранение настроек, папки и страницы | `saveSettingsOnly`, `persistAllSettings`, `inspectCurrentFolder`, `capturePageRequest`, `selectPage`, история |
| `16235–18229` | Холст, рендер и перевод | Кисть, рамки, `saveEditedPageTranslation`, `translateSelectedPage`, запуск перевода папки |
| `18230–19756` | Монитор, QA и Canon 18+ | `renderLiveMonitor`, `applyPublishedPages`, `openChapterQaInspector`, `renderCanonModalLists`, `connectFolderLiveStream` |
| `19757–21066` | Хоткеи, маскот и инициализация | `getOpenFloatingDetailsPopover`, `isAnyFloatingPopoverOpen`, глобальный `keydown` (`PageUp`/`PageDown`/`←`/`→`, `Escape`, `Tab`-ловушка), маскот Кицунэ |
| `21069–21652` | Дополнительные стили и инициализация | Тонкие правила оформления и авто-инициализация студии |
| `25108–27937` | Полноэкранное окно ретуши и снятия цензуры (`#retouch-studio-modal`) | В режиме полос рамка задаёт поиск. Умная кисть выбирает полосы по центру касания или траектории указателя. Ручная кисть и ластик используют заданный радиус. «Кадр» ограничивает контекст модели отдельно от маски. `rstFindBars` уточняет положение по пикселям с подсказками YOLO или локально. `rstSelectPageBars` готовит черновик. `rstCurrentMask` общий для показа и отправки, `rstEncodeMask` переключает большие выделения на отрезки. Запуск и применение слоя вручную. |
| `27938–32368` | Панель Мико (`#miko-panel` и IIFE чата) | Минималистичная 2-вкладочная шапка (`💬 Чат` / `🧰 Инструменты`), история чатов `#miko-chats`, автопересказ всей главы, Story T01–T09, `#miko-actions`, `#miko-editorial`, `#miko-vision`, `#miko-qa`, `#miko-memory`, `#miko-layers`, `#miko-workflows`, `#miko-comfyui`. **Важно:** последний `<script>` остаётся IIFE чата Мико без `localStorage`/`sessionStorage`/`innerHTML` |

---

## 6. Расширение Chrome (`extension/`) и скрипты запуска

- **`extension/` (Manifest V3, v8.0.0):**
  - `manifest.json` — хосты `http://127.0.0.1:8000/*` и `http://localhost:8000/*`, горячая клавиша `Alt+T` («Перевести все видимые страницы манги»).
  - `background.js` — сервис-воркер, бинарная отправка на `/translate/jobs`, опрос и отмена по ID, запуск перевода папок (`START_FOLDER_TRANSLATION`), управление разрешениями.
  - `content.js` — оверлей поверх страниц манги в браузере, ограниченное чтение изображения и передача в сервис-воркер, панель настроек, запуск студии по протоколу `manga-translator://`.
  - `grant.html` / `grant.js` — запрос опциональных host-прав на сайты.
- **Скрипты в корне проекта:**
  - `start_rust_studio.bat` -> `run_rust_studio.ps1` — выставляет `NO_PROXY`, находит CUDA DLL, при `-Rebuild` пересобирает релиз, запускает `miko-studio-rs.exe` с `--open-browser`.
  - `register_chrome_launcher.bat` — регистрирует `HKCU\Software\Classes\manga-translator` на `start_rust_studio.bat`.
  - `build_portable_release.bat` → `tools/package_release.ps1` собирает Lite, OnnxPack и Full в `dist/`. Параметры `-OutputDir` и `-CudaDir` задают отдельную папку результата и путь к DLL. Архивы распаковываются в пустой каталог. Сверяются перечень файлов и SHA-256, запускается `--self-check`, а для Full также `--verify-onnx-cuda`. В Full включены только Balsamiq Sans Bold, Comic Neue Bold, Neucha и Pangolin. У каждого ZIP есть файл `.sha256`.
  - `publish_onnx_release.bat` -> `tools/publish_onnx_release.ps1` — публикация ONNX-пака (`onnx-models-v1`).
  - `sync_github.bat` — интерактивный бэкап отслеживаемых файлов в GitHub с проверкой, что `config.json` в `.gitignore`.

---

## 7. Директории рантайма и модели (не в Git)

- `models/onnx/` — 6 рабочих ONNX-моделей:
  1. `rtdetr_v2_comic.onnx` (~164 МБ) — 3-классовый детектор бабблов/текста
  2. `yolo_bubble_det.onnx` (~99 МБ) — второй детектор бабблов
  3. `yolo26s_seg.onnx` (~40 МБ) — сегментация полигонов бабблов
  4. `manga_ocr_nar_small.onnx` (~203 МБ) — неавторегрессионный японский OCR
  5. `comic_text_segmenter.onnx` (~104 МБ) — нейросетевая маска штрихов текста
  6. `anime_lama.onnx` (~197 МБ) — инпейнтинг Anime-LaMa
  7. *(Опционально)* `censor_seg_yolo11m.onnx` (~45 МБ, `kitsumed/yolov11m_seg-2d-censorship-detection`) — нейросетевой детектор полос цензуры и мозаики (не входит в `REQUIRED_ONNX_MODELS`, при отсутствии используется штатный CV-детектор).
- `models/ort_runtime/` — `onnxruntime.dll`, `onnxruntime_providers_cuda.dll`, `onnxruntime_providers_shared.dll`, `onnxruntime_providers_tensorrt.dll`.
- `models/gguf/` — локальные GGUF-модели для `llama.cpp` (поддерживаются одиночные и многотомные split-шарды; вспомогательные `mmproj`/`mtp` автоматически скрываются).
- `tools/llama_cpp/` — бинарники CUDA-сборки `llama.cpp` (`llama-server.exe` и CUDA/GGML DLL).
- `.miko/miko_studio.db` — база SQLite WAL.
- `logs/` — `miko_studio.log`, `llama_server.log`, `llama_server_stderr.log`, `diagnostics_events.jsonl`, `ux_events.jsonl`, `ux_telemetry.json`.
- `fonts/` — комикс-шрифты (`.ttf`/`.otf`/`.ttc`).

---

## 8. Известные особенности и архитектурные компромиссы (для будущих задач)

1. В локальных запросах перевода llama.cpp и Ollama возвращают весь ответ сразу. `with_local_activity` передаёт в монитор события очереди, подготовки и ожидания в рамках задачи главы. Отсутствие промежуточных токенов не вызывает предупреждения. Таймаут `http_local` остаётся 900 с. События `/folder_stream` содержат снимки задания. После разрыва связи или 4,5 с тишины включается `/folder_status`. Видимая вкладка без монитора проверяет этот же маршрут при возврате, восстановлении сети и раз в 10 с. При подключении к уже запущенной главе она обновляет список через `/folder_inspect`, поскольку снимок содержит только последние 32 публикации.
2. **Память при плотных 27B–31B GGUF на 16 ГБ VRAM:** `gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf` (23.5 ГБ) при `-fit on -fitt 2048` держит ~13.2 ГБ в VRAM и ~14.4 ГБ в RAM (~3.3 tok/s). Для высокой локальной скорости на RTX 5070 Ti предпочтительны модели <=12 ГБ (100% в VRAM) либо MoE-модели (`gemma-4-26B-A4B`); для `qwen4:35b-a3b` (~37 ГБ, требуется Ollama ≥ `0.40.21`) при 16 ГБ VRAM и 32 ГБ RAM возможна нехватка памяти.
3. **Кнопка «🔀 Сменить» (`switch_model` в `folder_job.rs`):** обновляет `selected_model` и `folder_dynamic_model` со следующего шага/пачки, но **не прерывает** текущий уже летящий HTTP-запрос (для прерывания есть отдельная кнопка `abort_request`).
4. **Интеграция `web_studio.html`:** файл встроен в бинарник через `include_str!`, но на диске приоритет у реального `web_studio.html` рядом с `base_dir`. При проверке релиза/портативной сборки обязательно пересобирать `cargo build --release -p miko-server`.
5. **Практические особенности снятия цензуры через ComfyUI (проверено на реальных прогонах):**
   - **Никогда не отправляйте сплошную квадратную маску (`fill ~98%`) поверх тонких полосок цензуры:** стирание всего рисунка между полосками заставляет SDXL дорисовывать посторонние детали с нуля. В `#retouch-studio-modal` по умолчанию выбран режим полосок (`#rst-auto-isolate-bars-chk`). При сомнениях уточните маску вручную. Пропуск сегментации не разрешает заполнять рамку. В `bars_only` сервер отклоняет плотные квадратные выделения (`dense_bar_selection`). Для скрытых участков сохраняется метка «Предположительная дорисовка». Дополнительных галочек для ручного запуска нет. По умолчанию запас и растушёвка в студии равны нулю. В Artist с Fooocus Inpaint запрос `denoise >= 0.85` повышается до `1.0`. При пределе 1536 px по стороне уменьшаются добавленные поля. Выбранные пиксели и заданный кадр сохраняются целиком, для узкого кадра используется общий коэффициент масштабирования по обеим осям.
   - **WD14 Tagger для инпейнтинга:** всегда запускается на **нестёртом** кропе (`raw_crop_rgb_png`) и проходит строгий белый список `clean_wd14_tags_for_decensor` (без `1girl`/`2boys`/`blush`/`open mouth`/`glasses`/`belt`/`hood`), иначе SDXL рисует лица/очки/одежду внутри маски.
   - **Выбор чекпоинта и логов:** на ч/б манге `SDXL\waiIllustriousSDXL_v170.safetensors` даёт в ~2 раза меньший перепад яркости на стыке (`8.8` против `18.4` у `animePopCute`), а для совсем тонких полос `Anime-LaMa` даёт `~3.7`. Полный разбор каждого запуска ретуши пишется в `logs/miko_studio.log` с префиксами `[Redraw/ComfyUI]`, `[Redraw]` и `[Redraw/Scan]`. На этом ПК ComfyUI Desktop хранит `models/inpaint` и `custom_nodes` в `AppData\Local\Comfy-Desktop\ComfyUI-Installs\ComfyUI (1)\ComfyUI\`, а `input`/`output` — в `AppData\Local\Comfy-Desktop\ComfyUI-Shared\`.
