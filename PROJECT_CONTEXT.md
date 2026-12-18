# PROJECT_CONTEXT.md — Архитектура и технический справочник Miko-chan Manga Studio (v7.4.3 Pure Rust)

> **Актуальность:** 2026-12-16 · Версия `7.4.3` (`Cargo.toml` / `APP_VERSION_RS`) · 100% Pure Rust (без Python-рантайма; устаревшая Python-ветка v6.x заархивирована в Git-теге `legacy-python-v6`).
> **Быстрый старт для ИИ-агента:** начните с `AGENTS.md`, а для полного списка HTTP-эндпоинтов, CLI-флагов, `AppConfig` и таблиц SQLite откройте `docs/API_AND_CONFIG.md`. Хронология последних правок — в `docs/RECENT_CHANGES.md`.

---

## 1. Что это за программа

**Miko-chan Manga Studio (`sloppy-manga-translator`)** — локальная десктопная веб-студия и расширение для Chrome (Manifest V3) для автоматического перевода и интерактивного сканлейта японской манги (`ja`), корейской манхвы (`ko`) и китайской маньхуа (`zh`) на английский (`en`), русский (`ru`) и ромадзи (`romaji`).

Ключевые свойства системы:
- **Единый бинарник на Rust:** `target/release/miko-studio-rs.exe` (7 workspace-крейтов в `crates/`), запуск < 1 сек, встроенный HTTP/SSE-сервер Axum на `http://127.0.0.1:8000`.
- **Интерактивный SPA-интерфейс:** один файл `web_studio.html` (~21 190 строк, Vanilla HTML/CSS/JS) — редактор бабблов, масок замазки, шрифтов, отдельное окно инструментов главы (`#chapter-tools-modal`: глоссарий, поиск/замена и текст главы), канон 18+, live-монитор перевода папок (SSE), переработанное 5-вкладочное окно настроек (`#settings-modal`) и спокойный менеджер локальных моделей (ONNX / Hugging Face GGUF / Ollama / `llama.cpp`).
- **Гибридный AI-перевод:** облачные OpenAI-совместимые модели (по умолчанию `https://moduleapi.pro/v1`) + встроенный управляемый `llama-server.exe` (GGUF на CUDA/CPU) + Ollama, с автоматическим разделением обычных и 18+ реплик, кэшированием в SQLite и авто-вычиткой QA-линтером.
- **Локальное компьютерное зрение на GPU (ONNX Runtime):** 6 моделей `.onnx` в `models/onnx/` (детекция бабблов/текста, сегментация полигонов, японский OCR, сегментация штрихов текста, инпейнтинг Anime-LaMa) без зависимости от PyTorch/Python.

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
     - `LlamaCppManager` (`llamacpp.rs`) поднимает `tools/llama_cpp/llama-server.exe` с флагами `-ngl auto -fit on -fitt <llamacpp_reserve_mib> --fit-ctx 8192 -fa on -np 1 --jinja -c <ctx> -ctk q8_0 -ctv q8_0 --cache-ram 1024 --ctx-checkpoints 1 -b 2048 -ub 512/1024 --reasoning off --log-file logs/llama_server.log` (и `--image-max-tokens 560` при `mmproj`, с авто-откатом на `--no-mmproj-offload` при нехватке VRAM и сохранением телеметрии `LlamaInferenceStats` из `timings`), привязывает процесс к Win32 Job Object (`KILL_ON_JOB_CLOSE`) и выгружает его через 10 мин простоя (`LLAMA_IDLE_UNLOAD_SECS = 600`).
     - Для Prefix Caching (`cache_prompt: true`) статический `system`-промпт фиксируется неизменным на всю главу (`prompts.rs`), динамический контекст чанка перенесён в `user`, а `proofread.rs` дописывает правила вычитки строго в хвост `system`. При включённой визуальной вычитке прогрев и перевод сразу стартуют с `mmproj` (`VisionDemand::Prefer`), исключая перезагрузку модели перед вычиткой.
     - Таймаут `http_local` — **900 секунд**.
   - **Post-QA Linter (`qa_lint.rs`):** проверяет каждую переведённую реплику на `NameDrift`, `CanonForbidden`, `GrammarAnchor`, `StyleBan`, `UntranslatedJp`; в режиме `fix_and_retry` исправляет по правилам и отправляет проблемные строки на точечный доперевод.
   - Анализ с `chapter_prepass` учитывает актуальные сохранённые страницы всей главы и результаты OCR даже при повторе отдельных файлов. Перед очередной пачкой восстанавливаются до 16 последних реплик. Фоновая подготовка наследует контекст с теми же правилами исключения локальных реплик.
   - Кэш SQLite для главы учитывает файл, версию исходника, блок, соседние исходные фразы, модель, профиль, промпт, сводку и словарь. Размер пакета и текущая позиция внутри запроса могут меняться. После перевода `page_store::checkpoint` сохраняет блоки до отрисовки. При остановке вычитки в `pending_review_ids` остаются необработанные идентификаторы. Запрос без полученного ответа может потребовать повторного вызова модели.

   - **Локальная вычитка** (`miko-translator/src/proofread.rs`, `folder_job.rs`, `studio.rs`) в режиме «Максимум» проверяет новые переводы перед очисткой. Порядок реплик сохраняется, ключ кэша учитывает позицию, контекст и маршрут. Кэш хранит черновики, манифест и состояние страницы содержат итог. При включённом `use_image_context` Gemma 4 31B IT и Gemma 4 26B-A4B получают JPEG через локальный llama.cpp с родным `mmproj` (`models/gguf/mmproj-gemma-4-31B-it-Q8_0.gguf` или `models/gguf/gemma-4-26B-A4B-Heretic-Stable.mmproj-q8_0.gguf` / `mmproj-gemma-4-26B-A4B-it-*.gguf`). Для MoE-моделей при активном `mmproj` авто-оффлоад добавляет `+1` слой в ОЗУ (`effective_n_cpu_moe_for_launch`) для запаса VRAM на 16 ГБ GPU.

4. **Очистка / инпейнтинг (`miko-cleaner`)**
   - `RustCleanerEngine` (`engine.rs`, `CLEAN_ALGO_VERSION = "rust_lama_v5"`):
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

### `crates/miko-core` (1 807 строк) — общие модели, БД и безопасность
- `src/models.rs` (1 011) — `TextBlock`, `MaskStroke`, `GlossaryEntry`, `CanonOverride`, `AppConfig`, `FolderJobState`, геометрия полигонов (`clip_polygon_to_rect`, `polygon_area_abs`, `normalize_clean_bbox`), загрузка/сохранение `config.json`.
- `src/security.rs` (338) — `PRIVILEGED_ENDPOINTS`, проверка `Host`/`Origin`/`Referer`, `AllowedRoots`, `reject_unc_path`, `is_loopback_http_url`, `mask_api_key`.
- `src/atomic.rs` — подготовка соседнего временного файла, синхронизация и замена при сохранении.
- `src/storage.rs` — `StudioDb`, SQLite WAL. Таблица `cache_maintenance` хранит версию проверки переводов. `purge_refusal_cache` обрабатывает старые строки порциями по 512 и пропускает обработанную версию. Схема таблиц описана в `docs/API_AND_CONFIG.md`.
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

### `crates/miko-cleaner` (4 547 строк) — очистка и инпейнтинг
- `src/engine.rs` (2 084) — `RustCleanerEngine`, `CleanOptions`, `CLEAN_ALGO_VERSION`, логика масок, классификация фона баббла, интеграция с кэшем и LaMa.
- `src/lib.rs` (844) — публичный API и тесты.
- `src/cv.rs` (678) — чистый Rust CV: морфология (`dilate_ellipse`, `erode_ellipse`), компоненты связности, L2 distance transform, `inpaint_laplace_sor`, `hermite_wall_bridge`, заливка полигонов.
- `src/lama.rs` (371) — `AnimeLamaInpainter` (`anime_lama.onnx`, паддинг кратный 8, альфа-композитинг).
- `src/segmenter.rs` (281) — `NeuralStrokeSegmenter` (`comic_text_segmenter.onnx`).
- `src/cache.rs` (163) — `compute_clean_state_hash_opts` (должен оставаться синхронным с `is_block_skipped`!).
- `src/disk_cache.rs` — `CleanDiskCache`, до 240 WebP на диске, до 48 изображений и 128 МиБ RGB-буферов в оперативной памяти на экземпляр. `CleanPageResult.cleaned` и кэш используют общий `Arc<RgbImage>`. Большая страница может обслуживаться только с диска.

### `crates/miko-translator` — LLM-перевод, канон и QA
- `src/readings.rs` — чтения имён из примечаний `romaji=…`, транслитерация каны, локальные запросы для непрочитанных фрагментов с соседними репликами. Ответы с оставшимися кандзи отбрасываются. Для обычного пакетного режима `target_lang=romaji` предусмотрен отдельный промпт и проверка полноты перед сохранением результата.
- `src/client.rs` (3 359) — `RustTranslator`, `TranslateBatchRequest/Result`, облачный/локальный роутинг, 3x параллельные облачные чанки, 8-фразное дробление при отказах, `partition_ranges_for_local_budget` (мега-батчинг), `call_llamacpp_chat`, `call_ollama_chat`, `EndpointCircuitBreaker`, `TranslateRunControl`.
- `src/lib.rs` — экспорты, утилиты глоссария (Sakura/TSV/CSV/JSON-парсер `parse_glossary_file_content`), высокоуровневые тесты.
- `src/fast_dict.rs` — `FastDict` (`assets/fast_dict.json`, ~1 650+ фраз и SFX из кураторской таблицы и `nanoskript/jp-onomatopoeia`), мгновенный перевод однозначных коротких реплик и SFX без вызова LLM (с учётом пунктуации и приоритета пользовательского глоссария).
- `src/jmnedict.rs` — `JmnedictDb` (`assets/jmnedict_names.tsv.gz`, ~893 КБ gzip, 131K японских фамилий, имён и топонимов из `japanese-personal-name-dataset` + `EDRDG JMnedict 3.6.2`), контекстное авто-извлечение чтений (`auto-lock:jmnedict`).
- `src/llamacpp.rs` (1 126) — `LlamaCppManager`, сканирование split-GGUF в `models/gguf/`, сборка CLI-аргументов (`build_llama_server_args`), авто-откат неподдерживаемых флагов, Win32 Job Object, 10-минутный idle-watchdog.
- `src/prompts.rs` — системные/пользовательские промпты, антицензурная обёртка, детектор диалоговых пар «Вопрос → Ответ» (`detect_direct_address_qa_hints`), компактные лимиты символов для узких бабблов (<=42), парсер плоского JSON, `is_refusal_response`, `kana_to_romaji`, `compute_translation_cache_key_with_prompts`.
- `src/local_models.rs` (825) — каталог `RECOMMENDED_LOCAL_MODELS`, `ModelFamily`, `inference_profile_for_model`, `assess_hardware_fit` (под 16 ГБ VRAM + 32 ГБ RAM), `recommended_n_cpu_moe`.
- `src/canon.rs` — `CanonDb`, загрузка `assets/canon_en_adult.json` (включая школьные шифры `C学`/`K校`/`D学`/`S学`), `merge_overrides`, `is_explicit_nsfw_line`, `match_pure_moan_en`.
- `src/qa_lint.rs` — `QaMode` (`Off` / `Fix` / `FixAndRetry`), `lint_pair`, детекция дрейфа имён (Левенштейн) и нарушений канона/грамматики.
- `src/names.rs` — `FandomDb` (`assets/fandom_names.json`), извлечение имён из катаканы со стоп-листом заимствований, `resolve_name_lock`, `extract_chapter_character_profiles` («Паспорт героев главы»).
- `src/chapter.rs` — `ChapterAnalysis::build` (включая `character_profiles`) и `chapter_brief`.

### `crates/miko-renderer` (5 458 строк) — вёрстка и шрифты
- `src/lib.rs` (1 475) — экспорты, `list_available_fonts`, `FontInfo`, интеграционные тесты.
- `src/typography.rs` (1 243) — `format_comic_typography`, переносы/дефисы без двойных мягких дефисов, слогоделение, `compact_scream_for_narrow_bubble`.
- `src/layout.rs` (1 107) — `solve_bubble_layout_anchored`, `classify_bubble_role`, `harmonize_page_roles`, `compute_page_target_base_fs`.
- `src/engine.rs` (900) — `RustRendererEngine`, построение маски полости, auto-rescue pass, процедурные глифы (включая цензурные квадраты).
- `src/painter.rs` (733) — `FontCache`, рендер `ab_glyph`, проверка контакта со стенкой (`check_text_lines_wall_contact`), обводка/ореол.

- `src/transform.rs` — проверка сводного слоя текста, обводки и подложки по маске полости, поворот относительно центра и перенос на страницу. Авторасширение использует однородный светлый фон и проверяет расстояние до соседних блоков.

### `crates/miko-server` — сервер, конвейер и хабы
- `src/readings.rs` — `POST /page_romaji` в редакторе с явным выбором локальной модели, учётом профиля, статуса и непрочитанных знаков. Облачная отправка через этот маршрут исключена.
- `src/translation.rs` — объединение разовых параметров с сохранёнными настройками, глоссарии и контекст, защита пропущенных блоков при очистке, ручной перевод и локальный VLM OCR. `studio::run_full_rgb_pipeline` обслуживает файл, веб-изображение и CLI. Файл и ручной блок могут получить контекст сохранённой главы.
- `src/batch_plan.rs` — планирование диапазонов и балансировка последних пачек.
- `src/folder_index.rs` — естественный порядок файлов, определение исходной и выходной папок, проверка готовности, полное и сокращённое представления списка.
- `src/job_progress.rs` — номера запусков и снимков, публикация через watch, ограниченные списки событий и логов. Студия получает последние 32 результата записи и читает блоки выбранной страницы по запросу.
- `src/folder_job.rs` — оркестратор пакетного перевода папки, конвейерный prefetch, `folder_control` (`switch_model`, `abort_request`, `skip_stage`, `pause_after_batch`, `toggle_cloud_only`), `/page_blocks`, `/translate_manual_region`, `/folder_inspect`, `/folder_report` и автоэкспорт после завершения главы.
- `src/chapter_book.rs` — загрузка книги, атомарный экспорт файлов, импорт, локальная вычитка черновика и буквальная замена. Импорт и замена перерисовывают изменённые страницы. Для общей смены шрифта `/folder_render` занимает слот главы и отрисовывает сохранённые переводы с проверкой версий без вызовов OCR и LLM.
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

---

### Видеопамять и восстановление

- Вкладка «Мои модели» задаёт целевой запас llama.cpp. Менеджер сверяет его при повторном использовании процесса. Для MoE с переносом экспертов на CPU бюджет кэша экспертов на GPU равен `clamp(4096 − резерв, 0, 2048)` МиБ.
- `miko-translator/src/gpu.rs` читает NVML из System32 для первой карты NVIDIA и системную ОЗУ Windows. Без показаний GPU сохраняется обычная очередь. `miko-server/src/resources.rs` снимает показатели раз в 2 с и проверяет свободную память перед операциями ONNX под общей блокировкой.
- При запасе менее 4 ГиБ перед ONNX освобождается другой неактивный движок. Ниже 2 ГиБ перед обработкой изображений и в конце главы выгружается свободная модель llama.cpp. Ниже 1 ГиБ перед новой задачей даётся до трёх секунд на освобождение памяти, затем операция возвращает ошибку. Внешние процессы студия не завершает.
- До запуска фоновой задачи `folder_job.rs` записывает параметры главы в SQLite. После аварии интерфейс запрашивает подтверждение продолжения. Готовность страниц повторно проверяет `page_store`. Счётчик в диалоге показывает последний сохранённый прогресс.

## 5. Навигация по `web_studio.html` (около 21 190 строк)

Чтобы не сканировать весь одностраничный файл целиком, используйте опорные диапазоны строк:

| Строки | Раздел | Что внутри |
| :--- | :--- | :--- |
| `7–4893` | Основной `<style>` | Тёмная тема студии, `.topbar`, `.bento-left`, `.viewer-toolbar`, `.lm-*`, `#settings-modal`, `#chapter-tools-modal`, `.ai-route-segment`, `.model-clean-row`, `.model-row-menu`, `.adv-disclosure` |
| `4897–5031` | Верхняя панель (`topbar`) | 3-зонная шапка, пилюля статуса ИИ + селектор модели + поповер переключения режимов (`#topbar-ai-popover`), кнопки «Глоссарий», «Текст главы», «Настройки» |
| `5032–5393` | Левая панель (`bento-left`) | Выбор папки, карточка Live-монитора (`#lm-stall-banner`, `#lm-rate-limit-banner`, `#lm-controls`, лента событий `#lm-events-wrap`), список страниц `.page-row`, запуск/пауза |
| `5394–5722` | Центральный холст, редактор и вспомогательные модалки | Сплиттеры, канвас просмотра/рисования, `#text-drawer`, кисть маски, попап кружка `#N`, `#qa-inspector-modal`, `#canon-editor-modal` |
| `5723–6726` | Окно настроек (`#settings-modal`) | 5 вкладок: `Перевод и ИИ` (`tab-ai`), `Мои модели` (`tab-models`), `Стиль текста` (`tab-prompts`), `Шрифт и очистка` (`tab-font`), `Студия и система` (`tab-ui` + свёрнутая диагностика) |
| `6729–6904` | Инструменты главы (`#chapter-tools-modal`) | Отдельное модальное окно без сайдбара настроек с 2 вкладками: `Глоссарий и замена` (`tab-glossary`) и `Текст главы` (`tab-book`) |
| `6905–12017` | Состояние, настройки, модели и операции главы | `resetUiSettingsToDefaults`, `syncAiRoutingCardsUi`, `switchSettingsTab`, `openChapterToolsModal`, `loadDiagnosticsPanel`, `loadGlossaryPanel`, `runFolderFindReplace`, `loadModelStorageAndStacks` |
| `12018–15956` | Сохранение настроек, папки и страницы | `saveSettingsOnly`, `persistAllSettings`, `inspectCurrentFolder`, `capturePageRequest`, `selectPage`, история |
| `15957–18016` | Холст, рендер и перевод | Кисть, рамки, `saveEditedPageTranslation`, `translateSelectedPage`, запуск перевода папки |
| `18017–19354` | Монитор, QA и Canon 18+ | `renderLiveMonitor`, `applyPublishedPages`, `openChapterQaInspector`, `renderCanonModalLists`, `connectFolderLiveStream` |
| `19355–20602` | Хоткеи, маскот и инициализация | `getOpenFloatingDetailsPopover`, `isAnyFloatingPopoverOpen`, глобальный `keydown` (`PageUp`/`PageDown`/`←`/`→`, `Escape`, `Tab`-ловушка), маскот Кицунэ |
| `20603–21191` | Дополнительные стили и инициализация | Тонкие правила оформления и авто-инициализация студии |

---

## 6. Расширение Chrome (`extension/`) и скрипты запуска

- **`extension/` (Manifest V3, v7.4.3):**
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
- `models/ort_runtime/` — `onnxruntime.dll`, `onnxruntime_providers_cuda.dll`, `onnxruntime_providers_shared.dll`, `onnxruntime_providers_tensorrt.dll`.
- `models/gguf/` — локальные GGUF-модели для `llama.cpp` (поддерживаются одиночные и многотомные split-шарды; вспомогательные `mmproj`/`mtp` автоматически скрываются).
- `tools/llama_cpp/` — бинарники CUDA-сборки `llama.cpp` (`llama-server.exe` и CUDA/GGML DLL).
- `.miko/miko_studio.db` — база SQLite WAL.
- `logs/` — `miko_studio.log`, `llama_server.log`, `llama_server_stderr.log`, `diagnostics_events.jsonl`, `ux_events.jsonl`, `ux_telemetry.json`.
- `fonts/` — комикс-шрифты (`.ttf`/`.otf`/`.ttc`).

---

## 8. Известные особенности и архитектурные компромиссы (для будущих задач)

1. В локальных запросах llama.cpp и Ollama возвращают весь ответ сразу. `with_local_activity` передаёт в монитор события очереди, подготовки и ожидания в рамках задачи главы. Отсутствие промежуточных токенов не вызывает предупреждения. Таймаут `http_local` остаётся 900 с. События `/folder_stream` содержат снимки задания. После разрыва связи или 4,5 с тишины включается `/folder_status`. Видимая вкладка без монитора проверяет этот же маршрут при возврате, восстановлении сети и раз в 10 с. При подключении к уже запущенной главе она обновляет список через `/folder_inspect`, поскольку снимок содержит только последние 32 публикации.
2. **Память при плотных 27B–31B GGUF на 16 ГБ VRAM:** `gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf` (23.5 ГБ) при `-fit on -fitt 2048` держит ~13.2 ГБ в VRAM и ~14.4 ГБ в RAM (~3.3 tok/s). Для высокой локальной скорости на RTX 5070 Ti предпочтительны модели <=12 ГБ (100% в VRAM) либо MoE-модели (`gemma-4-26B-A4B`); для `qwen4:35b-a3b` (~37 ГБ, требуется Ollama ≥ `0.40.21`) при 16 ГБ VRAM и 32 ГБ RAM возможна нехватка памяти.
3. **Кнопка «🔀 Сменить» (`switch_model` в `folder_job.rs`):** обновляет `selected_model` и `folder_dynamic_model` со следующего шага/пачки, но **не прерывает** текущий уже летящий HTTP-запрос (для прерывания есть отдельная кнопка `abort_request`).
4. **Интеграция `web_studio.html`:** файл встроен в бинарник через `include_str!`, но на диске приоритет у реального `web_studio.html` рядом с `base_dir`. При проверке релиза/портативной сборки обязательно пересобирать `cargo build --release -p miko-server`.
