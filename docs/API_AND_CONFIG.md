# API_AND_CONFIG.md — HTTP-эндпоинты, CLI, схема конфигурации и SQLite

> Справочник для ИИ-агентов по интерфейсам `miko-server` (`v7.2.0`), структурам `miko-core` и хранилищу `.miko/miko_studio.db`.
> Источники истины: `crates/miko-server/src/lib.rs`, `crates/miko-server/src/main.rs`, `crates/miko-core/src/models.rs`, `crates/miko-core/src/storage.rs`, `crates/miko-core/src/security.rs`.

---

## 1. HTTP API (`crates/miko-server/src/lib.rs`, порт по умолчанию `127.0.0.1:8000`)

### Безопасность (`local_security_middleware`)
- Все запросы проверяются на доверенный заголовок `Host` (`127.0.0.1`, `localhost`, `::1`).
- Все маршруты из `PRIVILEGED_ENDPOINTS` (`crates/miko-core/src/security.rs`) дополнительно проверяют `Origin` и `Referer` (разрешены только локальные источники и расширение Chrome).
- Все файловые пути валидируются через `reject_unc_path` (запрет `\\server\share`, NUL-байтов) и `AllowedRoots` (только зарегистрированные корни: `base_dir`, `web_save_dir`, выбранные пользователем папки).
- API-ключи (`unsloth_api_key`, `hf_token`) помечены `#[serde(skip_serializing)]` в `AppConfig` и отдаются в UI только в замаскированном виде (`mask_api_key`).

### Таблица маршрутов

#### UI, статика и системный статус
| Метод | Путь | Обработчик | Назначение |
| :--- | :--- | :--- | :--- |
| `GET` | `/`, `/ui` | `serve_ui` | Отдаёт `web_studio.html` (с диска или `EMBEDDED_WEB_STUDIO_HTML`, `no-store`) |
| `GET` | `/mascot.png`, `/mascot_fox.png`, `/mascot_fox_sprites.png` | `serve_mascot*` | PNG-ассеты маскота |
| `GET` | `/health` | `health_check` | Статус сервера, GPU/ONNX, активная модель, флаги конфига, каталог моделей и облачных пресетов |
| `GET` | `/models` | `get_models` | Список доступных облачных, Ollama и локальных GGUF-моделей |
| `POST` | `/settings` | `update_settings` | Обновление и сохранение `AppConfig` в `config.json` + синхронизация рантайма переводчика |
| `GET`/`POST` | `/model_stack` | `get_model_stack` / `post_model_stack` | Дефолтная и сохранённые пользовательские связки моделей (`saved_model_stacks`) |
| `POST` | `/shutdown` | `shutdown_server` | Мягкое завершение процесса `miko-studio-rs` |

#### Пакетный перевод папки, SSE и live-управление
| Метод | Путь | Обработчик | Назначение |
| :--- | :--- | :--- | :--- |
| `POST` | `/folder_inspect` | `folder_job::folder_inspect` | Сканирует папку манги: список страниц, статус перевода (по манифесту + файлам), пути вывода |
| `POST` | `/translate_folder` | `folder_job::translate_folder` | Запуск фонового пакетного перевода папки (`skip_existing`, `target_lang`, `force_retranslate` и др.) |
| `GET` | `/folder_status` | `get_folder_status` | Текущий JSON-снимок задачи (`status`, `done`, `total`, `phase`, `live`, `logs`) |
| `GET` | `/folder_stream` | `stream_folder_status` | SSE-поток обновлений `FolderJobState` в реальном времени |
| `POST` | `/folder_stop` | `folder_job::folder_stop` | Немедленная безопасная пауза (`folder_stop_notify`) с сохранением кэша |
| `POST` | `/folder_control` | `folder_job::folder_control` | Управление на лету: `action` = `"abort_request"` \| `"skip_stage"` \| `"pause_after_batch"` \| `"toggle_cloud_only"` \| `"switch_model"` |
| `POST` | `/folder_find_replace` | `folder_job::folder_find_replace` | Глобальный поиск и замена перевода по всей папке с перерендером |
| `POST` | `/folder_clean_noise` | `compat::folder_clean_noise` | Очистка мусорных/шумовых блоков по главе |
| `GET` | `/folder_report` | `folder_job::folder_report` | Отчёт по переводу главы (`TRANSLATION_REPORT.txt`) |
| `POST` | `/open_folder_report` | `compat::open_folder_report` | Открыть отчёт в системе |
| `GET` | `/chapter_analysis` | `get_chapter_analysis` | Результаты прескана главы (Name Lock, 18+ канон, плотность NSFW) |

#### Одиночный перевод, OCR/очистка и редактор страниц
| Метод | Путь | Обработчик | Назначение |
| :--- | :--- | :--- | :--- |
| `POST` | `/translate` | `studio::translate_page` | Перевод страницы (используется расширением Chrome и UI; поддерживает base64/SSRF-safe `image_url`, `auto_save_web_pages`) |
| `POST` | `/translate_page_file` | `studio::translate_page_file` | Полный перевод файла на диске + синхронизация манифеста и сохранение |
| `POST` | `/save_edited_page` | `studio::save_edited_page` | Перерендер и сохранение отредактированных блоков/масок на диск |
| `POST` | `/page_blocks` | `folder_job::page_blocks` | Загрузка или принудительный перескан (`force_rescan`) блоков конкретной страницы |
| `POST` | `/page_romaji` | `folder_job::page_romaji` | Генерация Хэпбёрн-ромадзи для блоков страницы |
| `POST` | `/translate_manual_region` | `folder_job::translate_manual_region` | Полный цикл для обведённой вручную области: tight-ink OCR -> перевод (`bypass_target_lang_skip=true`) -> очистка -> рендер -> манифест |
| `POST` | `/retranslate_single_block` | `studio::retranslate_single_block` | Переперевод одного блока + живой перерендер страницы |
| `POST` | `/shorten_block_text` | `compat::shorten_block_text` | Сокращение переведённой реплики через LLM под тесный баббл |
| `POST` | `/auto_diamond_wrap` | `studio::auto_diamond_wrap` | Ручной вызов комикс-разбиения строк («ромбиком») |
| `POST` | `/ocr_rust` | `run_ocr_rust` | Прямой запуск `RustOcrEngine` на файле |
| `POST` | `/clean_rust` | `run_clean_rust` | Прямой запуск `RustCleanerEngine` на файле |
| `GET` | `/local_image` | `studio::local_image` | Безопасная раздача локального изображения в UI (`AllowedRoots`) |

#### Глоссарий, канон 18+, промпты, книга главы и QA
| Метод | Путь | Обработчик | Назначение |
| :--- | :--- | :--- | :--- |
| `GET`/`POST` | `/glossary` | `get_glossary` / `save_glossary` | Чтение/сохранение глоссария (`scope`: `"global"` или папка) |
| `GET`/`POST` | `/canon/en` | `get_canon_en` / `post_canon_en` | Встроенный 18+ канон и пользовательские оверрайды из SQLite |
| `POST` | `/prompt_preview` | `post_prompt_preview` | Предпросмотр собранных system/user промптов |
| `POST` | `/test_prompt` | `post_test_prompt` | Пробный вызов LLM по текущим настройкам промпта |
| `GET` | `/chapter_book` | `folder_job::chapter_book` | Экспорт сценария/книги главы |
| `POST` | `/chapter_book/import` | `compat::chapter_book_import` | Импорт отредактированной книги главы обратно в блоки |
| `POST` | `/chapter_book/proofread` | `compat::chapter_book_proofread` | Вычитка книги главы через LLM |
| `POST` | `/chapter_qa_check` | `compat::chapter_qa_check` | Прогон QA-инспектора по главе |
| `POST` | `/chapter_qa_autofix` | `compat::chapter_qa_autofix` | Автоисправление / переперевод проблемных реплик QA |

#### Хаб моделей, бутстрап, шрифты, проводник и диагностика
| Метод | Путь | Обработчик | Назначение |
| :--- | :--- | :--- | :--- |
| `GET`/`POST` | `/setup/status`, `/setup/install`, `/setup/cancel`, `/setup/install_ollama`, `/setup/install_llamacpp` | `bootstrap::*`, `llm_hub::*` | Статус и 1-кликовая установка ONNX-пака, Ollama и CUDA `llama.cpp` |
| `POST`/`GET` | `/pull_model`, `/pull_status` | `llm_hub::post_smart_pull_model`, `bootstrap::get_pull_status` | Умное скачивание моделей (GGUF или Ollama) и прогресс |
| `POST` | `/hf/inspect`, `/hf/download`, `/hf/cancel`, `/hf/import_ollama` | `llm_hub::*` | Просмотр квантов Hugging Face, скачивание GGUF в `models/gguf/`, импорт в Ollama |
| `GET`/`POST` | `/llamacpp/status`, `/llamacpp/warmup`, `/llamacpp/unload` | `llm_hub::*` | Статус, прогрев и принудительная выгрузка фонового `llama-server` |
| `GET`/`POST` | `/model_storage`, `/delete_model` | `compat::*` | Обзор размеров установленных моделей и их удаление |
| `GET`/`POST` | `/fonts/catalog`, `/fonts/file`, `/fonts/install`, `/fonts/upload`, `/fonts/delete`, `/fonts/open_folder` | `fonts::*` | Полное управление шрифтами в `fonts/` |
| `POST` | `/pick_folder`, `/pick_file`, `/pick_web_save_folder`, `/open_folder`, `/open_folder_path`, `/open_web_save_folder` | `folder_job::*` | Нативные Win32-диалоги выбора и открытие папок в Проводнике |
| `GET`/`POST` | `/diagnostics`, `/diagnostics/report`, `/diagnostics/download_log`, `/diagnostics/open_logs`, `/diagnostics/clear` | `get_diagnostics`, `compat::*` | Логи и системная диагностика |
| `GET`/`POST` | `/ux_telemetry/record`, `/ux_telemetry/report`, `/ux_telemetry/open_report`, `/ux_telemetry/clear` | `compat::*` | Локальная UX-телеметрия |

### Сохранение и продолжение перевода

- `POST /translate_folder` возвращает `run_id`. При занятом слоте сервер отвечает HTTP 409. Для продолжения задайте `skip_existing=true`, `force_retranslate=false`. При повторе ошибок можно передать `selected_files` со списком имён. Режим `pause_after_batch` останавливается на границе пачки.
- `/folder_status` и `/folder_stream` возвращают `done` и `current` по числу готовых страниц, `failed_files`, `incomplete_files` и `missing_blocks`. Итоговые состояния — `completed`, `partial`, `error` и `stopped`. Список проблемных файлов также записывается в `TRANSLATION_REPORT.txt`.
- `/folder_inspect` возвращает для каждой страницы `version` с полями `revision`, `history`, `missing_blocks`, `needs_render`, а также признаки `source_changed` и `unverified`. У старых страниц без номера ревизия равна нулю. Существующий результат без метаданных защищён от автоматической замены. Если он больше не нужен, можно явно перевести страницу заново.
- Эндпоинты `/save_edited_page`, `/translate_page_file`, `/retranslate_single_block`, `/shorten_block_text`, `/translate_manual_region` и повторный OCR через `/page_blocks` принимают `expected_revision`. Передавайте номер вместе с соответствующими блоками. Устаревшая версия вызывает HTTP 409. Старые клиенты без этого поля не могут обнаружить изменения, произошедшие до отправки запроса.
- Для отката отправьте в `/save_edited_page` пути `source_path`, `dest_path`, язык `target_lang`, текущую `expected_revision` и номер `restore_revision` из истории. Вместо хранения копий изображений сервер заново отрисовывает сохранённые блоки и параметры. История содержит до восьми предыдущих состояний страницы. Изменение исходника с несовпадающей отметкой блокирует откат.
- При повреждении `.translation_state.json` запись останавливается. Для ручного восстановления завершите работу с главой, сохраните копию всей папки, проверьте `.translation_state.json.bak`, скопируйте его на место повреждённого файла и снова откройте главу. Файл `.translation_state.lock` может оставаться в папке после выхода.


---

## 2. CLI-флаги `miko-studio-rs.exe` (`crates/miko-server/src/main.rs`)

| Флаг | По умолчанию | Описание |
| :--- | :--- | :--- |
| `--host <ADDR>` | `127.0.0.1` | Адрес бинда HTTP-сервера |
| `--port <PORT>` | `8000` | Порт HTTP-сервера |
| `--base-dir <PATH>` | авто (CWD / репо / папка exe) | Корень данных (`config.json`, `models/`, `fonts/`, `.miko/`) |
| `--open-browser` / `--no-browser` | авто | Открывать ли `http://127.0.0.1:8000` при старте |
| `--self-check` | `false` | Быстрая проверка UI, SQLite, шрифтов и ONNX-инвентаря без старта HTTP |
| `--verify-onnx` | `false` | Загрузка и тестовый прогон всех `.onnx` в `models/onnx/` с замером времени и EP |
| `--ocr <IMG>` | — | Автономный OCR одного изображения (`--repeat N` для бенчмарка) |
| `--clean <IMG>` | — | OCR + очистка одного изображения (`--out <PATH>`) |
| `--translate <IMG>` | — | Полный перевод одного изображения (`--target-lang`, `--mock-text`, `--out`) |
| `--translate-folder <DIR>` | — | Продолжить обработку папки. Незавершённый результат даёт ненулевой код выхода |
| `--force-retranslate` | `false` | При пакетном запуске заново распознать и перевести все страницы |

---

## 3. Ключевые поля `AppConfig` (`config.json`, `crates/miko-core/src/models.rs`)

- **Маршрутизация и модели:**
  - `selected_model`: основная модель (префиксы `unsloth::`, `cloud::`, `openai::`, `ollama::`, `llamacpp::`, по умолчанию `unsloth::deepseek-v4-flash`)
  - `unsloth_url`, `unsloth_api_key` *(skip_serializing)*, `hf_token` *(skip_serializing)*
  - `local_fallback_model_multilang`: резервная локальная модель для 18+ и откатов
  - `cloud_fallback_model`: резервная облачная модель (`"auto"`)
  - `preflight_nsfw_split` (`bool`): отправлять явные 18+ фразы сразу на локальную модель, остальное — в облако
  - `cloud_only_no_local_fallback` (`bool`): запретить откат на локальную модель
  - `local_num_ctx` (`u32`, по умолчанию `8192`): размер контекста для `llama.cpp` / Ollama
  - `llamacpp_n_cpu_moe` (`u32`, `0` = авто): число MoE-слоёв на CPU для `llama-server`
- **Качество перевода, промпты и канон:**
  - В режиме «Максимум» с явно выбранной локальной моделью `ultra_proofread_mode` принимает `off`, `selective` или `full` для EN/RU. `use_image_context` позволяет передать изображение в локальную Gemma 4 31B IT при наличии mmproj. Поле также принимает `POST /translate_folder`. Во время вычитки `skip_stage` пропускает оставшуюся проверку пачки.
  - `pipeline_mode` (`"fast"` \| `"balanced"` \| `"accuracy"` \| `"ultra"`), `translation_profile` (`"eco_book"` \| `"balanced"` \| `"pro"`), `ultra_proofread_mode`
  - `batch_pages` (`u32`, 1..100, дефолт в `config.example.json`: `15`), `lookahead_lines` (`4`)
  - `chapter_prepass`, `name_lock`, `adult_canon_en`, `qa_linter_mode` (`"off"` \| `"fix"` \| `"fix_and_retry"`)
  - `anti_censorship_prompt`, `anti_censorship_custom_prompt`, `custom_system_prompt`, `custom_context_prompt`, `prompt_preset_id`
- **OCR и вёрстка:**
  - `text_filter_mode` (`"bubbles_only"` \| `"dialogue_only"` \| `"bubbles_no_sighs"` \| `"all"`), `skip_sfx`, `skip_sighs`, `detect_free_text`, `min_text_length`
  - `min_font_size`, `max_font_size`, `font_scale_pct`, `default_font`, `uppercase`, `overflow_mode` (`"shrink"` и др.)
- **Файлы и интерфейс:**
  - `auto_save_web_pages`, `auto_export_chapter_book`, `web_save_dir`, `use_image_context`, `ui_settings` (JSON-объект), `glossary` (список `GlossaryEntry`).

---

## 4. Схема `TextBlock` и SQLite WAL (`.miko/miko_studio.db`)

### `TextBlock` (`crates/miko-core/src/models.rs`)
- **Геометрия:** `id`, `bbox: [i32; 4]` (рамка вёрстки), `clean_bbox: Option<[i32; 4]>` (рамка замазки), `text_bbox: Option<[i32; 4]>` (точный контур чернил), `bubble_polygon: Option<Vec<[i32; 2]>>`, `safe_bbox`, `bubble_bbox`, `lir_bbox`, флаги `bbox_modified`, `clean_bbox_modified`, `bbox_resized`, `is_merged_bubble`.
- **Текст и фильтрация:** `original_text`, `romaji_text`, `translated_text`, `confidence`, `is_free_text`, `is_deleted`, `skip_reason`.
- **Маска замазки:** `mask_dilate: Option<u8>` (1..28 px), `custom_mask_strokes: Option<Vec<MaskStroke>>` (`{ x, y, r, mode: "add" | "erase" }`).
- **Типографика:** `font_size`, `rendered_font_size`, `font_family`, `text_color`, `stroke_color`, `stroke_width`, `align`, `angle`, `style_preset`, `bg_style`, `bg_color`, `bg_padding`, `overflow_mode`.

### Таблицы SQLite WAL (`crates/miko-core/src/storage.rs`)
1. `translation_cache (cache_key PK, source_text, target_lang, translated_text, model_id, updated_at)` — персистентный кэш переводов (при старте сервера `purge_refusal_cache` автоматически вычищает пустые строки и цензурные отказы).
2. `glossary_entries (scope, src, dst, note, PK(scope, src))` — глобальный и покаталоговый глоссарии.
3. `page_states (page_key PK, clean_state_hash, blocks_json, updated_at)` — дополнительная копия для пакетных и ручных сохранений. Ключ `v2` включает язык, размер файла, время изменения и путь. `/page_blocks` берёт блоки из манифеста нужной главы. Старые записи SQLite по одному пути не используются.
4. `canon_overrides (lang, id, json, enabled, updated_at, PK(lang, id))` — пользовательские правки встроенного 18+ канона.
