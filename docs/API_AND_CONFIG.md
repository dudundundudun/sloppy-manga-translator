# API_AND_CONFIG.md — HTTP-эндпоинты, CLI, схема конфигурации и SQLite

> Справочник для ИИ-агентов по интерфейсам `miko-server` (`v7.3.0`), структурам `miko-core` и хранилищу `.miko/miko_studio.db`.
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
| `POST` | `/folder_render` | `chapter_book::render_folder` | Перерисовать сохранённые переводы с выбранным шрифтом без OCR, перевода и вычитки |
| `GET` | `/resources` | `resources::status` | Последний локальный снимок GPU, ОЗУ, очереди и резерва |
| `GET` / `POST` | `/folder_recovery` | `folder_job::{folder_recovery,dismiss_recovery}` | Незавершённая глава или снятие напоминания по run_id |
| `GET` | `/folder_status` | `get_folder_status` | Текущий JSON-снимок задачи (`status`, `done`, `total`, `phase`, `live`, `logs`) |
| `GET` | `/folder_stream` | `stream_folder_status` | SSE-поток обновлений `FolderJobState` в реальном времени |
| `POST` | `/folder_stop` | `folder_job::folder_stop` | Немедленная безопасная пауза (`folder_stop_notify`) с сохранением кэша |
| `POST` | `/folder_control` | `folder_job::folder_control` | Управление на лету: `action` = `"abort_request"` \| `"skip_stage"` \| `"pause_after_batch"` \| `"toggle_cloud_only"` \| `"switch_model"` |
| `POST` | `/folder_find_replace` | `chapter_book::find` | Глобальный поиск и замена перевода по всей папке с перерендером |
| `POST` | `/folder_clean_noise` | `compat::folder_clean_noise` | Очистка мусорных/шумовых блоков по главе |
| `GET` | `/folder_report` | `folder_job::folder_report` | Отчёт по переводу главы (`TRANSLATION_REPORT.txt`) |
| `POST` | `/open_folder_report` | `compat::open_folder_report` | Открыть отчёт в системе |
| `GET` | `/chapter_analysis` | `get_chapter_analysis` | Результаты прескана главы (Name Lock, 18+ канон, плотность NSFW) |

#### Одиночный перевод, OCR/очистка и редактор страниц
| Метод | Путь | Обработчик | Назначение |
| :--- | :--- | :--- | :--- |
| `POST` | `/translate` | `studio::translate_page` | Синхронный JSON с Base64 или URL, совместимость со старыми клиентами |
| `POST` / `GET` / `DELETE` | `/translate/jobs?id=…` | `web_jobs::{submit,status,cancel}` | Передача изображения, статус и результат, отмена или освобождение результата |
| `POST` | `/translate_page_file` | `studio::translate_page_file` | Полный перевод файла на диске + синхронизация манифеста и сохранение |
| `POST` | `/save_edited_page` | `studio::save_edited_page` | Перерендер и сохранение отредактированных блоков/масок на диск |
| `POST` | `/page_blocks` | `folder_job::page_blocks` | Загрузка или принудительный перескан (`force_rescan`) блоков конкретной страницы |
| `POST` | `/page_romaji` | `readings::page_romaji` | Транслитерация каны, закреплённые имена и опциональное локальное чтение кандзи |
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
| `GET`/`POST` | `/glossary` | `get_glossary` / `save_glossary` | Чтение/сохранение глоссария (`scope`: `"global"` / папка), автоподхват `glossary.json`/`.csv`/`.tsv`/`.txt` из папки главы/серии (`file_glossary`, `file_glossary_sources`) и импорт (`import_text`, `import_filename`, `import_scope`) |
| `GET`/`POST` | `/canon/en` | `get_canon_en` / `post_canon_en` | Встроенный 18+ канон и пользовательские оверрайды из SQLite |
| `POST` | `/prompt_preview` | `post_prompt_preview` | Предпросмотр собранных system/user промптов |
| `POST` | `/test_prompt` | `post_test_prompt` | Пробный вызов LLM по текущим настройкам промпта |
| `GET` | `/chapter_book` | `chapter_book::get` | Экспорт сценария/книги главы |
| `POST` | `/chapter_book/import` | `chapter_book::import` | Импорт отредактированной книги главы обратно в блоки |
| `POST` | `/chapter_book/proofread` | `chapter_book::proofread` | Локальная вычитка черновика частями |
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
| `GET`/`POST` | `/ux_telemetry/record`, `/ux_telemetry/report`, `/ux_telemetry/open_report`, `/ux_telemetry/clear` | `compat::*` | Сбор отключён, HTTP 501 |

### Книга, замена и отчёты

- Укажи `folder_path` и `target_lang` (`ru`, `en` или `romaji`). `GET /chapter_book` возвращает `book_md`, `bilingual_txt` и `bilingual_json`. При `save_files=true` в выходной папке создаются `.miko/_chapter_book.md`, `.miko/_chapter_script_bilingual.txt`, `.miko/_chapter_script_bilingual.json`. Поля с суффиксом `_path` содержат фактические пути. При `auto_export_chapter_book=true` экспорт включается для завершённой главы.
- Первая строка MD и TXT содержит отпечаток главы, языка, версий и источников. За заголовками `=== 001.png ===` идут строки `[7] "Перевод"` или `[7] "原文" || "Перевод"`. Строковые поля кодируются как JSON, включая переносы и кавычки. Исправляется только последний текст. Для удаления текста оставь `""`. Пропуски, повторы, изменённый оригинал и неизвестные ID отклоняются.
- `POST /chapter_book/proofread` принимает `book_text` и `ollama_model` с префиксом `ollama::` или `llamacpp::`. Возвращает книгу с предложениями, `checked_count` и `suggested_count`. Модель вызывается локально группами до 12 реплик с учётом длины. Ошибка модели даёт 502. Результат сохраняется только при импорте. Лимит тела вычитки и импорта составляет 16 МиБ.
- `POST /chapter_book/import` принимает `book_text`, для локально вычитанного текста передай `reviewed=true`. `POST /folder_find_replace` принимает `find_text`, `replace_text`, `match_case` и `search_in` (`translated` или `original`). Текст замены буквальный. По умолчанию оба маршрута используют `dry_run=true`. После просмотра `matches` повтори запрос с `dry_run=false` и полученным `preview_id`. При замене ID обязателен, при импорте дополнительно проверяется заголовок книги. Несовпадение версий до записи даёт 409.
- Применение публикует каждую страницу отдельно через `page_store`. Сверяй `updated_blocks_count`, `rerendered_pages_count` и `failed_pages`. При `status=partial` успешные страницы сохранены. Обнови книгу перед повтором. При полном отказе возвращается ошибка.
- `GET /folder_report` отдаёт статистику и содержимое последнего `TRANSLATION_REPORT.txt` с ID запуска. Если текста нет, `report_text` и `report_path` равны `null`. `POST /open_folder_report` в этом случае возвращает 404. Для передачи диагностики используй только `anonymous_text` из `GET /diagnostics/report`. Остальные поля и полный отчёт могут содержать пути и текст.

### Задачи расширения

1. Клиент создаёт ID (16–64 латинских букв, цифр или дефисов). `POST /translate/jobs?id=…` принимает `application/octet-stream`. Первые четыре байта задают длину JSON в UTF-8 как u32 little-endian. Далее идут метаданные `TranslatePayload` до 64 КиБ без Base64, затем байты изображения. При пустом хвосте нужен `image_url`.
2. Для PNG, JPEG, WebP и BMP действуют пределы 25 МиБ и 40 млн пикселей. Для старого JSON на `/translate` лимит всего тела составляет 34 МиБ. Расширенные лимиты действуют только на соответствующих маршрутах.
3. Ответ 202 содержит `job_id` и `status=running`. После потери ответа проверяй тот же ID через GET. По завершении GET возвращает ответ перевода или его ошибку. Повторный POST с тем же ID и данными возвращает состояние задачи, с другими данными выдаёт 409. DELETE отменяет задачу или освобождает готовое изображение. Уже отправленный запрос провайдеру может быть оплачен.
4. В памяти хранится до восьми выполняющихся или ожидающих получения задач. Через 15 минут после завершения запись удаляется. После DELETE ответ 410 действует до удаления записи. При 404, в том числе после перезапуска, перед повторным переводом проверь сохранённые файлы. Каталог учитывает название, отпечаток адреса главы и язык. Имя файла включает индекс и отпечаток пикселей.

### Язык OCR и порядок чтения

- `GET /health` возвращает `ocr_capabilities`. Поля `recognizer`, `files_present` и `vocabulary` характеризуют установку. Источник словаря — `onnx`, `manga-ocr-nar-small`, `embedded` или `invalid`. Поля `tokens`, `kana`, `han` и `hangul` отражают состав выбранного словаря. Поле `japanese` отражает наличие файлов и ожидаемого состава словаря. Проверку выполнения ONNX проводи отдельно. В `supported_source_langs` перечислены `auto` и `ja` при выполнении этих условий.
- При распознавании через `/ocr_rust`, `/translate`, `/translate/jobs`, `/translate_page_file`, `/translate_folder`, `/page_blocks` и `/translate_manual_region` доступны `lang` и `reading_direction`. Направление задаётся как `auto`, `rtl` или `ltr`. Явное направление имеет приоритет над прежним флагом `rtl`. Для ручного выделения порядок учитывается при повторном поиске блоков внутри области.
- Значения `auto` и `ja` по умолчанию задают чтение справа налево, `ko` и `zh` — слева направо. Во всех случаях автоматический OCR использует японский NAR. Корейский OCR недоступен, китайский экспериментальный. Поле `detected_lang` на этапе перевода определяется по полученному тексту.
- Ответы перевода страницы и запуска папки содержат объект `ocr` с полями `lang`, `reading_direction`, `rtl` и `warning`. Для сохранённых страниц применяется прежний порядок, `ocr` у старых записей может отсутствовать. Чтобы заново распознать блоки, используй `/page_blocks` с `force_rescan=true` и текущей версией страницы.

### Чтение японского текста

- `POST /page_romaji` принимает `blocks`, опциональные `source_path`, `source_dir`, `target_lang`, `ollama_model` и `use_llm`. По умолчанию работают конвертер каны и глоссарий. Для закрепления имени укажи в примечании к записи `七香` значение `romaji=Nanaka`. Если есть и другие заметки, отдели их точкой с запятой.
- При `use_llm=true` редактор запрашивает недостающее чтение каной у выбранной локальной модели Ollama или llama.cpp. При выборе облачной модели доступен явно настроенный локальный резерв, если профиль допускает его. Облачных вызовов у этого маршрута нет. Соседние реплики передаются как контекст. Удалённые блоки пропускаются.
- В ответе `status` принимает `ok` или `partial`. Поля `unread` (ID и оставшиеся знаки), `total`, `local_calls`, `active_model` и `warning` позволяют показать фактический результат. В `blocks` меняются только `romaji_text` и `romaji_source`. Итог сохраняется при сохранении страницы редактором.
- При отдельном выборе `target_lang=romaji` для автоматического перевода действует обычная маршрутизация профиля, включая облако, если оно разрешено. Страницы с непрочитанными знаками считаются неполными. Одиночный перевод сообщает `status=partial` и `missing_blocks`.

### Параметры перевода и перерисовки

- `/translate`, метаданные `/translate/jobs`, `/translate_page_file`, `/translate_folder`, `/retranslate_single_block` и `/translate_manual_region` принимают необязательные `pipeline_mode`, `translation_profile`, `use_image_context` и `ultra_proofread_mode` (`off`, `selective`, `full`). Значения действуют в пределах запуска. Профиль `local_only` в настройках имеет приоритет. Постоянные настройки изменяются через `POST /settings`.
- Одиночные результаты и страницы `/folder_inspect` содержат `applied` при наличии данных об обработке. Поля — `active_model`, `pipeline_mode`, `glossary_count`, `chapter_brief_available`, `image_requested`, `image_used`. Наличие изображения на входе OCR само по себе не означает, что изображение использовалось при вычитке. Для веб-изображений без пути к папке доступен глобальный словарь. Для локальных файлов добавляются словарь папки, сохранённые имена и сводка главы.
- В ручных операциях `use_vlm_ocr=true` отправляет вырезанную область в локальную модель llama.cpp с mmproj. Для повторного чтения блока передай `source_path`, `blocks` и `block_id`, для выделения — `source_path` и `bbox`. При недоступности модели или отсутствии читаемого текста возвращается HTTP 502. Распознанный текст переводится по выбранному маршруту.
- `POST /folder_render` принимает `folder_path`, `target_lang`, `default_font`, `font_scale_pct`, `min_font_size`, `max_font_size`, `uppercase`, `overflow_mode`. Занятый слот или конфликт при открытии главы даёт HTTP 409. Поля итогов — `status`, `rerendered_pages_count`, `skipped_pages_count` и массив `failed_pages`. Пропускаются страницы без перевода и с ожидающей вычиткой. В частичных переводах сохраняется оригинал на месте пустых реплик.

### Список страниц и прогресс

- `POST /folder_inspect` и `POST /open_folder_path` принимают `summary_only: true` в JSON, а `POST /pick_folder` принимает `?summary_only=true`. Тогда у страницы нет поля `blocks`. Сохраняются `has_saved_blocks`, `blocks_count`, `version`, `is_translated`, `missing_blocks`, пути и сведения об обработке. По умолчанию ответ полный.
- Для выбранной страницы студия отправляет `POST /page_blocks` с `source_path`, `source_dir`, `target_lang` и `saved_only: true`. Успех возвращает `cached: true`, `version`, `blocks`, `applied` и `ocr`. Если сохранённых блоков нет, они устарели или указан `force_rescan`, сервер возвращает 409 без запуска OCR. Обработка ошибок пути и манифеста сохранена.
- `GET /folder_status` и событие `status` в `GET /folder_stream` содержат один формат снимка. `sequence` увеличивается при изменении состояния. Сравнивать значения нужно в рамках `live.run_id`. Повторные события с тем же номером подтверждают связь. Массив `published` содержит последние 32 успешно записанные страницы текущего запуска с полями `filename`, `revision`, `missing_blocks`. Пропущенные при возобновлении страницы в него не попадают. После завершения студия заново загружает список.
- `live.stage` показывает шаг задания, в том числе `saving` и `saved`. Необязательное `live.activity` уточняет действие. Для llama.cpp это `queued`, `loading_model` и `awaiting_response`, для Ollama — ожидание полного ответа. После ответа пачки бывает `received`. Снимки могут объединять несколько быстрых обновлений.
- Пока есть события SSE, параллельный опрос не нужен. Интерфейс проверяет связь раз в 1,5 с. При ошибке или паузе в событиях от 4,5 с он запрашивает статус, максимум один запрос одновременно с таймаутом 8 с. Для локальных моделей без потока токенов индикатор показывает время ожидания.

### Проверка качества главы

- `POST /chapter_qa_check` возвращает `characters` с чтениями и ссылками на реплики, `outside`, `recovered`, `blank_pages` и сводку последнего запуска `quality_run`. У старых глав сводки может не быть. В ней учитываются только реально проверенные строки и доступные замеры памяти. Проверка работает по сохранённым блокам и не гарантирует полноту OCR.
- Новые поля `TextBlock` — `furigana` (пара из кандзи и каны) и `recovered_text` для надписей, найденных повторным чтением. При совпадении нескольких имён учитывается полное вхождение. Словарь пользователя приоритетнее распознанного чтения. При наличии противоречий чтение проверяется вручную.
- Проверка отмечает `duplicate`, `subject`, `script`, `ocr_noise` и `reading_conflict`. Подозрительные блоки готовых страниц остаются доступными для проверки. Повторное распознавание и очистка используют новые версии кэша.

### Сохранение и продолжение перевода

- После аварии `GET /folder_recovery` возвращает `run_id, request, done, total`. Пока занята очередь главы или нет записи, ответ равен `null`. После подтверждения интерфейс заново открывает папку через `/open_folder_path` и передаёт `recovery_id` в `POST /translate_folder`. Устаревший запуск получает 409. Для продолжения используются исходные имена файлов, `skip_existing=true` и `force_retranslate=false`. Для повтора с начала флаги обратные. `POST /folder_recovery` с полем `run_id` убирает только напоминание. Новое задание заменяет предыдущую запись.
- `/resources` и `/folder_recovery` защищены проверками локальных заголовков. В `/resources` доступны `ts` (Unix), `gpu` (total_mib, free_mib, temp_c, watts, load_pct, ram_used_mib, ram_total_mib), `pressure, reserve_mib, active_reserve_mib, operation, queue, stage, model, action, logging`. Недоступные показания равны `null`. Сервер пишет `logs/gpu.jsonl` и один архив `gpu.previous.jsonl` по 25 МиБ. Поле `error` отражает распознанные признаки ошибок памяти или CUDA в последних сообщениях главы. Текст запросов и ключи в журнал не включаются.

- При пакетной обработке `page_store` сначала сохраняет контрольную точку с текстом. Изображения готовятся во временных файлах. На группу до восьми страниц выполняется одна замена манифеста с резервной копией. Группа закрывается и раньше, если после очередной страницы прошло две секунды. Конфликт ревизии или исходника затрагивает только соответствующую страницу.

- Ответ запуска папки содержит также `batch_pages` (1–100) и `pipeline_mode`. Запланированные пачки могут отличаться по размеру при балансировке последних страниц. Максимум 100 страниц.
- Манифест хранит `chapter_analysis`, `name_lock` и для приостановленной вычитки список `pending_review_ids` в записи страницы. При продолжении с включённой вычиткой повторяются только незавершённые фрагменты. Готовые переводы и ручные правки используются как контекст. Для прежних записей без списка вычитка задним числом не запускается.

- `POST /translate_folder` возвращает `run_id`. При занятом слоте сервер отвечает HTTP 409. Для продолжения задайте `skip_existing=true`, `force_retranslate=false`. При повторе ошибок можно передать `selected_files` со списком имён. Режим `pause_after_batch` останавливается на границе пачки.
- `/folder_status` и `/folder_stream` возвращают `done` и `current` по числу готовых страниц, `failed_files`, `incomplete_files` и `missing_blocks`. Итоговые состояния — `completed`, `partial`, `error` и `stopped`. Список проблемных файлов также записывается в `TRANSLATION_REPORT.txt`.
- `/folder_inspect` возвращает для каждой страницы `version` с полями `revision`, `history`, `missing_blocks`, `needs_render`, а также признаки `source_changed` и `unverified`. У старых страниц без номера ревизия равна нулю. Существующий результат без метаданных защищён от автоматической замены. Если он больше не нужен, можно явно перевести страницу заново.
- Эндпоинты `/save_edited_page`, `/translate_page_file`, `/retranslate_single_block`, `/shorten_block_text`, `/translate_manual_region` и повторный OCR через `/page_blocks` принимают `expected_revision`. Передавайте номер вместе с соответствующими блоками. Устаревшая версия вызывает HTTP 409. Старые клиенты без этого поля не могут обнаружить изменения, произошедшие до отправки запроса.
- Для отката отправьте в `/save_edited_page` пути `source_path`, `dest_path`, язык `target_lang`, текущую `expected_revision` и номер `restore_revision` из истории. Вместо хранения копий изображений сервер заново отрисовывает сохранённые блоки и параметры. История содержит до восьми предыдущих состояний страницы. Изменение исходника с несовпадающей отметкой блокирует откат.
- При повреждении `.translation_state.json` запись останавливается. Для ручного восстановления завершите работу с главой, сохраните копию всей папки, проверьте `.translation_state.json.bak`, скопируйте его на место повреждённого файла и снова откройте главу. Файл `.translation_state.lock` может оставаться в папке после выхода.


---

### Проверка установки и занятость локального движка

- `GET /health` сохраняет `status=ready` для самого HTTP-сервера. Поле `engines_ready` требует шесть успешных проверок и доступную среду ONNX. В `gpu.onnx_ready_count` учитываются только проверенные модели. `GET /diagnostics` возвращает тот же счётчик рядом с инвентарём файлов.
- `GET /setup/status` разделяет `models_present_count` и `models_ready_count`. Для каждой записи `models[]` доступны `present`, `checksum_ok`, `inference_ok`, `provider`, `fallback_reason`, `error`, `load_ms`, `infer_ms`. Значение `null` означает отсутствие результата. Совместимое поле `installed` истинно после успешного прогона. `needs_verification` предлагает проверить уже найденный комплект. Причины перехода к обычной обработке изображения перечислены в `cleaner_warnings`.
- `POST /setup/install` с телом `{"profile":"cuda","verify_only":true}` проверяет локальные модели без скачивания. Профиль `cpu` пропускает ускорители. По умолчанию `verify_only=false`. Ответ `started` подтверждает запуск, итог доступен в `progress.status` через `/setup/status`. При занятом слоте главы или установки возвращается HTTP 409. Успешный переход на CPU виден в отчёте.
- `GET /llamacpp/status` показывает `runtime.projector_active`, `runtime.mtp_active` и `runtime.device`. В `/diagnostics` и `/setup/status` объект `device` находится на верхнем уровне. Поля `owner` и `queued` описывают операции данной студии. Выгрузка, смена GGUF и установка ждут освобождения движка.
- `GET /health` в элементах `recommended_models[]` дополнительно отдаёт `ollama_only`, `mmproj_repo`, `mmproj_filename`, `mtp_repo`, `mtp_filename`.
- `POST /hf/inspect` для репозиториев `*-i1-GGUF` при отсутствии `mmproj` дополнительно проверяет парный статический репозиторий `*-GGUF`, добавляет поле `repo` в `auxiliary_mmproj[]` / `auxiliary_mtp[]` и возвращает `recommended_mmproj` и `recommended_mtp`. Для `Qwen 4` в `llama.cpp` оценка `fit_tier`/`fit_note` и `recommended_n_cpu_moe` учитывают чтение ~11.5 ГБ таблицы `per_layer_token_embd` с SSD.
- `POST /hf/download` принимает необязательные `download_mmproj`, `download_mtp`, `mmproj_repo`, `mmproj_file`, `mtp_repo`, `mtp_file`, а `POST /pull_model` — необязательные `download_mmproj` (по умолчанию `true` для карточек `llamacpp` с проектором) и `download_mtp` (по умолчанию `false`). Доп. модули проверяются по SHA-256 и `validate_gguf` и публикуются рядом с основной моделью; их сбой не откатывает уже проверенную основную GGUF-модель.
- `POST /delete_model` для GGUF возвращает `files[]` с полями `name`, `deleted`, `error`. При частичном удалении возвращается HTTP 500 и `status=partial`, при полном отказе — `status=error`. Уже удалённые файлы перечислены в том же ответе.

## 2. CLI-флаги `miko-studio-rs.exe` (`crates/miko-server/src/main.rs`)

| Флаг | По умолчанию | Описание |
| :--- | :--- | :--- |
| `--host <ADDR>` | `127.0.0.1` | Адрес бинда HTTP-сервера |
| `--port <PORT>` | `8000` | Порт HTTP-сервера |
| `--base-dir <PATH>` | авто (CWD / репо / папка exe) | Корень данных (`config.json`, `models/`, `fonts/`, `.miko/`) |
| `--open-browser` / `--no-browser` | авто | Открывать ли `http://127.0.0.1:8000` при старте |
| `--self-check` | `false` | Быстрая проверка UI, SQLite, шрифтов и ONNX-инвентаря без старта HTTP |
| `--verify-onnx` | `false` | Последовательная проверка SHA-256 и запуск шести обязательных ONNX. Допускается переход с CUDA на DirectML или CPU. Ошибка комплекта даёт ненулевой код. Отчёт в `.miko/onnx-verification.json` |
| `--verify-onnx-cpu` | `false` | Та же проверка на CPU без попытки загрузить GPU |
| `--verify-onnx-cuda` | `false` | Проверка Full. Все шесть сеансов должны использовать CUDA |
| `--package-inventory` | `false` | Локальный JSON для сборки релиза с перечнем моделей, эталонными SHA-256 и каталогами поиска зависимостей CUDA |
| `--ocr <IMG>` | — | Автономный OCR одного изображения (`--repeat N` для бенчмарка) |
| `--source-lang <LANG>` | `auto` | Язык оригинала для OCR, очистки и перевода. Доступны `auto`, `ja`, `ko`, `zh`. Для KO и ZH выводится предупреждение |
| `--reading-direction <ORDER>` | `auto` | Порядок реплик по языку или явно `rtl` / `ltr` |
| `--clean <IMG>` | — | OCR + очистка одного изображения (`--out <PATH>`) |
| `--translate <IMG>` | — | Полный перевод одного изображения (`--target-lang`, `--mock-text`, `--out`) |
| `--translate-folder <DIR>` | — | Продолжить обработку папки. Незавершённый результат даёт ненулевой код выхода |
| `--resume` | режим по умолчанию | Продолжить пакетный перевод с сохранённых страниц и реплик |
| `--force-retranslate` | `false` | Заново распознать и перевести все страницы папки. Для `--translate` отключает чтение кэша |

---

## 3. Ключевые поля `AppConfig` (`config.json`, `crates/miko-core/src/models.rs`)

### Смена провайдера в `POST /settings`

| Ввод | Что происходит с ключом |
|---|---|
| Тот же адресат, поле отсутствует или пусто | Сохраняется. Регистр хоста, стандартный порт и путь не меняют адресата |
| Другая схема, хост или эффективный порт | Удаляется, если вместе с URL не прислали новый ключ |
| Непустой `unsloth_api_key` | Привязывается к адресу из этого же запроса или текущему адресу |
| `clear_api_key: true` | Удаляется даже при переданном ключе |
| Пустой адрес без ключа | Облачный шлюз и ключ отключаются |

Сервер принимает базовый URL HTTP(S) без логина, пароля, строки параметров и фрагмента. Неверный адрес или ключ без адреса даёт HTTP 400. Ошибка записи возвращает HTTP 500, в памяти остаются прежние настройки. Для перевода и обновления списка моделей указывай конечный URL. Клиенты не следуют перенаправлениям. При ошибке провайдера тело ответа не копируется в диагностику.

При сохранении `config.json` с ключом сервер записывает `unsloth_api_key_origin`. При несовпадении адресата на следующем запуске ключ игнорируется. Старый файл без поля трактуется как одна пара адреса и ключа до первого сохранения. Для смены провайдера используй интерфейс. Файл остаётся локальным и содержит ключ в открытом виде.

### Настройки перевода

- **Маршрутизация и модели:**
  - `selected_model`: основная модель (префиксы `unsloth::`, `cloud::`, `openai::`, `ollama::`, `llamacpp::`, по умолчанию `unsloth::deepseek-v4-flash`)
  - `unsloth_url`, `unsloth_api_key` *(skip_serializing)*, `hf_token` *(skip_serializing)*
  - `local_fallback_model_multilang`: резервная локальная модель для 18+ и откатов
  - `cloud_fallback_model`: резервная облачная модель (`"auto"`)
  - `preflight_nsfw_split` (`bool`): отправлять явные 18+ фразы сразу на локальную модель, остальное — в облако
  - `cloud_only_no_local_fallback` (`bool`): запретить откат на локальную модель
  - `llamacpp_reserve_mib` (1024–8192, по умолчанию 2048) задаёт желаемый свободный запас при следующем запуске. Профили используют 2048, 3072 и 4096 МиБ. Движок с автоподбором получает `--fit-target`. При переносе MoE в ОЗУ студия выключает несовместимый `--fit`, уменьшает кэш экспертов и проверяет остаток VRAM. В автоматическом режиме возможна одна коррекция на 1–4 слоя при наличии свободной ОЗУ. Успешный профиль запоминается до закрытия программы. Ручное число слоёв сохраняется. Доступный запас может оказаться ниже цели.
  - `GET /resources` возвращает `loads` со счётчиками запусков и коррекций за сеанс, последним PID, длительностью загрузки, фактическим остатком, целью, количеством слоёв в ОЗУ и флагом отклонения автоподбора. `active_reserve_mib` относится только к действующему автоматическому `--fit`. Если после запуска доступно меньше 1 ГиБ VRAM, студия откладывает повторный запуск этой модели на минуту. При свободной ОЗУ ниже 1536 МиБ запуск блокируется. Без показаний датчика пороги для него не применяются.
  - Если после запуска остаётся меньше 1024 МиБ VRAM, при следующей загрузке той же модели с тем же резервом автоматический профиль MoE отключает GPU-кэш экспертов. Ручная настройка слоёв и выбранный резерв остаются прежними.
  - При нехватке памяти перевод главы сохраняет принятые реплики. В статусе задания `live.stage = "memory_wait"` и `live.memory_wait_secs` показывают ожидание локального повтора. Возможны два повтора на пачку без повторной отправки в облако. После исчерпания попыток `status = "stopped"`, `live.memory_paused = true`. Кнопка «Продолжить перевод» возобновляет работу по сохранённым данным. В конце `live.memory_retries` и `quality_run.memory_retries` показывают число повторов за запуск. Поле `quality_run.memory_pause` содержит причину остановки или `null`.
  - `local_num_ctx` (`u32`, по умолчанию `8192`): размер контекста для `llama.cpp` / Ollama
  - `llamacpp_n_cpu_moe` (`u32`, `0` = авто): число MoE-слоёв на CPU для `llama-server`
- **Качество перевода, промпты и канон:**
  - В режиме «Максимум» при доступной локальной модели `ultra_proofread_mode` принимает `off`, `selective` или `full` для EN/RU. `use_image_context` позволяет передать изображение в локальную Gemma 4 31B IT при наличии mmproj. Поле также принимает `POST /translate_folder`. Для облачного черновика в гибридном режиме используется локальная резервная модель. В режиме «Только облако» локальная вычитка облачных черновиков отключена. Во время вычитки `skip_stage` пропускает оставшуюся проверку пачки.
  - `pipeline_mode` (`"fast"` \| `"balanced"` \| `"accuracy"` \| `"ultra"`), `translation_profile` (`"eco_book"` \| `"balanced"` \| `"turbo"` \| `"local_only"`), `ultra_proofread_mode`
  - При `local_only` перевод не получает адрес и ключ облака. Явная проверка провайдера через `/models?refresh=true` остаётся отдельным сетевым действием.
  - `batch_pages` (`u32`, 1..100, дефолт в `config.example.json`: `15`), `lookahead_lines` (`4`)
  - `chapter_prepass`, `name_lock`, `adult_canon_en`, `fast_dict_enabled` (дефолт `true`, быстрый словарь коротких фраз и SFX без LLM), `jmnedict_enabled` (дефолт `true`, офлайн-база 131K японских фамилий/имён/топонимов `JMnedict`), `qa_linter_mode` (`"off"` \| `"fix"` \| `"fix_and_retry"`)
  - `anti_censorship_prompt`, `anti_censorship_custom_prompt`, `custom_system_prompt`, `custom_context_prompt`, `prompt_preset_id`
- **OCR и вёрстка:**
  - `text_filter_mode` (`"bubbles_only"` \| `"dialogue_only"` \| `"bubbles_no_sighs"` \| `"all"`), `skip_sfx`, `skip_sighs`, `detect_free_text`, `min_text_length`
  - `min_font_size`, `max_font_size`, `font_scale_pct`, `default_font`, `uppercase`, `overflow_mode` (`"shrink"` и др.)
- **Файлы и интерфейс:**
  - `auto_save_web_pages`, `auto_export_chapter_book`, `web_save_dir`, `use_image_context`, `ui_settings` (JSON-объект), `glossary` (список `GlossaryEntry`).

---

## 4. Схема `TextBlock` и SQLite WAL (`.miko/miko_studio.db`)

### `TextBlock` (`crates/miko-core/src/models.rs`)

`romaji_source` — необязательный источник записи `romaji_text`. Значения `kana`, `glossary`, `local`, `glossary+local`, `cloud` и `cache`. Для проверки полноты чтения используй список `unread` ответа редактора.

`angle` задаётся в градусах. Рендер поворачивает текст, контур и подложку вокруг центра рамки в направлении CSS `rotate(-angle)`. В режиме `expand_bubble` допустима прибавка до 24 пикселей с каждой стороны в пределах свободного светлого фона. Сохранённая `bbox` при этом не меняется.

`translation_local` — признак черновика или правки локальной модели. Для старых данных по умолчанию `false`. В гибридном режиме отмеченные переводы исключаются из предыдущего контекста облака. При сокращении через `/shorten_block_text` передавай блок целиком либо `text`, `original_text` и `translation_local`. Сохрани отметку из ответа вместе с новым текстом. Кэш использует имеющееся поле `model_id` без изменения схемы.

- **Геометрия:** `id`, `bbox: [i32; 4]` (рамка вёрстки), `clean_bbox: Option<[i32; 4]>` (рамка замазки), `text_bbox: Option<[i32; 4]>` (точный контур чернил), `bubble_polygon: Option<Vec<[i32; 2]>>`, `safe_bbox`, `bubble_bbox`, `lir_bbox`, флаги `bbox_modified`, `clean_bbox_modified`, `bbox_resized`, `is_merged_bubble`.
- **Текст и фильтрация:** `original_text`, `romaji_text`, `translated_text`, `confidence`, `is_free_text`, `is_deleted`, `skip_reason`.
- **Маска замазки:** `mask_dilate: Option<u8>` (1..28 px), `custom_mask_strokes: Option<Vec<MaskStroke>>` (`{ x, y, r, mode: "add" | "erase" }`).
- **Типографика:** `font_size`, `rendered_font_size`, `font_family`, `text_color`, `stroke_color`, `stroke_width`, `align`, `angle`, `style_preset`, `bg_style`, `bg_color`, `bg_padding`, `overflow_mode`.

### Таблицы SQLite WAL (`crates/miko-core/src/storage.rs`)
1. `translation_cache (cache_key PK, source_text, target_lang, translated_text, model_id, updated_at)` — кэш переводов. Клиент проверяет пустые строки и отказы при чтении и перед записью.
2. `glossary_entries (scope, src, dst, note, PK(scope, src))` — глобальный и покаталоговый глоссарии.
3. `page_states (page_key PK, clean_state_hash, blocks_json, updated_at)` — дополнительная копия для пакетных и ручных сохранений. Ключ `v2` включает язык, размер файла, время изменения и путь. `/page_blocks` берёт блоки из манифеста нужной главы. Старые записи SQLite по одному пути не используются.
4. `canon_overrides (lang, id, json, enabled, updated_at, PK(lang, id))` — пользовательские правки встроенного 18+ канона.
5. `cache_maintenance (name PK, version)` — версия проверки сохранённых переводов. При запуске `purge_refusal_cache` обрабатывает старые строки по 512 в одной транзакции и после успеха записывает `refusals` с версией 1. При изменении правил очистки нужно увеличить `POLICY` в `storage.rs`.
6. `folder_recovery (slot PK, run_id, request, done, total)` хранит одну запись последнего активного перевода папки через HTTP. При штатном завершении фоновой задачи запись удаляется.
