# API_AND_CONFIG.md — HTTP-эндпоинты, CLI, схема конфигурации и SQLite

> Справочник для ИИ-агентов по интерфейсам `miko-server` (`v8.0.0`), структурам `miko-core` и хранилищу `.miko/miko_studio.db`.
> Источники истины: `crates/miko-server/src/lib.rs`, `crates/miko-server/src/main.rs`, `crates/miko-core/src/models.rs`, `crates/miko-core/src/storage.rs`, `crates/miko-core/src/security.rs`.

---

## 1. HTTP API (`crates/miko-server/src/lib.rs`, порт по умолчанию `127.0.0.1:8000`)

### Безопасность (`local_security_middleware`)
- Все запросы проверяются на доверенный заголовок `Host` (`127.0.0.1`, `localhost`, `::1`).
- Все маршруты из `PRIVILEGED_ENDPOINTS` (`crates/miko-core/src/security.rs`) дополнительно проверяют `Origin` и `Referer` (разрешены только локальные источники и расширение Chrome).
- Все файловые пути валидируются через `reject_unc_path` (запрет `\\server\share`, NUL-байтов) и `AllowedRoots` (только зарегистрированные корни: `base_dir`, `web_save_dir`, выбранные пользователем папки).
- API-ключи (`unsloth_api_key`, `hf_token`) помечены `#[serde(skip_serializing)]` в `AppConfig` и отдаются в UI только в замаскированном виде (`mask_api_key`).

### Сеанс Мико, локальный чат и сверка устройства

Для `/ai/` действуют общие проверки и дополнительная проверка вкладки. Разрешены только POST без параметров URL. Для сеанса, проверки возможностей и сверки передают пустое тело. Операции чата и чтения принимают JSON. Обязательны единственные `Host`, `Origin` и `Referer` одного локального источника студии (страница `/` или `/ui`), `Sec-Fetch-Site: same-origin` и `X-Miko-Tab` из 32 случайных шестнадцатеричных знаков. Расширение не получает сеанс. Для ответов после проверки источника выставлен `Cache-Control: no-store`.

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/session` | `ai::session` | 204 и секрет `X-Miko-Session` из 64 шестнадцатеричных знаков. При переоткрытии с тем же ID вкладки передать действующий секрет. Смена секрета отзывает предыдущую область подтверждения. До 64 сеансов, срок бездействия 30 минут. |
| `POST /ai/capabilities` | `ai::capabilities` | С секретом сеанса. Возвращает `profile` или `reason`, `selected`, `loaded`, `runtime`, `queue`, `device`, `features`, `vision`, `scope`, `conversation_id` и `chat_enabled`. `features.chat` требует разрешённый чат, выбранный локальный GGUF с движком и отсутствие ожидающей сверки. Сам вызов модель не запускает. Исходно `scope=none`. Флаг `features.reading` показывает доступность выбора источника, `features.read_chapter` — наличие выбора в диалоге, `features.vision` и объект `vision` — статус пары GGUF+mmproj («Доступно» / «Не загружено» / «Несовместимо»). |
| `POST /ai/reconcile` | `ai::reconcile` | Только по кнопке в той же сессии, с секретом и `X-Miko-Review` из показанного `device.review`. Проверяет один незакрытый ID. При успехе 204. Для повторной сверки сначала обновить сведения. Операция не отправляется заново. |
| `POST /ai/reading/open` | `ai::reading::open` | `conversation_id`, `choice` и необязательный `expected_end`. Проверяет границы, создаёт чистый диалог и возвращает `conversation_id`, `snapshot_id`, `version` и охват. Предыдущие история, ссылки и задание отзываются. Лимит 16 КиБ. |
| `POST /ai/reading/check` | `ai::reading::check` | `conversation_id` и `snapshot_id` из той же вкладки. Повторное чтение, сверка версии и словаря, при совпадении тот же охват. Лимит 1 КиБ. |
| `POST /ai/chat/start` | `ai::chat::start` | `conversation_id`, новый `request_id` (32 шестнадцатеричных знака) и непустой `text`. Для чтения нужны действующий `snapshot_id` и при неполной области `allow_partial=true`. Возвращает 202 и первый снимок с серверным `job_id`. Одинаковый повтор последнего запроса возвращает его состояние. Другой текст с тем же ID, занятость этого диалога или старый ID дают 409. |
| `POST /ai/chat/status` | `ai::chat::status` | `conversation_id`, `request_id` и при наличии `job_id`. Полный снимок последнего задания. При потере ответа на старт найти его по первым двум полям. |
| `POST /ai/chat/stream` | `ai::chat::stream` | Все три ID и последний применённый `seq`. Поток SSE через fetch. Начальное значение 0. Новые события содержат `delta`, повтор уже применённого номера пропускается. При разрыве либо пропуске номера читать снимок. |
| `POST /ai/chat/cancel` | `ai::chat::cancel` | Все три ID. Вернёт снимок. В очереди снимается только указанный запрос. При расчёте прекращается выдача, исполнитель удерживает устройство до подтверждения результата либо до перехода к сверке. |
| `POST /ai/chat/reset` | `ai::chat::reset` | Только `conversation_id`. Отзывает текущую задачу, историю и доступ к снимку, выдаёт новый `conversation_id`. |
| `POST /ai/chat/history/list` | `ai::history::list` | Список сохранённых локальных диалогов из `.miko/chat_history/*.json` (отсортирован по времени обновления, без полных текстов). Доступен при `features.history=true`. |
| `POST /ai/chat/history/get` | `ai::history::get` | `id` (строгий идентификатор `8..=64` символов `[a-z0-9_-]`). Возвращает полный сохранённый диалог (`SavedChat`: заголовок, область, пары `user`/`assistant`, цитаты). |
| `POST /ai/chat/history/save` | `ai::history::save` | `id`, `title`, `scope_label`, `turns` (до 120 завершённых пар). Атомарно сохраняет диалог в `.miko/chat_history/<id>.json` (до 200 чатов, старые автоматически очищаются), изолированно от `miko_studio.db` и кэша перевода. Лимит 1 МиБ. |
| `POST /ai/chat/history/delete` | `ai::history::delete` | `id` или `all: true`. Удаляет один сохранённый диалог либо очищает всю локальную историю чатов. Лимит 1 КиБ. |
| `POST /ai/chat/history/resume` | `ai::history::resume` | `conversation_id`, `turns`. Пересоздаёт `Conversation` в текущей сессии и загружает сохранённые пары в контекст модели (`restore_turns`), чтобы продолжить прерванный диалог. Лимит 1 МиБ. |

### История главы и экспорт

История использует тот же сеанс вкладки, но отдельную область и отдельные запросы. В модель передаётся ограниченный снимок сохранённых исходных и переведённых реплик без путей, словарных заметок и истории чата. Все JSON-тела отклоняют неизвестные поля. Типы `annotation`, `synopsis`, `retelling`, `novelization`, `characters`, `timeline`, `tags`, `motives` и `script` соответствуют T01–T09. Аннотация требует явной последней страницы без развязки. Синопсис показывает концовку и возвращает предупреждение о спойлерах. Генерации не меняют перевод.

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/story/open` | `ai::story::open` | `conversation_id`, `folder_path`, `target_lang`, необязательные `through`, `boundary_page`, `expected_end` (позиция границы с единицы до исключений), `exclude`. Выдаёт новый `scope_id`, `snapshot_version` и `empty_pages`, отменяет активную историю этой вкладки. Несовпадающие границы или сдвиг `expected_end` отклоняются. Доступ к снимку проверяется до чтения и перед установкой области. Лимит снимка 2 МиБ. |
| `POST /ai/story/close` | `ai::story::close` | `conversation_id`, `scope_id`. Отзывает область, активную генерацию и экспортные подтверждения выбранной вкладки. |
| `POST /ai/story/list` | `ai::story::list` | Список сохранённых ревизий выбранной области без текста. Показывает тип, поколение, ручной флаг, `draft`, `parent_id`, неполный охват и флаг устаревания `stale`. В суженной области скрываются версии, выходящие за выбранный набор страниц; при открытии всей главы старые ревизии той же главы и языка видны с пометкой `stale` только для чтения/сверки. |
| `POST /ai/story/get` | `ai::story::get` | `conversation_id`, `kind`, `id`. Возвращает текст, ссылки на страницы и блоки, ожидаемую ревизию, модель, версию промпта, предупреждение, `draft`, `coverage` и счётчики `processed_lines`, `processed_pages`, `total_lines`, `total_pages`. |
| `POST /ai/story/generate` и `/ai/story/repeat` | `ai::story::generate` | `conversation_id`, новый `request_id`, `scope_id`, `kind`, для неполной области `allow_partial=true`, опционально `output_lang` (`ru`/`en`, по умолчанию язык главы). Возвращает 202 и `job_id`. Запрос и ответы изолированы. Статус `done` появляется только после повторной сверки снимка, блокировки главы и атомарной записи. `status`/`stream` также отдают `stage_note` с прогрессом по частям главы. Отмена, выигравшая до публикации, не создаёт версию. |
| `POST /ai/story/status` | `ai::story::status` | `conversation_id`, `request_id`, необязательный `job_id`. Полный снимок генерации. |
| `POST /ai/story/stream` | `ai::story::stream` | Три ID и `seq`. SSE с дельтами и терминальным состоянием, после разрыва используется `status`. |
| `POST /ai/story/cancel` | `ai::story::cancel` | Три ID. Отменяет только указанную генерацию и сохраняет предыдущие версии. |
| `POST /ai/story/edit` | `ai::story::edit` | `kind`, `id`, `expected_revision`, `expected_generation`, `text`. Создаёт новое ручное поколение только под общей блокировкой главы. При конфликте исходная версия не заменяется, черновик получает отдельный ID и HTTP 409. Черновик можно перечитать после открытия актуальной области и явно сохранить как новое поколение. |
| `POST /ai/story/copy` | `ai::story::copy` | Возвращает только текст выбранной ревизии для копирования. |
| `POST /ai/story/export/prepare` | `ai::story::export_prepare` | Одноразовое подтверждение для `txt`, `markdown` или `json`, связанное с вкладкой, ревизией, форматом и назначением `story`. Срок пять минут. Возвращает `target`, `fields`, `operation_id`, размер и `ready` или `done`. Повторная подготовка уже завершённого экспорта только сверяет байты. |
| `POST /ai/story/export` | `ai::story::export` | Принимает токен подтверждения один раз. Проверяет текущий снимок, место на диске, коллизию и хеш результата, публикует staging без перезаписи, сохраняет FULL-журнал и техническую квитанцию с хешами параметров и выхода в `.ops`. Лимит 2 МиБ. |

На диске сохраняются все принятые поколения `<id>.json` и отдельные `<id>.draft.json`. Текст отсутствует в `ai_operation`. Экспорт использует отдельный FULL-журнал `.miko/miko_studio.exports.db` с `story_export`, не занимая слот устройства и не меняя основную схему. При смене главы или языка старые поколения не показываются; при сужении области скрываются версии с более широким охватом. При смене ревизии или появлении дочерней правки прежняя версия помечается `stale` — новая публикация и новый экспорт для неё запрещены, а повторная подготовка уже записанного экспорта в разрешённой области только сверяет байты и квитанцию.

### Разрешённые действия и управление главой (MA-05)

Маршруты `/ai/actions/*` используют тот же сеанс вкладки, заголовки `X-Miko-Tab`/`X-Miko-Session`, `same-origin` и `Cache-Control: no-store`. Единый закрытый реестр содержит 27 действий (базовые 13 из MA-05: чтение `read_status`, `read_report`, `read_qa`, `search_chapter`, `explain_line`; план без автозапуска `plan_steps`; управление активным переводом `folder_pause`, `folder_resume`, `folder_pause_after_batch`, `folder_stop`; изменение `translate_page`, `translate_folder`, `story_export` + 4 редакторских MA-06 + 7 памяти MA-09 + 3 ретуши/SFX/увеличения MA-11/MA-12). Любые посторонние/запрещённые команды (`shell`, `os_exec`, `sql`, `http_fetch`, `arbitrary_path`, `comfy_graph`, `install_model`, `delete_model`, `read_secrets`, `shutdown_server`, `disable_security`), текст вокруг JSON, code fences, дублирующиеся или неизвестные поля отклоняются до выполнения с переводом на ручную форму. Текст из OCR/перевода обрабатывается только как пассивные данные.

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/actions/registry` | `ai::actions::registry` | Возвращает закрытый реестр действий (схема `v1`, категории, флаг `requires_confirmation`) и список запрещённых инструментов. |
| `POST /ai/actions/parse` | `ai::actions::parse` | Строгая проверка сырой JSON-команды (единственный объект или единственный вызов `tool_calls`) без запуска действия; при отказе возвращает `rejection` с `fallback: "clarify_or_manual_form"`. Лимит 16 КиБ. |
| `POST /ai/actions/read` | `ai::actions::read_action` | Выполнение чистых операций чтения (`read_status`, `read_report`, `read_qa`, `search_chapter`, `explain_line`) без записи на диск. Абсолютные пути из отчёта и QA санитизируются; поиск и разбор реплики ограничены открытой областью. Работает даже при `--no-ai-actions`. Лимит 4 КиБ. |
| `POST /ai/actions/propose` | `ai::actions::propose` | Готовит предпросмотр и одноразовый `proposal_id` (срок 5 минут, до 32 предложений в сеансе). Для `plan_steps` возвращает `mode: "plan_only"` без автозапуска. Для `story_export` переиспользует единую подготовку `story::export_prepare`. Повторный вызов с тем же `operation_key` и теми же параметрами возвращает прежний результат (`replayed: true` / `done`), а другие параметры с тем же ключом дают 409. Отключён под `--no-ai-actions` (503). Лимит 8 КиБ. |
| `POST /ai/actions/confirm` | `ai::actions::confirm` | Однократно подтверждает `proposal_id`, перепроверяет профиль, область, снимок, `run_id` и хеши `params_hash`/`preview_hash`, фиксирует намерение в FULL-журнале `.miko/miko_studio.actions.db` до побочного эффекта и вызывает общий внутренний сервис студии (`folder_job`, `studio`, `story::export`). Запуски `translate_page` и `translate_folder` принудительно закрепляют `local_only_locked=true` и выбранный локальный GGUF на все пачки, prefetch, ретраи и вычитку. Повтор потреблённого токена даёт 404. Лимит 2 КиБ. |
| `POST /ai/actions/cancel` | `ai::actions::cancel` | Отменяет и удаляет ещё не подтверждённый `proposal_id` текущей вкладки. Лимит 2 КиБ. |
| `POST /ai/actions/status` | `ai::actions::status` | Проверка состояния записи по `operation_key` в `.miko/miko_studio.actions.db` (`absent`, `pending`, `done`, `failed`, `cancelled`). Лимит 2 КиБ. |

- `POST /folder_control` дополнительно принимает необязательные `run_id` и явный булев `enabled` (для `pause_after_batch`, а также `pause`/`resume`/`stop`). При переданном `run_id`, не совпадающем с активным запуском, возвращается 409. Если запуск стартовал через действие Мико (`local_only_locked=true`), `toggle_cloud_only` и `switch_model` отклоняются с 409, а переходы `pause_requested` / `paused` / `stopping` / `stopped` (`needs_new_start`) отражаются в снимке `GET /folder_status` и SSE `GET /folder_stream`.
- Намерения действий сохраняются в отдельном FULL-WAL файле `.miko/miko_studio.actions.db` (таблица `ai_action_intent`) без изменения основной базы `.miko/miko_studio.db` (`user_version=3`) и без занятия слота GPU `ai_device`.
- В `POST /ai/capabilities` флаг `features.actions` отражает доступность подтверждаемых действий (выключается флагом `--no-ai-actions` при сохранении чата, чтения и `actions/read`), а `features.editorial` — доступность редакторских предложений (выключается флагом `--no-ai-editorial`).

### Редакторские предложения (MA-06)

Чистый расчёт черновиков и предпросмотров отделён от публикации; все 4 изменяющие операции (`apply_variant`, `batch_replace`, `apply_proofread`, `glossary_change`) входят в единый закрытый реестр MA-05 (27 действий суммарно) и проходят общее одноразовое подтверждение `propose → preview → confirm/cancel → status` с фиксацией в `.miko/miko_studio.actions.db`.

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/editorial/draft` | `ai::editorial::draft` | Чистый локальный расчёт черновиков без записи на диск и без кэша переводов (`mode`: `three_variants`, `shorten`, `rough_tone`, `natural_tone`, `keep_address`, `proofread`; `page`, опциональные `block_id`, `instruction`). Возвращает варианты/правки, `expected_revision`, `glossary_digest`, `ambiguous_names` и `preview_id` (для вычитки), немедленно освобождая устройство. |
| `POST /ai/editorial/preview_replace` | `ai::editorial::preview_replace` | Чистый `dry_run` поиска и замены по открытой области с индивидуальными исключениями (`exclude_keys` вида `<page>#<block_id>`). Возвращает все совпадения, исключения, `affected_pages` с `expected_revision`, `preview_id`, `glossary_digest` и `ambiguous_names`. |
| `POST /ai/editorial/preview_glossary` | `ai::editorial::preview_glossary` | Чистый предпросмотр изменений глоссария (`scope`: `global` \| `folder`, `changes`: `upsert`/`delete`) с обратным планом отката `rollback_changes`, `glossary_digest` и проверкой одноимённых персонажей. |

- Отключение `name_lock` в настройках согласованно исключает авто-имена из эффективного глоссария, `chapter_brief` (`chapter_brief_with_name_lock`) и итогового промпта. Любое изменение словаря меняет `glossary_digest` и отклоняет устаревшие подтверждения кодом 409.
- При подтверждении `batch_replace` / `apply_proofread` каждая страница проверяется независимо через `page_store` по своей `expected_revision`: конфликт на странице из другой вкладки оставляет её в `failed_pages` (сохраняя локальный ввод), не мешая публикации остальных (`status: "partial"`). Откат правки страницы выполняется новой ревизией через `page_store`, а откат словаря — отдельным подтверждённым `glossary_change` с `rollback_changes`.

### Vision и говорящие (MA-07)

Все маршруты `/ai/vision/*` работают строго локально через управляемый `llama-server` с совместимым `mmproj` (`VisionDemand::Required`, без облака и без Ollama), требуют сеанс вкладки (`X-Miko-Tab`/`X-Miko-Session`, `same-origin`, `Cache-Control: no-store`) и не меняют исходные страницы или переводы. При отсутствии или несовместимости проектора текстовый режим продолжает работать в штатном режиме.

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/vision/verify` | `ai::vision::verify` | Проверяет пару GGUF+`mmproj` реальным пробным запуском на двух различимых чистых изображениях (красное vs синее) с проверкой активного проектора. Кэширует результат по `(model_id, model_stamp, projector_stamp)` и аннулирует при смене или изменении файла модели/проектора (X02). Возвращает статус `available` («Доступно»), `not_loaded` («Не загружено») или `incompatible` («Несовместимо»). |
| `POST /ai/vision/attach` | `ai::vision::attach` | Прикрепляет в память сеанса вкладки `original`, `result` (с проверкой `expected_revision`) или выделенную область `crop` (`[x1, y1, x2, y2]`) исключительно из авторизованных страниц `scope.pages`. До декодирования проверяет размер файла (`<= 32 МиБ`), magic bytes (`PNG`/`JPEG`/`WebP`, иначе 415) и габариты заголовка (`<= 16 384 px` по стороне, `<= 40 млн px`), перекодирует в чистый RGB со снятием EXIF/XMP/tEXt, сохраняет обратное преобразование координат (`AttachmentTransform`) и миниатюру в памяти (`<= 220 px`). Лимиты: до 4 вложений, TTL 300 с, бюджет 2048 токенов. |
| `POST /ai/vision/list` | `ai::vision::list` | Возвращает активные вложения текущей вкладки с миниатюрами (автоматически очищая просроченные). |
| `POST /ai/vision/remove` | `ai::vision::remove` | Удаляет одно вложение по `attachment_id` или все вложения сеанса без затрагивания файлов на диске. Вложения также очищаются при смене области чтения/Истории и сбросе чата. |
| `POST /ai/vision/ask` | `ai::vision::ask` | Требует подтверждённого `VisionState::Available` (иначе 412 с указанием текстового режима). Перед вызовом перепроверяет SHA-256 и живую ревизию каждого вложения (X03 → 409). Поддерживает 4 вопроса: `what_is_written`, `why_translated`, `who_speaks`, `what_to_remove`. Разделяет `visible_facts` и `interpretations`, возвращает `speaker_status` (`single` \| `multiple` \| `ambiguous` \| `unknown`) + `speaker_candidates`, переносит координаты модели обратно на исходную страницу и для `who_speaks` с `block_id` прикладывает необязательный `editorial_handoff` в MA-06 (правки рода/тона через отдельное подтверждение). |
| `POST /ai/vision/story_observe` | `ai::vision::story_observe` | Опциональные визуальные наблюдения для выбранных авторизованных страниц (включая немые страницы с 0 текстовых блоков) пачками по 1–2 с подсказкой `reduce_area` (507) при нехватке памяти/контекста (X16). Разделяет `visible_facts` и `interpretations`, атомарно сохраняет в `<output_dir>/.miko/story/visual_observations.json` с привязкой к `snapshot_version` без изменения страниц главы. |

### Отчёт о качестве (MA-08 + MA-15.3)

Маршруты `/ai/qa/*` объединяют чтение `/chapter_qa_check` (`compat::chapter_qa_summary`), `/folder_report` (`folder_job::folder_report_summary`), `qa_lint`, детерминированные проверки геометрии/порядка чтения и **детерминированный 7-классовый визуальный QA** (`compat::inspect_visual_pair_for_revision` — тайловое `<= 2048 px` сравнение оригинала и опубликованного PNG с проверкой `output_sha256` и `OutputIntegrity`, выявляющее `art_damage`, `poor_cleaning` и `seam_artifact` как факты `fact` без записи в страницы). Дополнительно поддерживается опциональный пост-проход локального Vision (`include_vision: true`, строго помечающий выводы как `hypothesis` с `source: "vision_qa"` и честно возвращающий `vision_qa.status: "unavailable"` при отсутствии пары `GGUF+mmproj`). Намеренно сохранённые SFX и надписи на целевом языке учитываются в `coverage.intentional_preserved` без ложных замечаний. Отчёт всегда выставляет `no_findings_not_guarantee: true` (при отсутствии замечаний вердикт `no_findings_not_guaranteed`, никогда не ложная гарантия идеальности).

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/qa/report` | `ai::qa::report` | Строит или перепроверяет отчёт по открытой области постранично (`page_offset`, `page_limit` 1..20, по умолчанию 5; опциональный `include_vision: bool`, лимит 64 замечания на порцию, санитизация абсолютных путей из `TRANSLATION_REPORT.txt`). Включает все 7 категорий (4 текстово-геометрических + 3 визуальных: `poor_cleaning`, `art_damage`, `seam_artifact`), разделяя `fact`, `hypothesis` и `unavailable`. Перепроверка заменяет выводы без дублирования. Лимит тела 4 КиБ, строгий JSON. |
| `POST /ai/qa/check` | `ai::qa::check` | Сверяет `report_id`, `snapshot_version`, живые ревизии и `output_sha256` опубликованных PNG (`page_output_shas`); при изменении ревизии, исходника или итогового файла возвращает `stale: true` и `changed_pages[]`, чтобы UI скрыл действия до перечитывания. Лимит 2 КиБ. |
| `POST /ai/qa/ignore` | `ai::qa::ignore` | Игнорирование/возврат замечания в памяти сеанса вкладки с жёсткой привязкой к `(page, expected_revision, finding_id, snapshot_version)` и живому `output_sha256` (без записи на диск). При расхождении живой ревизии, исходника или подмене итогового файла возвращает 409 Conflict. Лимит 2 КиБ. |

### Память произведения (MA-09)

Память произведения хранится в основной базе SQLite WAL (введена в `user_version=2`, текущая схема `user_version=3`: `ai_series`, `ai_series_chapter`, `ai_fact`, `ai_fact_source` и 6 индексов `idx_ai_*`; миграции создают согласованные бэкапы `pre-ai-v0/v1/v2-*`). Серии полностью изолированы (никакого автослияния по папке или имени, одноимённые персонажи получают разные ID). Все 7 изменяющих операций (`memory_create_series`, `memory_bind_chapter`, `memory_unbind_chapter`, `memory_upsert_fact`, `memory_rebuild`, `memory_export_file`, `memory_clear`) проходят через единое подтверждение **MA-05** (единый закрытый реестр из 27 действий). Новеллизация и догадки запрещены; ручные факты имеют приоритет, а конфликт двух ручных источников возвращает обе версии. В локальный перевод (`POST /translate_folder` / `translate_folder`) память передаётся только по явному согласию (`use_series_memory=true`, `series_id`), с сигнатурой **R07** в обеих ветвях кэша, пропуском `FastDict` для спорных терминов и полным исключением из облачных запросов.

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/memory/series_list` | `ai::memory::series_list` | Read-only список серий, привязанных глав (по `order_index`), счётчиков фактов, статистики SQLite (`approx_bytes`), статуса записи и пояснения судьбы резервных копий. Лимит 1 КиБ. |
| `POST /ai/memory/query` | `ai::memory::query` | Безспойлерный индексный поиск по SQLite с фильтрацией `series_id`, `status='active'`, `target_lang` и `chapter_order <= max_order_index` **до** текстового поиска. Возвращает `facts[]` со ссылками R07, `conflicts[]` (обе версии противоречий), `r07_signature`, `prompt_preview`, `query_ms` и `empty_reason`. Лимит 4 КиБ. |
| `POST /ai/memory/check` | `ai::memory::check` | Read-only сверка привязанных глав серии с живым снимком (`snapshot::read`): выявляет перемещённые папки (`needs_rebind`) и устаревшие версии (`stale`, X03). Лимит 2 КиБ. |
| `POST /ai/memory/export` | `ai::memory::export_preview` | Read-only предпросмотр экспорта серии в `json` или `markdown` с `backup_notice` без записи файлов. Лимит 2 КиБ. |

### Слои, история и повторный рендер (MA-10)

Неизменяемые артефакты ретуши хранятся в `<output_dir>/.miko/redraw/` в виде lossless PNG: закреплённая очищенная основа `B` (`base_<id>.png`, `CleanBaseRef`) и упорядоченные принятые слои (`layer_<id>_px.png` + `layer_<id>_mask.png`, `RedrawLayerRef`) с хешами оригинала (`source_sha256`), пикселей основы, предшественников (`predecessor_ids`/`predecessor_sha256`), области `[x0, y0, x1, y1]` и параметров без приватных промптов. Все точки рендера R01 (`studio.rs`, `folder_job.rs`, `chapter_book.rs`, `compat.rs`, немые страницы с 0 реплик, `/folder_render`) используют единый композитор `redraw_store::prepare_page_canvas` (вставка готовых пикселей ровно один раз без повторной растушёвки, воспроизведение принятой основы без ONNX; одноразовые веб-картинки не связываются с папкой). Ключи RAM и дискового кэша очистки (`compute_clean_state_hash_v2`, `v9-source-sfx-ordered`) включают `source_sha256` и отпечаток исключений SFX, никогда не записывая слои в кэш очистки. В манифесте сохраняется `output_sha256`: `page_store::inspect_output_state` отличает подтверждённый незавершённый вывод (`incomplete`, восстанавливаемый без модели) от неизвестной внешней подмены (`tampered_conflict`, включая подмену при совпадающих размере и времени → HTTP 409 без молчаливой перезаписи).

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/layers/list` | `ai::layers::list` | Read-only перечень слоёв, закреплённой основы `B`, состояния (`empty` \| `valid` \| `missing_ref` \| `blocked_tail` \| `stale_source`), целостности выхода (`verified` \| `legacy_ok` \| `incomplete` \| `tampered_conflict`), истории ревизий, квот диска `.miko/redraw/` и статуса `--no-ai-layers`. Работает даже при `--no-ai-layers`. Лимит 2 КиБ. |
| `POST /ai/layers/export` | `ai::layers::export_artifact` | Read-only lossless PNG экспорт `composed`, `clean_base`, `layer_pixels` или `layer_mask` без обращения к модели и ONNX (409 при `missing_ref`/`stale_source`/`blocked_tail`). Работает даже при `--no-ai-layers`. Лимит 2 КиБ. |
| `POST /ai/layers/restore` | `ai::layers::restore_revision` | Откат страницы к исторической ревизии (`expected_revision`, `target_revision`) с созданием **новой ревизии** и воспроизведением из закреплённой основы `B` без ONNX и моделей; 409 при конфликте версий, исходника или подмены PNG. Работает даже при `--no-ai-layers`. Лимит 2 КиБ. |
| `POST /ai/layers/recover` | `ai::layers::recover_output` | Восстановление подтверждённого незавершённого вывода (`incomplete`) на диске без модели/ONNX; при `tampered_conflict` возвращает 409 без перезаписи. Работает даже при `--no-ai-layers`. Лимит 2 КиБ. |
| `POST /ai/layers/gc` | `ai::layers::gc` | Безопасная двухфазная уборка собственных бесхозных файлов `base_*.png` / `layer_*.png` в `.miko/redraw/` после повторной сверки активного манифеста, истории, `.bak` и живого снимка активных staging-ссылок под `.translation_state.lock` (`gc_redraw_artifacts_with`). Останавливается при повреждении манифеста/`.bak`, не трогает чужие файлы. Отключается флагом `--no-ai-layers` (503). Лимит 1 КиБ. |

- Все маршруты `/ai/layers/*` строго проверяют принадлежность страницы авторизованному списку `scope.pages` (403 вне области чтения). Отключение раннего слоя (`enabled=false`) блокирует зависимый хвост в `inspect_page_layers`.

### AI Redraw с ручной маской, кандидаты, Smart, Artist, SFX и отдельное увеличение (MA-11 + MA-12 + MA-15)

Отдельный режим ручной маски AI Redraw (вне текстовых рамок, работает и на немых страницах с 0 блоков) рассчитывает 1–4 локальных варианта **Fast** (`Anime-LaMa` ONNX через `with_cleaner_engine` / `admit_onnx` либо честный `CV Laplace` без ONNX), **Smart** (`smart_auto`, `smart_remove_text`, `smart_restore_bg`, `smart_continue_lines`, `smart_reconstruct_occluded`) и **Artist** (`artist` через локальный ComfyUI MA-14 `sdxl_inpaint_v1` с проверкой возможностей графа, без лишних чекбоксов согласия) на независимом буфере в памяти сеанса вкладки без записи на диск и без кэша очистки. Все три режима используют единый контракт варианта `RedrawVariantRecord`, единую маску `A`/`G`, инвариант `changed_outside_a == 0`, метрики **R03.5**, единое подтверждение **MA-05** (`apply_redraw_layer`, `apply_sfx_outcome`, `export_upscaled_page` — всего **27** действий в закрытом реестре) и lossless-хранилище **MA-10**. Проверенные профили `(art_class, method, model_profile_key)` с флагом `rejected_inferior` хранятся в `<base_dir>/.miko/redraw_profiles.json`, отдельные экспорты увеличения — в `<output_dir>/.miko/exports/` без изменения базовых координат и манифеста. Всего в сервере **168** HTTP-маршрутов (**85** под `/ai/`). В `/ai/capabilities` доступны флаги `features.redraw` и `features.smart_redraw`.

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/redraw/methods` | `ai::redraw::methods` | Возвращает доступные локальные методы Fast, Smart и Artist (под `--no-ai-smart` — без Smart, под `--no-ai-comfyui` или выключенном ComfyUI — без Artist), реального исполнителя (`anime_lama` + EP / `cv_laplace` / `smart_local` / `smart_hybrid_lama` / `artist_comfyui`), флаг `neural_censor_detector_ready` (наличие опционального `models/onnx/censor_seg_yolo11m.onnx`), фактические `graph_capabilities` закреплённого графа `sdxl_inpaint_v1`, лимиты и статус `editor_enabled` / `smart_enabled`. Лимит 1 КиБ. |
| `POST /ai/redraw/artist/vision_hint` | `ai::artist::vision_hint` | Принимает тот же формат `explicit_mask_runs` и опциональную рамку кадра `context_rect: [x0,y0,x1,y1]`, что `/ai/redraw/start`. Фаза 1 перед запуском Artist: при доступном локальном ComfyUI с `WD14Tagger|pysssss` сначала за доли секунды получает очищенные теги через WD14 (0 VRAM) строго по заданному кадру (или адаптивному кропу), иначе собирает опциональные наблюдения локального MA-07 Vision или детерминированную подсказку по кольцу рисунка без Vision; возвращает редактируемые `prompt_draft` / `negative_prompt_draft`, `art_class`, `graph_capabilities` и `gpu_held_after_hint=false` (0 записей на диск). Лимит 2 МиБ. |
| `POST /ai/redraw/benchmark` | `ai::artist::benchmark` | Сравнение `Fast`, `Smart` и `Artist` (при включённом локальном ComfyUI) по единой странице, маске `A` и масштабу с метриками R03.5 (`changed_outside_a == 0`). Сохраняет профили `(art_class, method, model_profile_key)` в `.miko/redraw_profiles.json`, помечает невыигрышные/сомнительные профили `rejected_inferior=true` и честно возвращает `no_data` / «преимущество не подтверждено». Лимит 2 МиБ. |
| `POST /ai/redraw/preview_mask` | `ai::redraw::preview_mask` | Растеризует и возвращает точную видимую маску `A` (`visible_rect`, `mask_a_nonzero`, `has_holes`, `mask_l8_sha256`, `mask_a_data_url`) до запуска генерации с нулевой записью на диск и без GPU. Пустую `A` (в т.ч. полностью стёртую ластиком) отклоняет кодом 400, превышение квот — 413, страницу вне `scope.pages` — 403, `--no-ai-layers` — 503. Лимит 512 КиБ. |
| `POST /ai/redraw/start` | `ai::redraw::start` | Запускает последовательный расчёт 1–4 вариантов Fast, Smart или Artist (`202 Accepted`, `job_id`), освобождая `DeviceLease` сразу после каждого варианта (GPU не удерживается при выборе пользователя). Поддерживает опциональную рамку кадра `context_rect: [x0,y0,x1,y1]` (ограничивает контекст WD14 и SDXL одной панелью манги, не влияя на бинарную маску `A`). Без `context_rect` Artist использует адаптивный компактный кроп `288–640 px` с апскейлом до `~1024 px` (до `3.5x`), мягкую маску `DifferentialDiffusion` (2 px градиент при `feather_px=0`), родной `denoise=1.0` для Fooocus Inpaint (`>=0.85`) и автоматическое разбиение разнесённых по странице полос (`>512×512`) на независимые кластеры (до 6 шт.) с отдельным WD14 и кропом на каждый кадр. При превышении 1536 px по стороне уменьшаются только добавочные поля. Маска и ручной кадр должны помещаться целиком. Масштаб ограничен по длинной стороне с выравниванием размеров до кратных 8. Для `artist` отклоняет неподдерживаемые флагами графа поля (`monochrome_mode`, `preserve_lines`, `preserve_screentone` → 400) и проверяет MA-14 ComfyUI. Поля `consent_comfyui_disclosure`, `adult_content_confirmed`, `region_manually_verified`, `acknowledge_speculative` принимаются для обратной совместимости и не блокируют ручной запуск. Для `bars_only` обязательна явная маска; для полос при заполнении ≥80% минимальной рамки с отношением сторон <2,4 возвращается 400 до вычислений. `explicit_mask_rect` принимает либо `explicit_mask_b64`, либо `explicit_mask_runs` (см. ниже). Отклоняет `prompt` для Fast/Smart (400), недоступный `fast_lama` (409), конфликты ревизии/исходника/подмены PNG (409), превышение лимитов (413) и `--no-ai-layers`/`--no-ai-smart`/`--no-ai-comfyui` (503). Лимит 512 КиБ. |
| `POST /ai/redraw/status` | `ai::redraw::status` | Возвращает компактный статус, метаданные вариантов, метрики R03.5, `auto_decision`, `speculative_label`, а также `auto_prompt_used` (безопасные теги WD14 при пустом ручном промпте) и `fooocus_inpaint_used` (без тяжёлых base64-картинок); при смене страницы, ревизии, версии маски, исходника или основы `B` помечает задание `stale: true` и отвергает опоздавшие варианты. Лимит 2 КиБ. |
| `POST /ai/redraw/preview` | `ai::redraw::preview` | Ленивая выдача PNG по требованию (`Cache-Control: no-store`): `thumbnail` (для полосы вариантов) и 4 вида одинакового масштаба и одинакового `compare_rect` (`original_full`, `base_full`, `variant_full`, `mask_a`), в т.ч. для элементов пакетной галереи. Лимит 2 КиБ. |
| `POST /ai/redraw/cancel` | `ai::redraw::cancel` | Отменяет активный расчёт и/или отбрасывает непринятые варианты из памяти вкладки (отзывая связанные `apply_redraw_layer` предложения MA-05) с нулевой записью на диск (X07/X12). Лимит 2 КиБ. |
| `POST /ai/redraw/candidates/scan` | `ai::smart::candidates_scan` | Read-only поиск кандидатов страницы: при наличии `models/onnx/censor_seg_yolo11m.onnx` сначала прогоняет тайловый `YOLOv11m-seg` (`source: "yolo11_censor_seg"` / `"yolo11_mosaic_seg"`, с попиксельной маской `seg_mask_b64` и кластеризацией соседних полосок), затем дополняет отделёнными OCR `free_text`/`large_sfx` и CV-детекторами (`censor_bar`/`mosaic`/`scan_defect` без дублей и с защитой от ложных срабатываний на рамках/клетке/штриховке/растре); возвращает `neural_censor_detector_ready` (в этом ответе означает успешный запуск), `neural_scan_ran`, `neural_scan_failed`, `suggested_sfx_exclusions` и 0 записей в каталог главы. Лимит 4 КиБ. |
| `POST /ai/redraw/candidates/update` | `ai::smart::candidates_update` | Правка границ, пометка защиты SFX (`protected_sfx`) или отклонение (`dismissed`) кандидата в памяти сеанса вкладки без изменения файлов и реплик. Лимит 4 КиБ. |
| `POST /ai/redraw/profiles` | `ai::smart::profiles` | Чтение (`list`), оценка R03.5 (`rate`: `better`/`equal`/`worse`) и сброс (`reset`) проверенных локальных профилей в `<base_dir>/.miko/redraw_profiles.json`. Лимит 4 КиБ. |
| `POST /ai/redraw/gallery/start` | `ai::smart::gallery_start` | Ограниченная последовательная галерея кандидатов (до 12 областей в пределах одной страницы) с ленивыми превью и остановкой при нехватке памяти (X16) или сомнительном результате (`stop_on_doubtful`) с сохранением готовых вариантов. Жёстко запрещает `folder_wide=true`, `censor_bar`, `mosaic` и `smart_reconstruct_occluded` (400, D05). Лимит 16 КиБ. |
| `POST /ai/redraw/gallery/status` | `ai::smart::gallery_status` | Компактный статус галереи (`queued`/`running`/`done`/`paused_low_memory`/`paused_doubtful`/`cancelled`/`failed`), метрики R03.5 и ленивые ссылки `job_id`/`variant_id` для индивидуального выбора. Лимит 2 КиБ. |
| `POST /ai/redraw/gallery/cancel` | `ai::smart::gallery_cancel` | Отменяет оставшиеся элементы очереди галереи с сохранением уже рассчитанных вариантов и 0 записей на диск (X12). Лимит 2 КиБ. |
| `POST /ai/sfx/preview` | `ai::sfx::preview` | Read-only предпросмотр трёх исходов SFX (`keep_japanese` с обнаружением уже вычищенного звука и диффом пересборки основы `B`, `remove` — только после выбора фона, иначе 409; `replace_russian` — фон + проверка глифов кириллицы + проверка коллизий с соседними бабблами + наклонный рендер). Лимит 16 КиБ. |
| `POST /ai/upscale/preview` | `ai::upscale::preview` | Отдельный предпросмотр детализации и увеличения по фиксированной ревизии (`lanczos` / `detail_enhance`, отключаемая локальная коррекция, перекрывающиеся тайлы, сравнение с Lanczos3, проверка квот декодированного размера до 64 МП / 16 384 px до выделения памяти, `base_coords_modified=false`, честный отчёт `upscale_backends` о наличии локального `realesrgan`, 0 записей на диск). Лимит 4 КиБ. |

#### Локальные и полные 6-фазные сценарии (MA-13 + MA-15.4, 10 маршрутов)

Запуск из чата и по кнопкам строит **один и тот же канонический план** (`WorkflowPlanSpec` + `plan_hash`) из закрытого списка типов шагов MA-05 (запрещены произвольный код, shell, SQL, URL и внешние графы ComfyUI). В MA-15.4 добавлены опции `use_artist` (использование Artist в фазе 4 при доступном локальном ComfyUI, с возвратом к локальным предложениям `fast_auto`/`smart_auto` и повторным выбором пользователя при отключении ComfyUI во время паузы `waiting_choice`) и `update_memory` (сбор кандидатов фактов серии в фазе 6 строго через `ready_for_ma05_confirm`, `auto_mutated_without_confirm=false`), тайловая обработка длинных полос (`<= 2048 px`) и буфер не более 1 страницы в памяти, 7-классовый визуальный QA в фазе 5 и версии/охват всех 6 фаз в отчёте `<output_dir>/.miko/workflow_reports/wf_<id>.json`. Состояние сохраняется в SQLite WAL `user_version=3` (`ai_workflow`, `ai_step`), шаблоны — в `<base_dir>/.miko/workflow_templates.json`.

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/workflows/presets` | `ai::workflows::presets` | Read-only (доступен и при `--no-ai-workflows`): возвращает 4 пресета (`translate_and_story`, `check_ready_chapter`, `redraw_proposals_only`, `full_processing`), закрытый список `allowed_action_kinds`, локальные шаблоны и `workflows_enabled`/`rollback_note`. |
| `POST /ai/workflows/templates` | `ai::workflows::templates` | `op`: `list` (read-only), `save` / `delete` (503 при `--no-ai-workflows`). Атомарное хранение пользовательских шаблонов в `.miko/workflow_templates.json` (до 32 шт.). |
| `POST /ai/workflows/preview` | `ai::workflows::preview` | Единый предпросмотр без записи на диск (`entry_point`: `"chat"` или `"button"`). Проверяет циклы/зависимости, закрытые типы MA-05, свободный диск, несохранённые правки, готовность локальной модели/Vision/Memory/QA и `boundary_page`. Явно возвращает `validation.unavailable_steps` + `requires_plan_adjustment` (никогда не пропускает обещанные шаги тихо), `skips`, `disk_writes`, `pause_points`, `cost_bounds` (`local_only_locked=true`, `comfyui_used=false`) и `plan_hash`. |
| `POST /ai/workflows/confirm` | `ai::workflows::confirm` | 202 Accepted (или 200 `replayed=true` при повторной доставке с тем же `operation_key` + `plan_hash`, X13; 409 при конфликте плана/хэша или сдвиге ревизий/исходников X01/X03). Запускает 6-фазный локальный координатор с однократным владением триггером «Истории» (подавляет ранний автозапуск MA-04 в фазе 3). |
| `POST /ai/workflows/list` | `ai::workflows::list` | Read-only (доступен при `--no-ai-workflows`): список сохранённых сценариев из SQLite `ai_workflow` (фильтр `current_chapter_only`, `limit`). |
| `POST /ai/workflows/status` | `ai::workflows::status` | Read-only (доступен при `--no-ai-workflows`): полная карточка сценария (7 состояний `queued`/`running`/`waiting_choice`/`partial`/`done`/`stopped`/`failed` + подфаза `stopping` «останавливается», все 6 шагов `ai_step`, предложения фазы 4, ссылки QA → маска и сводка отчёта). |
| `POST /ai/workflows/decide` | `ai::workflows::decide` | Применяет раздельные решения пользователя (`accept_ids`, `reject_ids`, `proceed`) в состоянии `waiting_choice` (без удержания GPU) и продолжает фазы 5–6. |
| `POST /ai/workflows/stop` | `ai::workflows::stop` | Безопасная остановка (X12): во время перевода переводит подфазу в `stopping` («останавливается») и штатно останавливает `folder_job`; в `waiting_choice` переводит в `stopped` без публикации непринятых дорисовок и с сохранением опубликованных страниц. |
| `POST /ai/workflows/reconcile` | `ai::workflows::reconcile` | Read/reconcile (доступен и при `--no-ai-workflows`): сверяет `ai_workflow`/`ai_step`, `ai_device`, `folder_recovery` и живые SHA-256/ревизии страниц; после аварийного перезапуска помечает прерванные шаги как `stopped` без сброса подтверждённых `done` и выявляет `drifted_steps` (`requires_new_preview`). |
| `POST /ai/workflows/resume` | `ai::workflows::resume` | 202 Accepted (503 при `--no-ai-workflows`; 409 при незавершённой сверке устройства или при дрейфе файлов без `repreview_confirmed=true`). Продолжает **только** незавершённые/затронутые шаги, не повторяя уже подтверждённые `done`. |

#### Дополнительный локальный ComfyUI (MA-14, 8 маршрутов, выключен по умолчанию)

Настройка выключена по умолчанию (`comfyui_enabled=false`). Без запущенного ComfyUI полностью работают локальные режимы Fast/Smart (MA-11/MA-12). Соединения HTTP и WS привязаны к проверенному loopback `SocketAddr` без редиректов, прокси и сетевых узлов. До передачи выполняется явный предпросмотр раскрытия; намерение сохраняется в отдельном FULL-sync журнале `.miko/miko_studio.comfyui.db` и блокирует допуск MA-01 при неопределённом исходе (`X06`) до явной сверки.

| Маршрут | Обработчик | Контракт |
|---|---|---|
| `POST /ai/comfyui/config` | `ai::comfyui::config` | Чтение (работает и при `--no-ai-comfyui`) либо обновление настроек (`enabled`, `host`, `port`, `checkpoint`, `profile_id="sdxl_inpaint_v1"`, `persist`) со строгой loopback-валидацией (запрет внешних хостов, путей, логинов, портов `< 1024`). |
| `POST /ai/comfyui/check` | `ai::comfyui::check` | Проверяет `/system_stats`, `/object_info` (обязательные 7 узлов `sdxl_inpaint_v1`, опциональные `has_differential_diffusion`, `has_clip_set_last_layer`, `has_fooocus_inpaint` + `fooocus_head_file`/`fooocus_patch_file`, `has_wd14_tagger` + `wd14_tagger_model` через V1/V3-парсер, и детекция сетевых узлов), `/models/checkpoints`, `/queue` и доказанную поддержку адресного `/interrupt` (`>= 0.3.20`), возвращая список ограничений. |
| `POST /ai/comfyui/preview` | `ai::comfyui::preview` | Read-only предпросмотр передачи (0 загрузок, 0 записей на диск): кадрирование + дополнение до кратности 8, RGBA-маска `LoadImage` (`1 − alpha`), base64-превью и явный список файлов/истории, остающихся у локального ComfyUI. |
| `POST /ai/comfyui/start` | `ai::comfyui::start` | 202 Accepted (или 200 `replayed=true` при повторной доставке `operation_key + request_digest`, X13; 409 при неразрешённом исходе MA-01/ComfyUI или дрейфе X01/X03; `consent_disclosure` опционально для совместимости). Ждёт чужую очередь `/queue` без `DeviceLease` (X04), проверяет память/калибровку под lease (выгружая только управляемые простаивающие ресурсы), отправляет `/prompt` один раз и очищает PNG от метаданных `tEXt` с `changed_outside_a == 0`. |
| `POST /ai/comfyui/status` | `ai::comfyui::status` | Текущее состояние намерения (`reserved`/`waiting_foreign_queue`/`uploading`/`submitting`/`submitted`/`running`/`downloading`/`done`/`cancelled`/`failed`/`unknown`), прогресс, метрики R03.5, `changed_outside_a` и очищенное превью. |
| `POST /ai/comfyui/cancel` | `ai::comfyui::cancel` | Адресное прерывание `POST /interrupt {"prompt_id": ...}` (или снятие своего ID из `queue_pending`) **только** при доказанной поддержке и принадлежности; на старых серверах отбрасывает результат локально и ждёт завершения без общего `/interrupt` и `/free`. |
| `POST /ai/comfyui/calibrate` | `ai::comfyui::calibrate` | Осознанная калибровка памяти (ΔVRAM, ΔRAM, Δcommit), длительности и полярности маски на малом асимметричном фрагменте `256×256` с сохранением в `.miko/comfyui_calibration.json`. |
| `POST /ai/comfyui/reconcile` | `ai::comfyui::reconcile` | Явная сверка неразрешённой операции после обрыва (X06, до или после `prompt_id`) либо рестарта (X08/X09): проверяет `/queue`, `/history/{prompt_id}` или остановку службы + свежий замер памяти и снимает запрет MA-01 без повторной отправки и без автоприменения. |

Для чата и чтения обязательны `X-Miko-Tab` и `X-Miko-Session`. Неизвестные и повторяющиеся поля JSON запрещены. Путь принимается только при открытии области. В запросе чата запрещены пути отдельными полями, модель, роли, инструменты и история. Один диалог на вкладку, одно текущее задание, до 512 ключей запроса, до трёх потоков на задание. При превышении лимита ключей или потоков ответ 429. Для неизвестного задания 404. Смена закреплённого профиля при старте, чтении или подписке даёт 409. Отмена и сброс остаются адресными. Выключенный чат возвращает 503.

Снимок содержит три ID, `seq`, `phase`, `terminal`, `text`, `error`, `budget` и `omitted`. Фазы `queued`, `loading`, `running`, `cancelling` завершаются одной из `done`, `failed`, `cancelled`. В контекст попадают только целые пары с непустым успешным ответом. Явный повтор в UI создаёт новый `request_id`. История хранится в памяти до смены сеанса или сброса, до 24 пар и 128 КиБ. Срок бездействия обновляется запросами вкладки.

**Передача маски ретуши.** Для `/ai/redraw/start` и `/ai/redraw/artist/vision_hint` клиент может указать `explicit_mask_rect: [x0,y0,x1,y1]` и массив `explicit_mask_runs: [[offset,length],…]` вместо base64. Индекс отсчитывается от нуля построчно внутри рамки. Длина задаёт число пикселей маски со значением 255. Остальные пиксели равны нулю. Допустимы от 1 до 20 000 упорядоченных отрезков положительной длины без пересечений, максимум 4 194 304 пикселя в рамке. Сервер проверяет границы до создания растра. Одновременная передача разных форматов маски отклоняется. Лимиты размера HTTP-запросов сохранены.

**Чтение сохранённых реплик.** В `choice` передают абсолютный `folder_path`, `target_lang` (`ru`, `en` или `romaji`) и объект `area`. Разрешены только следующие варианты.

| `kind` | Другие поля `area` | Охват |
|---|---|---|
| `line` | `page` и целый `block` | Одна реплика по имени файла страницы и ID блока |
| `page` | `page` | Доступные реплики указанного файла |
| `chapter` | Необязательные `through` и `exclude` | До имени файла включительно в естественном порядке, `null` означает всю главу. Из диапазона вычитается до 128 уникальных имён файлов |

`expected_end` — номер с единицы для страницы или конца диапазона до исключений. Вкладка передаёт его для защиты от вставки или удаления страницы. В ответе `scope`, `language`, `total`, `available`, `indexed`, `lines`, `missing`, `omitted` (реплики), `untranslated`, `gaps` по причинам, `partial`, `disagreements`, `windows`, `summaries` и `rebuilt`. Тексты при открытии и сверке не возвращаются. Проверки ограничены двумя одновременными чтениями по 20 секунд, 2048 изображениями, 128 МиБ на файл, 2 ГиБ суммарно, 32 МиБ манифеста, 32 768 блоками, 2 МиБ текста после выбора и 8192 фрагментами. Нет запуска OCR, перевода или сохранения при чтении.

При чтении ответ модели скрыт до полной проверки. У задания есть `snapshot_id` и `citations`. Для `done` доступны `source_pages` и `source_fragments`, фактически отобранные для вопроса. Каждая ссылка содержит номер и имя страницы, отпечаток, `revision`, `block`, `kind` (`ocr` или `translation`), `quote`, `ocr_confidence`, `processing`, `glossary_checked`, язык и ID главы и снимка. Сервер сверяет буквальное вхождение цитаты в переданный фрагмент и исходный блок. Это не гарантирует правильность вывода модели. В отсутствие подтверждения — `no_evidence`. При изменении версии — `stale` или HTTP 412, требуется перечитать. Чужой диалог даёт 409, отсутствие согласия с пропусками 422, исчерпание времени сверки 408. Новый выбор всегда выдаёт новые ID, включая возврат к прежнему источнику.

Тело запуска до 32 КиБ, остальные тела чата до 1 КиБ. Текст до 16 КиБ UTF-8, ответ до 32 КиБ. Расчёт `budget` использует шаблон и токенизатор запущенного GGUF, при недоступной операции — оценку по байтам с `estimated=true`. Запас 64 токена, ответ 256–1024 токена. Исключаются только старейшие пары, число пропущенных пар показывает `omitted`. Слишком большой отдельный запрос получает `too_long`. У потока движка предел события 64 КиБ, всего 2 МиБ, ожидание очередной порции до 90 с и весь POST до 300 с.

ID вкладки и секрет остаются в оперативной памяти. После перезагрузки вкладка устанавливает новый сеанс. Изменение выбранного профиля требует нового просмотра. Ошибки 400/413 означают неверный ввод или избыточное тело, 401 — отсутствие действующего сеанса, 403 — отказ по источнику, 409 — расхождение профиля, устаревшее подтверждение или неподтверждённое освобождение, 429 — предел сеансов, 503 — недоступность состояния.

`device.state` различает `idle`, `queued`, `running`, `done`, `failed`, `http`, `oom`, `unknown` и `stopped`. При неопределённом исходе новые вычисления закрыты и после перезапуска. Сверка может завершить только собственный управляемый llama.cpp. Для остальных процессов требуется подтверждение окончания, для Ollama — остановка службы владельцем и два отказа в подключении к фиксированному адресу. Затем повторно проверяются устройство и свободная память. Закрытие панели не отменяет запрет. После подтверждённого OOM выберите меньшую модель или контекст и отдельно запустите задачу.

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
| `POST` | `/folder_control` | `folder_job::folder_control` | Управление на лету: `action` = `"pause"` \| `"resume"` \| `"stop"` \| `"abort_request"` \| `"skip_stage"` \| `"pause_after_batch"` \| `"toggle_cloud_only"` \| `"switch_model"` (с опциональными `run_id` и `enabled`) |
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
- `/resources` и `/folder_recovery` защищены проверками локальных заголовков. В `/resources` доступны `ts` (Unix), `gpu` (total_mib, free_mib, temp_c, watts, load_pct, ram_used_mib, ram_total_mib, commit_free_mib, commit_total_mib), `pressure, reserve_mib, active_reserve_mib, operation, queue, stage, model, action, logging`. Недоступные показания равны `null`. Сервер пишет `logs/gpu.jsonl` и один архив `gpu.previous.jsonl` по 25 МиБ. Поле `error` отражает распознанные признаки ошибок памяти или CUDA в последних сообщениях главы. Дисковая копия исключает поля model, operation, action, UUID видеокарты, тексты запросов и ключи.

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

Сервер и отдельные вычислительные режимы CLI на Windows используют общее системное событие. Проверка подготовленной установки ONNX наследует дескриптор родителя. При запуске `--verify-onnx`, `--verify-onnx-cpu`, `--verify-onnx-cuda`, `--ocr` или `--clean` действует также сохранённый запрет данного профиля. Сторонние процессы не подчиняются блокировке. В студии допускается до 32 ожидающих вычислений, асинхронное ожидание ограничено 900 секундами. Для Ollama повторно проверяется `/api/ps`. Другая резидентная модель даёт ограниченное ожидание вне очереди. Занятость других клиентов той же моделью по этому ответу определить нельзя.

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
| `--no-auto-setup` | `false` | Пропустить фоновый запуск Ollama и автоматическую установку шрифтов при старте сервера. Для изолированной проверки указать отдельный `--base-dir` и `--no-browser`. |
| `--no-ai-chat` | `false` | Отключить приём чата на сервере. Доступны проверка профиля, сверка устройства и обычный перевод. Сеансовую переписку студия на диск не пишет. |
| `--no-ai-reading` | `false` | Отключить чтение главы при сохранении свободного локального чата. При `--no-ai-chat` обе возможности отключены. |
| `--no-ai-actions` | `false` | Отключить подтверждаемые и изменяющие действия `/ai/actions/{propose,confirm}` (режим только чтения: `actions/read`, чат, чтение и «История» сохраняются). |
| `--no-ai-editorial` | `false` | Отключить редакторские предложения `/ai/editorial/*` и действия `apply_variant`/`batch_replace`/`apply_proofread`/`glossary_change` (503) при сохранении чата, чтения, «Истории» и управления главой MA-05. |
| `--no-ai-vision` | `false` | Отключить Vision `/ai/vision/*` (503, очистка вложений, `features.vision=false`) при полном сохранении текстового чата, чтения, «Истории», действий и редакторских предложений. |
| `--no-ai-qa` | `false` | Отключить отчёт о качестве Мико `/ai/qa/*` (503, `features.qa=false`) с откатом к штатным `/chapter_qa_check` и `/folder_report` при сохранении остальных функций Мико. |
| `--no-ai-memory` | `false` | Отключить память произведения `/ai/memory/*` и действия `memory_*` (503, `features.memory=false`) без удаления сохранённых таблиц SQLite и без влияния на перевод, чат, чтение, «Историю», Vision и QA. |
| `--no-ai-layers` | `false` | Отключить редактор и уборку слоёв (`features.layers_editor=false`, `/ai/layers/gc` и `/ai/redraw/*` → 503), сохраняя чтение (`/ai/layers/list`), экспорт (`/ai/layers/export`), восстановление незавершённого вывода (`/ai/layers/recover`) и откат (`/ai/layers/restore`, `/save_edited_page`). |
| `--no-ai-smart` | `false` | Отключить режимы Smart, поиск кандидатов, пакетную галерею, локализацию SFX и отдельное увеличение (`features.smart_redraw=false`, маршруты MA-12 → 503), возвращая ручной выбор **Fast (MA-11)** и полностью сохраняя чтение/откат слоёв MA-10. |
| `--no-ai-workflows` | `false` | Отключить создание, предпросмотр, подтверждение и продолжение локальных сценариев (`features.workflows=false`, `/ai/workflows/{preview,confirm,decide,resume}` и запись шаблонов → 503), сохраняя просмотр списка, статус, сверку (`reconcile`) и полный доступ к готовым страницам и функциям MA-01–MA-12. |
| `--no-ai-comfyui` | `false` | Отключить дополнительный адаптер ComfyUI (`features.comfyui_adapter=false`, `/ai/comfyui/{check,preview,start,calibrate}` и запись настроек → 503), сохраняя чтение настроек, сверку (`reconcile`), все принятые слои MA-10 и локальные режимы Fast/Smart (MA-11/MA-12). |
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
  - `GET /resources` возвращает `loads` со счётчиками запусков и коррекций за сеанс, последним PID, длительностью загрузки, фактическим остатком, целью, количеством слоёв в ОЗУ и флагом отклонения автоподбора. `active_reserve_mib` относится только к действующему автоматическому `--fit`. Если после запуска доступно меньше 1 ГиБ VRAM, студия откладывает повторный запуск этой модели на минуту. При свободной ОЗУ ниже 1536 МиБ запуск блокируется. Перед управляемой загрузкой GGUF тяжелее 8 ГиБ нужны совпадение устройства CUDA и NVML, свежие данные о VRAM и ОЗУ и запас системного commit от 1536 МиБ. При кратковременном дефиците ОЗУ после загрузки выполняется повторный замер до трёх секунд без отправки текста.
  - Если после запуска остаётся меньше 1024 МиБ VRAM, при следующей загрузке той же модели с тем же резервом автоматический профиль MoE отключает GPU-кэш экспертов. Ручная настройка слоёв и выбранный резерв остаются прежними.
  - Для управляемой Gemma 4 31B Q6_K с проектором и контекстом до 8192 проверен режим `--load-mode none`. Он выбирается до запуска при подтверждённом устройстве с 15 360–16 384 МиБ VRAM, свободных от 14 000 МиБ VRAM, не более 32 768 МиБ физической ОЗУ и не менее 20 480 МиБ свободной ОЗУ и доступного commit. Явное значение `LLAMA_ARG_LOAD_MODE` имеет приоритет для этого профиля. Выбор GGUF, контекст и настройки пользователя сохраняются.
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
  - `auto_save_web_pages`, `auto_export_chapter_book`, `auto_story_after_translation` (по умолчанию `false`), `auto_story_types` (список T01–T09, по умолчанию `annotation`, `synopsis`, `retelling`), `web_save_dir`, `use_image_context`, `ui_settings` (JSON-объект), `glossary` (список `GlossaryEntry`). Автогенерация запускается только после `completed`, ключуется финальным снимком, языком, профилем и типом, а при ошибке истории статус перевода не меняется. Аннотация без безопасной границы пропускается.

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
7. `ai_operation (id PK, kind, state, pid, started, updated)` хранит только случайный технический ID, вид ресурса (`load`, `gguf`, `ollama`, `onnx`, `verify`), состояние, PID и время Unix. Для внешней службы PID равен 0. Текст и хеш текста, секреты и параметры диалога здесь не сохраняются.
8. `ai_device (slot PK, operation_id UNIQUE FK)` допускает только слот 1. Начало операции и захват слота фиксируются одной транзакцией на выделенном соединении WAL с `synchronous=FULL` до запуска. Кэш остаётся в режиме NORMAL. Сбой квитанции или `unknown` сохраняет запрет.
9. `ai_series (id PK, title, notes, created_at, updated_at)` — изолированные серии памяти произведения (без автослияния по имени или папке).
10. `ai_series_chapter (id PK, series_id FK, order_index, title, folder_path, target_lang, snapshot_version, source_rev_digest, status, updated_at)` — явные привязки глав к серии с редактируемым порядком и перепривязкой после перемещения.
11. `ai_fact (id PK, series_id FK, chapter_binding_id FK, kind, entity_key, subject, value, target_lang, origin, confirmed, confidence, status, manual_note, version, created_at, updated_at)` — факты 8 типов (`name`, `alias`, `speech`, `address`, `term`, `relation`, `event`, `open_thread`) с запретом `novelization`/`guess` на уровне CHECK.
12. `ai_fact_source (id PK, fact_id FK, chapter_binding_id FK, chapter_order, page_name, page_index, page_revision, source_fingerprint, block_id, quote, evidence_type, snapshot_version, stale)` — проверяемые ссылки R07 и 6 индексов `idx_ai_*` для безспойлерного поиска (`user_version=2`).
13. `ai_workflow (id PK, operation_key UNIQUE, schema_version, preset, title, entry_point, owner_tab, folder_path, target_lang, scope_json, plan_json, plan_hash, options_json, state, subphase, uncertain_reason, folder_run_id, report_json, created_at, updated_at)` — долговременное состояние локальных сценариев MA-13 (7 состояний + X13 идемпотентность по `operation_key` + `plan_hash`, 2 индекса `idx_ai_workflow_*`).
14. `ai_step (id PK, workflow_id FK, step_key, phase, action_kind, depends_on_json, enabled, params_json, input_version_hash, state, child_operation_id, checkpoint_json, result_json, error_text, started_at, updated_at, UNIQUE(workflow_id, step_key))` — шаги 6 фаз сценария, контрольные точки выбора и хэши входных версий (`idx_ai_step_workflow_phase`, `user_version=3`).
15. Отдельный FULL-sync журнал `.miko/miko_studio.comfyui.db` (`comfy_intent`) — устойчивое хранение намерения, `operation_key` (X13), `endpoint`, этапа обмена и `prompt_id` для MA-14 без изменения схемы v3 `miko_studio.db`; незавершённые этапы (`submitting`/`submitted`/`running`/`downloading`/`unknown`) блокируют `DeviceLease::check_ready()` и `/ai/capabilities` до явной сверки.

### Схема и возврат на копию

Даже `--self-check` сначала сверяет существующую SQLite в режиме чтения с учётом WAL. Неизвестная версия, некорректная структура, нарушение целостности или связи занятости блокируют открытие для записи. Новая база получает `user_version=3`. При переходе `0→3`, `1→3` или `2→3` под `BEGIN IMMEDIATE` создаётся `.miko/pre-ai-v0-<id>/` (`pre-ai-v1-<id>/`, `pre-ai-v2-<id>/`) с автономной копией SQLite, `inventory.json` и при наличии манифестом базового каталога и его `.bak`. В схеме 0 нет внешних файлов Мико. Содержимое пользовательских глав не переносится по путям из зеркала страниц. Перед изменением оригинала миграция проверяется на пробной копии, затем транзакция проверяется повторным открытием.

При ошибке остановите писателей и сохраните оба комплекта, включая имеющийся WAL. В отдельной папке восстановите проверенный `miko_studio.db` из резервного комплекта в `.miko/`, а перечисленные в описи манифесты в корень копии. Сверьте SHA-256 манифестов, словарь и слот восстановления. Не соединяйте старую БД с чужим WAL. Проверка новой сборкой повторит переход на копии. Для прежнего бинарника оставьте отдельную копию версии 0, в ней не будет более поздних правок.
