# RECENT_CHANGES.md — Хронология последних изменений (для ИИ-агентов)

> Этот файл помогает любому новому ИИ-агенту за 10 секунд понять, что менялось в проекте последним, какие инварианты добавлены и какое количество тестов должно проходить.
>
> **Правило обновления для ИИ-агентов:** после каждого завершённого изменения добавляйте новую запись **в самый верх** списка (под заголовком `## Последние изменения`) по шаблону:
> `### YYYY-MM-DD · <commit|uncommitted> — <Краткий заголовок>`
> - Что изменено и зачем (конкретные файлы/крейты)
> - Проверка (`cargo clippy`, `cargo test` N/N)

---

## Последние изменения

### 2026-12-16 · v7.4.0 — Быстрый словарь фраз/SFX, офлайн-база фамилий/мест `JMnedict` (131K), автоподхват `glossary.json` и выбор модели в шапке

- **Быстрый словарь шаблонов и SFX (`miko-translator/src/fast_dict.rs`, `assets/fast_dict.json`):** встроен двуязычный (EN/RU) словарь ~1 650+ фраз и звуковых эффектов (127 групп коротких однозначных реплик + 70 ключевых двуязычных SFX + 1 188 отфильтрованных SFX из `nanoskript/jp-onomatopoeia` / *The JADED Network*). Мгновенно переводит короткие реплики (`えっ！？`, `待って！`, `ちかっ`, `ドキドキ`…) с сохранением пунктуации без обращения к LLM (приоритет всегда у пользовательского глоссария; отключаемо через `fast_dict_enabled` в `AppConfig` и настройках UI).
- **Офлайн-база японских фамилий, имён и топонимов `JMnedict` (`miko-translator/src/jmnedict.rs`, `assets/jmnedict_names.tsv.gz`, ~893 КБ gzip):** объединены частотные первичные чтения из `shuheilocale/japanese-personal-name-dataset` (MIT) + `EDRDG JMnedict 3.6.2` (131 022 записи: 78 962 фамилии, 48 856 мест/станций, 3 716 популярных имён). Контекстный экстрактор (`extract_name_locks`) автоматически подкладывает точные чтения (`堀田 → Hotta`, `小村 → Komura`, `秋葉原 → Akihabara`) в `ChapterAnalysis.name_lock` и пакетный перевод с пометкой `auto-lock:jmnedict; romaji=...` (строго локально, отсекается в `cloud_prompts`; управляемо через `jmnedict_enabled`).
- **Автоподхват глоссария папки и импорт словарей сообщества (`miko-translator/src/lib.rs`, `miko-server/src/{translation,folder_job,lib}.rs`, `web_studio.html`):** добавлен универсальный парсер `parse_glossary_file_content` (JSON-объекты DeepManga / manga-translator-ui, простые JSON-карты, JSON-массивы, CSV с кавычками и заголовками, TSV, Sakura `.txt`). При переводе и в `GET /glossary` студия автоматически подхватывает `glossary.json` / `.csv` / `.tsv` / `.txt` из папки главы и родительской папки серии (с проверками `AllowedRoots` и лимитом 2 МБ). Починен и расширен серверный импорт `POST /glossary` (`import_text`, `import_filename`, `import_scope`, `imported_count`).
- **Выбор модели прямо на главном экране (`web_studio.html`):** блок `#topbar-ai-wrap` объединён в двухсекционный элемент — слева кнопка режима (`Облако / Гибрид / На ПК`), справа выпадающий список `#topbar-sel-model` с группировкой и мгновенным сохранением через `POST /settings` (+ `switch_model` при активной задаче).
- **Проверка:** `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (189/189, 4 opt-in), `node crates/miko-server/tests/reliability-ui.cjs`, релизная сборка `target/release/miko-studio-rs.exe` и живой контрольный прогон на `Qwen 4 Q6_K`.

### 2026-12-15 · 78713ab — Завершение Задачи 10.1: 4-модельный стенд на RTX 5070 Ti и 20× ускорение `Qwen 4` (`recommended_n_cpu_moe`)

- **Настройка MoE-оффлоада для 40-слойной `Qwen 4` (`crates/miko-translator/src/local_models.rs`):** на живом замере `Qwen4-35B-A3B-ja-clean-Uncensored-Heretic.i1-IQ4_XS.gguf + mmproj` (под `llama.cpp 1.1.1-dev b13335 CUDA 13.5`) выявлено, что прежний автоподбор `--n-cpu-moe 12 (+1)` переполнял 16 ГБ VRAM (`15 957 МиБ`, WDDM-перелив → `5,00 tok/s`, `335 с`). Добавлена отдельная шкала для 40-слойной `ModelFamily::Qwen4` (`20 / 24 / 28`), снизившая VRAM до `14,5–15,4 ГБ` и ускорившая `Qwen 4` до **87,11 tok/s** (до **102,8 tok/s** на одиночном тесте) и **50,4 с** за полные 5 страниц с визуальной вычиткой (`5/5` маркеров, `0` отказов).
- **Сравнение 4 моделей (`docs/BENCHMARKS.md`, `docs/NEXT_STEPS.md`):** зафиксированы полные замеры для `Qwen 4 ja-clean` (`50,4 с`, `87,11 tok/s`, `5/5`), `Gemma 4 26B HauhauCS Balanced` (`112,8 с`, `48,42 tok/s`, `4/5`), `Gemma 4 26B Heretic-Stable Q8_0` (`121,4 с`, `29,17 tok/s`, `5/5`) и `Gemma 4 31B ARA Q6_K` (`289,9 с`, `3,17 tok/s`, `5/5`).
- **Проверка:** `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (183/183, 4 opt-in), `node crates/miko-server/tests/reliability-ui.cjs` и пересборка `target/release/miko-studio-rs.exe`.

### 2026-12-15 · 1183af4 — Этап 10: стенд сравнения моделей (`10.1`), живые проверки (`10.2`), фикс CI-упаковки и зелёный GitHub Actions (`#49574329667`)

- **Фикс CI (`tools/package_release.ps1`, Задача `10.2` #5):** по логам `gh run view 49541838549 --log-failed` выявлена причина всех падений `.github/workflows/windows.yml` на `windows-2022` — `tar.exe -a -cf` падал на кириллическом `ПРОЧТИ_МЕНЯ.txt` в локали `CP1252`. Упаковка и распаковка переведены на `.NET [System.IO.Compression.ZipFile]` с явным `UTF-8`. После пуша `1183af4` облачный прогон `Windows checks` (`#49574329667`) впервые завершился **полностью зелёным (`success`, 8м 10с)**, включая сборку, 183 теста Rust, UI-тесты, `chapter_bench -- 25` и распаковку/самопроверку `MikoStudio-Portable-Lite-win64.zip`.
- **Стенд сравнения моделей (`tools/benchmark_local_models.ps1`, `docs/BENCHMARKS.md`, Задача `10.1`):** создан изолированный 5-страничный синтетический бенчмарк для любых GGUF в `models/gguf/`. Проведены полные живые прогоны с `mmproj` на обеих установленных моделях: `gemma-4-26B-A4B-Heretic-Stable.Q8_0.gguf` (`121.4 с`, `29.17 tok/s`, `15747 МиБ VRAM`, `5/5` смысловых маркеров, `0` отказов) и `gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf` (`289.9 с`, `3.17 tok/s`, `15624 МиБ VRAM`, `5/5` маркеров, `0` отказов).
- **Живые эксплуатационные проверки (`docs/BENCHMARKS.md`, Задача `10.2` #1–4):** на изолированном `miko-studio-rs.exe` + реальный ONNX CUDA + `llama.cpp + mmproj` подтверждены пауза после пачки (`3/6`) + ручная правка + `HTTP 409` + продолжение с новым размером пачки (`6/6`, правка сохранена), живой `VLM OCR` (прочёл `C学Ⅱ年` с картинки и перевёл как `2nd year, middle school`), бинарный `/translate/jobs` (`202 → 200 → 204`), защита старой папки без манифеста (`unverified=true`, неизменный `SHA-256`) и переключение `26B-A4B ↔ 31B` с чистым освобождением VRAM (`15849 → 2125 МиБ`).
- **Проверка:** `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (183/183, 4 opt-in), `node crates/miko-server/tests/reliability-ui.cjs` и `package_release.ps1 -Mode Lite -SkipBuild`. Остатки Этапа 10 (скачивание новых 22–36 ГБ кандидатов, пуш CI, проверка в живом Chrome и Ollama) зафиксированы в `docs/NEXT_STEPS.md`.

### 2026-12-15 · 1183af4 — Этап 9: каталог `Qwen 4 Uncensored` и мягких `Gemma 4 26B-A4B`, авто-`mmproj` и проверка `MTP` на GPU

- **Задача 9.1 (`miko-translator/src/{local_models,lib,llamacpp}.rs`, `miko-server/src/llm_hub.rs`, `web_studio.html`):** исправлена опечатка в `hf_filename` для `gemma4-26b-a4b-heretic:Q8_0` (`.Q8_0.gguf`); добавлен учёт SSD-таблицы `per_layer_token_embd` (~11.5 ГБ) для `Qwen 4` в `llama.cpp` (`effective_resident_bytes_llamacpp`, `assess_hardware_fit_for_model`, `recommended_n_cpu_moe`) при сохранении предупреждения ~37 ГБ для Ollama; отфильтрованы служебные `.imatrix.gguf` / `LoRA` (`is_auxiliary_non_model`); добавлены 4 утверждённые карточки (`Gemma 4 26B-A4B HauhauCS Balanced Q6_K_P`, `Heretic ARA v2 i1-Q6_K`, `Qwen4-35B-A3B ja-clean Heretic i1-IQ4_XS` и `Qwen4-35B-A3B Heretic v3 UD-Q4_K_XL`) и флаг `ollama_only` (чтобы HF-карточки VLM не блокировали выбор `llama.cpp`).
- **Задача 9.2 (`miko-translator/src/llamacpp.rs`, `miko-server/src/{bootstrap,llm_hub}.rs`, `web_studio.html`):** `projector_for` переведён на строгий классификатор `VisionSubfamily` (`Gemma4_31B`, `Gemma4_26BA4B` включая `HauhauCS`/`ARA v2`/`MeroMero`, `Qwen4_35BA3B`) с ранжированием по варианту и кванту без перекрёстного подбора; в `/hf/inspect` добавлен автопоиск `mmproj` в парном статическом репозитории `mradermacher/*-GGUF` и поля `recommended_mmproj` / `recommended_mtp`; добавлена атомарная докачка доп. модулей `download_single_auxiliary_gguf` (с SHA-256 и `validate_gguf`, без отката основной модели при сбое доп. модуля) и включённая по умолчанию галочка `mmproj` в каталоге и HF-инспекторе.
- **Задача 9.3 (`miko-translator/src/llamacpp.rs`, `docs/BENCHMARKS.md`, `web_studio.html`):** проведён реальный замер `mtp-gemma-4-26B-A4B-it.gguf` (`--spec-type draft-mtp`) на RTX 5070 Ti (`llama-server 1.1.0-dev build 12858`, `gemma-4-26B-A4B-Heretic-Stable.Q8_0.gguf`): при CPU-оффлоаде MoE (`--n-cpu-moe 20/21`) `draft-mtp` замедлил генерацию на **24.3–28.9%** (`26.49 → 20.06 tok/s` в тексте и `25.92 → 18.44 tok/s` с `mmproj`, `+417 МиБ` VRAM). Реализована полная поддержка `mtp_drafter_for` + `LlamaCppStatus.mtp_active` + авто-откат без `-md` при ошибке старта, но авто-включение ограничено режимом без CPU-оффлоада MoE (`eff_moe == 0`), а галочка `MTP` в UI снята по умолчанию с пояснением.
- **Проверка:** добавлены тесты в `local_models.rs`, `llamacpp.rs`, `llm_hub.rs` и `reliability-ui.cjs`. Прошли `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (183/183, 4 opt-in), `node crates/miko-server/tests/reliability-ui.cjs`, release-сборка и изолированный `--self-check`. Следующий шаг в `docs/NEXT_STEPS.md` — задача `10.1` (Этап 10).

### 2026-12-15 · 1183af4 — Этап 8: школьные шифры (`C学`/`K校`/`D学`), детектор «Вопрос → Ответ» и «Паспорт героев главы»

- **Задача 8.1 (`miko-ocr/src/{filter,lib}.rs`, `miko-translator/assets/canon_en_adult.json`, `miko-translator/src/{canon,qa_lint,prompts,proofread}.rs`):** подтверждено отсутствие `Ⅰ/Ⅱ/Ⅲ` в `nar_vocabulary_6817.json`; добавлена `normalize_school_roman_numerals` перед ранним выходом в `sanitize_nar_stutter` (без влияния на английские вывески); в `canon_en_adult.json` (`2026.12.15-1`) добавлены 4 записи `category: "grammar"` (`school_cipher_chuugaku/koukou/daigaku/shougaku`, не помечаемые как NSFW); в `qa_lint.rs` включены `forbid_en` + `auto_fix` для `Grammar` с защитой от смешанных строк `C学 + 高校`; в `prompts.rs` (`v7.3-dialogue-5`) и `proofread.rs` добавлены сверка возраста/школы (`同い年`) и пометка подозрительных рамок с шифрами/римскими цифрами для проверки по картинке (`mmproj`).
- **Задача 8.2 (`miko-translator/src/{prompts,lib}.rs`):** добавлен детектор диалоговых связок `detect_direct_address_qa_hints` (секция `DIALOGUE CONTINUITY HINTS:` для перевода и вычитки) с защитой от сцен с 3 собеседниками.
- **Задача 8.3 (`miko-translator/src/{names,chapter,qa_lint,lib}.rs`):** добавлен локальный «Паспорт героев главы» (`extract_chapter_character_profiles`, поле `ChapterAnalysis.character_profiles` с `#[serde(default)]`): карточки `Имя(возраст)`, самопредставления `ボクは…` и частые обращения с суффиксами (`≥ 2` раз) со строгим стоп-листом и пометкой `auto-lock:chapter-intro` (отсекаются в `cloud_prompts` без утечки в облако).
- **Проверка:** добавлены 6 новых тестов (включая сквозной тест приватности и автоисправления в `crates/miko-server/tests/privacy.rs`). Прошли `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (181/181, 4 opt-in), 3 ONNX-теста `onnx_`, `node crates/miko-server/tests/reliability-ui.cjs` и изолированный release `--self-check`. Следующий шаг в `docs/NEXT_STEPS.md` — задача `9.1` (Этап 9).

### 2026-12-15 · 70095b5 — Умный парсер ответов вычитки (`proofread.rs`)

- В `crates/miko-translator/src/proofread.rs` улучшен разбор JSON-ответов локальной вычитки (`extract_json_object`, `apply_edits`): теперь аккуратно снимаются `<think>`-блоки, обёртки ```` ```json ````, короткий текст вокруг скобок и обёртки вида `{"edits": {...}}` / `{"0": {"text": "..."}}`; значения `null` и повторённые моделью `read-only` ID на смешанных страницах безопасно игнорируются без отбрасывания валидных правок для редактируемых строк. При реальном сбое формата пишется краткое диагностическое предупреждение в лог (`tracing::warn!`), а все защитные фильтры и запрет на изменение `read-only` строк сохранены.
- Добавлен юнит-тест `tolerant_parser_handles_fences_wrappers_nulls_and_readonly_echoes`. Прошли `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (175/175, 4 opt-in), `node crates/miko-server/tests/reliability-ui.cjs` и сборка release + `--self-check`.

### 2026-12-15 · v7.3.0 — Релиз v7.3.0 (портативные архивы Lite + Full CUDA + Chrome Extension)

- Версия workspace, сервера (`APP_VERSION_RS`), `web_studio.html`, расширения `extension/manifest.json` и документации поднята с `7.2.0` до `7.3.0`. Обновлён `README.md` (поддержка `mmproj` для `Gemma 4 26B-A4B`, актуальный каталог с `Qwen4-35B-A3B`, 174 теста).
- Собраны и проверены по `SHA-256` (+ `--self-check` и `--verify-onnx-cuda` на 6 моделях ONNX) портативные архивы `MikoStudio-Portable-Lite-win64.zip`, `MikoStudio-Portable-Full-CUDA-win64.zip` и `MikoStudio-Chrome-Extension-v7.3.0.zip`.

### 2026-12-15 · 52aa016 — Защита имён/местоимений/кана-слов, OCR-сверка по картинке и авто-вычитка при локальном фоллбэке

- В `crates/miko-translator/src/prompts.rs` (`DEFAULT_SYSTEM_STYLE_PROMPT`, версия ключа кэша `v7.2-dialogue-4`) добавлены явные правила: не выбрасывать имена и родственные связи из оригинала, различать обращения во 2-м лице (`あんちゃん` → `you`) и самопредставления (`ハナよ` → `I'm Hana`), а также не превращать короткие кана-слова (`ちか` = `too close`) в выдуманные имена.
- В `crates/miko-translator/src/proofread.rs` усилена инструкция вычитки: добавлена проверка потерянных имён, путаницы 2-го/3-го лица и самопредставлений, а при прикреплённой странице (`mmproj`) разрешено исправлять очевидные опечатки OCR в цифрах, классах и символах по реальному тексту на картинке.
- В `crates/miko-server/src/{folder_job,studio}.rs` исправлено включение локальной вычитки после фоллбэка с облака на `llamacpp::` / `ollama::`: если исходная модель была облачной, но перевод фактически выполнила локальная модель в режиме «Максимум», вычитка с `mmproj` теперь запускается автоматически (без потери префикса `ollama::` при прямом локальном запуске).
- Прошли `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (174/174, 4 opt-in), `node crates/miko-server/tests/reliability-ui.cjs`, сборка release + `--self-check` и живая проверка 1–2 страниц манги с `mmproj`.

### 2026-12-15 · 19dfc88 — Поддержка родного `mmproj` для Gemma 4 26B-A4B и точность регистра/вежливости в промптах

- В `crates/miko-translator/src/llamacpp.rs` расширен подбор проектора зрения (`projector_for` / `projector_candidates`): теперь поддерживаются и модели `gemma-4-26b-a4b-*` (с родными `gemma-4-26B-A4B-Heretic-Stable.mmproj-{q8_0,bf16,f16}.gguf` и `mmproj-gemma-4-26B-A4B-it-{Q8_0,BF16,F16}.gguf`) без перекрёстного подбора чужого `mmproj` (31B или безымянных `mmproj-model-*.gguf`). Добавлен запас видеопамяти `+1` слой CPU-оффлоада (`effective_n_cpu_moe_for_launch`) при активном `mmproj` на MoE-моделях, повторный запуск с `+2` слоями при нехватке VRAM и переиспользование уже поднятого vision-сервера для последующих текстовых пачек без лишних перезапусков.
- В `crates/miko-translator/src/client.rs` выделена ошибка `TranslatorError::VisionUnavailable`, а в `crates/miko-server/src/folder_job.rs` переход вычитки на текстовый режим (`visual = false`) срабатывает только при недоступности vision/HTTP-сбое (`VisionUnavailable | ApiStatus`), а не из-за разового невалидного JSON-ответа на отдельной странице. Обновлены подсказка в `web_studio.html` и описание в `PROJECT_CONTEXT.md`.
- В `crates/miko-translator/src/{prompts,proofread}.rs` обновлены базовые правила перевода и вычитки (`DEFAULT_SYSTEM_STYLE_PROMPT`, версия ключа кэша `v7.2-dialogue-3`): убрано требование сокращать текст («punchy and concise»), добавлены явные правила сохранять уровень вежливости/регистра, саркастические контрасты (вежливое обращение + одиночное грубое слово) и переводить идиомы по смыслу без выдуманного сленга.
- Установлен и проверен по SHA-256 файл `models/gguf/gemma-4-26B-A4B-Heretic-Stable.mmproj-q8_0.gguf`. Прошли `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (174/174, 4 opt-in), `node crates/miko-server/tests/reliability-ui.cjs`, сборка release + `--self-check` и живой тест `miko-studio-rs.exe` со страницей манги и `mmproj` на RTX 5070 Ti (`--n-cpu-moe 21`).

### 2026-12-15 · uncommitted — Удаление старых Qwen и добавление `qwen4:35b-a3b` в каталог

- В `miko-translator/src/{local_models,client}.rs`, `web_studio.html`, `extension/content.js` и `config.example.json` удалены устаревшие записи Qwen2/Qwen3/Qwen3-VL из каталога и автовыбора (`auto_translation_candidate`), а в каталог локальных моделей добавлена `qwen4:35b-a3b` (~37 ГБ, Ollama Library, MoE/VLM, предупреждение о памяти и требовании Ollama ≥ `0.40.21`).
- В `miko-server/src/llm_hub.rs` добавлена проверка версии Ollama (`supports_qwen4` ≥ `0.40.21`) перед скачиванием и импортом Qwen4, а также проверка финального `status == "success"` в потоке `/api/pull`. В `web_studio.html` при выборе локального режима больше не подставляется удалённая модель из `localStorage`, а ошибки загрузки в каталоге подсвечиваются красным.
- Прошли `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (173/173, 4 opt-in), `node crates/miko-server/tests/reliability-ui.cjs` (9 групп проверок, включая каталог Qwen4 и защиту от старых записей `localStorage`) и сборка release + `--self-check`.

### 2026-12-15 · uncommitted — Восстановление монитора перевода папки

- В `web_studio.html` вкладка без монитора проверяет активное задание при возврате, восстановлении сети и каждые 10 секунд, пока видима. При потере ответа на запуск проверяет статус без повторной отправки задания. Для той же папки и языка восстанавливает счётчик, управление и список страниц с сохранением правок. Во время долгого локального запроса поясняет, когда обновятся счётчики.
- В `crates/miko-server/tests/reliability-ui.cjs` прошли 8 групп проверок, включая потерю ответа, поздние события и смену главы или языка. В Ego Lite проверены два сценария отключения монитора на работающей главе. При возврате фокуса и по таймеру восстановились 25/128, выбор страницы и кнопка паузы. Сервер продолжал перевод. Изменения затрагивают только веб-интерфейс, его тесты и документацию.

Этапы 2–7 объединены в коммите `Complete translator audit stages 2-7`. Его хеш можно получить командой `git log -1 --format=%H --fixed-strings --grep="Complete translator audit stages 2-7"`.

### 2026-12-15 · Этап 7. Длинные главы, сохранение и проверки Windows

- `miko-cleaner/src/{disk_cache,engine}.rs` ограничивают память кэша 128 МиБ и передают общий RGB-буфер через `Arc`. В тесте 48 крупных страниц пик RAM процесса снизился с 588 до 157 МиБ. В `miko-core/src/storage.rs`, `miko-server/src/lib.rs` и `miko-translator/src/client.rs` введена версия проверки SQLite. На базе из 100 000 строк повторный запуск после очистки занял 2 мс против 103 мс.
- `miko-server/src/{page_store,folder_job}.rs` готовят временные файлы вне блокировки, проверяют каждую ревизию и публикуют до восьми страниц за одно сохранение манифеста. Сохранены контрольные точки и восстановление после сбоя. Вынесены `batch_plan.rs`, `folder_index.rs` и `job_progress.rs`.
- В `miko-core/src/models.rs`, `client.rs` и `web_studio.html` появились номера снимков, сведения о записанных страницах и состояния локального запроса. Студия загружает блоки выбранной страницы и использует резервный опрос при потере SSE. Устранена возможная коллизия временных каталогов в `tests/privacy.rs` и `updates.rs`. Пять повторов параллельных тестов приватности прошли.
- В `examples/chapter_bench.rs`, `tools/benchmark_chapters.ps1`, `tools/prepare_ci_fonts.ps1` и `.github/workflows/windows.yml` добавлены тестовые главы, проверка шрифтов по SHA-256 и сценарий Windows CI. [Замеры](BENCHMARKS.md) включают первый проход, продолжение, нагрузку на память, ввод-вывод и отдельную проверку CUDA. На 300 страницах с имитацией OCR и перевода первый проход занял 38,4 с против 51,7 с. При продолжении сохранились 12 правок, повторно обработано 12 страниц.
- Локально прошли 169 обычных тестов Rust, три отдельных ONNX, строгий Clippy и `reliability-ui.cjs`. Проверены ответы SSE и API, конфликты, отказ записи изображения, задержка локального ответа и поздняя загрузка блоков. Пересобран release, встроенный HTML совпадает с файлом, распакованный Lite прошёл `--self-check`. GitHub Actions, полный перевод реальной GGUF и браузерный прогон не запускались. Дальнейшие проверки описаны в [плане](NEXT_STEPS.md).

### 2026-12-15 · Этап 6. Проверка моделей, очередь и обновления

- В `miko-server/src/{verification,bootstrap,main,lib}.rs`, `miko-ort/src/lib.rs` и `web_studio.html` добавлены проверка всех шести ONNX, отчёт о провайдере и причинах переключения, кнопка проверки без загрузки и строгий режим CUDA. `miko-cleaner/src/engine.rs` сообщает о работе без нейросетей и исключает запись результата после сбоя LaMa в обычный кэш.
- В `miko-translator/src/{llamacpp,client,readings,proofread}.rs` и обработчиках `folder_job`, `studio`, `chapter_book`, `compat` запросы к локальному движку согласованы с OCR, очисткой, прогревом и выгрузкой. Занятая модель сохраняется до конца ответа. Отменённый запрос покидает очередь.
- В `updates.rs`, `llm_hub.rs` и `bootstrap.rs` установка идёт через временные каталоги с проверкой файлов и резервной копией. Для GitHub обязательна опубликованная SHA-256. Удаление GGUF возвращает итог по частям. В `tools/package_release.ps1` добавлены перечни файлов, проверка архивов после распаковки и фиксированный выбор шрифтов.
- Проверено 163 теста Rust и отдельно три теста ONNX из `tests/reliability.rs`, включая одновременные запросы главы и страницы. Строгий Clippy и `tests/reliability-ui.cjs` прошли. Release содержит актуальный HTML. Повреждённый комплект вернул 1, обычная проверка при отсутствии CUDA вернула 0 с причиной перехода на CPU для всех шести моделей, строгая вернула 1. В PowerShell 7 собраны Lite, OnnxPack и Full. Из распакованного Full все шесть моделей прошли тест CUDA.
- Границы проверки включают реальные сетевые обновления, импорт в Ollama и одновременную работу разных больших GGUF. Их не запускали. Тест с Gemma и mmproj оставлен отдельным. Для продолжения см. `docs/NEXT_STEPS.md`, задача 7.1.

### 2026-12-14 · Этап 5. Язык OCR, длинные страницы и чтение кандзи

- `miko-ocr/src/{languages,strips,pipeline,lib}.rs` определяют состав действующего словаря NAR, направление чтения и разбиение высоких страниц на фрагменты с перекрытием. Установленный словарь содержит 6 817 элементов, 176 знаков каны, 6 271 иероглиф и 0 знаков хангыля. Японский OCR проверен. Отдельные распознаватели для KO и ZH не подключены, ограничения показаны в интерфейсе.
- `miko-server/src/{lib,studio,folder_job,page_store,main,readings}.rs`, `web_studio.html`, `extension/{background,content}.js` передают язык и порядок чтения, сохраняют результаты OCR и сообщают о частичном переводе. В CLI добавлены `--source-lang` и `--reading-direction`.
- `miko-core/src/{lib,models}.rs` и `miko-translator/src/{lib,readings,client,prompts}.rs` разделяют чтение каны и кандзи, учитывают пометки `romaji=Nanaka` и сохраняют источник чтения. Редактор запрашивает чтение только у локальной модели. Старые страницы с необработанными кандзи при переводе в ромадзи снова попадают в очередь.
- Проверки в `miko-server/tests/{privacy,reliability,server_tests}.rs` и `reliability-ui.cjs` охватывают приватность, поздние ответы, глоссарий и продолжение. 157 тестов Rust прошли в общем прогоне. Отдельно прошли два теста ONNX на CPU, включая страницу 768 × 2400 с двумя японскими репликами в перекрытии при RTL и LTR. Строгий Clippy, Node.js, release, изолированный `--self-check` и сверка HTML прошли. В Ego Lite проверены меню и сохранение настроек на локальной тестовой странице. Ответы Ollama имитировались. Gemma, реальная сессия расширения в Chrome и пользовательские главы не запускались.
- Следующая задача в `docs/NEXT_STEPS.md` — 6.1, проверка установки и запуска моделей.

### 2026-12-14 · Этап 4. Перевод, продолжение главы и рендер

- `miko-server/src/{translation,studio,main,folder_job,lib,page_store}.rs` и `miko-core/src/models.rs` согласуют разовые настройки, применение словарей и сводки, ручной VLM OCR, сохранение исходного текста при пропуске и отчёт `applied`. CLI различает `--resume` и `--force-retranslate`. Пачки ограничены 100 страницами.
- `miko-translator/src/{client,lib}.rs` и `folder_job.rs` сохраняют привязку перевода к месту в главе при смене размера пачки. Программа восстанавливает предыдущие реплики и исключает локальные переводы из облачного контекста, в том числе при фоновых запросах. Остановленную вычитку можно продолжить по `pending_review_ids`.
- `miko-renderer/src/{engine,lib,painter,transform}.rs` поворачивают текст, подложку и контур, проверяют границы полости и соседние блоки при авторасширении. Через защищённый `POST /folder_render` в `chapter_book.rs`, `miko-core/src/security.rs` и `miko-server/src/lib.rs` можно сменить оформление без запросов к переводчику. Обновлены `web_studio.html` и `extension/{background,content}.js`.
- В `miko-server/tests/{privacy.rs,reliability.rs,reliability-ui.cjs}` добавлены проверки настроек, двух режимов CLI, остановки во время локальной вычитки и продолжения с другой пачкой, ручного перевода и перерисовки. PNG с поворотом проверен на кириллице и латинице. 151 тест Rust прошёл в общем прогоне. Из двух дополнительных отдельно прошёл `onnx_page_cli_and_extension_apply_the_same_settings` с ONNX на CPU и пустой страницей. Ответы языковых моделей имитировал локальный тестовый сервер. Реальная Gemma с mmproj и сеанс Chrome не проверялись.
- Прошли строгий Clippy, Node.js, release-сборка, `--self-check` в пустой папке и сверка встроенного HTML. Windows блокировала замену старого EXE. Предыдущий файл сохранён рядом с новой сборкой под именем `miko-studio-rs.previous-20261214-142053.exe`. Следующая задача в `docs/NEXT_STEPS.md` — 5.1.

### 2026-12-14 · Этап 3. Книга главы, редактор и расширение

- `crates/miko-server/src/chapter_book.rs`, `folder_job.rs`, `compat.rs`, `lib.rs` и `web_studio.html` согласуют экспорт MD/TXT/JSON, автоэкспорт, открытие текстовых файлов, предварительную локальную вычитку, импорт и замену. Повторная публикация проверяет ревизию и оригинал каждой изменённой страницы. При частичном отказе видны затронутые файлы. Замена сохраняет буквальные знаки доллара.
- У отчёта запуска теперь есть ID. Просмотр и копирование разделены, доступна обезличенная сводка. Выключен сбор UX-событий. Ответы редактора проверяют главу, язык, страницу и версию правок.
- `web_jobs.rs`, `studio.rs`, `Cargo.toml` и `extension/{background,content}.js` добавляют BMP, контроль размеров, бинарные задачи, опрос по ID и разные пути автосохранения. Состояние задачи хранится в памяти. После установки обновления перезагрузи расширение и вкладки.
- В `crates/miko-server/tests/{reliability.rs,server_tests.rs,reliability-ui.cjs}` проверены повторное открытие после двух правок, ошибочный ответ модели, конфликты, частичный отказ, буфер обмена, ответы в обратном порядке, PNG свыше 2 МиБ и обрыв связи. Применялись временные главы, имитатор Ollama и тестовый интерфейс Node.js. Реальные главы, модель и сеанс Chrome не использовались.
- Прошли 143 теста Rust. Пропущен один отдельный тест с Gemma 4 31B и mmproj. Строгий Clippy без предупреждений, тесты Node.js, release-сборка, `--self-check` в пустом каталоге и сверка встроенного HTML прошли. В `docs/NEXT_STEPS.md` следующая задача 4.1.

### 2026-12-14 · Этап 2. Конфиденциальность перевода и смена провайдера

- `miko-translator/src/{client,prompts,proofread}.rs`, `miko-core/src/{models,storage}.rs`, `miko-server/src/{folder_job,studio,compat,lib,main}.rs` — раздельный контекст для локальной модели и облака, включая фоновую пачку, повторы, продолжение и сокращение. Локальные черновики сохраняют отметку `translation_local`. Профиль `local_only` исключает облачный перевод даже при устаревшем выборе модели.
- `miko-core/src/security.rs`, `web_studio.html` и обработчики настроек — привязка ключа к схеме, хосту и порту. Смена адресата очищает старый ключ. Запросы перевода и списка моделей не следуют перенаправлениям. В `.gitignore` добавлены резервная копия, временный файл и блокировка главы.
- Проверки в `miko-server/tests/privacy.rs`, `server_tests.rs`, `reliability-ui.cjs` и модульных тестах ядра и переводчика. Воспроизведены оба дефекта на локальных имитаторах. Использованы фиктивные ключи и глава из пяти страниц. Прошли 136 тестов Rust, один тест с реальной Gemma отключён. Clippy без предупреждений. Node.js проверил форму, редактор и расширение. Сборка release прошла `--self-check` в чистой папке. Встроенный интерфейс побайтно совпадает с HTML на диске.
- Обновлены `docs/NEXT_STEPS.md`, `docs/API_AND_CONFIG.md` и `PROJECT_CONTEXT.md`. Следующая задача — 3.1, книга главы и вычитка.

### 2026-12-14 · `f635d55` — Этап 1. Сохранение правок и продолжение перевода
- План дальнейших работ и критерии приёмки собраны в [NEXT_STEPS.md](NEXT_STEPS.md). Исходные наблюдения до исправлений сохранены в [аудите](AUDIT_2026-12-14.md).
- `miko-core/atomic.rs`, `models.rs`, `miko-server/page_store.rs`, `folder_job.rs`, `studio.rs`, `compat.rs`, `lib.rs`, `main.rs` — запись без удаления предыдущего файла, история до восьми версий, проверка ревизий, контрольные точки до рендера, защита старых изображений и учёт пропусков. CLI по умолчанию продолжает работу.
- `web_studio.html` — восстановление версий, выгрузка черновика при конфликте, повтор проблемных страниц. `extension/background.js` отменяет запросы своей вкладки без остановки папки.
- `miko-cleaner/cache.rs`, `disk_cache.rs`, `engine.rs` — порядок операций, полная геометрия маски, параметры сегментации и данные моделей в ключе. Ошибка записи кэша не отменяет отрисовку.
- Проверки в изолированной копии с тестовыми изображениями и имитацией перевода. `cargo clippy --workspace --all-targets -- -D warnings` без предупреждений. `cargo test --workspace` — 131 успешно, 1 отключённый тест с локальной моделью. `node crates/miko-server/tests/reliability-ui.cjs` — проверки сохранения, отмены запроса расширения и синтаксиса.

### 2026-12-13 · `0d1e74b` — Контекст диалогов и локальная вычитка
- `miko-translator` сохраняет порядок реплик в запросе, различает повторы и привязывает кэш к диалогу. Новый `proofread.rs` сверяет черновик с оригиналом, `llamacpp.rs` подключает mmproj для Gemma 4 31B IT.
- `miko-server` и `web_studio.html` поддерживают вычитку страниц и папок в режиме «Максимум», пропуск проверки пачки и возврат к тексту без картинки.
- Проверено 115 тестов workspace и отдельно `local_gemma_vision_review` на Gemma 4 31B Q6_K. Clippy без предупреждений, release и self-check прошли.

### 2026-12-13 · (working tree) — Актуализация контекстной документации для ИИ-агентов
- Устаревший `PROJECT_CONTEXT.md` (оставался от Python v6.1.0 на порту 5000) полностью переписан под актуальную архитектуру **v7.2.0 Pure Rust**.
- Созданы универсальные точки входа и справочники: `AGENTS.md`, `CLAUDE.md`, `docs/API_AND_CONFIG.md`, `docs/RECENT_CHANGES.md`.
- Зафиксирована диагностическая заметка по реальному прогону: `call_llamacpp_chat` сейчас использует `stream: false` (900s timeout), а UI показывает жёлтый баннер `isStalled` через 90 секунд без новых ключей (`web_studio.html:16781`).

### 2026-12-12 · `7452713` — Исследовательские гайды по локальным LLM и GGUF
- Добавлены два подробных бенчмарк-отчёта конца 2026 года по локальным GGUF-моделям (Q5–Q8, Dense vs MoE, Ollama и `llama.cpp`) для перевода манги:
  - `GGUF-модели для перевода манги.md`
  - `Локальные LLM для перевода манги.md`

### 2026-12-12 · `55a2c97` — Локальный мега-батчинг, 8-битный KV-кэш и оптимизация памяти
- **Динамический мега-батчинг** (`crates/miko-translator/src/client.rs`, `local_models.rs`): пачки по 12–20 страниц (~100–120 фраз) теперь пакуются в минимальное число сбалансированных локальных запросов (`partition_ranges_for_local_budget`) вместо десятков мелких запросов; добавлен авто-откат с делением пополам при переполнении контекста, динамический `compute_local_max_tokens` и таймаут `http_local = 900s`.
- **8192 контекст + 8-битный KV-кэш + авто-выгрузка** (`crates/miko-translator/src/llamacpp.rs`, `crates/miko-core/src/models.rs`): включены `-ctk q8_0 -ctv q8_0`, `--fit-ctx 8192`, `--cache-ram 1024`, запись лога через `--log-file logs/llama_server.log` и 10-минутный idle-watchdog (`LLAMA_IDLE_UNLOAD_SECS = 600`) для освобождения VRAM/RAM.
- **Устранение «хвостов» страниц и освобождение VRAM** (`crates/miko-server/src/folder_job.rs`): добавлен `build_page_batch_ranges` (сливает мелкие хвосты по 1–5 стр.), освобождение ONNX OCR/клинера перед запуском `llama-server`, прогрев для прямых локальных моделей, лимит `batch_pages` повышен до 100.
- **Компактные промпты и быстрые стоны** (`prompts.rs`, `canon.rs`): лимиты символов в промпте выводятся только для тесных бабблов (<= 42 символов); расширена мгновенная таблица `match_pure_moan_en`.
- **UI** (`web_studio.html`): дефолтный `local_num_ctx = 8192` (+ опция 12288), пресеты размера пачки 12/15/25/40.
- **Тесты:** `110/110` passing, 0 clippy warnings.

### 2026-12-06 · `5f4ece9` — Полный редизайн главного окна и полноэкранных настроек
- **`web_studio.html`:** пересобрана верхняя панель `.topbar` (3 зоны, монохромные SVG, единая пилюля ИИ + поповер `#topbar-ai-popover` для Cloud Only / Cloud + 18+ Local / Local PC), однострочный `.viewer-toolbar` под 1440px.
- **`#settings-modal`:** 3-позиционный визуальный выбор маршрутизации ИИ вместо конфликтующих чекбоксов, плоские строки `.settings-list` + сворачиваемые `.adv-disclosure`, живое превью шрифта баббла, 4-карточный выбор OCR-фильтра, перенос Chrome/сохранения в UI & Files, шорткат `Ctrl+,`.
- **Тесты:** `105/105` passing, 0 clippy warnings.

### 2026-12-06 · `e54189e` — Исправление паники на разворотах, цензурные квадраты и диаграммы
- **`miko-renderer` (`engine.rs`, `layout.rs`):** исправлена паника `clamp(min > max)` на широких разворотах (double-page spreads) в Auto-Rescue Pass и `harmonize_page_roles` (`test_spread_aside_auto_rescue_never_panics`); улучшена процедурная отрисовка цензурных квадратов.
- **`miko-ocr` (`tight_ink.rs`, `pipeline.rs`):** улучшено восстановление диаграммных и цензурных рамок (`find_enclosing_diagram_box`).

### 2026-12-06 · `847e8f3` — Облачный рекавери, ручное выделение, типографика без двойных дефисов
- **`miko-translator` (`client.rs`):** точная детекция `content_filter`/`SAFETY`/`prohibited`/пустых ответов облака + 8-фразное дробление при отказах и повторные микро-чанки.
- **`miko-server` (`folder_job.rs`):** `skip_existing` и `/folder_inspect` перестали пропускать полупереведённые страницы.
- **`/translate_manual_region` (`miko-ocr`, `miko-server`, `web_studio.html`):** превращён из заглушки в полноценный цикл OCR -> перевод -> очистка -> рендер -> манифест, с кликом сквозь пины `#N` в режиме рисования.
- **`miko-renderer` (`typography.rs`):** жёсткий запрет двойных мягких дефисов и исправленный перенос 3-согласных кластеров.
- **Тесты:** `103/103` passing.

### 2026-12-04 · `16f4315`, `0966912`, `44d12ac`, `bcbd6b6` — Релиз v7.2.0 (100% Pure Rust, вывод Python)
- **Официальный отказ от Python (`44d12ac`):** удалены все legacy Python-файлы (~50 600 строк, сохранены в теге `legacy-python-v6`). Расширение Chrome и протокол `manga-translator://` полностью переведены на Rust-сервер на порту `8000`.
- **Аудит и харденинг (`0966912`):** автоматический loopback `no_proxy` bypass под VPN; синхронизация `compute_clean_state_hash_opts` с `RustCleanerEngine`; флаг `bypass_target_lang_skip` для всех ручных действий пользователя; защита от переперевода вывесок уже на целевом языке (`is_text_already_in_target_lang`, `bcbd6b6`); 0 предупреждений `cargo clippy --workspace --all-targets -- -D warnings`.
- **Тесты:** `99/99` passing; собраны портативные релизы Lite и Full CUDA + расширение v7.2.0.

### 2026-11-25 – 2026-11-30 · `f0f9441` .. `7776638` — Создание Pure-Rust движка и релиз v7.1.0
- Построен 7-крейтовый Rust-движок (`miko-core`, `miko-ort`, `miko-ocr`, `miko-cleaner`, `miko-translator`, `miko-renderer`, `miko-server`) с Anime-LaMa на CUDA ONNX, встроенным `llama.cpp` + Hugging Face GGUF Hub, пресканом главы (`ChapterAnalysis`), Name Lock (`fandom_names.json`), Adult Canon (`canon_en_adult.json`), QA-линтером, нативными Win32-диалогами, Win32 Job Object для `llama-server.exe` и живым SSE-монитором.
