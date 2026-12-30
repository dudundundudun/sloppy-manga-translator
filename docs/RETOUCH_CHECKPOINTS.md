# Ретушь · контрольные точки

[План и порядок восстановления](RETOUCH_HANDOFF.md) · [исследование](retouch-research-2026-12-27/README.md)

Дописывай записи в конец. Для продолжения достаточно последних 40 строк и соответствующего раздела плана. Действует последняя полная запись с парным маркером `END CP-…`. Если запись оборвалась, сохрани её, проверь фактические изменения и добавь новую запись с новым номером. Каждый блок самодостаточен, до 12 строк. Статус относится к указанному подпункту.

## CP-001 · 2026-12-27 09:22 +03:00 · RT-0 · IN_PROGRESS
- Цель — подготовить передачу результатов исследования. Внедрение RT-1…RT-8 в этом запросе не начиналось.
- Основа — HEAD `7b2dad4`, много чужих и совместных незакоммиченных правок. Сохранить текущее рабочее дерево, включая новые файлы.
- На диске — исследование и CSV в `docs/retouch-research-2026-12-27/`, создан этот журнал.
- Проверено — сверены названия функций UI и точка входа теста `testMinimalMikoAndRetouchStudio`. В исходном коде выбор и показ варианта ещё не синхронизированы.
- Открыто — записать план, проверить переходы между документами и стартовое состояние UI-тестов. Активных тестов и серверов этой передачи нет.
- NEXT — закончить `docs/RETOUCH_HANDOFF.md` и зафиксировать проверку передачи. Первая задача разработки после поручения владельца — RT-1.1.
<!-- END CP-001 -->


## CP-002 · 2026-12-27 09:44 +03:00 · RT-0 · DONE
- Цель — объединить план ChatGPT с результатами независимого исследования экосистемы десенсоринга и аудита кода Miko, добавить готовые промпты для продолжения после лимита токенов.
- Файлы — обновлены `docs/RETOUCH_HANDOFF.md` (единый план RT-1…RT-10 + 4 промпта для нового чата), добавлен `docs/retouch-research-2026-12-27/EXTERNAL_RESEARCH.md`.
- Проверка — базовые JS-тесты: `node crates/miko-server/tests/retouch-bars.cjs` (EXIT 0) и `node crates/miko-server/tests/reliability-ui.cjs` (EXIT 0).
- Открыто — переходим сразу к реализации этапа RT-1 (предпросмотр и сохранение одного варианта).
- NEXT — RT-1.1: добавить в `crates/miko-server/tests/reliability-ui.cjs` (`testMinimalMikoAndRetouchStudio`) воспроизводимый тест гонки `rstSelectVariant` (A→B→ответ B→ответ A), блокировки `apply-btn` при загрузке/ошибке, отмены и закрытия окна.
<!-- END CP-002 -->

## CP-003 · 2026-12-27 09:47 +03:00 · RT-1.1 · DONE
- Цель — воспроизвести гонку предпросмотра и сохранения варианта в `reliability-ui.cjs` (`testMinimalMikoAndRetouchStudio`).
- Файлы — `crates/miko-server/tests/reliability-ui.cjs`: добавлены 5 сценариев RT-1 (A→B→ответ B→ответ A; A→B→A; `rstPollJob` при незагруженном превью; ошибка загрузки + повтор; дрейф маски / отмена / закрытие окна).
- Проверка — `node crates/miko-server/tests/reliability-ui.cjs` упал ровно на воспроизведённой ошибке (`RT-1: apply must be disabled while A is loading`, EXIT 1).
- Открыто — переходим к исправлению в `web_studio.html`.
- NEXT — RT-1.2: разделить `selectedVariantId` и `loadedVariantId`, привязать превью к `selectSeq` и актуальности задания/страницы/ревизии/маски в `web_studio.html`, очищать `job` в `closeRetouchStudio`.
<!-- END CP-003 -->

## CP-004 · 2026-12-27 09:53 +03:00 · RT-1.3 · DONE
- Цель — полностью закрыть этап RT-1 (достоверный предпросмотр и сохранение только видимого варианта).
- Файлы — `web_studio.html` (`rstJobStillCurrent`, `rstCanApplyCurrentVariant`, `rstSyncApplyButton`, `rstSelectVariant`, `rstPollJob`, `rstRenderThumbs`, `rstInvalidateResult`, `rstApplySelectedVariant`, `closeRetouchStudio`) и `crates/miko-server/tests/reliability-ui.cjs` (6 сценариев RT-1: A→B→ответ B→ответ A, A→B→A, медленный `img.decode()` + смена страницы, `rstPollJob`, ошибка загрузки + повтор, дрейф маски / отмена / закрытие окна).
- Детали — `selectedVariantId` и `loadedVariantId` разделены, каждый выбор привязан к `selectSeq` и актуальности `(job, page, revision, maskVersion)`; `base_full` грузится в фоне, не блокируя готовность `variant_full`; `apply-btn` включается только после загрузки и декодирования выбранного варианта; `closeRetouchStudio` вызывает `rstInvalidateResult`.
- Проверка — `node crates/miko-server/tests/retouch-bars.cjs` (EXIT 0), `node crates/miko-server/tests/reliability-ui.cjs` (EXIT 0), `cargo check -p miko-server` (EXIT 0, 0 предупреждений).
- Открыто — нет по RT-1. Этап RT-1 полностью закрыт.
- NEXT — RT-2.1: расширить `crates/miko-server/tests/retouch-bars.cjs` контрольными тестами для умной кисти `4` (пересекающие линии, точечный растр, штриховка, наклон, неточные концы, просвет 1 px, JPEG-ореол, край страницы, рамки панелей и буквы как отрицательные примеры).
<!-- END CP-004 -->

## CP-005 · 2026-12-27 09:57 +03:00 · RT-2.1 · DONE
- Цель — добавить контрольные и отрицательные тесты для умной кисти `4` (RT-2.1) в `crates/miko-server/tests/retouch-bars.cjs`.
- Файлы — `crates/miko-server/tests/retouch-bars.cjs`: добавлены 9 групп проверок (пересекающие контуры 4/12 px, точечный растр, штриховка, неточные короткий/длинный жесты со сдвигом оси, тонкие 2 px и слегка серые полосы, зазор 1 px между двумя полосами, вертикаль с пересечением, наклон, край страницы, а также отказы на фоне, квадрате и строке букв).
- Проверка — `node crates/miko-server/tests/retouch-bars.cjs` упал на `RT-2 crossing contours 4px` (EXIT 1), подтвердив исходный дефект.
- Открыто — переходим к реализации `rstExtractGuidedBar` в `web_studio.html`.
- NEXT — RT-2.2: реализовать направляющую по оси жеста под любым углом с автоцентровкой, оценкой толщины, подрезкой концов и защитой зазоров в `web_studio.html` (`rstFindBars`).
<!-- END CP-005 -->

## CP-006 · 2026-12-27 10:02 +03:00 · RT-2.2 · DONE
- Цель — реализовать направляющую умной кисти `4` под любым углом с автоцентровкой, оценкой толщины, подрезкой концов и защитой зазоров.
- Файлы — `web_studio.html` (`rstExtractGuidedBar`, интеграция в `rstFindBars` при `snap === true` и длине жеста `>= 14 px`).
- Проверка — `node crates/miko-server/tests/retouch-bars.cjs` (EXIT 0), `node crates/miko-server/tests/reliability-ui.cjs` (EXIT 0). Замер на 64 эталонных полосах ChatGPT (`grayA` + `grayB`): EXACT `62/64` exact (`0` пропусков, `fn=0`, `IoU=0.9998`), SHORT-3 ±1px `62/64` (`IoU=0.9998`), LONG+3 ±1px `57/64` (`0` пропусков, `IoU=0.9983`) — против старых `28/64` (`IoU=0.727`).
- Открыто — переходим к RT-2.3 (YOLO Pixel Snap в `censor_seg.rs`).
- NEXT — RT-2.3: добавить `refine_censor_bar_mask_pixels` в `crates/miko-cleaner/src/censor_seg.rs` для уточнения грубых масок `160×160` класса `CensorBar` по реальным пикселям с защитой просветов и unit-тестами.
<!-- END CP-006 -->

## CP-007 · 2026-12-27 10:08 +03:00 · RT-2.4 · DONE
- Цель — полностью закрыть этап RT-2 (умная кисть `4` по направлению штриха + YOLO Pixel Snap).
- Файлы — `web_studio.html` (`rstExtractGuidedBar`, `rstFindBars`), `crates/miko-cleaner/src/censor_seg.rs` (`refine_censor_bar_mask_pixels` + 3 unit-теста), `crates/miko-server/tests/retouch-bars.cjs` (+9 тестовых групп RT-2).
- Проверка — `cargo test -p miko-cleaner` (29/29 OK), `cargo clippy --workspace --all-targets -- -D warnings` (OK, 0 warnings), `node crates/miko-server/tests/retouch-bars.cjs` (OK), `node crates/miko-server/tests/reliability-ui.cjs` (OK). На 64 полосах: `62/64` exact (`IoU=0.9998`), при неточных концах `SHORT-3` `62/64` (`0.9998`), `LONG+3` `57/64` (`0.9983`).
- Открыто — нет по RT-2. Этап RT-2 полностью закрыт.
- NEXT — RT-3.1: проверить `compute_redraw_candidate` в `crates/miko-cleaner/src/engine.rs` и `inpaint_candidate_crop` в `crates/miko-cleaner/src/lama.rs`, добавить тест на 8 разнесённых полос и длинную полосу (> 512 px).
<!-- END CP-007 -->

## CP-008 · 2026-12-27 10:14 +03:00 · RT-3.3 · DONE
- Цель — полностью закрыть этап RT-3 (покластерная и тайловая 1:1 обработка `Fast (Anime-LaMa)` без сжатия разнесённых и длинных полос).
- Файлы — `crates/miko-cleaner/src/lama.rs` (`build_lama_clusters`, `cover_axis_intervals`, `build_512_window_tensors`, `inpaint_candidate_with_runner`, обновление `inpaint_candidate_crop` + 3 unit-теста: 8 разнесённых полос `1152×2304`, длинная полоса `760×10` с плавным стыком, массивный сплошной квадрат с откатом).
- Детали — близкие компоненты маски собираются в кластеры до `384×384` (до 64 кластеров, без старого лимита в 6), каждый прогоняется в родном `512×512` (масштаб 1:1); длинные тонкие полосы проходят перекрывающимися 1:1 окнами с линейным кроссфейдом; обычная очистка бабблов (`inpaint_crop_rgb`) не затронута.
- Проверка — `cargo test -p miko-cleaner` (32/32 OK), `cargo clippy --workspace --all-targets -- -D warnings` (OK, 0 warnings).
- Открыто — нет по RT-3. Этап RT-3 полностью закрыт.
- NEXT — RT-4.1: разделить режимы подготовки входа ComfyUI (`OpaqueBar`, `Mosaic`, `Translucent`) в `redraw.rs`, `artist.rs`, `comfyui/graph.rs` и `web_studio.html`.
<!-- END CP-008 -->

## CP-009 · 2026-12-27 10:22 +03:00 · RT-4.3 · TESTING
- Цель — реализовать нестирающий конвейер для мозаики и полупрозрачных полос (`CensorPrepMode`: `OpaqueBar` / `Mosaic` / `Translucent`) в ComfyUI и UI.
- Файлы — `crates/miko-server/src/ai/comfyui/graph.rs` (`CensorPrepMode`, `smooth_mosaic_inside_mask`, `prepare_comfy_inputs_for_mode` + unit-тест `rt4_mosaic_and_translucent_preserve_signal_instead_of_laplace_erasing`), `crates/miko-server/src/ai/artist.rs` (отключение принудительного Fooocus `denoise=1.0` для `Mosaic`/`Translucent`, передача `effective_denoise` и `prep_mode`), `crates/miko-server/src/ai/redraw.rs` (`censor_prep_mode` + умные дефолты denoise + поля статуса), `web_studio.html` (радиокнопка «Засвет / прозр.», автоподсказка denoise, показ реального `effective_denoise` и режима), `crates/miko-server/tests/reliability-ui.cjs`.
- Проверка — запускаем JS-тесты, `cargo clippy --workspace --all-targets -- -D warnings` и полный `cargo test --workspace`.
- Открыто — ожидаем результат полного прогона.
- NEXT — после зелёного прогона записать `CP-010 (RT-4.3 DONE)`, обновить `docs/RECENT_CHANGES.md` и перейти к `RT-5.1` (Wavelet / Low-Frequency ColorMatch + принудительный ч/б режим в `compose_comfy_output`).
<!-- END CP-009 -->

## CP-010 · 2026-12-27 10:28 +03:00 · RT-4.3 · DONE
- Цель — полностью закрыть этап RT-4 (нестирающая подготовка мозаики и полупрозрачных полос / засветов в ComfyUI + UI-режим «Засвет / прозр.»).
- Файлы — `crates/miko-server/src/ai/comfyui/graph.rs` (`CensorPrepMode`, `smooth_mosaic_inside_mask`, `prepare_comfy_inputs_for_mode` + unit-тест), `crates/miko-server/src/ai/artist.rs` (честный denoise и отключение стирающего Fooocus для `Mosaic`/`Translucent`), `crates/miko-server/src/ai/redraw.rs` (`censor_prep_mode`, `effective_denoise`, `prep_mode`), `crates/miko-server/src/ai/smart.rs`, `web_studio.html` (`rst-mode-translucent`, автоподсказка denoise, отображение фактического `effective_denoise` и режима), `crates/miko-server/tests/reliability-ui.cjs`, `docs/RECENT_CHANGES.md`.
- Проверка — `node crates/miko-server/tests/retouch-bars.cjs` (OK), `node crates/miko-server/tests/reliability-ui.cjs` (OK), `cargo clippy --workspace --all-targets -- -D warnings` (OK, 0 warnings), `cargo test --workspace` (**406 passed, 0 failed, 4 ignored**).
- Открыто — этапы RT-1, RT-2, RT-3 и RT-4 полностью закрыты и проверены.
- NEXT — RT-5.1: реализовать в `crates/miko-server/src/ai/comfyui/graph.rs` (`compose_comfy_output`) пост-коррекцию низкой частоты (Wavelet / Low-Frequency ColorMatch к кольцу оригинала, убирает серые/желтоватые заплатки от SDXL VAE) и принудительный ч/б режим (`RT-5.2`) для чёрно-белой манги.
<!-- END CP-010 -->

## CP-011 · 2026-12-27 10:36 +03:00 · RT-5.3 · TESTING
- Цель — реализовать RT-5: гармоническую пост-коррекцию цвета/яркости VAE (Wavelet/Low-Frequency), калибровку точек белого/чёрного в ч/б манге и честный показ фактического `denoise` + рамки контекста `context_crop_rect` в UI.
- Файлы — `crates/miko-server/src/ai/comfyui/graph.rs` (`apply_vae_lowfreq_color_match`, `enforce_monochrome_inside_mask` + 2 unit-теста), `crates/miko-server/src/ai/artist.rs`, `crates/miko-server/src/ai/redraw.rs`, `crates/miko-server/src/ai/smart.rs`, `web_studio.html` (`rstSyncDenoiseLabel`, пунктирная рамка `👁 Контекст ИИ`), `crates/miko-server/tests/reliability-ui.cjs`.
- Проверка — запускаем JS-тесты, `cargo clippy --workspace --all-targets -- -D warnings` и `cargo test -p miko-server`.
- Открыто — ожидаем результат проверки.
- NEXT — после зелёного прогона записать `CP-012 (RT-5.3 DONE)`, обновить `docs/RECENT_CHANGES.md` и перейти к `RT-6.1` (просмотр карты различий и кисть «Вернуть исходное» в предпросмотре).
<!-- END CP-011 -->

## CP-012 · 2026-12-27 10:42 +03:00 · RT-5.3 · DONE
- Цель — полностью закрыть этап RT-5 (гармоническая пост-коррекция цвета VAE, ч/б калибровка бумаги/туши и прозрачность ComfyUI в UI).
- Файлы — `crates/miko-server/src/ai/comfyui/graph.rs` (`apply_vae_lowfreq_color_match`, `enforce_monochrome_inside_mask`, интеграция в `compose_comfy_output` + 2 unit-теста), `crates/miko-server/src/ai/artist.rs`, `crates/miko-server/src/ai/redraw.rs`, `crates/miko-server/src/ai/smart.rs`, `web_studio.html` (`rstSyncDenoiseLabel`, пунктирный `👁 Контекст ИИ`), `crates/miko-server/tests/reliability-ui.cjs`.
- Проверка — `node crates/miko-server/tests/retouch-bars.cjs` (OK), `node crates/miko-server/tests/reliability-ui.cjs` (OK), `cargo clippy --workspace --all-targets -- -D warnings` (OK, 0 warnings), `cargo test -p miko-server --lib ai::comfyui::graph::tests` (16/16 OK).
- Открыто — этапы RT-1…RT-5 полностью закрыты.
- NEXT — RT-6.1 + RT-6.2: добавить карту различий («Изменения») и кисть «Вернуть исходное» (Partial Undo) на экране предпросмотра варианта, гарантируя совпадение предпросмотра с сохранённым PNG-слоем.
<!-- END CP-012 -->

## CP-013 · 2026-12-27 10:33 +03:00 · RT-6.2 · IN_PROGRESS
- Восстановление после обрыва — последняя полная запись `CP-012` (`RT-5.3 · DONE`) цела, висящих процессов нет. В `registry.rs`, `actions.rs`, `web_studio.html` и `reliability-ui.cjs` правки RT-6 (карта различий + кисть «Вернуть исходное» `restore_strokes`) уже записаны, осталась незаконченная правка `crates/miko-server/src/ai/redraw.rs`.
- Файлы — `crates/miko-server/src/ai/redraw.rs`: дописываем `apply_restore_strokes_to_variant`, проброс `restore_strokes` в `prepare_apply_redraw_proposal` и unit-тест `rt6_restore_strokes_shrink_mask_a_and_restore_work_canvas_pixels`.
- Проверка — запускаем сразу после завершения правки `redraw.rs`.
- Открыто — проверка JS + Rust для RT-6.
- NEXT — завершить правку `redraw.rs`, прогнать `retouch-bars.cjs`, `reliability-ui.cjs`, `cargo clippy` и `cargo test -p miko-server --lib ai::redraw::tests`, затем записать `CP-014 (RT-6.2 DONE)`.
<!-- END CP-013 -->

## CP-014 · 2026-12-27 10:36 +03:00 · RT-6.2 · DONE
- Цель — полностью закрыть этап RT-6 (карта различий + кисть «Вернуть исходное» / Partial Undo в предпросмотре).
- Файлы — `crates/miko-server/src/ai/actions/registry.rs` (`RestoreStrokeArg`, валидация `restore_strokes`), `crates/miko-server/src/ai/actions.rs`, `crates/miko-server/src/ai/redraw.rs` (`apply_restore_strokes_to_variant`, проброс в `prepare_apply_redraw_proposal` + unit-тест `rt6_restore_strokes_shrink_mask_a_and_restore_work_canvas_pixels`), `web_studio.html` (вкладка «Различия» с `rstRenderDiffCanvas`, кнопка «🧹 Вернуть исходное» с живым холстом и сбросом, отправка `restore_strokes`), `crates/miko-server/tests/reliability-ui.cjs`.
- Проверка — `node crates/miko-server/tests/retouch-bars.cjs` (OK), `node crates/miko-server/tests/reliability-ui.cjs` (OK), `cargo clippy --workspace --all-targets -- -D warnings` (OK, 0 warnings), `cargo test -p miko-server --lib ai::redraw::tests` (5/5 OK).
- Открыто — этапы RT-1…RT-6 полностью закрыты.
- NEXT — RT-7.1: проверить `analyze_art_ring` и `choose_smart_auto_profile` в `crates/miko-cleaner/src/smart.rs`, исправить ложную классификацию сдвинутого точечного растра (staggered/grainy screentone dots, 6/8 промахов в наборе B) как `lineart` и уточнить честный выбор метода.
<!-- END CP-014 -->

## CP-015 · 2026-12-27 10:40 +03:00 · RT-7.2 · DONE
- Цель — полностью закрыть этап RT-7 (классификатор сдвинутого 45° скринтона + честный подбор локального метода).
- Файлы — `crates/miko-cleaner/src/smart.rs` (`detect_ring_periodicity` с шагом `2..=20` и проверкой сдвинутой решётки `(px/2, py_half)` + отсечкой зернистого градиента, `synthesize_periodic_texture` с полушаговыми векторами `(±px/2, ±py)`, обновлённый `choose_smart_auto_profile` + 3 unit-теста `rt7_*`), `docs/RECENT_CHANGES.md`.
- Проверка — `cargo test -p miko-cleaner` (35/35 OK), `cargo test -p miko-server --test ma12` (6/6 OK), `cargo clippy --workspace --all-targets -- -D warnings` (OK, 0 warnings), `node crates/miko-server/tests/retouch-bars.cjs` (OK), `node crates/miko-server/tests/reliability-ui.cjs` (OK).
- Открыто — этапы RT-1…RT-7 полностью закрыты и проверены.
- NEXT — RT-8.1: модульный апгрейд графа ComfyUI (`crates/miko-server/src/ai/comfyui/{transport.rs,graph.rs}`, `artist.rs`, `redraw.rs`, `web_studio.html`) — опциональные слоты LoRA (`LoraLoader`) и авто-распознавание `NoobAI-XL v-pred` (`ModelSamplingDiscrete` с `v_prediction`, `zsnr=true`), строго опционально через `/object_info` probe без поломки mock-тестов `ma14`/`ma15`.
<!-- END CP-015 -->

## CP-016 · 2026-12-27 11:13 +03:00 · RT-8.3 · TESTING
- Цель — реализовать весь этап RT-8 (модульный опциональный апгрейд ComfyUI-графа `sdxl_inpaint_v1`: 1–2 слота LoRA, авто-поддержка NoobAI-XL v-pred, опциональный ControlNet Tile на мозаике и универсальный сэмплер `LanPaint_KSampler`).
- Файлы — `crates/miko-server/src/ai/comfyui/{transport.rs,graph.rs}`, `crates/miko-server/src/ai/{artist.rs,redraw.rs,smart.rs}`, `web_studio.html`, `crates/miko-server/tests/reliability-ui.cjs`.
- Проверка — запускаем `retouch-bars.cjs`, `reliability-ui.cjs`, `cargo clippy --workspace --all-targets -- -D warnings`, `graph::tests`, `transport::tests`, `ma14`, `ma15`.
- Открыто — ожидаем результат проверки.
- NEXT — после зелёного прогона записать `CP-017 (RT-8.3 DONE)`, обновить `docs/RECENT_CHANGES.md` и перейти к `RT-9` (оценка локальных ONNX-движков и второго ComfyUI-профиля Edit-моделей 2026).
<!-- END CP-016 -->

## CP-017 · 2026-12-27 11:16 +03:00 · RT-8.3 · DONE
- Цель — полностью закрыть этап RT-8 (модульный опциональный апгрейд ComfyUI-графа `sdxl_inpaint_v1`: LoRA 1–2 слота, авто `NoobAI-XL v-pred`, ControlNet Tile на мозаике и `LanPaint_KSampler`).
- Файлы — `crates/miko-server/src/ai/comfyui/transport.rs` (проба `LoraLoader`, `ModelSamplingDiscrete`, `ControlNetLoader`/`ControlNetApplyAdvanced`, `LanPaint_KSampler` + селекторы Tile/Lineart и строгая проверка схемы), `crates/miko-server/src/ai/comfyui/graph.rs` (узлы `"14".."18"` + `LanPaint_KSampler` на `"7"` + строгая валидация в `validate_comfy_graph` + unit-тест `rt8_modular_graph_supports_loras_vpred_controlnet_and_lanpaint_strictly`), `crates/miko-server/src/ai/{artist.rs,redraw.rs,smart.rs}`, `web_studio.html` (выпадающий список LoRA + вес + бейджи возможностей), `crates/miko-server/tests/reliability-ui.cjs`.
- Проверка — `node crates/miko-server/tests/retouch-bars.cjs` (OK), `node crates/miko-server/tests/reliability-ui.cjs` (OK), `cargo clippy --workspace --all-targets -- -D warnings` (OK, 0 warnings), `cargo test -p miko-server --lib ai::comfyui` (19/19 OK), `cargo test -p miko-server --test ma14 --test ma15` (3/3 + 5/5 OK).
- Открыто — этапы RT-1…RT-8 полностью закрыты и проверены.
- NEXT — RT-9: проверить фактическое наличие ONNX-моделей в `models/onnx/` и ограничения `profile_id` в `ma14`/`ma15`, оценить готовность RT-9.1/RT-9.2, затем перейти к сквозной приёмке и релизной сборке RT-10.
<!-- END CP-017 -->

## CP-018 · 2026-12-27 11:19 +03:00 · RT-9 · BLOCKED
- Цель — оценить готовность этапа RT-9 (опциональные локальные ONNX-движки RT-9.1 и второй ComfyUI-профиль `Qwen-Image-Edit`/`FLUX.1-Fill` RT-9.2).
- Факт на диске — в `models/onnx/` лежат только 6 базовых ONNX-моделей + `censor_seg_yolo11m.onnx` (весов `Manga-Inpaint`, `ONNX-демозаикера` и `SAM 2.1 ONNX` нет). По правилу 23 `AGENTS.md` в ComfyUI пока закреплён единственный граф `sdxl_inpaint_v1` — добавление второго профиля требует отдельного решения владельца и наличия весов Flux-Fill / Qwen-Image-Edit.
- Решение — переходим к RT-10 (сквозная приёмка, полный прогон тестов, релизная сборка `miko-studio-rs.exe` с `RT-1…RT-8` и обновление документации); RT-9 остаётся как опциональный этап 3 по запросу владельца.
- Открыто — запуск полного `cargo test --workspace`, `cargo build --release -p miko-server` и `--self-check` во временной папке.
- NEXT — RT-10.1/RT-10.2: выполнить все JS-тесты, `cargo clippy`, `cargo test --workspace`, `cargo build --release -p miko-server`, `--self-check` с временным `--base-dir`, обновить `docs/RECENT_CHANGES.md` и записать финальный чекпоинт `CP-019`.
<!-- END CP-018 -->

## CP-019 · 2026-12-27 11:24 +03:00 · RT-10.2 · DONE
- Цель — завершить сквозную приёмку и релизную сборку по итогам этапов RT-1…RT-8 (RT-10).
- Файлы — обновлены `docs/RECENT_CHANGES.md`, `docs/RETOUCH_CHECKPOINTS.md`; пересобран релизный бинарник `target/release/miko-studio-rs.exe` с актуальным встроенным `web_studio.html`.
- Проверка — `node crates/miko-server/tests/retouch-bars.cjs` (OK), `node crates/miko-server/tests/reliability-ui.cjs` (OK), `cargo clippy --workspace --all-targets -- -D warnings` (OK, 0 warnings), `cargo test --workspace` (**413 passed, 0 failed, 4 ignored**), `cargo build --release -p miko-server` (OK), `target/release/miko-studio-rs.exe --base-dir <tmp> --no-auto-setup --no-browser --self-check` (**SELF_CHECK OK**, `startup_ms=19`).
- Остаточные ограничения — RT-9 (опциональные локальные ONNX `Manga-Inpaint`/`DeMosaic`/`SAM 2.1` и второй ComfyUI-профиль `Qwen-Image-Edit`/`FLUX.1-Fill`) отложен до установки соответствующих весов и решения владельца по правилу 23 `AGENTS.md`; все изменения находятся в рабочем дереве (не закоммичены, без потери чужих правок).
- NEXT — при желании владельца: (1) проверить новую сборку на реальных страницах манги/мозаики в студии, (2) закоммитить изменения, или (3) открыть опциональный этап RT-9 (скачать веса ONNX-демозаикера / Manga-Inpaint или подключить профиль `Qwen-Image-Edit` / `FLUX.1-Fill` для RTX 5070 Ti 16 ГБ).
<!-- END CP-019 -->

### CP-020 · 2026-12-27 11:52 · Audit-Fixes (P0+P1+P2) · IN_PROGRESS
- **Сделано:** Применены все исправления по итогам аудита живой сессии `037.webp` (P0: честный denoise + случайный/закрепляемый seed + дедупликация повторов; раздельный WD14-кадр и плотный SDXL-зум внутри большой ручной рамки; убран двойной размыв `soft_diff` + Fooocus на полосках при `feather=0` и `denoise>=0.99`, кольцо `apply_vae_lowfreq_color_match` вынесено на `4..=10 px`, ч/б калибровка выполняется до R03.5-метрик, в `compute_r035_metrics` починена оценка узких полос; расширен словарь WD14-тегов и убрана проза, добавлена кнопка очистки промпта и автосброс при смене страницы; P1: кеши `/object_info` 90с и WD14 на 32 записи, разовая загрузка кропа/маски на кластер, событийный WS без спама `/history`, `spawn_blocking` для декода/композиции без лишнего PNG, упреждающая выгрузка idle ONNX при `<5500 MiB` VRAM + опциональный `VAEDecodeTiled`, точное логирование `effective_cfg`, `seed`, `soft_blur_px`, `grad`, `doubtful`, `[Redraw/Scan]` с `ms`/`ep`, `[Redraw] APPLY` и `RESTORE`; P2: запоминание движка, выравнивание порога чёрных полос `<=56`, очищен дубликат `rstFillComfyLoras`).
- **Файлы:** `crates/miko-server/src/ai/comfyui/graph.rs`, `crates/miko-server/src/ai/comfyui/transport.rs`, `crates/miko-server/src/ai/comfyui.rs`, `crates/miko-server/src/ai/artist.rs`, `crates/miko-server/src/ai/redraw.rs`, `crates/miko-server/src/ai/smart.rs`, `crates/miko-server/src/ai/layers.rs`, `crates/miko-server/src/resources.rs`, `crates/miko-cleaner/src/censor_seg.rs`, `crates/miko-cleaner/src/smart.rs`, `web_studio.html`, `crates/miko-server/tests/reliability-ui.cjs`.
- **Проверки:** `retouch-bars.cjs` PASS, `reliability-ui.cjs` PASS; запускаем `cargo clippy`, `cargo test --workspace`, `cargo build --release -p miko-server` и `--self-check`.
- **NEXT:** Прогнать полную верификацию Rust + release-сборку и записать финальный `CP-021`.
<!-- END CP-020 -->

### CP-021 · 2026-12-27 11:55 · Audit-Fixes (P0+P1+P2) · DONE
- **Сделано:** Завершена полная верификация и релизная сборка всех исправлений качества, скорости, VRAM, логирования и UI по итогам аудита живой сессии `037.webp`.
- **Проверки:**
  - `node crates/miko-server/tests/retouch-bars.cjs` — **PASS**
  - `node crates/miko-server/tests/reliability-ui.cjs` — **PASS** (включая проверки честного `denoise`, случайного/закреплённого `seed`, кнопки `✕ Авто-WD14` и сброса промпта)
  - `cargo clippy --workspace --all-targets -- -D warnings` — **PASS** (0 предупреждений)
  - `cargo test --workspace` — **415 passed, 0 failed, 4 ignored** (добавлены unit-тесты для раздельного WD14-кадра и плотного SDXL-зума, 1-проходного `soft_blur_px`, `VAEDecodeTiled`, расширенного словаря WD14 и `extract_vae_decode_tiled_keys`)
  - `cargo build --release -p miko-server` — **PASS** (65s)
  - `.\target\release\miko-studio-rs.exe --base-dir <tmp> --no-auto-setup --no-browser --self-check` — **SELF_CHECK OK** (`startup_ms=20`)
- **NEXT:** Готово к живому тесту пользователем (перезапустить `start_rust_studio.bat` и проверить ретушь на реальной странице). Опционально: `RT-9` по отдельному решению владельца.
<!-- END CP-021 -->
