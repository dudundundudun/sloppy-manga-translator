# Независимое исследование: экосистема десенсоринга, аудит кода Miko и дорожная карта (27.12.2026)

> Дополняет лабораторные замеры узких полос в [README.md](README.md) и [measurements.csv](measurements.csv).  
> Полный план реализации с частыми чекпоинтами находится в [RETOUCH_HANDOFF.md](../RETOUCH_HANDOFF.md) и [RETOUCH_CHECKPOINTS.md](../RETOUCH_CHECKPOINTS.md).

## 1. Главные выводы

1. **Сильные стороны Miko-chan Manga Studio (уже лучше большинства специализированных утилит):**
   - Строгий инвариант `changed_outside_a == 0` и неразрушающий стек PNG-слоёв без потерь (`MA-10`), с мгновенным откатом.
   - Единая студия: перевод, очистка бабблов, вёрстка и ретушь живут на одной чистой основе (`redraw_store::prepare_page_canvas`).
   - Встроенный адаптивный `Crop & Stitch` (`288..640 → ~1024 px`), разбиение далёких панелей до 6 кластеров (`split_mask_into_comfy_clusters`), ручная рамка «Кадр» (`context_rect`), авто-детект `Fooocus Inpaint` / `DifferentialDiffusion` / `CLIPSetLastLayer(-2)` и безопасный авто-промпт WD14 (`clean_wd14_tags_for_decensor`).
   - Строгий контроль памяти на RTX 5070 Ti (16 ГБ VRAM) + 32 ГБ RAM.

2. **Критическая находка в нашем коде (не затронутая в отчёте ChatGPT):**
   - В `crates/miko-server/src/ai/comfyui/graph.rs` (`prepare_comfy_inputs_with_context`, ~L1054–1068) `inpaint_laplace_sor` **полностью стирает пиксели внутри маски для ВСЕХ режимов — включая «Мозаику» (`occluded_region: true`) и полупрозрачные полосы!**
   - В `crates/miko-server/src/ai/artist.rs` (~L896–905) при наличии Fooocus `effective_denoise` принудительно выставляется в `1.0` для любого запроса `>= 0.85`.
   - В других сильных программах (DeepMosaics, Hent-AI + `4x_FatalPixels`, Camelia, ComfyUI-воркфлоу с ControlNet Tile/Blur) **мозаика и полупрозрачные полосы никогда не стираются в ноль**, потому что в них сохранены реальные цвета, тени, силуэты и часть контуров.

3. **Остальные ключевые пробелы Miko по сравнению с лучшими практиками 2025–2026:**
   - Нет покластерной обработки `512×512` в `Fast (Anime-LaMa)` (подтверждено тестом ChatGPT: ошибка 40,61 vs 17,48).
   - Нет пост-выравнивания низкой частоты (Wavelet / Low-Frequency Color Match) и принудительного ч/б режима после SDXL VAE (убирает «заплатки» оттенка на бумаге манги и коже манхвы).
   - Грубые маски `160×160` от `YOLOv11m-seg` расширяются `dilate_ellipse(..., 2)` без пиксельного уточнения (`YOLO → Pixel Snap`), что съедает просветы между тонкими полосами.
   - Закреплённый граф `sdxl_inpaint_v1` не поддерживает опциональные **LoRA** (decensor/screentone), **NoobAI-XL v-pred** (`ModelSamplingDiscrete`), **ControlNet (Tile/Blur, Lineart Anime)** и универсальный сэмплер **LanPaint**.
   - Нет кисти «Вернуть исходное» (Partial Undo) на этапе предпросмотра варианта (как в BallonsTranslator / Krita), и есть гонка в `rstSelectVariant` (`web_studio.html`).
   - Не задействованы возможности RTX 5070 Ti (16 ГБ, Blackwell FP8): опциональные локальные ONNX-модели (**Manga-Inpaint**, **ONNX-демозаикер**, **SAM 2.1** — `models/sam2.1_b.pt` уже есть на диске) и второй ComfyUI-профиль под Edit-модели нового поколения (**`Qwen-Image-Edit` FP8 + 4-step Lightning LoRA**, **`FLUX.1-Fill-dev` FP8**).

## 2. Матрица 4 поколений программ десенсоринга

| Поколение | Представители | Что берём в Miko |
| :--- | :--- | :--- |
| **1-е (GAN / U-Net / ESRGAN)** | DeepCreamPy, Hent-AI, DeepMosaics, Ladecensor (`4x_FatalPixels`) | Чёткое разделение пайплайнов «сплошная полоса» vs «мозаика»; демозаика как перевод/восстановление сигнала, а не закрашивание дыры. |
| **2-е (Сегментация + LaMa/Manga)** | Er0manga (`Er0mangaSeg` + `Er0mangaInpaint`), Camelia, IOPaint (`LaMa`, `Manga`, `MI-GAN`, `MAT`), BallonsTranslator | Локальный покластерный `CROP` для LaMa; отдельный режим для полупрозрачных полос; кисть частичного возврата исходника; спец-модели для скринтонов. |
| **3-е (SDXL/Illustrious + UX)** | Krita AI Diffusion, ComfyUI (`CropAndStitch`, `Fooocus`, `BrushNet`, `LanPaint`, `ControlNet Tile/Lineart`, `LoRA`, `Wavelet ColorMatch`) | Нестирающая подготовка для мозаики (`Gaussian smooth` + `denoise 0.60–0.75` + `Tile`), `Wavelet ColorMatch` + ч/б lock в Rust, опциональные `LoRA`, `NoobAI v-pred`, `ControlNet`, `LanPaint`. |
| **4-е (Edit-модели 2025–2026 + SAM 2.1)** | `Qwen-Image-Edit` (FP8 + Lightning), `FLUX.1-Fill` / `Kontext` (FP8/GGUF), `SAM 2.1` | Клик-сегментация наклеек/засветов (`SAM 2.1`) и второй ComfyUI-профиль под цветную манхву и «световые мечи» на RTX 5070 Ti 16 ГБ VRAM. |
