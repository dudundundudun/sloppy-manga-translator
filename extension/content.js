/**
 * Content Script (v6.1.0) — Локальный и облачный AI-переводчик Манги / Манхвы / Маньхуа
 *
 * Ключевые улучшения v6.1.0:
 * 1. Изоляция панели и бейджей в закрытом Shadow DOM (mode: "closed") + WeakMap вместо expando на <img>.
 * 2. Полный отказ от хранения unslothApiKey в chrome.storage и Light DOM (write-only поле + clear_api_key).
 * 3. Проверка e.isTrusted на чувствительных кнопках/горячих клавишах и полный cleanup при ре-инжекции.
 */

(() => {
  let wasPanelOpen = false;
  if (typeof window.__mtCleanup === "function") {
    try {
      const prevState = window.__mtCleanup();
      wasPanelOpen = Boolean(prevState && prevState.open);
    } catch (_) {}
  }

  const oldHost = document.getElementById("mt-studio-shadow-host");
  if (oldHost) oldHost.remove();
  const oldPanel = document.getElementById("mt-floating-panel");
  if (oldPanel) {
    wasPanelOpen = wasPanelOpen || oldPanel.classList.contains("mt-open");
    oldPanel.remove();
  }
  const oldFab = document.getElementById("mt-fab-launcher");
  if (oldFab) oldFab.remove();
  const oldBadges = document.getElementById("mt-badges-layer");
  if (oldBadges) oldBadges.remove();
  const oldStyle = document.getElementById("mt-floating-styles");
  if (oldStyle) oldStyle.remove();

  const MIN_WIDTH = 280;
  const MIN_HEIGHT = 350;

  const DEFAULT_SETTINGS = {
    lang: "auto",
    readingDirection: "auto",
    targetLang: "en",
    model: "auto",
    lastLocalModel: "",
    pipelineMode: "balanced",
    translationProfile: "balanced",
    useImageContext: false,
    antiCensorshipPrompt: false,
    preflightNsfwSplit: true,
    cloudOnlyNoLocalFallback: false,
    uppercase: false,
    minFontSize: 12,
    maxFontSize: 32,
    overflowMode: "shrink",
    textFilterMode: "dialogue_only",
    skipSighs: true,
    skipSfx: true,
    detectFreeText: false,
    minTextLength: 2,
    autoSaveWeb: true,
    webSaveDir: "",
    unslothUrl: "https://moduleapi.pro/v1",
    hideFab: false,
    minimized: false,
    panelPos: null,
  };

  let settings = { ...DEFAULT_SETTINGS };
  let availableModelsCache = [];
  let resolvedServerModel = "";
  let serverHasApiKey = false;
  let serverMaskedApiKey = "";
  let activeServerBaseUrl = "http://127.0.0.1:8000";
  let showingOriginal = false;
  let folderPollTimer = null;
  let pullPollTimer = null;
  let isCheckingServer = false;
  let pendingForceRefresh = false;
  let modelSwitchSeq = 0;
  let isModelSwitching = false;
  let pageBatchRunning = false;
  let pageStopRequested = false;
  let activeTranslateRequestId = null;

  const imgStateMap = new WeakMap();
  const activeObjectUrls = new Set();

  function getMediaState(el) {
    let st = imgStateMap.get(el);
    if (!st) {
      st = {
        originalSrc: "",
        originalSrcset: "",
        originalBase64: "",
        originalBlobUrl: "",
        translatedDataUrl: "",
        translatedObjectUrl: "",
        translated: false,
        busy: false,
        pageIndex: 0,
        isCanvas: el?.tagName === "CANVAS",
        pictureSrcsets: null,
        listeners: [],
      };
      imgStateMap.set(el, st);
    }
    return st;
  }

  function revokeManagedUrl(url) {
    if (!url || typeof url !== "string" || !url.startsWith("blob:")) return;
    if (activeObjectUrls.has(url)) {
      activeObjectUrls.delete(url);
    }
    try {
      URL.revokeObjectURL(url);
    } catch (_) {}
  }

  function dataUrlToBlobUrl(dataUrl) {
    if (!dataUrl || typeof dataUrl !== "string") return "";
    try {
      const commaIdx = dataUrl.indexOf(",");
      if (commaIdx === -1) return dataUrl;
      const meta = dataUrl.slice(5, commaIdx);
      const mime = (meta.split(";")[0] || "image/webp").trim() || "image/webp";
      const binStr = atob(dataUrl.slice(commaIdx + 1));
      const bytes = new Uint8Array(binStr.length);
      for (let i = 0; i < binStr.length; i++) {
        bytes[i] = binStr.charCodeAt(i);
      }
      const blob = new Blob([bytes], { type: mime });
      const objUrl = URL.createObjectURL(blob);
      activeObjectUrls.add(objUrl);
      return objUrl;
    } catch (_) {
      return dataUrl;
    }
  }

  function normalizePipelineMode(mode) {
    const m = String(mode || "balanced").trim().toLowerCase();
    return (m === "ultra" || m === "accuracy" || m === "hq" || m === "max" || m === "high") ? "ultra" : "balanced";
  }

  function migrateAndLoadSettings(onLoaded) {
    if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
      try {
        chrome.storage.local.remove("mt_unsloth_key");
      } catch (_) {}
      chrome.storage.local.get(
        [
          "mt_source_lang",
          "mt_reading_direction",
          "mt_target_lang",
          "mt_model_v8",
          "mt_last_local_model",
          "mt_pipeline_mode",
          "mt_translation_profile",
          "mt_use_image_context",
          "mt_anti_censorship_prompt",
          "mt_preflight_nsfw_split",
          "mt_cloud_only_no_local_fallback",
          "mt_uppercase",
          "mt_min_font_size",
          "mt_max_font_size",
          "mt_overflow_mode",
          "mt_text_filter_mode",
          "mt_skip_sighs",
          "mt_skip_sfx",
          "mt_detect_free_text",
          "mt_min_text_length",
          "mt_auto_save_web",
          "mt_web_save_dir",
          "mt_unsloth_url",
          "mt_hide_fab",
          "mt_minimized",
          "mt_panel_pos",
        ],
        (stored) => {
          const s = stored || {};
          settings.lang = s.mt_source_lang || DEFAULT_SETTINGS.lang;
          settings.readingDirection = ["auto","rtl","ltr"].includes(s.mt_reading_direction) ? s.mt_reading_direction : "auto";
          settings.targetLang = s.mt_target_lang || DEFAULT_SETTINGS.targetLang;
          settings.model = s.mt_model_v8 || DEFAULT_SETTINGS.model;
          settings.lastLocalModel = s.mt_last_local_model || "";
          settings.pipelineMode = normalizePipelineMode(s.mt_pipeline_mode || DEFAULT_SETTINGS.pipelineMode);
          settings.translationProfile = ["eco_book", "balanced", "turbo", "local_only"].includes(s.mt_translation_profile)
            ? s.mt_translation_profile
            : DEFAULT_SETTINGS.translationProfile;
          settings.useImageContext =
            s.mt_use_image_context !== undefined ? Boolean(s.mt_use_image_context) : false;
          settings.antiCensorshipPrompt =
            s.mt_anti_censorship_prompt !== undefined ? Boolean(s.mt_anti_censorship_prompt) : false;
          settings.preflightNsfwSplit =
            s.mt_preflight_nsfw_split !== undefined ? Boolean(s.mt_preflight_nsfw_split) : true;
          settings.cloudOnlyNoLocalFallback =
            s.mt_cloud_only_no_local_fallback !== undefined ? Boolean(s.mt_cloud_only_no_local_fallback) : false;
          settings.uppercase =
            s.mt_uppercase !== undefined ? Boolean(s.mt_uppercase) : DEFAULT_SETTINGS.uppercase;
          settings.minFontSize =
            parseInt(String(s.mt_min_font_size || DEFAULT_SETTINGS.minFontSize), 10) || 12;
          settings.maxFontSize =
            parseInt(String(s.mt_max_font_size || DEFAULT_SETTINGS.maxFontSize), 10) || 32;
          settings.overflowMode = s.mt_overflow_mode || "shrink";
          settings.textFilterMode = s.mt_text_filter_mode || "dialogue_only";
          settings.skipSighs = s.mt_skip_sighs !== undefined ? Boolean(s.mt_skip_sighs) : true;
          settings.skipSfx = s.mt_skip_sfx !== undefined ? Boolean(s.mt_skip_sfx) : true;
          settings.detectFreeText =
            s.mt_detect_free_text !== undefined ? Boolean(s.mt_detect_free_text) : false;
          settings.minTextLength = parseInt(String(s.mt_min_text_length || 2), 10) || 2;
          settings.autoSaveWeb =
            s.mt_auto_save_web !== undefined ? Boolean(s.mt_auto_save_web) : true;
          settings.webSaveDir = s.mt_web_save_dir || "";
          settings.unslothUrl = s.mt_unsloth_url || DEFAULT_SETTINGS.unslothUrl;
          settings.hideFab = Boolean(s.mt_hide_fab);
          settings.minimized = Boolean(s.mt_minimized);
          settings.panelPos = s.mt_panel_pos || null;
          if (typeof onLoaded === "function") onLoaded();
        }
      );
    } else if (typeof onLoaded === "function") {
      onLoaded();
    }
  }

  function saveLocalSettings() {
    if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
      try {
        chrome.storage.local.set({
          mt_source_lang: settings.lang,
          mt_reading_direction: settings.readingDirection,
          mt_target_lang: settings.targetLang,
          mt_model_v8: settings.model,
          mt_last_local_model: settings.lastLocalModel || "",
          mt_pipeline_mode: settings.pipelineMode || "balanced",
          mt_translation_profile: settings.translationProfile || "balanced",
          mt_use_image_context: Boolean(settings.useImageContext),
          mt_anti_censorship_prompt: Boolean(settings.antiCensorshipPrompt),
          mt_preflight_nsfw_split: Boolean(settings.preflightNsfwSplit),
          mt_cloud_only_no_local_fallback: Boolean(settings.cloudOnlyNoLocalFallback),
          mt_uppercase: Boolean(settings.uppercase),
          mt_min_font_size: Number(settings.minFontSize) || 12,
          mt_max_font_size: Number(settings.maxFontSize) || 32,
          mt_overflow_mode: settings.overflowMode || "shrink",
          mt_text_filter_mode: settings.textFilterMode || "dialogue_only",
          mt_skip_sighs: Boolean(settings.skipSighs),
          mt_skip_sfx: Boolean(settings.skipSfx),
          mt_detect_free_text: Boolean(settings.detectFreeText),
          mt_min_text_length: Number(settings.minTextLength) || 2,
          mt_auto_save_web: Boolean(settings.autoSaveWeb),
          mt_web_save_dir: settings.webSaveDir || "",
          mt_unsloth_url: settings.unslothUrl,
          mt_hide_fab: Boolean(settings.hideFab),
          mt_minimized: Boolean(settings.minimized),
          mt_panel_pos: settings.panelPos || null,
        });
      } catch (_) {}
    }
  }

  function safeSendMessage(payload) {
    return new Promise((resolve) => {
      try {
        if (!chrome || !chrome.runtime || !chrome.runtime.id) {
          resolve({
            ok: false,
            error: "Расширение было обновлено. Обновите вкладку (F5).",
          });
          return;
        }
        chrome.runtime.sendMessage(payload, (response) => {
          if (chrome.runtime.lastError) {
            resolve({
              ok: false,
              error: chrome.runtime.lastError.message || "Ошибка связи с фоновым скриптом",
            });
            return;
          }
          resolve(response || { ok: false, error: "Пустой ответ от фонового скрипта" });
        });
      } catch (err) {
        resolve({
          ok: false,
          error: err && err.message ? err.message : "Контекст расширения недействителен (нажмите F5)",
        });
      }
    });
  }

  function triggerCustomProtocol(url) {
    const a = document.createElement("a");
    a.href = url;
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => a.remove(), 500);
  }

  const shadowHost = document.createElement("div");
  shadowHost.id = "mt-studio-shadow-host";
  shadowHost.style.cssText = "all: initial; position: static; z-index: 2147483647;";
  (document.body || document.documentElement).appendChild(shadowHost);
  const uiRoot = shadowHost.attachShadow({ mode: "closed" });
  const $mt = (id) => uiRoot.getElementById(id);

  const style = document.createElement("style");
  style.id = "mt-floating-styles";
  style.textContent = `
    #mt-floating-panel {
      color-scheme: dark;
      position: fixed;
      top: 14px;
      right: 18px;
      z-index: 2147483647;
      display: none;
      flex-direction: column;
      background: rgba(15, 16, 24, 0.98);
      color: #f3f4f6;
      border-radius: 14px;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 13px;
      box-shadow: 0 16px 42px rgba(0, 0, 0, 0.78);
      border: 1px solid rgba(255, 255, 255, 0.22);
      backdrop-filter: blur(16px);
      width: min(356px, calc(100vw - 16px));
      max-width: calc(100vw - 16px);
      box-sizing: border-box;
      max-height: calc(100vh - 28px);
      overflow: hidden;
      user-select: none;
    }
    @media (max-width: 400px) {
      #mt-floating-panel {
        right: 8px;
      }
    }
    #mt-floating-panel.mt-open {
      display: flex !important;
    }
    #mt-floating-panel.mt-minimized {
      width: 268px;
    }
    #mt-floating-panel.mt-minimized #mt-panel-body {
      display: none !important;
    }
    .mt-header-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid rgba(255, 255, 255, 0.1);
      padding: 10px 13px 8px 13px;
      cursor: grab;
      background: rgba(255, 255, 255, 0.02);
      flex-shrink: 0;
    }
    .mt-header-row:active {
      cursor: grabbing;
    }
    #mt-floating-panel.mt-minimized .mt-header-row {
      border-bottom: none;
      padding-bottom: 10px;
    }
    #mt-panel-body {
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding: 10px 14px 13px 14px;
      overflow-y: auto;
      max-height: calc(100vh - 76px);
      scrollbar-width: thin;
      scrollbar-color: rgba(129, 140, 248, 0.4) transparent;
    }
    .mt-title {
      font-weight: 700;
      font-size: 13px;
      color: #a5b4fc;
      display: flex;
      align-items: center;
      gap: 7px;
      pointer-events: none;
    }
    .mt-ver-tag {
      font-size: 11px;
      font-weight: 700;
      padding: 1px 5px;
      border-radius: 5px;
      background: rgba(99, 102, 241, 0.25);
      color: #c7d2fe;
      border: 1px solid rgba(129, 140, 248, 0.35);
    }
    .mt-server-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: #ef4444;
      display: inline-block;
      box-shadow: 0 0 6px #ef4444;
      flex-shrink: 0;
    }
    .mt-server-dot.online {
      background: #22c55e;
      box-shadow: 0 0 8px #22c55e;
    }
    .mt-icon-btn {
      background: rgba(255, 255, 255, 0.08);
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: #e5e7eb;
      border-radius: 6px;
      padding: 3px 7px;
      cursor: pointer;
      font-size: 12px;
      line-height: 1.2;
      transition: background 0.15s, border-color 0.15s;
    }
    .mt-icon-btn:hover {
      background: rgba(255, 255, 255, 0.18);
      border-color: rgba(255, 255, 255, 0.3);
    }
    .mt-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .mt-label {
      font-size: 11.5px;
      color: #9ca3af;
      white-space: nowrap;
    }
    .mt-select, .mt-input {
      background: #1c1d29;
      color: #fff;
      border: 1px solid rgba(255, 255, 255, 0.3);
      border-radius: 7px;
      padding: 5px 8px;
      font-size: 12px;
      outline: none;
      flex: 1;
      min-width: 0;
      cursor: pointer;
      pointer-events: auto !important;
    }
    .mt-select:focus, .mt-input:focus {
      border-color: #818cf8;
    }
    .mt-select:focus-visible,
    .mt-input:focus-visible,
    .mt-model-search:focus-visible,
    .mt-btn:focus-visible,
    .mt-icon-btn:focus-visible,
    .mt-pill-btn:focus-visible,
    .mt-model-item:focus-visible,
    #mt-active-model-bar:focus-visible {
      outline: 2px solid #a5b4fc;
      outline-offset: 2px;
    }
    .mt-input {
      cursor: text;
      user-select: text;
    }
    /* Карточка выбора активной модели */
    #mt-active-model-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      background: linear-gradient(135deg, rgba(30, 32, 48, 0.95), rgba(22, 24, 36, 0.95));
      border: 1px solid rgba(129, 140, 248, 0.35);
      border-radius: 9px;
      padding: 7px 10px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    #mt-active-model-bar:hover {
      border-color: #818cf8;
      background: linear-gradient(135deg, rgba(40, 43, 66, 0.98), rgba(26, 28, 44, 0.98));
    }
    #mt-active-model-bar.mt-open {
      border-color: #a5b4fc;
      box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25);
    }
    .mt-model-bar-left {
      display: flex;
      flex-direction: column;
      gap: 2px;
      min-width: 0;
      flex: 1;
    }
    .mt-model-bar-top {
      display: flex;
      align-items: center;
      gap: 6px;
      min-width: 0;
    }
    .mt-provider-badge {
      font-size: 11px;
      font-weight: 700;
      padding: 1.5px 6px;
      border-radius: 5px;
      text-transform: uppercase;
      letter-spacing: 0.3px;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .mt-provider-badge.auto {
      background: rgba(99, 102, 241, 0.3);
      color: #c7d2fe;
      border: 1px solid rgba(129, 140, 248, 0.45);
    }
    .mt-provider-badge.cloud {
      background: rgba(16, 185, 129, 0.25);
      color: #6ee7b7;
      border: 1px solid rgba(52, 211, 153, 0.45);
    }
    .mt-provider-badge.ollama {
      background: rgba(245, 158, 11, 0.25);
      color: #fcd34d;
      border: 1px solid rgba(251, 191, 36, 0.45);
    }
    #mt-active-model-title {
      font-size: 12px;
      font-weight: 700;
      color: #f9fafb;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    #mt-active-model-sub {
      font-size: 11.5px;
      color: #b4bcd0;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .mt-model-bar-chevron {
      font-size: 11px;
      color: #a5b4fc;
      font-weight: 700;
      padding: 2px 5px;
      border-radius: 5px;
      background: rgba(255, 255, 255, 0.06);
      flex-shrink: 0;
    }
    /* Быстрые пресет-кнопки */
    .mt-provider-pills {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 4px;
      width: 100%;
    }
    .mt-pill-btn {
      background: rgba(255, 255, 255, 0.06);
      color: #d1d5db;
      border: 1px solid rgba(255, 255, 255, 0.16);
      border-radius: 7px;
      padding: 5px 3px;
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
      text-align: center;
      transition: all 0.15s ease;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .mt-pill-btn:hover:not(:disabled) {
      background: rgba(255, 255, 255, 0.15);
      border-color: rgba(255, 255, 255, 0.28);
    }
    .mt-pill-btn:disabled {
      opacity: 0.55;
      cursor: wait;
    }
    .mt-pill-btn.active {
      background: rgba(79, 70, 229, 0.42);
      border-color: #818cf8;
      color: #ffffff;
      box-shadow: 0 0 10px rgba(99, 102, 241, 0.3);
    }
    .mt-pill-btn.flash.active {
      background: rgba(14, 165, 233, 0.38);
      border-color: #38bdf8;
      color: #ffffff;
      box-shadow: 0 0 10px rgba(56, 189, 248, 0.28);
    }
    .mt-pill-btn.pro.active {
      background: rgba(5, 150, 105, 0.44);
      border-color: #34d399;
      color: #ffffff;
      box-shadow: 0 0 10px rgba(52, 211, 153, 0.28);
    }
    .mt-pill-btn.grok.active {
      background: rgba(236, 72, 153, 0.38);
      border-color: #f472b6;
      color: #ffffff;
      box-shadow: 0 0 10px rgba(244, 114, 182, 0.28);
    }
    .mt-pill-btn.local.active {
      background: rgba(217, 119, 6, 0.42);
      border-color: #fbbf24;
      color: #ffffff;
      box-shadow: 0 0 10px rgba(251, 191, 36, 0.28);
    }
    /* Выпадающий список моделей с категориями и поиском */
    #mt-custom-model-picker {
      display: none;
      flex-direction: column;
      gap: 5px;
      max-height: 235px;
      overflow-y: auto;
      background: #12131c;
      border: 1px solid rgba(129, 140, 248, 0.35);
      border-radius: 9px;
      padding: 7px;
      scrollbar-width: thin;
    }
    .mt-model-search {
      background: #1b1c28;
      color: #f3f4f6;
      border: 1px solid rgba(255, 255, 255, 0.18);
      border-radius: 6px;
      padding: 5px 8px;
      font-size: 11.5px;
      outline: none;
      width: 100%;
      box-sizing: border-box;
      margin-bottom: 2px;
      user-select: text;
    }
    .mt-model-search:focus {
      border-color: #818cf8;
    }
    .mt-model-group-title {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.4px;
      color: #b4bcd0;
      padding: 4px 4px 2px 4px;
      border-top: 1px solid rgba(255, 255, 255, 0.07);
      margin-top: 2px;
    }
    .mt-model-group-title:first-of-type {
      border-top: none;
      margin-top: 0;
    }
    .mt-model-item {
      background: rgba(255, 255, 255, 0.04);
      color: #f3f4f6;
      border: 1px solid transparent;
      border-radius: 6px;
      padding: 6px 8px;
      font-size: 11.5px;
      text-align: left;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      transition: background 0.12s, border-color 0.12s;
    }
    .mt-model-item:hover {
      background: rgba(99, 102, 241, 0.24);
      border-color: rgba(129, 140, 248, 0.45);
    }
    .mt-model-item.selected {
      background: rgba(79, 70, 229, 0.36);
      border-color: #818cf8;
      font-weight: 600;
    }
    .mt-model-item.downloadable {
      background: rgba(245, 158, 11, 0.08);
      border-color: rgba(245, 158, 11, 0.22);
      color: #fde68a;
    }
    .mt-model-item.downloadable:hover {
      background: rgba(245, 158, 11, 0.2);
      border-color: rgba(251, 191, 36, 0.5);
    }
    .mt-model-item-name {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      flex: 1;
    }
    .mt-model-item-tag {
      font-size: 11px;
      padding: 1px 5px;
      border-radius: 4px;
      background: rgba(255, 255, 255, 0.1);
      color: #d1d5db;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .mt-btn {
      background: linear-gradient(135deg, #6366f1, #4f46e5);
      color: #fff;
      border: none;
      border-radius: 8px;
      padding: 8px 10px;
      font-weight: 600;
      font-size: 12.5px;
      cursor: pointer;
      transition: opacity 0.15s, transform 0.1s;
      text-align: center;
    }
    .mt-btn:hover:not(:disabled) { opacity: 0.93; }
    .mt-btn:active:not(:disabled) { transform: scale(0.98); }
    .mt-btn:disabled { opacity: 0.55; cursor: not-allowed; }
    .mt-btn.secondary {
      background: rgba(255, 255, 255, 0.1);
      font-weight: 500;
    }
    .mt-btn.danger {
      background: linear-gradient(135deg, #dc2626, #b91c1c);
      color: #fff;
    }
    .mt-btn.folder {
      background: linear-gradient(135deg, #059669, #047857);
    }
    .mt-btn.server-start {
      background: linear-gradient(135deg, #ea580c, #c2410c);
    }
    .mt-status {
      font-size: 11.5px;
      color: #d1d5db;
      text-align: center;
      min-height: 16px;
      word-break: break-word;
      padding-top: 2px;
    }
    #mt-settings-drawer {
      display: none;
      flex-direction: column;
      gap: 7px;
      background: rgba(0, 0, 0, 0.38);
      padding: 9px;
      border-radius: 9px;
      border: 1px solid rgba(255, 255, 255, 0.1);
      margin-top: 2px;
    }
    .mt-progress-box {
      display: none;
      flex-direction: column;
      gap: 5px;
      background: rgba(255, 255, 255, 0.06);
      padding: 7px 9px;
      border-radius: 8px;
      font-size: 11px;
      border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .mt-progress-bar-bg {
      width: 100%;
      height: 6px;
      background: rgba(255, 255, 255, 0.15);
      border-radius: 4px;
      overflow: hidden;
    }
    .mt-progress-bar-fill {
      width: 0%;
      height: 100%;
      background: #10b981;
      transition: width 0.25s ease;
    }
    #mt-badges-layer {
      position: fixed !important;
      top: 0 !important;
      left: 0 !important;
      width: 0 !important;
      height: 0 !important;
      overflow: visible !important;
      z-index: 2147483640 !important;
      pointer-events: none !important;
    }
    .mt-translate-badge {
      position: fixed !important;
      top: -9999px;
      right: auto;
      z-index: 2147483640 !important;
      background: rgba(17, 24, 39, 0.9) !important;
      color: #fff !important;
      border: 1px solid rgba(255, 255, 255, 0.25) !important;
      border-radius: 7px !important;
      padding: 5px 10px !important;
      font-size: 12px !important;
      font-weight: 600 !important;
      line-height: 1.2 !important;
      cursor: pointer !important;
      opacity: 0;
      pointer-events: none !important;
      transition: opacity 0.18s ease !important;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.5) !important;
    }
    .mt-translate-badge.mt-visible,
    .mt-translate-badge:hover,
    .mt-translate-badge.mt-loading,
    .mt-translate-badge.mt-error {
      opacity: 1 !important;
      pointer-events: auto !important;
    }
    #mt-fab-launcher {
      position: fixed !important;
      bottom: 18px !important;
      right: 18px !important;
      z-index: 2147483646 !important;
      display: flex !important;
      align-items: center !important;
      gap: 6px !important;
      background: linear-gradient(135deg, #4f46e5, #6366f1) !important;
      color: #ffffff !important;
      border: 1px solid rgba(255, 255, 255, 0.28) !important;
      border-radius: 999px !important;
      padding: 8px 13px !important;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
      font-size: 12.5px !important;
      font-weight: 700 !important;
      cursor: pointer !important;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.6) !important;
      opacity: 0.88 !important;
      transition: opacity 0.15s ease, transform 0.15s ease !important;
      user-select: none !important;
    }
    #mt-fab-launcher:hover {
      opacity: 1 !important;
      transform: translateY(-1px) scale(1.03) !important;
    }
    #mt-fab-launcher.mt-hidden {
      display: none !important;
    }
  `;
  uiRoot.appendChild(style);

  const extVersion =
    (typeof chrome !== "undefined" &&
      chrome.runtime &&
      typeof chrome.runtime.getManifest === "function" &&
      chrome.runtime.getManifest().version) ||
    "7.4.0";

  const panel = document.createElement("div");
  panel.id = "mt-floating-panel";
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-label", "Панель Manga Translator");
  panel.innerHTML = `
    <div id="mt-header-drag" class="mt-header-row" title="Перетащите за шапку в удобное место экрана">
      <div class="mt-title">
        <span id="mt-server-dot" class="mt-server-dot" title="Статус локального сервера"></span>
        <span>Manga Translator</span>
        <span class="mt-ver-tag">v${extVersion}</span>
      </div>
      <div style="display:flex; gap:4px;">
        <button id="mt-web-ui-btn" type="button" class="mt-icon-btn" aria-label="Открыть локальную Веб-Студию" title="Открыть локальную Веб-Студию (http://127.0.0.1:8000/)">🌐</button>
        <button id="mt-refresh-btn" type="button" class="mt-icon-btn" aria-label="Обновить статус и список моделей" title="Обновить статус и список моделей">🔄</button>
        <button id="mt-settings-toggle" type="button" class="mt-icon-btn" aria-label="Настройки перевода" title="Настройки API, шрифта, фильтрации и сохранений">⚙️</button>
        <button id="mt-minimize-btn" type="button" class="mt-icon-btn" aria-label="Свернуть или развернуть панель" title="Свернуть/развернуть панель">—</button>
        <button id="mt-close-panel-btn" type="button" class="mt-icon-btn" aria-label="Скрыть панель" title="Скрыть окно (Esc)">✕</button>
      </div>
    </div>

    <div id="mt-panel-body">
      <div class="mt-row">
        <label class="mt-label" for="mt-source-lang">Языки:</label>
        <select id="mt-source-lang" class="mt-select" aria-label="Язык оригинала" title="Язык оригинала">
          <option value="auto">Авто · OCR JA</option>
          <option value="ja">🇯🇵 Японский</option>
          <option value="ko">⚠ Корейский</option>
          <option value="zh">⚠ Китайский</option>
        </select>
        <span style="color:#9ca3af; font-size:12px;" aria-hidden="true">→</span>
        <select id="mt-target-lang" class="mt-select" aria-label="Язык перевода" title="Язык перевода">
          <option value="en">🇬🇧 English</option>
          <option value="ru">🇷🇺 Русский</option>
          <option value="romaji">🔤 Romaji</option>
        </select>
      </div>
      <div class="mt-row">
        <label class="mt-label" for="mt-reading">Порядок реплик</label>
        <select id="mt-reading" class="mt-select">
          <option value="auto">По языку</option>
          <option value="rtl">Справа налево</option>
          <option value="ltr">Слева направо</option>
        </select>
      </div>
      <div id="mt-ocr-advice" role="status" style="font-size:12px;line-height:1.45;margin-bottom:8px"></div>

      <div class="mt-row">
        <label class="mt-label" for="mt-pipeline-mode">Режим:</label>
        <select id="mt-pipeline-mode" class="mt-select" title="Режим работы пайплайна (Стандарт / Максимум HQ)">
          <option value="balanced">⚖️ Стандарт (Быстрый и чистый)</option>
          <option value="ultra">💎 Максимум (HQ + Deep Redraw)</option>
        </select>
      </div>

      <!-- Карточка текущей ИИ-модели -->
      <div id="mt-active-model-bar" role="button" tabindex="0" aria-expanded="false" aria-controls="mt-custom-model-picker" title="Нажмите, чтобы выбрать любую облачную или локальную ИИ-модель">
        <div class="mt-model-bar-left">
          <div class="mt-model-bar-top">
            <span id="mt-provider-badge" class="mt-provider-badge auto">✨ АВТО</span>
            <span id="mt-active-model-title">Автовыбор лучшей модели</span>
          </div>
          <div id="mt-active-model-sub">Проверка доступных моделей...</div>
        </div>
        <span id="mt-model-chevron" class="mt-model-bar-chevron" aria-hidden="true">📋 ▾</span>
      </div>

      <!-- 5 четких кнопок быстрого переключения без конфликтов подсветки -->
      <div class="mt-provider-pills">
        <button id="mt-pill-auto" type="button" class="mt-pill-btn" title="Автоматический выбор лучшей доступной модели">✨ Авто</button>
        <button id="mt-pill-flash" type="button" class="mt-pill-btn flash" title="DeepSeek V4 Flash — быстрый и экономный облачный перевод">⚡ Flash</button>
        <button id="mt-pill-pro" type="button" class="mt-pill-btn pro" title="DeepSeek V4 Pro — максимальное литературное качество">🧠 Pro</button>
        <button id="mt-pill-grok" type="button" class="mt-pill-btn grok" title="Grok 18+ (вся манга только в облаке без Ollama)">🚀 Grok</button>
        <button id="mt-pill-local" type="button" class="mt-pill-btn local" title="Локальная модель Ollama (100% на вашей видеокарте без цензуры)">🦙 Лок.</button>
      </div>

      <!-- Выпадающий список всех моделей с поиском и категориями -->
      <div id="mt-custom-model-picker">
        <input id="mt-model-search-input" aria-label="Поиск модели перевода" class="mt-model-search" type="text" placeholder="🔍 Поиск модели (qwen, shisa, deepseek, gemma)..." />
        <div id="mt-model-list-items" style="display:flex; flex-direction:column; gap:4px;"></div>
      </div>

      <!-- Прогресс скачивания локальной модели Ollama -->
      <div id="mt-pull-progress-wrap" class="mt-progress-box">
        <div id="mt-pull-progress-text">📥 Скачивание модели в Ollama...</div>
        <div class="mt-progress-bar-bg"><div id="mt-pull-progress-fill" class="mt-progress-bar-fill" style="background:#f59e0b;"></div></div>
      </div>

      <button id="mt-start-server-btn" class="mt-btn server-start" style="display:none;">
        🚀 Запустить локальный сервер
      </button>

      <div style="display:flex; gap:6px;">
        <button id="mt-translate-all-btn" class="mt-btn" style="flex:1;" title="Перевести все страницы манги на вкладке (Alt+T)">⚡ Перевести стр. (Alt+T)</button>
        <button id="mt-translate-viewport-btn" class="mt-btn secondary" title="Перевести только кадры, которые сейчас видны на экране">🎯 Кадр</button>
        <button id="mt-stop-page-btn" class="mt-btn danger" style="display:none;" title="Остановить пакетный перевод текущей страницы">⏹ Стоп</button>
      </div>

      <div id="mt-page-progress-wrap" class="mt-progress-box">
        <div id="mt-page-progress-text">Перевод страниц...</div>
        <div class="mt-progress-bar-bg"><div id="mt-page-progress-fill" class="mt-progress-bar-fill" style="background:#6366f1;"></div></div>
      </div>

      <div style="display:flex; gap:6px;">
        <button id="mt-folder-btn" class="mt-btn folder" style="flex:1;">📁 Перевести папку</button>
        <button id="mt-open-saved-btn" class="mt-btn secondary" title="Открыть папку на ПК, куда автоматически сохраняется переведенная манга из браузера">📂 Сохранения</button>
      </div>

      <div id="mt-folder-progress-wrap" class="mt-progress-box">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:6px;">
          <div id="mt-folder-progress-text" style="flex:1;">Подготовка...</div>
          <button id="mt-folder-stop-btn" type="button" class="mt-icon-btn" style="color:#fca5a5; border-color:rgba(248,113,113,0.4);" title="Остановить перевод папки (прогресс сохранится)">⏹ Стоп</button>
        </div>
        <div class="mt-progress-bar-bg"><div id="mt-progress-bar-fill" class="mt-progress-bar-fill"></div></div>
      </div>

      <button id="mt-toggle-orig-btn" class="mt-btn secondary" style="display:none;">
        👁 Показать оригинал
      </button>

      <div id="mt-settings-drawer">
        <div class="mt-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#34d399; font-weight:600;">
            <input id="mt-autosave-chk" type="checkbox" checked />
            💾 Автосохранение перевода на ПК
          </label>
        </div>
        <div class="mt-row" id="mt-save-dir-row">
          <label class="mt-label" for="mt-web-save-dir" title="Папка автосохранения манги из браузера">Папка:</label>
          <input id="mt-web-save-dir" class="mt-input" type="text" placeholder="По умолчанию: Saved_Manga" />
          <button id="mt-pick-save-dir-btn" type="button" class="mt-icon-btn" aria-label="Выбрать папку на компьютере" title="Выбрать папку на компьютере">📁</button>
        </div>
        <div class="mt-row">
          <label class="mt-label" for="mt-unsloth-url">Cloud API URL:</label>
          <input id="mt-unsloth-url" class="mt-input" type="text" placeholder="https://moduleapi.pro/v1" />
        </div>
        <div class="mt-row">
          <label class="mt-label" for="mt-unsloth-key">API Key:</label>
          <input id="mt-unsloth-key" class="mt-input" type="password" autocomplete="off" placeholder="Оставьте пустым, чтобы не менять" />
          <button id="mt-clear-key-btn" type="button" class="mt-icon-btn" aria-label="Очистить API-ключ на сервере" title="Очистить API Key на сервере">✖</button>
        </div>
        <div class="mt-row">
          <label class="mt-label" for="mt-manual-model">ID модели:</label>
          <input id="mt-manual-model" class="mt-input" type="text" placeholder="auto или ollama::qwen4:35b-a3b" />
        </div>
        <div class="mt-row">
          <label class="mt-label" for="mt-min-font-slider">Мин. шрифт: <b id="mt-min-font-val">12</b>px</label>
          <input id="mt-min-font-slider" type="range" min="8" max="36" step="1" value="12" style="flex:1;" />
        </div>
        <div class="mt-row">
          <label class="mt-label" for="mt-font-slider">Макс. шрифт: <b id="mt-font-val">32</b>px</label>
          <input id="mt-font-slider" type="range" min="14" max="64" step="2" value="32" style="flex:1;" />
        </div>
        <div class="mt-row">
          <label class="mt-label" for="mt-overflow-mode-sel">Переполнение:</label>
          <select id="mt-overflow-mode-sel" class="mt-select">
            <option value="shrink">📐 Уменьшать шрифт (внутри баббла)</option>
            <option value="expand_bubble">🎈 Расширять тесный баббл</option>
            <option value="overflow">🔓 Разрешить выход за края</option>
          </select>
        </div>
        <div class="mt-row">
          <label class="mt-label" for="mt-filter-mode-sel">Объем текста:</label>
          <select id="mt-filter-mode-sel" class="mt-select">
            <option value="dialogue_only">💬 Только диалоги (без вздохов/SFX)</option>
            <option value="bubbles_no_sighs">💭 Диалоги + фон (без вздохов/SFX)</option>
            <option value="long_only">🛡 Только длинные фразы (4+ симв.)</option>
            <option value="bubbles_only">🗨 Все бабблы (со вздохами)</option>
            <option value="all">🔊 Переводить вообще всё</option>
          </select>
        </div>
        <div class="mt-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#e5e7eb;">
            <input id="mt-skip-sighs-chk" type="checkbox" checked />
            🚫 Не переводить вздохи (а, о, ах, ох, мм)
          </label>
        </div>
        <div class="mt-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#e5e7eb;">
            <input id="mt-skip-sfx-chk" type="checkbox" checked />
            🚫 Не переводить звуки фона (SFX)
          </label>
        </div>
        <div class="mt-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#e5e7eb;">
            <input id="mt-free-text-chk" type="checkbox" />
            🔍 Переводить текст ВНЕ бабблов (на фоне)
          </label>
        </div>
        <div class="mt-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#e5e7eb;">
            <input id="mt-uppercase-chk" type="checkbox" />
            Заглавные буквы (КОМИКС-СТИЛЬ)
          </label>
        </div>
        <div class="mt-row">
          <label class="mt-label" for="mt-translation-profile-sel">Профиль:</label>
          <select id="mt-translation-profile-sel" class="mt-select" title="Профиль пакетного перевода папки">
            <option value="eco_book">💎 Эконом + Книга (1–2 запроса)</option>
            <option value="balanced">⚖️ Баланс (пачки по 15 стр.)</option>
            <option value="turbo">🚀 Турбо (до 3 потоков)</option>
            <option value="local_only">🏠 Локальный 100% (Ollama)</option>
          </select>
        </div>
        <div class="mt-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#60a5fa; font-weight:600;" title="Передавать уменьшенное превью страницы с номерами бабблов #1..#N в мультимодальную модель">
            <input id="mt-image-context-chk" type="checkbox" />
            👁 Визуальный контекст страницы (VLM)
          </label>
        </div>
        <div class="mt-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#f472b6; font-weight:600; white-space:normal;" title="Не перекидывает 18+ бабблы, Pass 0, доперевод и ошибки в локальную Ollama">
            <input id="mt-cloud-only-chk" type="checkbox" />
            🚀 Вся манга только в облаке (без Ollama — для Grok 18+)
          </label>
        </div>
        <div class="mt-row" id="mt-preflight-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#e5e7eb; white-space:normal;" title="Отправляет острые 18+ бабблы в локальную Ollama, чтобы цензура не срывала всю пачку">
            <input id="mt-preflight-nsfw-chk" type="checkbox" checked />
            <span id="mt-preflight-label-text">🛡 Pre-Flight 18+ разделение в локальную Ollama</span>
          </label>
        </div>
        <div class="mt-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#f472b6; font-weight:600; white-space:normal;" title="Добавляет в начало системного промпта контекст взрослой художественной локализации манги">
            <input id="mt-anti-censorship-chk" type="checkbox" />
            📜 Расширенный контекст взрослой художественной манги
          </label>
        </div>
        <div class="mt-row">
          <label class="mt-label" style="cursor:pointer; display:flex; align-items:center; gap:6px; color:#d1d5db; white-space:normal;" title="Скрывает круглую кнопку в углу страницы (панель всегда доступна по иконке расширения в тулбаре или Alt+T)">
            <input id="mt-hide-fab-chk" type="checkbox" />
            🙈 Скрыть плавающую кнопку «Переводчик»
          </label>
        </div>
        <div class="mt-row">
          <button id="mt-grant-cors-btn" type="button" class="mt-btn secondary" style="flex:1; padding:5px 8px; font-size:11.5px;" title="Выдать расширению временное/постоянное право скачивать картинки с CDN текущего сайта">🔓 Разрешить CORS для этого сайта</button>
        </div>
        <div class="mt-row" style="margin-top:2px;">
          <button id="mt-save-settings-btn" class="mt-btn secondary" style="flex:1; padding:6px;">💾 Сохранить настройки</button>
          <button id="mt-stop-server-btn" class="mt-btn secondary" style="color:#fca5a5; padding:6px 9px;" title="Выключить локальный сервер">⏹ Сервер</button>
        </div>
      </div>

      <div id="mt-status-text" class="mt-status">Нажмите 🔄 для проверки сервера</div>
    </div>
  `;
  uiRoot.appendChild(panel);

  const fabLauncher = document.createElement("button");
  fabLauncher.id = "mt-fab-launcher";
  fabLauncher.type = "button";
  fabLauncher.title = `Открыть панель Manga Translator v${extVersion} (Alt+T — перевести страницу)`;
  fabLauncher.innerHTML = `<span>🉐</span><span>Переводчик</span>`;
  uiRoot.appendChild(fabLauncher);

  function setPanelOpenState(openState) {
    panel.classList.toggle("mt-open", Boolean(openState));
    fabLauncher.classList.toggle("mt-hidden", Boolean(openState) || Boolean(settings.hideFab));
    if (openState) {
      applySavedPanelPosition();
      checkServerAndLoadModels(false, false);
    }
  }

  if (wasPanelOpen) {
    setPanelOpenState(true);
  }

  fabLauncher.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    setPanelOpenState(true);
  });

  ["mousedown", "mouseup", "click", "dblclick", "keydown"].forEach((evtName) => {
    panel.addEventListener(evtName, (e) => {
      if (evtName === "keydown" && e.key === "Escape") {
        e.preventDefault();
        if (customModelPicker && customModelPicker.style.display === "flex") {
          setModelPickerOpen(false);
          activeModelBar?.focus();
        } else {
          setPanelOpenState(false);
          fabLauncher?.focus();
        }
      }
      e.stopPropagation();
    });
  });

  const headerDrag = $mt("mt-header-drag");
  const serverDot = $mt("mt-server-dot");
  const minimizeBtn = $mt("mt-minimize-btn");
  const sourceLangSelect = $mt("mt-source-lang");
  const readingOrder = $mt("mt-reading");
  let ocrCapabilities;
  function updateOcrAdvice(){
    const label=$mt("mt-ocr-advice");
    const missing=ocrCapabilities && !ocrCapabilities.japanese;
    const warn=settings.lang==="ko" || settings.lang==="zh";
    label.style.color=missing || warn ? "#fbbf24" : "#a1a1aa";
    label.textContent=(missing ? "Проверьте установку модели NAR. " : "") +
      (settings.lang==="ko" ? "Нет корейского OCR. Японская модель может исказить или пропустить хангыль." :
       settings.lang==="zh" ? "Экспериментально. Японский OCR распознаёт часть китайских иероглифов." :
       "Японский OCR. Язык определяется после распознавания.");
  }
  readingOrder.addEventListener("change",()=>{ settings.readingDirection=readingOrder.value; saveLocalSettings(); });
  const targetLangSelect = $mt("mt-target-lang");
  const pipelineModeSelect = $mt("mt-pipeline-mode");
  const translationProfileSelect = $mt("mt-translation-profile-sel");
  const imageContextChk = $mt("mt-image-context-chk");
  const cloudOnlyChk = $mt("mt-cloud-only-chk");
  const preflightRow = $mt("mt-preflight-row");
  const preflightNsfwChk = $mt("mt-preflight-nsfw-chk");
  const preflightLabelText = $mt("mt-preflight-label-text");
  const antiCensorshipChk = $mt("mt-anti-censorship-chk");
  const hideFabChk = $mt("mt-hide-fab-chk");
  const grantCorsBtn = $mt("mt-grant-cors-btn");
  const activeModelBar = $mt("mt-active-model-bar");
  const providerBadge = $mt("mt-provider-badge");
  const activeModelTitle = $mt("mt-active-model-title");
  const activeModelSub = $mt("mt-active-model-sub");
  const modelChevron = $mt("mt-model-chevron");
  const pillAuto = $mt("mt-pill-auto");
  const pillFlash = $mt("mt-pill-flash");
  const pillPro = $mt("mt-pill-pro");
  const pillGrok = $mt("mt-pill-grok");
  const pillLocal = $mt("mt-pill-local");
  const customModelPicker = $mt("mt-custom-model-picker");
  const modelSearchInput = $mt("mt-model-search-input");
  const modelListItems = $mt("mt-model-list-items");
  const pullProgressWrap = $mt("mt-pull-progress-wrap");
  const pullProgressText = $mt("mt-pull-progress-text");
  const pullProgressFill = $mt("mt-pull-progress-fill");
  const startServerBtn = $mt("mt-start-server-btn");
  const translateAllBtn = $mt("mt-translate-all-btn");
  const translateViewportBtn = $mt("mt-translate-viewport-btn");
  const stopPageBtn = $mt("mt-stop-page-btn");
  const pageProgressWrap = $mt("mt-page-progress-wrap");
  const pageProgressText = $mt("mt-page-progress-text");
  const pageProgressFill = $mt("mt-page-progress-fill");
  const folderBtn = $mt("mt-folder-btn");
  const folderProgressWrap = $mt("mt-folder-progress-wrap");
  const folderProgressText = $mt("mt-folder-progress-text");
  const folderStopBtn = $mt("mt-folder-stop-btn");
  const progressBarFill = $mt("mt-progress-bar-fill");
  const toggleOrigBtn = $mt("mt-toggle-orig-btn");
  const settingsDrawer = $mt("mt-settings-drawer");
  const unslothUrlInput = $mt("mt-unsloth-url");
  const unslothKeyInput = $mt("mt-unsloth-key");
  const clearKeyBtn = $mt("mt-clear-key-btn");
  const manualModelInput = $mt("mt-manual-model");
  const minFontSlider = $mt("mt-min-font-slider");
  const minFontVal = $mt("mt-min-font-val");
  const fontSlider = $mt("mt-font-slider");
  const fontVal = $mt("mt-font-val");
  const overflowModeSel = $mt("mt-overflow-mode-sel");
  const autoSaveChk = $mt("mt-autosave-chk");
  const webSaveDirInput = $mt("mt-web-save-dir");
  const pickSaveDirBtn = $mt("mt-pick-save-dir-btn");
  const openSavedBtn = $mt("mt-open-saved-btn");
  const filterModeSel = $mt("mt-filter-mode-sel");
  const skipSighsChk = $mt("mt-skip-sighs-chk");
  const skipSfxChk = $mt("mt-skip-sfx-chk");
  const freeTextChk = $mt("mt-free-text-chk");
  const uppercaseChk = $mt("mt-uppercase-chk");
  const statusText = $mt("mt-status-text");

  /* Перетаскивание панели за шапку */
  let isDraggingPanel = false;
  let dragOffsetX = 0;
  let dragOffsetY = 0;

  function applySavedPanelPosition() {
    if (settings.panelPos && typeof settings.panelPos.left === "number" && typeof settings.panelPos.top === "number") {
      const maxLeft = Math.max(10, window.innerWidth - 280);
      const maxTop = Math.max(10, window.innerHeight - 80);
      const clampedLeft = Math.min(Math.max(8, settings.panelPos.left), maxLeft);
      const clampedTop = Math.min(Math.max(8, settings.panelPos.top), maxTop);
      panel.style.left = `${clampedLeft}px`;
      panel.style.top = `${clampedTop}px`;
      panel.style.right = "auto";
    }
  }

  headerDrag.addEventListener("mousedown", (e) => {
    if (!e.isTrusted) return;
    if (e.target.closest("button")) return;
    isDraggingPanel = true;
    const rect = panel.getBoundingClientRect();
    dragOffsetX = e.clientX - rect.left;
    dragOffsetY = e.clientY - rect.top;
    e.preventDefault();
  });

  const onWindowMouseMove = (e) => {
    if (!isDraggingPanel) return;
    const maxLeft = Math.max(8, window.innerWidth - panel.offsetWidth - 8);
    const maxTop = Math.max(8, window.innerHeight - 54);
    const newLeft = Math.min(Math.max(8, e.clientX - dragOffsetX), maxLeft);
    const newTop = Math.min(Math.max(8, e.clientY - dragOffsetY), maxTop);
    panel.style.left = `${Math.round(newLeft)}px`;
    panel.style.top = `${Math.round(newTop)}px`;
    panel.style.right = "auto";
    settings.panelPos = { left: Math.round(newLeft), top: Math.round(newTop) };
  };
  window.addEventListener("mousemove", onWindowMouseMove);

  const onWindowMouseUp = () => {
    if (isDraggingPanel) {
      isDraggingPanel = false;
      saveLocalSettings();
    }
  };
  window.addEventListener("mouseup", onWindowMouseUp);

  minimizeBtn.addEventListener("click", () => {
    settings.minimized = !settings.minimized;
    panel.classList.toggle("mt-minimized", settings.minimized);
    minimizeBtn.textContent = settings.minimized ? "▢" : "—";
    saveLocalSettings();
  });

  function formatModelDisplayName(modelId) {
    const raw = String(modelId || "auto").trim();
    if (!raw || raw === "auto") return "Автовыбор лучшей модели";
    const found = availableModelsCache.find((m) => m && m.id === raw);
    if (found && found.name) {
      return found.name.replace(/^\[.*?\]\s*/, "").replace(/^[🚀🦙☁️📥✨]+\s*/, "").trim();
    }
    return raw.replace(/^(?:unsloth|ollama)::/, "");
  }

  function isModelInstalled(m) {
    return Boolean(m && m.installed !== false && String(m.installed).toLowerCase() !== "false");
  }

  function getBestInstalledLocalModel() {
    const installedLocal = availableModelsCache.filter(
      (m) =>
        m &&
        m.provider === "ollama" &&
        isModelInstalled(m) &&
        String(m.id || "").startsWith("ollama::") &&
        !String(m.id || "").toLowerCase().includes("glm-ocr")
    );
    if (settings.lastLocalModel && installedLocal.some((m) => m.id === settings.lastLocalModel)) {
      return settings.lastLocalModel;
    }
    if (installedLocal.length > 0) {
      return installedLocal[0].id;
    }
    return null;
  }

  function findBestGrokModelInCache() {
    const cloudGroks = availableModelsCache
      .filter((m) => m && String(m.id || "").startsWith("unsloth::") && String(m.id || "").toLowerCase().includes("grok"))
      .map((m) => String(m.id));
    if (cloudGroks.length === 0) {
      return "unsloth::grok-4.7";
    }
    const nonImg = cloudGroks.filter((id) => !id.toLowerCase().includes("image") && !id.toLowerCase().includes("vision-only"));
    const pool = nonImg.length > 0 ? nonImg : cloudGroks;
    const prefs = ["grok-4.7", "grok-4-fast-non-reasoning", "grok-4-fast", "grok-4"];
    for (const p of prefs) {
      const hit = pool.find((id) => id.toLowerCase().includes(p));
      if (hit) return hit;
    }
    return pool[0];
  }

  function syncCloudOnlyExtensionUi() {
    const cloudOnly = Boolean(cloudOnlyChk ? cloudOnlyChk.checked : settings.cloudOnlyNoLocalFallback);
    if (preflightRow) preflightRow.style.opacity = cloudOnly ? "0.55" : "1";
    if (preflightNsfwChk) preflightNsfwChk.disabled = cloudOnly;
    if (preflightLabelText) {
      preflightLabelText.textContent = cloudOnly
        ? "🛡 Pre-Flight 18+ (отключён режимом «Вся манга только в облаке»)"
        : "🛡 Pre-Flight 18+ разделение в локальную Ollama";
    }
  }

  function updateProviderPillsUI() {
    const sel = String(settings.model || "auto").trim();
    const selLow = sel.toLowerCase();
    const eff = sel === "auto" ? String(resolvedServerModel || "auto") : sel;

    const isAuto = !sel || sel === "auto";
    const isLocal = !isAuto && sel.startsWith("ollama::");
    const isGrok = !isAuto && !isLocal && selLow.includes("grok");
    const isFlash =
      !isAuto &&
      !isLocal &&
      !isGrok &&
      (sel === "unsloth::deepseek-v4-flash" ||
        sel.endsWith("/deepseek-v4-flash") ||
        sel.endsWith("::deepseek-chat"));
    const isPro =
      !isAuto &&
      !isLocal &&
      !isGrok &&
      (sel === "unsloth::deepseek-v4-pro" ||
        sel.endsWith("/deepseek-v4-pro") ||
        sel.endsWith("::deepseek-reasoner"));

    pillAuto.classList.toggle("active", isAuto);
    pillFlash.classList.toggle("active", isFlash);
    pillPro.classList.toggle("active", isPro);
    if (pillGrok) pillGrok.classList.toggle("active", isGrok);
    pillLocal.classList.toggle("active", isLocal);

    [pillAuto, pillFlash, pillPro, pillGrok, pillLocal].forEach((b) => {
      if (b) b.disabled = isModelSwitching;
    });

    const shortResolved = (eff || "auto").replace(/^(?:unsloth|ollama)::/, "");
    if (isAuto) {
      providerBadge.className = "mt-provider-badge auto";
      providerBadge.textContent = "✨ АВТО";
      activeModelTitle.textContent = `Авто (${shortResolved})`;
      activeModelSub.textContent = eff.startsWith("unsloth::")
        ? (settings.cloudOnlyNoLocalFallback ? "Облачный API (без Ollama)" : "Активен облачный API + локальный резерв Ollama")
        : "Активна локальная модель Ollama (на GPU)";
    } else if (sel.startsWith("unsloth::")) {
      providerBadge.className = "mt-provider-badge cloud";
      providerBadge.textContent = settings.cloudOnlyNoLocalFallback ? "🚀 CLOUD 18+" : "☁️ CLOUD";
      activeModelTitle.textContent = formatModelDisplayName(sel);
      activeModelSub.textContent = settings.cloudOnlyNoLocalFallback
        ? `ID: ${sel.replace(/^unsloth::/, "")} · только облако`
        : `ID: ${sel.replace(/^unsloth::/, "")}`;
    } else if (sel.startsWith("ollama::")) {
      providerBadge.className = "mt-provider-badge ollama";
      providerBadge.textContent = "🦙 OLLAMA";
      activeModelTitle.textContent = formatModelDisplayName(sel);
      activeModelSub.textContent = `Локально на GPU (${sel.replace(/^ollama::/, "")})`;
    } else {
      providerBadge.className = "mt-provider-badge auto";
      providerBadge.textContent = "⚙️ СВОЯ";
      activeModelTitle.textContent = sel;
      activeModelSub.textContent = "Пользовательская модель";
    }
  }

  function syncUiFromSettings() {
    sourceLangSelect.value = settings.lang;
    readingOrder.value = settings.readingDirection;
    updateOcrAdvice();
    targetLangSelect.value = settings.targetLang;
    if (pipelineModeSelect) {
      pipelineModeSelect.value = settings.pipelineMode || "balanced";
    }
    if (translationProfileSelect) {
      translationProfileSelect.value = settings.translationProfile || "balanced";
    }
    if (imageContextChk) {
      imageContextChk.checked = Boolean(settings.useImageContext);
    }
    if (cloudOnlyChk) {
      cloudOnlyChk.checked = Boolean(settings.cloudOnlyNoLocalFallback);
    }
    if (preflightNsfwChk) {
      preflightNsfwChk.checked = settings.preflightNsfwSplit !== false;
    }
    syncCloudOnlyExtensionUi();
    unslothUrlInput.value = settings.unslothUrl;
    unslothKeyInput.value = "";
    if (serverHasApiKey) {
      const maskHint = serverMaskedApiKey ? ` (${serverMaskedApiKey})` : "";
      unslothKeyInput.placeholder = `••••••••${maskHint} — введите новый для замены`;
    } else {
      unslothKeyInput.placeholder = "Пусто, если без пароля";
    }
    manualModelInput.value = settings.model !== "auto" ? settings.model : "";
    minFontSlider.value = String(settings.minFontSize);
    minFontVal.textContent = String(settings.minFontSize);
    fontSlider.value = String(settings.maxFontSize);
    fontVal.textContent = String(settings.maxFontSize);
    overflowModeSel.value = settings.overflowMode || "shrink";
    autoSaveChk.checked = settings.autoSaveWeb !== false;
    webSaveDirInput.value = settings.webSaveDir || "";
    filterModeSel.value = settings.textFilterMode || "dialogue_only";
    skipSighsChk.checked = settings.skipSighs !== false;
    skipSfxChk.checked = settings.skipSfx !== false;
    freeTextChk.checked = Boolean(settings.detectFreeText);
    uppercaseChk.checked = settings.uppercase;
    if (antiCensorshipChk) antiCensorshipChk.checked = Boolean(settings.antiCensorshipPrompt);
    if (hideFabChk) hideFabChk.checked = Boolean(settings.hideFab);
    fabLauncher.classList.toggle("mt-hidden", panel.classList.contains("mt-open") || Boolean(settings.hideFab));
    panel.classList.toggle("mt-minimized", Boolean(settings.minimized));
    minimizeBtn.textContent = settings.minimized ? "▢" : "—";
    applySavedPanelPosition();
    updateProviderPillsUI();
  }

  migrateAndLoadSettings(syncUiFromSettings);

  $mt("mt-close-panel-btn").addEventListener("click", () => {
    setPanelOpenState(false);
  });

  $mt("mt-web-ui-btn").addEventListener("click", async (e) => {
    if (!e.isTrusted) return;
    const baseRes = await safeSendMessage({ action: "GET_ACTIVE_SERVER_BASE" });
    const base = (baseRes && baseRes.ok && baseRes.data && baseRes.data.baseUrl)
      ? baseRes.data.baseUrl
      : activeServerBaseUrl;
    activeServerBaseUrl = base;
    window.open(`${base}/`, "_blank");
  });

  sourceLangSelect.addEventListener("change", () => {
    settings.lang = sourceLangSelect.value;
    updateOcrAdvice();
    saveLocalSettings();
  });

  targetLangSelect.addEventListener("change", () => {
    settings.targetLang = targetLangSelect.value;
    saveLocalSettings();
  });

  if (pipelineModeSelect) {
    pipelineModeSelect.addEventListener("change", () => {
      settings.pipelineMode = normalizePipelineMode(pipelineModeSelect.value || "balanced");
      if (settings.pipelineMode === "ultra") {
        settings.useImageContext = true;
        if (imageContextChk) imageContextChk.checked = true;
      }
      saveLocalSettings();
      safeSendMessage({
        action: "SAVE_SERVER_SETTINGS",
        pipelineMode: settings.pipelineMode,
        useImageContext: settings.useImageContext,
      });
    });
  }

  if (translationProfileSelect) {
    translationProfileSelect.addEventListener("change", () => {
      settings.translationProfile = translationProfileSelect.value || "balanced";
      saveLocalSettings();
      safeSendMessage({
        action: "SAVE_SERVER_SETTINGS",
        translationProfile: settings.translationProfile,
      });
    });
  }

  if (imageContextChk) {
    imageContextChk.addEventListener("change", () => {
      settings.useImageContext = imageContextChk.checked;
      saveLocalSettings();
      safeSendMessage({
        action: "SAVE_SERVER_SETTINGS",
        useImageContext: settings.useImageContext,
      });
    });
  }

  if (cloudOnlyChk) {
    cloudOnlyChk.addEventListener("change", () => {
      settings.cloudOnlyNoLocalFallback = cloudOnlyChk.checked;
      syncCloudOnlyExtensionUi();
      updateProviderPillsUI();
      saveLocalSettings();
      safeSendMessage({
        action: "SAVE_SERVER_SETTINGS",
        cloudOnlyNoLocalFallback: settings.cloudOnlyNoLocalFallback,
      });
    });
  }

  if (preflightNsfwChk) {
    preflightNsfwChk.addEventListener("change", () => {
      settings.preflightNsfwSplit = preflightNsfwChk.checked;
      saveLocalSettings();
      safeSendMessage({
        action: "SAVE_SERVER_SETTINGS",
        preflightNsfwSplit: settings.preflightNsfwSplit,
      });
    });
  }

  if (antiCensorshipChk) {
    antiCensorshipChk.addEventListener("change", () => {
      settings.antiCensorshipPrompt = antiCensorshipChk.checked;
      saveLocalSettings();
      safeSendMessage({
        action: "SAVE_SERVER_SETTINGS",
        antiCensorshipPrompt: settings.antiCensorshipPrompt,
      });
    });
  }

  if (hideFabChk) {
    hideFabChk.addEventListener("change", () => {
      settings.hideFab = hideFabChk.checked;
      saveLocalSettings();
      fabLauncher.classList.toggle("mt-hidden", panel.classList.contains("mt-open") || Boolean(settings.hideFab));
    });
  }

  if (grantCorsBtn) {
    grantCorsBtn.addEventListener("click", async (e) => {
      if (!e.isTrusted) return;
      const pageOrigin = location.origin && location.origin.startsWith("http") ? `${location.origin}/*` : "";
      if (!pageOrigin) {
        statusText.textContent = "⚠️ На этой странице нельзя выдать CORS-доступ.";
        return;
      }
      const res = await safeSendMessage({
        action: "REQUEST_HOST_PERMISSION",
        originPattern: pageOrigin,
      });
      if (res && res.ok && res.data && res.data.granted) {
        statusText.textContent = `🔓 Доступ CORS разрешён для ${location.host}!`;
      } else if (res && res.ok && res.data && res.data.pendingPrompt) {
        statusText.textContent = "🪟 Подтвердите CORS-доступ в открывшемся окне...";
      } else {
        statusText.textContent = `⚠️ ${(res && res.error) || "Доступ не выдан пользователем"}`;
      }
    });
  }

  function setModelPickerOpen(openState) {
    customModelPicker.style.display = openState ? "flex" : "none";
    activeModelBar.classList.toggle("mt-open", openState);
    activeModelBar.setAttribute("aria-expanded", openState ? "true" : "false");
    modelChevron.textContent = openState ? "📋 ▴" : "📋 ▾";
    if (openState) {
      renderCustomModelList(availableModelsCache, resolvedServerModel);
    }
  }

  function toggleModelPickerFromBar() {
    const isHidden =
      customModelPicker.style.display === "none" || !customModelPicker.style.display;
    setModelPickerOpen(isHidden);
    if (isHidden) {
      checkServerAndLoadModels(true, true);
      requestAnimationFrame(() => modelSearchInput?.focus());
    }
  }

  activeModelBar.addEventListener("click", toggleModelPickerFromBar);
  activeModelBar.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggleModelPickerFromBar();
    }
  });

  modelSearchInput.addEventListener("input", () => {
    renderCustomModelList(availableModelsCache, resolvedServerModel);
  });

  async function startPullingLocalModel(modelId, displayName) {
    const cleanTag = String(modelId || "").replace(/^ollama::/, "").trim();
    if (!cleanTag) return;

    pullProgressWrap.style.display = "flex";
    pullProgressFill.style.width = "2%";
    pullProgressText.textContent = `📥 Запуск скачивания ${cleanTag} в Ollama...`;
    statusText.textContent = `📥 Скачивание модели ${cleanTag}...`;

    const isPureOcrModel = cleanTag.toLowerCase().includes("glm-ocr");
    const res = await safeSendMessage({
      action: "PULL_MODEL",
      model: cleanTag,
      setAsDefault: !isPureOcrModel,
    });

    if (!res || !res.ok) {
      pullProgressText.textContent = `❌ Ошибка: ${(res && res.error) || "Не удалось начать скачивание"}`;
      return;
    }

    if (pullPollTimer) clearInterval(pullPollTimer);
    pullPollTimer = setInterval(async () => {
      const stRes = await safeSendMessage({ action: "GET_PULL_STATUS" });
      if (!stRes || !stRes.ok || !stRes.data) return;
      const st = stRes.data;
      const pct = Number(st.progress_pct) || 0;
      pullProgressFill.style.width = `${Math.min(100, Math.max(2, pct))}%`;
      if (st.status === "downloading") {
        const gbInfo =
          st.total_gb > 0 ? ` (${st.completed_gb}/${st.total_gb} ГБ, ${pct.toFixed(0)}%)` : "";
        pullProgressText.textContent = `📥 ${st.message || `Скачивание ${cleanTag}`}${gbInfo}`;
      } else if (st.status === "completed") {
        clearInterval(pullPollTimer);
        pullPollTimer = null;
        pullProgressFill.style.width = "100%";
        pullProgressText.textContent = `✅ Модель ${cleanTag} скачана и готова!`;
        const fullId = `ollama::${cleanTag}`;
        if (!isPureOcrModel) {
          settings.lastLocalModel = fullId;
          await applySelectedModel(fullId);
        }
        await checkServerAndLoadModels(true, true);
        setTimeout(() => {
          pullProgressWrap.style.display = "none";
        }, 3500);
      } else if (st.status === "error") {
        clearInterval(pullPollTimer);
        pullPollTimer = null;
        pullProgressText.textContent = `❌ Ошибка скачивания: ${st.error || st.message}`;
      }
    }, 1200);
  }

  async function applySelectedModel(newModelId) {
    const cleanTarget = String(newModelId || "auto").trim() || "auto";
    const reqId = ++modelSwitchSeq;

    settings.model = cleanTarget;
    if (cleanTarget.startsWith("ollama::")) {
      settings.lastLocalModel = cleanTarget;
    }
    manualModelInput.value = settings.model !== "auto" ? settings.model : "";
    isModelSwitching = true;
    saveLocalSettings();
    updateProviderPillsUI();
    renderCustomModelList(availableModelsCache, resolvedServerModel);

    statusText.textContent = "⏳ Переключение ИИ-модели...";
    const res = await safeSendMessage({
      action: "SET_ACTIVE_MODEL",
      selectedModel: settings.model,
    });

    if (reqId !== modelSwitchSeq) {
      return;
    }
    isModelSwitching = false;

    if (res && res.ok && res.data) {
      availableModelsCache = res.data.models || availableModelsCache;
      resolvedServerModel = res.data.active_model || settings.model;
      serverHasApiKey = Boolean(res.data.has_unsloth_key);
      updateProviderPillsUI();
      renderCustomModelList(availableModelsCache, resolvedServerModel);
      const shortLabel = resolvedServerModel.replace(/^.*?::/, "");
      const prefix = resolvedServerModel.startsWith("unsloth::") ? "☁️ Cloud" : "🦙 Ollama";
      statusText.textContent = `✅ Активна: ${prefix} (${shortLabel})`;
    } else {
      updateProviderPillsUI();
      statusText.textContent = `⚠️ Выбрана локально: ${settings.model} (сервер офлайн)`;
    }
  }

  pillAuto.addEventListener("click", () => {
    applySelectedModel("auto");
  });

  pillFlash.addEventListener("click", () => {
    applySelectedModel("unsloth::deepseek-v4-flash");
  });

  pillPro.addEventListener("click", () => {
    applySelectedModel("unsloth::deepseek-v4-pro");
  });

  if (pillGrok) {
    pillGrok.addEventListener("click", async () => {
      const targetGrok = findBestGrokModelInCache();
      settings.cloudOnlyNoLocalFallback = true;
      if (cloudOnlyChk) cloudOnlyChk.checked = true;
      if (settings.translationProfile === "local_only") {
        settings.translationProfile = normalizePipelineMode(settings.pipelineMode) === "ultra" ? "eco_book" : "balanced";
        if (translationProfileSelect) translationProfileSelect.value = settings.translationProfile;
      }
      syncCloudOnlyExtensionUi();
      await applySelectedModel(targetGrok);
      await safeSendMessage({
        action: "SAVE_SERVER_SETTINGS",
        selectedModel: targetGrok,
        cloudOnlyNoLocalFallback: true,
        translationProfile: settings.translationProfile,
      });
      syncUiFromSettings();
      statusText.textContent = `🚀 Активен ${targetGrok.replace(/^.*?::/, "")} (вся манга в облаке без Ollama)`;
    });
  }

  pillLocal.addEventListener("click", () => {
    const bestLocal = getBestInstalledLocalModel();
    if (bestLocal) {
      applySelectedModel(bestLocal);
    } else {
      setModelPickerOpen(true);
      checkServerAndLoadModels(true, true);
      statusText.textContent = "🦙 Выберите или скачайте локальную модель Ollama из списка ↓";
    }
  });

  minFontSlider.addEventListener("input", () => {
    settings.minFontSize = parseInt(minFontSlider.value, 10);
    if (settings.minFontSize > settings.maxFontSize) {
      settings.maxFontSize = settings.minFontSize;
      fontSlider.value = String(settings.maxFontSize);
      fontVal.textContent = String(settings.maxFontSize);
    }
    minFontVal.textContent = String(settings.minFontSize);
    saveLocalSettings();
  });

  fontSlider.addEventListener("input", () => {
    settings.maxFontSize = parseInt(fontSlider.value, 10);
    if (settings.maxFontSize < settings.minFontSize) {
      settings.minFontSize = settings.maxFontSize;
      minFontSlider.value = String(settings.minFontSize);
      minFontVal.textContent = String(settings.minFontSize);
    }
    fontVal.textContent = String(settings.maxFontSize);
    saveLocalSettings();
  });

  overflowModeSel.addEventListener("change", () => {
    settings.overflowMode = overflowModeSel.value || "shrink";
    saveLocalSettings();
    safeSendMessage({
      action: "SAVE_SERVER_SETTINGS",
      overflowMode: settings.overflowMode,
    });
  });

  autoSaveChk.addEventListener("change", () => {
    settings.autoSaveWeb = autoSaveChk.checked;
    saveLocalSettings();
    safeSendMessage({
      action: "SAVE_SERVER_SETTINGS",
      autoSaveWeb: settings.autoSaveWeb,
      webSaveDir: settings.webSaveDir,
    });
  });

  webSaveDirInput.addEventListener("change", () => {
    settings.webSaveDir = webSaveDirInput.value.trim();
    saveLocalSettings();
  });

  pickSaveDirBtn.addEventListener("click", async (e) => {
    if (!e.isTrusted) return;
    statusText.textContent = "Выберите папку сохранения в окне Windows...";
    const res = await safeSendMessage({ action: "PICK_WEB_SAVE_FOLDER" });
    if (res && res.ok && res.data && res.data.status === "ok") {
      settings.webSaveDir = res.data.web_save_dir || "";
      webSaveDirInput.value = settings.webSaveDir;
      saveLocalSettings();
      statusText.textContent = `💾 Папка сохранений: ${settings.webSaveDir}`;
    } else if (res && res.ok && res.data && res.data.status === "busy") {
      statusText.textContent = `⏳ ${res.data.message || "Диалог выбора папки уже открыт."}`;
    } else {
      statusText.textContent = "Выбор папки отменен.";
    }
  });

  openSavedBtn.addEventListener("click", async (e) => {
    if (!e.isTrusted) return;
    const res = await safeSendMessage({
      action: "OPEN_WEB_SAVE_FOLDER",
      path: settings.webSaveDir || null,
    });
    if (res && res.ok) {
      statusText.textContent = "📂 Папка сохраненной манги открыта в Проводнике!";
    } else {
      statusText.textContent = `❌ ${(res && res.error) || "Не удалось открыть папку"}`;
    }
  });

  filterModeSel.addEventListener("change", () => {
    const m = filterModeSel.value;
    settings.textFilterMode = m;
    if (m === "dialogue_only") {
      settings.skipSighs = true;
      settings.skipSfx = true;
      settings.detectFreeText = false;
      settings.minTextLength = 2;
    } else if (m === "bubbles_no_sighs") {
      settings.skipSighs = true;
      settings.skipSfx = true;
      settings.detectFreeText = true;
      settings.minTextLength = 2;
    } else if (m === "long_only") {
      settings.skipSighs = true;
      settings.skipSfx = true;
      settings.detectFreeText = false;
      settings.minTextLength = 4;
    } else if (m === "bubbles_only") {
      settings.skipSighs = false;
      settings.skipSfx = true;
      settings.detectFreeText = false;
      settings.minTextLength = 1;
    } else if (m === "all") {
      settings.skipSighs = false;
      settings.skipSfx = false;
      settings.detectFreeText = true;
      settings.minTextLength = 1;
    }
    syncUiFromSettings();
    saveLocalSettings();
    safeSendMessage({
      action: "SAVE_SERVER_SETTINGS",
      textFilterMode: settings.textFilterMode,
      skipSighs: settings.skipSighs,
      skipSfx: settings.skipSfx,
      detectFreeText: settings.detectFreeText,
      minTextLength: settings.minTextLength,
    });
  });

  skipSighsChk.addEventListener("change", () => {
    settings.skipSighs = skipSighsChk.checked;
    saveLocalSettings();
    safeSendMessage({ action: "SAVE_SERVER_SETTINGS", skipSighs: settings.skipSighs });
  });

  skipSfxChk.addEventListener("change", () => {
    settings.skipSfx = skipSfxChk.checked;
    saveLocalSettings();
    safeSendMessage({ action: "SAVE_SERVER_SETTINGS", skipSfx: settings.skipSfx });
  });

  freeTextChk.addEventListener("change", () => {
    settings.detectFreeText = freeTextChk.checked;
    saveLocalSettings();
    safeSendMessage({ action: "SAVE_SERVER_SETTINGS", detectFreeText: settings.detectFreeText });
  });

  uppercaseChk.addEventListener("change", () => {
    settings.uppercase = uppercaseChk.checked;
    saveLocalSettings();
    safeSendMessage({ action: "SAVE_SERVER_SETTINGS", uppercase: settings.uppercase });
  });

  $mt("mt-settings-toggle").addEventListener("click", () => {
    const isHidden = settingsDrawer.style.display === "none" || !settingsDrawer.style.display;
    settingsDrawer.style.display = isHidden ? "flex" : "none";
  });

  $mt("mt-refresh-btn").addEventListener("click", () => {
    checkServerAndLoadModels(false, true);
  });

  if (clearKeyBtn) {
    clearKeyBtn.addEventListener("click", async (e) => {
      if (!e.isTrusted) return;
      unslothKeyInput.value = "";
      statusText.textContent = "🔑 Очистка API-ключа на сервере...";
      const res = await safeSendMessage({
        action: "SAVE_SERVER_SETTINGS",
        clearApiKey: true,
      });
      if (res && res.ok && res.data) {
        serverHasApiKey = Boolean(res.data.has_unsloth_key);
        serverMaskedApiKey = String(res.data.masked_api_key || "");
        syncUiFromSettings();
        statusText.textContent = "✅ API-ключ удален с сервера.";
      } else {
        statusText.textContent = `❌ ${(res && res.error) || "Сервер недоступен"}`;
      }
    });
  }

  $mt("mt-save-settings-btn").addEventListener("click", async (e) => {
    if (!e.isTrusted) return;
    settings.unslothUrl = unslothUrlInput.value.trim() || "https://moduleapi.pro/v1";
    const enteredKey = unslothKeyInput.value.trim();
    settings.autoSaveWeb = autoSaveChk.checked;
    settings.webSaveDir = webSaveDirInput.value.trim();
    settings.overflowMode = overflowModeSel.value || "shrink";
    settings.useImageContext = Boolean(imageContextChk ? imageContextChk.checked : settings.useImageContext);
    settings.antiCensorshipPrompt = Boolean(antiCensorshipChk ? antiCensorshipChk.checked : settings.antiCensorshipPrompt);
    settings.preflightNsfwSplit = Boolean(preflightNsfwChk ? preflightNsfwChk.checked : settings.preflightNsfwSplit);
    settings.cloudOnlyNoLocalFallback = Boolean(cloudOnlyChk ? cloudOnlyChk.checked : settings.cloudOnlyNoLocalFallback);
    if (translationProfileSelect) {
      settings.translationProfile = translationProfileSelect.value || "balanced";
    }
    if (hideFabChk) {
      settings.hideFab = hideFabChk.checked;
    }
    const manualMod = manualModelInput.value.trim();
    if (manualMod) {
      settings.model = manualMod;
    } else {
      settings.model = "auto";
    }
    saveLocalSettings();
    updateProviderPillsUI();
    statusText.textContent = "💾 Сохранение настроек на сервере...";

    const savePayload = {
      action: "SAVE_SERVER_SETTINGS",
      unslothUrl: settings.unslothUrl,
      selectedModel: settings.model,
      pipelineMode: settings.pipelineMode,
      translationProfile: settings.translationProfile,
      useImageContext: settings.useImageContext,
      autoSaveWeb: settings.autoSaveWeb,
      webSaveDir: settings.webSaveDir,
      textFilterMode: settings.textFilterMode,
      skipSighs: settings.skipSighs,
      skipSfx: settings.skipSfx,
      detectFreeText: settings.detectFreeText,
      minTextLength: settings.minTextLength,
      minFontSize: settings.minFontSize,
      maxFontSize: settings.maxFontSize,
      uppercase: settings.uppercase,
      overflowMode: settings.overflowMode,
      antiCensorshipPrompt: settings.antiCensorshipPrompt,
      preflightNsfwSplit: settings.preflightNsfwSplit,
      cloudOnlyNoLocalFallback: settings.cloudOnlyNoLocalFallback,
    };
    if (enteredKey) {
      savePayload.unslothApiKey = enteredKey;
    }

    const res = await safeSendMessage(savePayload);
    if (res && res.ok && res.data) {
      availableModelsCache = res.data.models || [];
      resolvedServerModel = res.data.active_model || settings.model;
      serverHasApiKey = Boolean(res.data.has_unsloth_key);
      serverMaskedApiKey = String(res.data.masked_api_key || "");
      if (res.data.unsloth_url) {
        settings.unslothUrl = res.data.unsloth_url;
      }
      if (typeof res.data.anti_censorship_prompt === "boolean") {
        settings.antiCensorshipPrompt = res.data.anti_censorship_prompt;
      }
      if (typeof res.data.preflight_nsfw_split === "boolean") {
        settings.preflightNsfwSplit = res.data.preflight_nsfw_split;
      }
      if (typeof res.data.cloud_only_no_local_fallback === "boolean") {
        settings.cloudOnlyNoLocalFallback = res.data.cloud_only_no_local_fallback;
      }
      if (res.data.translation_profile) {
        settings.translationProfile = res.data.translation_profile;
      }
      saveLocalSettings();
      unslothKeyInput.value = "";
      syncUiFromSettings();
      renderCustomModelList(availableModelsCache, resolvedServerModel);
      const shortActive = resolvedServerModel.replace(/^.*?::/, "");
      const probeErr = res.data.unsloth_status?.error;
      statusText.textContent = probeErr
        ? `✅ Сохранено! Активна: ${shortActive} (⚠️ ${probeErr})`
        : `✅ Сохранено! Активна: ${shortActive}`;
    } else {
      statusText.textContent = `❌ ${(res && res.error) || "Сервер недоступен"}`;
    }
  });

  startServerBtn.addEventListener("click", async (e) => {
    if (!e.isTrusted) return;
    statusText.textContent = "Запуск сервера (~6–10 сек)...";
    triggerCustomProtocol("manga-translator://start");

    for (let attempt = 1; attempt <= 12; attempt++) {
      await new Promise((r) => setTimeout(r, 2000));
      const ok = await checkServerAndLoadModels(true, false);
      if (ok) return;
      statusText.textContent = `Ожидание готовности сервера (${attempt}/12)...`;
    }
    statusText.textContent = "Не удалось дождаться ответа сервера. Нажмите 🔄";
  });

  $mt("mt-stop-server-btn").addEventListener("click", async (e) => {
    if (!e.isTrusted) return;
    await safeSendMessage({ action: "STOP_SERVER" });
    setTimeout(() => checkServerAndLoadModels(false, false), 800);
  });

  function renderCustomModelList(models, activeModel) {
    modelListItems.innerHTML = "";
    const query = (modelSearchInput.value || "").trim().toLowerCase();
    const list = Array.isArray(models) ? models : [];
    const shortActive = (activeModel || "auto").replace(/^.*?::/, "");

    const addGroupHeader = (title) => {
      const hdr = document.createElement("div");
      hdr.className = "mt-model-group-title";
      hdr.textContent = title;
      modelListItems.appendChild(hdr);
    };

    const createItemButton = (item, badgeText, isDownloadable = false) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const isSel =
        !isDownloadable &&
        (settings.model === item.id || (settings.model === "auto" && item.id === "auto"));
      btn.className =
        "mt-model-item" +
        (isSel ? " selected" : "") +
        (isDownloadable ? " downloadable" : "");

      const nameSpan = document.createElement("span");
      nameSpan.className = "mt-model-item-name";
      nameSpan.textContent = item.name || item.id;
      btn.appendChild(nameSpan);

      const rightSpan = document.createElement("span");
      rightSpan.className = "mt-model-item-tag";
      rightSpan.textContent = isSel ? "✅ Активна" : badgeText;
      btn.appendChild(rightSpan);

      btn.addEventListener("click", () => {
        if (isDownloadable) {
          startPullingLocalModel(item.id, item.name);
        } else {
          applySelectedModel(item.id);
          setModelPickerOpen(false);
        }
      });
      modelListItems.appendChild(btn);
    };

    if (!query || "авто auto".includes(query) || shortActive.toLowerCase().includes(query)) {
      addGroupHeader("✨ Автоматический выбор");
      createItemButton(
        { id: "auto", name: `✨ Авто (${shortActive})` },
        "Рекомендуется",
        false
      );
    }

    const cloudModels = list.filter(
      (m) =>
        m &&
        (m.provider === "unsloth" || String(m.id || "").startsWith("unsloth::")) &&
        (!query ||
          String(m.name || "").toLowerCase().includes(query) ||
          String(m.id || "").toLowerCase().includes(query))
    );
    if (cloudModels.length > 0) {
      addGroupHeader("☁️ Облачные ИИ-модели (DeepSeek / OpenAI API)");
      cloudModels.forEach((m) => {
        const cleanName = String(m.name || m.id).replace(/^\[Cloud API\]\s*/, "☁️ ");
        createItemButton({ ...m, name: cleanName }, "Cloud API", false);
      });
    }

    const formatSizeLabel = (sz, prefix = "") => {
      if (!sz) return prefix || "Локально";
      const s = String(sz).trim();
      const withUnit = s.toUpperCase().includes("ГБ") || s.toUpperCase().includes("GB") ? s : `${s} ГБ`;
      return prefix ? `${prefix} ~${withUnit}` : withUnit;
    };

    const installedOllama = list.filter(
      (m) =>
        m &&
        (m.provider === "ollama" || String(m.id || "").startsWith("ollama::")) &&
        isModelInstalled(m) &&
        !String(m.id || "").toLowerCase().includes("glm-ocr") &&
        (!query ||
          String(m.name || "").toLowerCase().includes(query) ||
          String(m.id || "").toLowerCase().includes(query))
    );
    if (installedOllama.length > 0) {
      addGroupHeader("🦙 Установленные локальные модели (Ollama GPU)");
      installedOllama.forEach((m) => {
        const cleanName = String(m.name || m.id).replace(/^\[Ollama\]\s*/, "🦙 ");
        createItemButton({ ...m, name: cleanName }, formatSizeLabel(m.size_gb), false);
      });
    }

    const downloadableOllama = list.filter(
      (m) =>
        m &&
        !isModelInstalled(m) &&
        (!query ||
          String(m.name || "").toLowerCase().includes(query) ||
          String(m.id || "").toLowerCase().includes(query))
    );
    if (downloadableOllama.length > 0) {
      addGroupHeader("📥 Скачать в Ollama в 1 клик (Без цензуры)");
      downloadableOllama.forEach((m) => {
        const cleanName = String(m.name || m.id).replace(/\s*\[📥 Скачать в Ollama\]\s*/g, "").trim();
        createItemButton(
          { ...m, name: `📥 ${cleanName}` },
          formatSizeLabel(m.size_gb, "Скачать"),
          true
        );
      });
    }

    if (modelListItems.children.length === 0) {
      const emptyMsg = document.createElement("div");
      emptyMsg.style.cssText = "color:#9ca3af; font-size:11.5px; text-align:center; padding:8px;";
      emptyMsg.textContent = "Модели по запросу не найдены";
      modelListItems.appendChild(emptyMsg);
    }
  }

  async function checkServerAndLoadModels(silent = false, forceRefresh = false) {
    if (isCheckingServer) {
      if (forceRefresh) pendingForceRefresh = true;
      return false;
    }
    isCheckingServer = true;

    try {
      if (!silent) {
        statusText.textContent = "Проверка связи с сервером...";
      }

      const healthRes = await safeSendMessage({ action: "CHECK_HEALTH" });
      if (!healthRes || !healthRes.ok) {
        serverDot.classList.remove("online");
        startServerBtn.style.display = "block";
        if (!silent) {
          statusText.textContent = "Сервер выключен. Нажмите кнопку запуска ↑";
        }
        return false;
      }

      serverDot.classList.add("online");
      startServerBtn.style.display = "none";

      const hd = healthRes.data || {};
      ocrCapabilities=hd.ocr_capabilities;
      updateOcrAdvice();
      const baseRes = await safeSendMessage({ action: "GET_ACTIVE_SERVER_BASE" });
      if (baseRes && baseRes.ok && baseRes.data && baseRes.data.baseUrl) {
        activeServerBaseUrl = baseRes.data.baseUrl;
      }
      serverHasApiKey = Boolean(hd.has_unsloth_key);
      serverMaskedApiKey = String(hd.masked_api_key || "");
      if (hd.unsloth_url) {
        settings.unslothUrl = hd.unsloth_url;
      }
      if (hd.selected_model) {
        settings.model = hd.selected_model;
        if (hd.selected_model.startsWith("ollama::")) {
          settings.lastLocalModel = hd.selected_model;
        }
      }
      if (typeof hd.auto_save_web_pages === "boolean") {
        settings.autoSaveWeb = hd.auto_save_web_pages;
      }
      if (hd.web_save_dir) {
        settings.webSaveDir = hd.web_save_dir;
      }
      if (hd.overflow_mode) {
        settings.overflowMode = hd.overflow_mode;
      }
      if (hd.pipeline_mode) {
        settings.pipelineMode = normalizePipelineMode(hd.pipeline_mode);
      }
      if (hd.translation_profile && ["eco_book", "balanced", "turbo", "local_only"].includes(hd.translation_profile)) {
        settings.translationProfile = hd.translation_profile;
      }
      if (typeof hd.use_image_context === "boolean") {
        settings.useImageContext = hd.use_image_context;
      }
      if (hd.text_filter_mode) {
        settings.textFilterMode = hd.text_filter_mode;
      }
      if (typeof hd.skip_sighs === "boolean") {
        settings.skipSighs = hd.skip_sighs;
      }
      if (typeof hd.skip_sfx === "boolean") {
        settings.skipSfx = hd.skip_sfx;
      }
      if (typeof hd.detect_free_text === "boolean") {
        settings.detectFreeText = hd.detect_free_text;
      }
      if (typeof hd.min_text_length === "number" && hd.min_text_length >= 1) {
        settings.minTextLength = hd.min_text_length;
      }
      if (typeof hd.min_font_size === "number" && hd.min_font_size >= 6) {
        settings.minFontSize = hd.min_font_size;
      }
      if (typeof hd.max_font_size === "number" && hd.max_font_size >= 8) {
        settings.maxFontSize = hd.max_font_size;
      }
      if (typeof hd.uppercase === "boolean") {
        settings.uppercase = hd.uppercase;
      }
      if (typeof hd.anti_censorship_prompt === "boolean") {
        settings.antiCensorshipPrompt = hd.anti_censorship_prompt;
      }
      if (typeof hd.preflight_nsfw_split === "boolean") {
        settings.preflightNsfwSplit = hd.preflight_nsfw_split;
      }
      if (typeof hd.cloud_only_no_local_fallback === "boolean") {
        settings.cloudOnlyNoLocalFallback = hd.cloud_only_no_local_fallback;
      }
      saveLocalSettings();
      if (hd.folder_job && hd.folder_job.status === "running" && !folderPollTimer) {
        pollFolderStatus();
      }

      let activeMod = hd.active_model || hd.ollama_model || "auto";
      const easyOcrOk = hd.easyocr_installed;
      let modelsList = Array.isArray(hd.models) ? hd.models : null;

      if (forceRefresh || pendingForceRefresh || !modelsList) {
        pendingForceRefresh = false;
        const modelsRes = await safeSendMessage({
          action: "GET_MODELS",
          refresh: true,
        });
        if (modelsRes && modelsRes.ok && modelsRes.data) {
          modelsList = modelsRes.data.models || [];
          activeMod = modelsRes.data.active_model || activeMod;
          if (modelsRes.data.selected_model) {
            settings.model = modelsRes.data.selected_model;
          }
        }
      }

      availableModelsCache = modelsList || [];
      resolvedServerModel = activeMod;
      syncUiFromSettings();
      renderCustomModelList(availableModelsCache, activeMod);

      const shortMod = activeMod.replace(/^.*?::/, "");
      const providerIcon = activeMod.startsWith("unsloth::") ? "☁️ Cloud:" : "🦙 Ollama:";
      statusText.textContent = easyOcrOk
        ? `${providerIcon} ${shortMod} (JA/KO/ZH)`
        : `${providerIcon} ${shortMod} (JA)`;
      return true;
    } finally {
      isCheckingServer = false;
      if (pendingForceRefresh) {
        pendingForceRefresh = false;
        checkServerAndLoadModels(true, true);
      }
    }
  }

  function isMangaCandidate(el) {
    if (!el || !el.isConnected) return false;
    if (el.closest(".gallery, .thumb-container, #thumbnail-container, #mt-floating-panel, #mt-studio-shadow-host")) {
      return false;
    }
    if (el.tagName === "CANVAS") {
      if (el.closest(".video-js, video, [data-player]")) return false;
      if (!el.width || !el.height) return false;
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        return rect.width >= MIN_WIDTH && rect.height >= MIN_HEIGHT;
      }
      return el.width >= MIN_WIDTH && el.height >= MIN_HEIGHT;
    }
    if (el.tagName !== "IMG") return false;
    const rect = el.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      return rect.width >= MIN_WIDTH && rect.height >= MIN_HEIGHT;
    }
    const w = el.naturalWidth || 0;
    const h = el.naturalHeight || 0;
    return w >= MIN_WIDTH && h >= MIN_HEIGHT;
  }

  function isImageInViewport(el) {
    if (!isMangaCandidate(el)) return false;
    const rect = el.getBoundingClientRect();
    const vh = window.innerHeight || document.documentElement.clientHeight;
    const visibleTop = Math.max(0, rect.top);
    const visibleBottom = Math.min(vh, rect.bottom);
    return visibleBottom - visibleTop >= Math.min(180, rect.height * 0.25);
  }

  function isSafeFetchUrl(urlStr) {
    try {
      const parsed = new URL(urlStr, location.href);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
      const host = (parsed.hostname || "").trim().toLowerCase().replace(/^\[|\]$/g, "").replace(/\.+$/, "");
      if (!host || host === "localhost" || host.endsWith(".localhost") || host.endsWith(".local")) return false;
      if (/^\d+$/.test(host) || /^0x[0-9a-f]+$/i.test(host)) return false;
      if (
        host === "0.0.0.0" ||
        /^127\./.test(host) ||
        /^10\./.test(host) ||
        /^192\.168\./.test(host) ||
        /^169\.254\./.test(host) ||
        /^0\./.test(host) ||
        /^172\.(1[6-9]|2\d|3[01])\./.test(host) ||
        /^100\.(6[4-9]|[7-9]\d|1([01]\d|2[0-7]))\./.test(host)
      ) {
        return false;
      }
      if (host === "::1" || host === "::" || host.startsWith("fe80:") || host.startsWith("fc") || host.startsWith("fd") || host.includes("::ffff:")) {
        return false;
      }
      return true;
    } catch (_) {
      return false;
    }
  }

  function resetElementStateIfSrcChanged(el) {
    if (!el || el.tagName !== "IMG") return false;
    const st = imgStateMap.get(el);
    if (!st || !st.translated) return false;
    const curSrc = (el.getAttribute("src") || el.currentSrc || el.src || "").trim();
    if (!curSrc) return false;
    if (
      (st.translatedObjectUrl && curSrc === st.translatedObjectUrl) ||
      (st.translatedDataUrl && curSrc === st.translatedDataUrl) ||
      (st.originalSrc && curSrc === st.originalSrc)
    ) {
      return false;
    }
    if (st.translatedObjectUrl) {
      revokeManagedUrl(st.translatedObjectUrl);
    }
    if (st.originalBlobUrl) {
      revokeManagedUrl(st.originalBlobUrl);
    }
    st.translated = false;
    st.busy = false;
    st.originalSrc = "";
    st.originalSrcset = "";
    st.originalBase64 = "";
    st.originalBlobUrl = "";
    st.translatedDataUrl = "";
    st.translatedObjectUrl = "";
    st.pictureSrcsets = null;
    const badge = imgBadgeMap.get(el);
    if (badge) {
      badge.classList.remove("mt-loading", "mt-error");
      badge.textContent = "🉐 Перевести";
      badge.title = "";
      updateBadgePosition(el, badge);
    }
    return true;
  }

  function resolveImageUrl(el) {
    if (!el || el.tagName === "CANVAS") return "";
    resetElementStateIfSrcChanged(el);
    const st = imgStateMap.get(el);
    const candidates = [
      st && st.translated ? st.originalSrc : "",
      el.currentSrc,
      el.src,
      el.dataset ? el.dataset.src : "",
      el.dataset ? el.dataset.lazySrc : "",
      el.dataset ? el.dataset.original : "",
      el.dataset ? el.dataset.url : "",
    ];
    for (const c of candidates) {
      if (typeof c === "string" && c.trim() && !c.startsWith("data:image/gif") && !c.startsWith("data:image/svg")) {
        return c.trim();
      }
    }
    return "";
  }

  function clearPictureSources(img, st) {
    const pic = img.parentElement;
    if (pic && pic.tagName === "PICTURE") {
      if (!st.pictureSrcsets) st.pictureSrcsets = new Map();
      pic.querySelectorAll("source").forEach((sourceEl) => {
        if (sourceEl.srcset && !st.pictureSrcsets.has(sourceEl)) {
          st.pictureSrcsets.set(sourceEl, sourceEl.srcset);
        }
        sourceEl.removeAttribute("srcset");
      });
    }
  }

  function restorePictureSources(img, st) {
    if (!st || !st.pictureSrcsets) return;
    st.pictureSrcsets.forEach((origSrcset, sourceEl) => {
      if (sourceEl && sourceEl.isConnected && origSrcset) {
        sourceEl.setAttribute("srcset", origSrcset);
      }
    });
  }

  function tryExtractCanvasBase64(el) {
    try {
      if (!el) return null;
      if (el.tagName === "CANVAS") {
        if (!el.width || !el.height) return null;
        return el.toDataURL("image/webp", 0.92);
      }
      if (!el.complete || !el.naturalWidth || !el.naturalHeight) return null;
      const canvas = document.createElement("canvas");
      canvas.width = el.naturalWidth;
      canvas.height = el.naturalHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(el, 0, 0);
      return canvas.toDataURL("image/webp", 0.92);
    } catch (_) {
      return null;
    }
  }

  function drawObjectUrlToCanvas(canvas, url) {
    return new Promise((resolve, reject) => {
      if (!canvas || canvas.tagName !== "CANVAS" || !url) {
        reject(new Error("Invalid canvas draw target"));
        return;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        reject(new Error("Canvas 2D context unavailable"));
        return;
      }
      const tmpImg = new Image();
      tmpImg.onload = () => {
        try {
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(tmpImg, 0, 0, canvas.width, canvas.height);
          resolve();
        } catch (err) {
          reject(err);
        }
      };
      tmpImg.onerror = () => reject(new Error("Не удалось отрисовать переведённое изображение на canvas"));
      tmpImg.src = url;
    });
  }

  async function readLimitedImage(res) {
    const oversized = () => Object.assign(new Error("Лимит изображения 25 МиБ"), { oversized:true });
    const limit = 25 * 1024 * 1024;
    if (Number(res.headers.get("content-length")) > limit) {
      await res.body?.cancel();
      throw oversized();
    }
    const reader = res.body.getReader(), parts = [];
    let size = 0;
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        size += value.byteLength;
        if (size > limit) {
          await reader.cancel();
          throw oversized();
        }
        parts.push(value);
      }
    } finally { reader.releaseLock(); }
    return new Blob(parts, { type:res.headers.get("content-type") || "application/octet-stream" });
  }

  async function tryFetchInPageContext(url) {
    if (!isSafeFetchUrl(url)) return null;
    try {
      const parsed = new URL(url, location.href);
      const credMode = parsed.origin === location.origin ? "include" : "omit";
      const res = await fetch(parsed.href, { credentials: credMode });
      if (!res.ok) return null;
      const blob = await readLimitedImage(res);
      if (!blob.size) return null;
      const dataUrl = await new Promise((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve(typeof reader.result === "string" ? reader.result : null);
        reader.onerror = () => resolve(null);
        reader.readAsDataURL(blob);
      });
      if (dataUrl) return dataUrl;
    } catch (e) { if (e.oversized) throw e; }
    return null;
  }

  function resolveCandidatePageIndex(targetEl) {
    const st = getMediaState(targetEl);
    if (st.pageIndex > 0) {
      return st.pageIndex;
    }
    const allCandidates = Array.from(document.querySelectorAll("img, canvas")).filter((el) => isMangaCandidate(el));
    const idx = allCandidates.indexOf(targetEl);
    const pageNum = idx >= 0 ? idx + 1 : 1;
    st.pageIndex = pageNum;
    return pageNum;
  }

  async function blobUrlToDataUrl(blobUrl) {
    if (!blobUrl || typeof blobUrl !== "string" || !blobUrl.startsWith("blob:")) return null;
    try {
      const res = await fetch(blobUrl);
      if (!res.ok) return null;
      const blob = await readLimitedImage(res);
      if (!blob || blob.size < 16) return null;
      return await new Promise((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve(typeof reader.result === "string" ? reader.result : null);
        reader.onerror = () => resolve(null);
        reader.readAsDataURL(blob);
      });
    } catch (e) {
      if (e.oversized) throw e;
      return null;
    }
  }

  async function translateSingleImage(el, badge, explicitPageIndex = null) {
    resetElementStateIfSrcChanged(el);
    const st = getMediaState(el);
    if (st.busy) return { ok: false, skipped: true };
    const srcUrl = st.isCanvas ? location.href : (st.originalSrc || resolveImageUrl(el));
    if (!srcUrl && !st.isCanvas) return { ok: false, error: "Пустой URL картинки" };

    const pageIndex = explicitPageIndex || resolveCandidatePageIndex(el);

    st.busy = true;
    if (badge) {
      badge.classList.remove("mt-error");
      badge.classList.add("mt-loading");
      badge.textContent = "⏳ Перевод...";
      updateBadgePosition(el, badge);
    }

    const reqId = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    activeTranslateRequestId = reqId;
    try {
      const isRetranslate = Boolean(st.translated);
      if ((el.naturalWidth || el.width) * (el.naturalHeight || el.height) > 40000000)
        throw new Error("Лимит изображения 40 Мпикс");
      let imageB64 = st.isCanvas
        ? (isRetranslate
            ? (st.originalBase64 || (st.originalBlobUrl ? await blobUrlToDataUrl(st.originalBlobUrl) : null))
            : tryExtractCanvasBase64(el))
        : null;
      if (st.isCanvas && imageB64 && !st.originalBlobUrl) {
        st.originalBlobUrl = dataUrlToBlobUrl(imageB64);
      }
      if (st.isCanvas && st.originalBlobUrl && st.originalBlobUrl.startsWith("blob:")) {
        st.originalBase64 = "";
      } else if (imageB64 && !st.originalBase64 && !isRetranslate) {
        st.originalBase64 = imageB64;
      }
      if (!imageB64 && !st.isCanvas && srcUrl) {
        imageB64 = await tryFetchInPageContext(srcUrl);
      }
      if (!st.isCanvas) {
        st.originalBase64 = "";
      }

      const response = await safeSendMessage({
        action: "TRANSLATE_IMAGE",
        requestId: reqId,
        imageUrl: st.isCanvas || imageB64 ? null : srcUrl,
        imageBase64: imageB64,
        translationProfile: settings.translationProfile,
        lang: settings.lang,
        readingDirection: settings.readingDirection,
        targetLang: settings.targetLang,
        model: settings.model,
        pipelineMode: settings.pipelineMode,
        useImageContext: settings.useImageContext,
        antiCensorshipPrompt: settings.antiCensorshipPrompt,
        uppercase: settings.uppercase,
        minFontSize: settings.minFontSize,
        maxFontSize: settings.maxFontSize,
        overflowMode: settings.overflowMode,
        detectFreeText: settings.detectFreeText,
        textFilterMode: settings.textFilterMode,
        skipSighs: settings.skipSighs,
        skipSfx: settings.skipSfx,
        minTextLength: settings.minTextLength,
        forceRetranslate: isRetranslate,
        autoSave: settings.autoSaveWeb !== false,
        saveDir: settings.webSaveDir || null,
        chapterTitle: document.title || location.hostname || "Web_Manga",
        pageUrl: location.href,
        pageIndex: pageIndex,
      });

      if (!response || !response.ok) {
        throw new Error((response && response.error) || "Ошибка сервера");
      }

      const result = response.data;
      if (result.blocks_count === 0 || !result.translated_image) {
        if (badge) badge.textContent = "Нет диалогов";
        return { ok: true, empty: true };
      }

      const finalDataUrl = result.translated_image.startsWith("data:")
        ? result.translated_image
        : `data:image/webp;base64,${result.translated_image}`;

      const nextObjUrl = dataUrlToBlobUrl(finalDataUrl);
      if (st.translatedObjectUrl) {
        revokeManagedUrl(st.translatedObjectUrl);
      }
      st.translatedDataUrl = nextObjUrl.startsWith("blob:") ? "" : finalDataUrl;
      st.translatedObjectUrl = nextObjUrl;
      st.translated = true;

      if (st.isCanvas) {
        await drawObjectUrlToCanvas(el, nextObjUrl);
      } else {
        if (!st.originalSrc) {
          st.originalSrc = srcUrl;
        }
        if (el.srcset && !st.originalSrcset) {
          st.originalSrcset = el.srcset;
          el.removeAttribute("srcset");
        }
        clearPictureSources(el, st);
        el.src = nextObjUrl;
      }

      showingOriginal = false;
      toggleOrigBtn.textContent = "👁 Показать оригинал";

      const langBadge = (result.detected_lang || settings.lang).toUpperCase();
      const savedMark = result.saved_output_path ? " 💾" : "";
      if (badge) {
        badge.textContent = result.missing_blocks ? "⚠ Пропущено " + result.missing_blocks + savedMark :
          `✅ ${langBadge}→${settings.targetLang.toUpperCase()} (${result.blocks_count})${savedMark} 🔁`;
        badge.title = result.saved_output_path
          ? `Сохранено на ПК: ${result.saved_output_path}\nНажмите, чтобы перевести страницу заново`
          : "Нажмите, чтобы перевести эту страницу заново с текущими настройками";
        const a = result.applied;
        if (a) badge.title += `\n${a.active_model} · Терминов в словаре ${a.glossary_count} · ${a.image_used ? "С изображением" : "Только текст"}`;
      }
      toggleOrigBtn.style.display = "block";
      if (result.missing_blocks) return {ok:false,error:"Неполный перевод. Пропущено " + result.missing_blocks};
      return { ok: true, blocks: result.blocks_count };
    } catch (err) {
      console.error("[MangaTranslator] Ошибка:", err);
      if (badge) {
        badge.textContent = "❌ Ошибка (повторить)";
        badge.classList.add("mt-error");
      }
      statusText.textContent = `❌ ${err.message}`;
      return { ok: false, error: err.message };
    } finally {
      if (activeTranslateRequestId === reqId) {
        activeTranslateRequestId = null;
      }
      st.busy = false;
      if (badge) {
        badge.classList.remove("mt-loading");
        updateBadgePosition(el, badge);
      }
    }
  }

  let badgesLayer = $mt("mt-badges-layer");
  if (!badgesLayer) {
    badgesLayer = document.createElement("div");
    badgesLayer.id = "mt-badges-layer";
    uiRoot.appendChild(badgesLayer);
  }

  const trackedImages = new Set();
  const visibleTrackedImages = new Set();
  const hookedLoadTargets = new Set();
  const imgBadgeMap = new WeakMap();
  const hookedLoadImages = new WeakSet();

  const intersectionObserver = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          const target = entry.target;
          if (!target.isConnected) {
            visibleTrackedImages.delete(target);
            trackedImages.delete(target);
            return;
          }
          if (entry.isIntersecting) {
            visibleTrackedImages.add(target);
          } else {
            visibleTrackedImages.delete(target);
            const b = imgBadgeMap.get(target);
            if (b && !b.classList.contains("mt-loading") && !b.classList.contains("mt-error")) {
              b.classList.remove("mt-visible");
              updateBadgePosition(target, b);
            }
          }
        });
      }, { rootMargin: "150px 0px" })
    : null;

  function updateBadgePosition(el, badge) {
    if (!el || !el.isConnected || !badge) return;
    const rect = el.getBoundingClientRect();
    const isVisibleInViewport =
      rect.width >= MIN_WIDTH &&
      rect.height >= MIN_HEIGHT &&
      rect.bottom > 40 &&
      rect.top < window.innerHeight - 40 &&
      rect.right > 40 &&
      rect.left < window.innerWidth - 40;

    const isActiveState =
      badge.classList.contains("mt-visible") ||
      badge.classList.contains("mt-loading") ||
      badge.classList.contains("mt-error") ||
      badge.matches(":hover");

    if (!isVisibleInViewport || !isActiveState) {
      badge.style.top = "-9999px";
      return;
    }

    const clampedTop = Math.max(10, Math.min(rect.top + 10, rect.bottom - 38));
    const rightOffset = Math.max(10, document.documentElement.clientWidth - rect.right + 10);
    badge.style.top = `${Math.round(clampedTop)}px`;
    badge.style.right = `${Math.round(rightOffset)}px`;
  }

  function cleanupDisconnectedElement(el) {
    visibleTrackedImages.delete(el);
    trackedImages.delete(el);
    if (intersectionObserver) {
      try { intersectionObserver.unobserve(el); } catch (_) {}
    }
    const badge = imgBadgeMap.get(el);
    if (badge) badge.remove();
    imgBadgeMap.delete(el);
    const st = imgStateMap.get(el);
    if (st) {
      if (st.translatedObjectUrl) revokeManagedUrl(st.translatedObjectUrl);
      if (st.originalBlobUrl) revokeManagedUrl(st.originalBlobUrl);
      if (Array.isArray(st.listeners)) {
        st.listeners.forEach(([target, evt, fn, opts]) => {
          try { target.removeEventListener(evt, fn, opts); } catch (_) {}
        });
        st.listeners = [];
      }
    }
  }

  function refreshActiveBadgePositions() {
    visibleTrackedImages.forEach((el) => {
      if (!el.isConnected) {
        cleanupDisconnectedElement(el);
        return;
      }
      const badge = imgBadgeMap.get(el);
      if (badge) {
        updateBadgePosition(el, badge);
      }
    });
  }

  let scrollScanTimer = null;
  let mutationScanTimer = null;
  const onWindowScroll = () => {
    refreshActiveBadgePositions();
    if (!scrollScanTimer) {
      scrollScanTimer = setTimeout(() => {
        scrollScanTimer = null;
        scanPageImages();
      }, 250);
    }
  };

  const onWindowResize = () => {
    refreshActiveBadgePositions();
    applySavedPanelPosition();
  };

  window.addEventListener("scroll", onWindowScroll, { passive: true });
  window.addEventListener("resize", onWindowResize, { passive: true });

  /* Отслеживание наведения по координатам курсора — только среди видимых в viewport кандидатов */
  let pointerRafPending = false;
  let lastPointerX = -1;
  let lastPointerY = -1;
  const onGlobalPointerMove = (e) => {
    lastPointerX = e.clientX;
    lastPointerY = e.clientY;
    if (pointerRafPending) return;
    pointerRafPending = true;
    requestAnimationFrame(() => {
      pointerRafPending = false;
      if (panel.classList.contains("mt-open")) {
        const pRect = panel.getBoundingClientRect();
        if (
          lastPointerX >= pRect.left &&
          lastPointerX <= pRect.right &&
          lastPointerY >= pRect.top &&
          lastPointerY <= pRect.bottom
        ) {
          return;
        }
      }
      visibleTrackedImages.forEach((el) => {
        if (!el.isConnected) {
          cleanupDisconnectedElement(el);
          return;
        }
        const badge = imgBadgeMap.get(el);
        if (!badge) return;
        const r = el.getBoundingClientRect();
        const inside =
          r.width >= MIN_WIDTH &&
          r.height >= MIN_HEIGHT &&
          lastPointerX >= r.left &&
          lastPointerX <= r.right &&
          lastPointerY >= r.top &&
          lastPointerY <= r.bottom;
        if (inside) {
          if (!badge.classList.contains("mt-visible")) {
            badge.classList.add("mt-visible");
          }
          updateBadgePosition(el, badge);
        } else if (!badge.matches(":hover") && badge.classList.contains("mt-visible")) {
          badge.classList.remove("mt-visible");
          updateBadgePosition(el, badge);
        }
      });
    });
  };
  window.addEventListener("mousemove", onGlobalPointerMove, { passive: true });

  function attachBadgeToImage(el) {
    if (imgBadgeMap.has(el)) return;
    if (!isMangaCandidate(el)) return;

    if (!badgesLayer || !badgesLayer.isConnected) {
      badgesLayer = $mt("mt-badges-layer");
      if (!badgesLayer) {
        badgesLayer = document.createElement("div");
        badgesLayer.id = "mt-badges-layer";
        uiRoot.appendChild(badgesLayer);
      }
    }

    const st = getMediaState(el);
    const badge = document.createElement("button");
    badge.type = "button";
    badge.className = "mt-translate-badge";
    badge.textContent = "🉐 Перевести";

    const showBadge = () => {
      if (!isMangaCandidate(el)) return;
      badge.classList.add("mt-visible");
      updateBadgePosition(el, badge);
    };

    const hideBadge = () => {
      badge.classList.remove("mt-visible");
      setTimeout(() => {
        if (!badge.matches(":hover") && !badge.classList.contains("mt-visible")) {
          updateBadgePosition(el, badge);
        }
      }, 60);
    };

    const onBadgeEnter = () => {
      badge.classList.add("mt-visible");
      updateBadgePosition(el, badge);
    };

    const onBadgeClick = (e) => {
      if (!e.isTrusted) return;
      e.preventDefault();
      e.stopPropagation();
      translateSingleImage(el, badge);
    };

    el.addEventListener("mouseenter", showBadge);
    el.addEventListener("mouseleave", hideBadge);
    badge.addEventListener("mouseenter", onBadgeEnter);
    badge.addEventListener("mouseleave", hideBadge);
    badge.addEventListener("click", onBadgeClick);
    st.listeners.push(
      [el, "mouseenter", showBadge, false],
      [el, "mouseleave", hideBadge, false],
      [badge, "mouseenter", onBadgeEnter, false],
      [badge, "mouseleave", hideBadge, false],
      [badge, "click", onBadgeClick, false]
    );

    badgesLayer.appendChild(badge);
    imgBadgeMap.set(el, badge);
    trackedImages.add(el);
    if (intersectionObserver) {
      intersectionObserver.observe(el);
    }
    if (isImageInViewport(el)) {
      visibleTrackedImages.add(el);
    }
  }

  function scanPageImages() {
    document.querySelectorAll("img, canvas").forEach((el) => {
      resetElementStateIfSrcChanged(el);
      if (imgBadgeMap.has(el)) return;
      if (isMangaCandidate(el)) {
        attachBadgeToImage(el);
      } else if (el.tagName === "IMG" && !hookedLoadImages.has(el)) {
        hookedLoadImages.add(el);
        hookedLoadTargets.add(el);
        const onImgLoad = () => attachBadgeToImage(el);
        const st = getMediaState(el);
        el.addEventListener("load", onImgLoad);
        st.listeners.push([el, "load", onImgLoad, false]);
      }
    });
  }

  async function runImagesBatchTranslation(candidates, modeLabel = "страницы") {
    if (pageBatchRunning) return;
    if (!candidates || candidates.length === 0) {
      statusText.textContent = "Страницы для перевода не найдены.";
      return;
    }

    pageBatchRunning = true;
    pageStopRequested = false;
    translateAllBtn.disabled = true;
    translateViewportBtn.disabled = true;
    stopPageBtn.style.display = "inline-block";
    pageProgressWrap.style.display = "flex";
    pageProgressFill.style.width = "0%";

    let okCount = 0;
    let failCount = 0;
    let lastError = "";

    for (let i = 0; i < candidates.length; i++) {
      if (pageStopRequested) {
        break;
      }
      const pct = Math.round((i / candidates.length) * 100);
      pageProgressFill.style.width = `${pct}%`;
      pageProgressText.textContent = `⏳ Перевод ${i + 1} из ${candidates.length} (готово: ${okCount})...`;
      statusText.textContent = `⏳ Перевод ${modeLabel}: ${i + 1} из ${candidates.length}...`;

      const res = await translateSingleImage(candidates[i], imgBadgeMap.get(candidates[i]));
      if (pageStopRequested) {
        break;
      }
      if (res && res.ok) {
        okCount++;
      } else if (!res?.skipped) {
        failCount++;
        lastError = res?.error || "Ошибка";
      }
      pageProgressFill.style.width = `${Math.round(((i + 1) / candidates.length) * 100)}%`;
    }

    pageBatchRunning = false;
    translateAllBtn.disabled = false;
    translateViewportBtn.disabled = false;
    stopPageBtn.style.display = "none";
    setTimeout(() => {
      if (!pageBatchRunning) pageProgressWrap.style.display = "none";
    }, 3000);

    if (pageStopRequested) {
      statusText.textContent = `⏸ Остановлено: переведено ${okCount} из ${candidates.length} стр.`;
    } else if (failCount === 0) {
      statusText.textContent = `✅ Готово! Переведено: ${okCount} из ${candidates.length} стр.`;
    } else if (okCount > 0) {
      statusText.textContent = `⚠️ Переведено: ${okCount}, ошибок: ${failCount} (${lastError})`;
    } else {
      statusText.textContent = `❌ Ошибка (${failCount} стр.): ${lastError}`;
    }
  }

  async function translateAllVisibleImages() {
    scanPageImages();
    const allMangaImgs = Array.from(document.querySelectorAll("img, canvas")).filter((el) => {
      resetElementStateIfSrcChanged(el);
      return isMangaCandidate(el);
    });
    let candidates = allMangaImgs.filter((el) => !imgStateMap.get(el)?.translated);
    if (candidates.length === 0 && allMangaImgs.length > 0) {
      candidates = allMangaImgs;
    }
    await runImagesBatchTranslation(candidates, "главы");
  }

  async function translateViewportImagesOnly() {
    scanPageImages();
    const viewportImgs = Array.from(document.querySelectorAll("img, canvas")).filter((el) => {
      resetElementStateIfSrcChanged(el);
      return isImageInViewport(el);
    });
    if (viewportImgs.length === 0) {
      statusText.textContent = "На текущем экране не найдено кадров манги.";
      return;
    }
    await runImagesBatchTranslation(viewportImgs, "текущего экрана");
  }

  stopPageBtn.addEventListener("click", () => {
    pageStopRequested = true;
    statusText.textContent = "⏹ Прерывание перевода...";
    safeSendMessage({
      action: "CANCEL_TRANSLATE",
      requestId: activeTranslateRequestId || null,
    });
  });

  async function toggleOriginalAll() {
    const translatedEls = Array.from(trackedImages).filter((el) => {
      const st = imgStateMap.get(el);
      return Boolean(el.isConnected && st && st.translated);
    });
    if (translatedEls.length === 0) return;

    showingOriginal = !showingOriginal;
    for (const el of translatedEls) {
      const st = imgStateMap.get(el);
      if (!st) continue;
      if (st.isCanvas) {
        const targetUrl = showingOriginal ? st.originalBlobUrl : st.translatedObjectUrl;
        if (targetUrl) {
          try { await drawObjectUrlToCanvas(el, targetUrl); } catch (_) {}
        }
        continue;
      }
      if (showingOriginal) {
        el.src = st.originalSrc;
        if (st.originalSrcset) {
          el.setAttribute("srcset", st.originalSrcset);
        }
        restorePictureSources(el, st);
      } else {
        if (el.srcset) el.removeAttribute("srcset");
        clearPictureSources(el, st);
        el.src = st.translatedObjectUrl || st.translatedDataUrl;
      }
    }
    toggleOrigBtn.textContent = showingOriginal ? "👁 Вернуть перевод" : "👁 Показать оригинал";
  }

  function pollFolderStatus() {
    if (folderPollTimer) clearInterval(folderPollTimer);
    folderProgressWrap.style.display = "flex";

    folderPollTimer = setInterval(async () => {
      const res = await safeSendMessage({ action: "GET_FOLDER_STATUS" });
      if (!res || !res.ok || !res.data) return;

      const st = res.data;
      if (st.status === "running") {
        const pct = st.total > 0 ? Math.round((st.current / st.total) * 100) : 0;
        progressBarFill.style.width = `${pct}%`;
        const detLang = (st.detected_lang || st.lang || "auto").toUpperCase();
        folderProgressText.textContent = `[${st.current}/${st.total} | ${detLang}] ${st.current_file} (${st.elapsed_sec}с)`;
        folderBtn.disabled = true;
        folderStopBtn.style.display = "inline-block";
      } else if (st.status === "completed") {
        clearInterval(folderPollTimer);
        folderPollTimer = null;
        progressBarFill.style.width = "100%";
        folderProgressText.textContent = `✅ Готово! Все ${st.total} стр. за ${st.elapsed_sec}с`;
        statusText.textContent = "Папка с переводом открыта в Проводнике!";
        folderBtn.disabled = false;
        folderStopBtn.style.display = "none";
      } else if (st.status === "stopped") {
        clearInterval(folderPollTimer);
        folderPollTimer = null;
        folderProgressText.textContent = `⏸ Остановлено на ${st.current}/${st.total} стр. (прогресс сохранен)`;
        statusText.textContent = "Перевод папки поставлен на паузу.";
        folderBtn.disabled = false;
        folderStopBtn.style.display = "none";
      } else if (st.status === "error") {
        clearInterval(folderPollTimer);
        folderPollTimer = null;
        folderProgressText.textContent = `❌ Ошибка: ${st.error}`;
        folderBtn.disabled = false;
        folderStopBtn.style.display = "none";
      } else if (st.status === "idle") {
        clearInterval(folderPollTimer);
        folderPollTimer = null;
        folderProgressWrap.style.display = "none";
        folderBtn.disabled = false;
        folderStopBtn.style.display = "none";
      }
    }, 1000);
  }

  folderStopBtn.addEventListener("click", async (e) => {
    if (!e.isTrusted) return;
    folderProgressText.textContent = "⏸ Остановка перевода папки...";
    await safeSendMessage({ action: "STOP_FOLDER_TRANSLATION" });
  });

  folderBtn.addEventListener("click", async (e) => {
    if (!e.isTrusted) return;
    statusText.textContent = "Выберите папку в открывшемся окне Windows...";
    folderBtn.disabled = true;

    const res = await safeSendMessage({
      action: "START_FOLDER_TRANSLATION",
      lang: settings.lang,
      readingDirection: settings.readingDirection,
      targetLang: settings.targetLang,
      model: settings.model,
      pipelineMode: settings.pipelineMode,
      translationProfile: settings.translationProfile,
      useImageContext: settings.useImageContext,
      antiCensorshipPrompt: settings.antiCensorshipPrompt,
      uppercase: settings.uppercase,
      minFontSize: settings.minFontSize,
      maxFontSize: settings.maxFontSize,
      overflowMode: settings.overflowMode,
      detectFreeText: settings.detectFreeText,
      textFilterMode: settings.textFilterMode,
      skipSighs: settings.skipSighs,
      skipSfx: settings.skipSfx,
      minTextLength: settings.minTextLength,
    });

    if (!res || !res.ok || !res.data) {
      statusText.textContent = `Ошибка: ${(res && res.error) || "Сервер недоступен"}`;
      folderBtn.disabled = false;
      return;
    }

    if (res.data.status === "cancelled") {
      statusText.textContent = "Выбор папки отменен.";
      folderBtn.disabled = false;
      return;
    }

    if (res.data.status === "busy") {
      statusText.textContent = `⏳ ${res.data.message || "Диалог выбора папки уже открыт."}`;
      folderBtn.disabled = false;
      return;
    }

    if (typeof res.data.total_images !== "number") {
      statusText.textContent = `ℹ️ ${res.data.message || "Перевод папки не запущен."}`;
      folderBtn.disabled = false;
      return;
    }

    statusText.textContent = `Перевод папки (${res.data.total_images} стр., пропущено готовых: ${res.data.already_translated || 0})...`;
    pollFolderStatus();
  });

  translateAllBtn.addEventListener("click", (e) => {
    if (!e.isTrusted) return;
    translateAllVisibleImages();
  });
  translateViewportBtn.addEventListener("click", (e) => {
    if (!e.isTrusted) return;
    translateViewportImagesOnly();
  });
  toggleOrigBtn.addEventListener("click", (e) => {
    if (!e.isTrusted) return;
    toggleOriginalAll();
  });

  const onRuntimeMessage = (msg, _sender, sendResponse) => {
    if (_sender && _sender.id && _sender.id !== chrome.runtime.id) {
      return false;
    }
    if (msg && msg.action === "TOGGLE_PANEL") {
      const willOpen = !panel.classList.contains("mt-open");
      setPanelOpenState(willOpen);
      if (typeof sendResponse === "function") sendResponse({ ok: true, open: willOpen });
      return false;
    }
    if (msg && msg.action === "TRIGGER_TRANSLATE_PAGE") {
      if (!panel.classList.contains("mt-open")) {
        setPanelOpenState(true);
      }
      translateAllVisibleImages();
      if (typeof sendResponse === "function") sendResponse({ ok: true });
      return false;
    }
    return false;
  };
  chrome.runtime.onMessage.addListener(onRuntimeMessage);

  function isEditableTarget(target) {
    if (!target || target.nodeType !== 1) return false;
    const tag = target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
    return Boolean(target.isContentEditable);
  }

  const onKeyDown = (e) => {
    if (!e.isTrusted) return;
    if (isEditableTarget(e.target)) return;
    if (e.altKey && !e.ctrlKey && !e.metaKey && (e.code === "KeyT" || e.key === "t" || e.key === "T")) {
      e.preventDefault();
      if (!panel.classList.contains("mt-open")) {
        setPanelOpenState(true);
      }
      translateAllVisibleImages();
    }
  };
  window.addEventListener("keydown", onKeyDown);

  scanPageImages();
  const observer = new MutationObserver((mutations) => {
    for (const m of mutations) {
      if (m.type === "attributes" && m.target && m.target.tagName === "IMG") {
        resetElementStateIfSrcChanged(m.target);
      }
    }
    if (mutationScanTimer) return;
    mutationScanTimer = setTimeout(() => {
      mutationScanTimer = null;
      scanPageImages();
    }, 250);
  });
  if (document.body) {
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["src", "srcset", "data-src", "data-lazy-src", "data-original", "width", "height"],
    });
  }

  window.__mtCleanup = () => {
    const wasOpen = panel.classList.contains("mt-open");
    pageStopRequested = true;
    if (activeTranslateRequestId) {
      safeSendMessage({ action: "CANCEL_TRANSLATE", requestId: activeTranslateRequestId });
      activeTranslateRequestId = null;
    }
    observer.disconnect();
    if (intersectionObserver) {
      try { intersectionObserver.disconnect(); } catch (_) {}
    }
    window.removeEventListener("keydown", onKeyDown);
    window.removeEventListener("scroll", onWindowScroll);
    window.removeEventListener("resize", onWindowResize);
    window.removeEventListener("mousemove", onGlobalPointerMove);
    window.removeEventListener("mousemove", onWindowMouseMove);
    window.removeEventListener("mouseup", onWindowMouseUp);
    const deferredRevokeUrls = new Set();
    Array.from(trackedImages).forEach((el) => {
      const st = imgStateMap.get(el);
      if (el.isConnected && st && st.translated) {
        if (st.isCanvas) {
          const origBlob = st.originalBlobUrl;
          if (origBlob) {
            deferredRevokeUrls.add(origBlob);
            activeObjectUrls.delete(origBlob);
            st.originalBlobUrl = "";
            drawObjectUrlToCanvas(el, origBlob)
              .catch(() => {})
              .finally(() => revokeManagedUrl(origBlob));
          }
        } else if (st.originalSrc) {
          el.src = st.originalSrc;
          if (st.originalSrcset) {
            el.setAttribute("srcset", st.originalSrcset);
          }
          restorePictureSources(el, st);
        }
      }
      cleanupDisconnectedElement(el);
    });
    hookedLoadTargets.forEach((el) => {
      const st = imgStateMap.get(el);
      if (st && Array.isArray(st.listeners)) {
        st.listeners.forEach(([target, evt, fn, opts]) => {
          try { target.removeEventListener(evt, fn, opts); } catch (_) {}
        });
        st.listeners = [];
      }
    });
    hookedLoadTargets.clear();
    visibleTrackedImages.clear();
    trackedImages.clear();
    Array.from(activeObjectUrls).forEach((url) => {
      if (!deferredRevokeUrls.has(url)) revokeManagedUrl(url);
    });
    activeObjectUrls.clear();
    if (scrollScanTimer) clearTimeout(scrollScanTimer);
    if (mutationScanTimer) clearTimeout(mutationScanTimer);
    if (folderPollTimer) clearInterval(folderPollTimer);
    if (pullPollTimer) clearInterval(pullPollTimer);
    if (shadowHost && shadowHost.isConnected) shadowHost.remove();
    try {
      chrome.runtime.onMessage.removeListener(onRuntimeMessage);
    } catch (_) {}
    return { open: wasOpen };
  };
})();
