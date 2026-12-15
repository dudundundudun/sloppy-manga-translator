/**
 * Background Service Worker (v6.1.0)
 *
 * Изменения v6.1.0:
 * 1. Персистентность activeServerBase в chrome.storage.session при усыплении MV3 Service Worker.
 * 2. SSRF-валидация URL изображений, отказ от credentials: "include", таймаут 30с и лимит 25 МБ в fetchImageAsDataUrl.
 * 3. Надежный цикл ожидания после on-demand инъекции content.js (chrome.scripting.executeScript).
 * 4. Проверка sender.id / структуры msg и корректная передача clear_api_key.
 */

const SERVER_URLS = ["http://127.0.0.1:8000", "http://localhost:8000"];
const MAX_REMOTE_IMAGE_BYTES = 25 * 1024 * 1024;
let activeServerBase = SERVER_URLS[0];
const activeTranslateControllers = new Map();

async function getActiveServerBase() {
  try {
    if (chrome.storage && chrome.storage.session) {
      const stored = await chrome.storage.session.get("mt_active_server_base");
      if (stored && typeof stored.mt_active_server_base === "string" && SERVER_URLS.includes(stored.mt_active_server_base)) {
        activeServerBase = stored.mt_active_server_base;
      }
    }
  } catch (_) {}
  return activeServerBase;
}

async function setActiveServerBase(baseUrl) {
  activeServerBase = baseUrl;
  try {
    if (chrome.storage && chrome.storage.session) {
      await chrome.storage.session.set({ mt_active_server_base: baseUrl });
    }
  } catch (_) {}
}

function isSafeRemoteImageUrl(urlStr) {
  try {
    const parsed = new URL(urlStr);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return false;
    }
    const host = (parsed.hostname || "").trim().toLowerCase().replace(/^\[|\]$/g, "").replace(/\.+$/, "");
    if (!host || host === "localhost" || host.endsWith(".localhost") || host.endsWith(".local")) {
      return false;
    }
    if (/^\d+$/.test(host) || /^0x[0-9a-f]+$/i.test(host)) {
      return false;
    }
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
    if (
      host.includes(":") &&
      (
        host === "::1" ||
        host === "::" ||
        host.startsWith("fe80:") ||
        /^f[cd][0-9a-f]{2}:/i.test(host) ||
        host.includes("::ffff:")
      )
    ) {
      return false;
    }
    return true;
  } catch (_) {
    return false;
  }
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode.apply(null, chunk);
  }
  return btoa(binary);
}

async function blobToDataUrl(blob) {
  const nativeMime = (blob.type || "").toLowerCase();
  if (
    nativeMime === "image/jpeg" ||
    nativeMime === "image/jpg" ||
    nativeMime === "image/webp" ||
    nativeMime === "image/png"
  ) {
    const buffer = await blob.arrayBuffer();
    return `data:${nativeMime};base64,${arrayBufferToBase64(buffer)}`;
  }

  try {
    if (typeof OffscreenCanvas !== "undefined" && typeof createImageBitmap !== "undefined") {
      const bitmap = await createImageBitmap(blob);
      const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
      const ctx = canvas.getContext("2d");
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();
      const webpBlob = await canvas.convertToBlob({ type: "image/webp", quality: 0.92 });
      const buffer = await webpBlob.arrayBuffer();
      return `data:image/webp;base64,${arrayBufferToBase64(buffer)}`;
    }
  } catch (_) {}

  const mime = nativeMime.startsWith("image/") ? nativeMime : "image/png";
  const buffer = await blob.arrayBuffer();
  return `data:${mime};base64,${arrayBufferToBase64(buffer)}`;
}

async function callLocalServer(endpoint, options = {}, timeoutMs = 180000, externalSignal = null) {
  let lastError = null;
  const method = String(options.method || "GET").toUpperCase();
  const hasBody = options.body !== undefined && options.body !== null;
  const currentBase = await getActiveServerBase();

  for (const baseUrl of [currentBase, ...SERVER_URLS.filter((u) => u !== currentBase)]) {
    if (externalSignal && externalSignal.aborted) {
      const cancelErr = new Error("Перевод остановлен пользователем");
      cancelErr.noRetry = true;
      throw cancelErr;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const onExternalAbort = () => controller.abort();
    if (externalSignal && typeof externalSignal.addEventListener === "function") {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }

    try {
      const reqHeaders = { ...(options.headers || {}) };
      if (hasBody && !reqHeaders["Content-Type"]) {
        reqHeaders["Content-Type"] = "application/json";
      }

      const res = await fetch(`${baseUrl}${endpoint}`, {
        ...options,
        method,
        cache: "no-store",
        signal: controller.signal,
        headers: reqHeaders,
      });

      if (res.status === 204) return {};
      const contentType = res.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        const data = await res.json();
        if (!res.ok) {
          const httpErr = new Error(data.detail || data.error || `Ошибка сервера HTTP ${res.status}`);
          httpErr.httpStatus = res.status;
          httpErr.noRetry = true;
          throw httpErr;
        }
        await setActiveServerBase(baseUrl);
        return data;
      }

      if (res.status === 502 || res.status === 503) {
        lastError = new Error(
          `HTTP ${res.status}: VPN или прокси перехватывает локальный адрес ${baseUrl}. Отключите прокси для 127.0.0.1.`
        );
        if (method === "GET") {
          continue;
        }
        lastError.noRetry = true;
        throw lastError;
      }

      const text = await res.text();
      const nonJsonErr = new Error(`Некорректный ответ сервера (${res.status}): ${text.slice(0, 120)}`);
      nonJsonErr.httpStatus = res.status;
      nonJsonErr.noRetry = true;
      throw nonJsonErr;
    } catch (err) {
      if (err && err.noRetry) {
        throw err;
      }
      if (err && err.name === "AbortError") {
        if (externalSignal && externalSignal.aborted) {
          const cancelErr = new Error("Перевод остановлен пользователем");
          cancelErr.noRetry = true;
          throw cancelErr;
        }
        lastError = new Error(`Превышен таймаут ожидания ответа от ${baseUrl}${endpoint}`);
        if (method !== "GET") {
          lastError.noRetry = true;
          throw lastError;
        }
      } else {
        lastError = err;
      }
      if (method !== "GET") throw lastError;
    } finally {
      clearTimeout(timer);
      if (externalSignal && typeof externalSignal.removeEventListener === "function") {
        externalSignal.removeEventListener("abort", onExternalAbort);
      }
    }
  }

  throw lastError || new Error("Локальный сервер (127.0.0.1:8000) недоступен");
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

async function fetchImageAsDataUrl(imageUrl) {
  if (!imageUrl) {
    throw new Error("Пустой URL изображения");
  }
  if (imageUrl.startsWith("data:image/")) {
    return imageUrl;
  }
  if (!isSafeRemoteImageUrl(imageUrl)) {
    throw new Error("Запрещенный URL изображения");
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 30000);
  try {
    const res = await fetch(imageUrl, {
      method: "GET",
      credentials: "omit",
      cache: "no-cache",
      signal: controller.signal,
    });

    if (!res.ok) {
      throw new Error(`HTTP ${res.status} при скачивании картинки`);
    }

    const blob = await readLimitedImage(res);
    if (!blob.size) throw new Error("Скачан пустой файл изображения");
    return await blobToDataUrl(blob);
  } finally {
    clearTimeout(timer);
  }
}

function imageJobBody(metadata, encoded) {
  const json = new TextEncoder().encode(JSON.stringify(metadata));
  if (json.length > 65536) throw new Error("Слишком длинное описание страницы");
  const data = encoded ? encoded.slice(encoded.indexOf(",") + 1) : "";
  if (data.length > Math.ceil(MAX_REMOTE_IMAGE_BYTES / 3) * 4) throw new Error("Лимит изображения 25 МиБ");
  const bytes = atob(data);
  if (bytes.length > MAX_REMOTE_IMAGE_BYTES) throw new Error("Лимит изображения 25 МиБ");
  const result = new Uint8Array(4 + json.length + bytes.length);
  new DataView(result.buffer).setUint32(0, json.length, true);
  result.set(json, 4);
  for (let i = 0; i < bytes.length; i++) result[4 + json.length + i] = bytes.charCodeAt(i);
  return result;
}

async function translateJob(metadata, encoded, signal) {
  const path = "/translate/jobs?id=" + crypto.randomUUID();
  const body = imageJobBody(metadata, encoded);
  const release = () => callLocalServer(path, { method:"DELETE" }, 10000).catch(() => {});
  let result;
  try {
    try {
      result = await callLocalServer(path, { method:"POST", headers:{"Content-Type":"application/octet-stream"}, body }, 30000, signal);
    } catch (e) {
      if (signal.aborted || (e.httpStatus && e.httpStatus < 500)) throw e;
      // The server may already have received the job. Only look up its ID.
    }
    let failures = 0;
    while (!result || result.status === "running") {
      if (signal.aborted) throw new Error("Перевод остановлен пользователем");
      if (result || failures) await new Promise(resolve => setTimeout(resolve, 1000));
      try {
        result = await callLocalServer(path, { method:"GET" }, 30000, signal);
        failures = 0;
      } catch (e) {
        if (e.httpStatus && e.httpStatus !== 404 && e.httpStatus !== 410) void release();
        if (signal.aborted || e.httpStatus || ++failures >= 5) throw e;
      }
    }
    return result;
  } finally {
    if (signal.aborted || result && result.status !== "running") void release();
  }
}

async function sendMessageToTab(tabId, payload) {
  try {
    await chrome.tabs.sendMessage(tabId, payload);
    return;
  } catch (_) {}

  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ["content.js"],
    });
    for (let attempt = 0; attempt < 6; attempt++) {
      await new Promise((resolve) => setTimeout(resolve, 80 * (attempt + 1)));
      try {
        await chrome.tabs.sendMessage(tabId, payload);
        return;
      } catch (_) {}
    }
  } catch (injErr) {
    console.warn("[MangaTranslator] Не удалось внедрить скрипт:", injErr);
  }
}

chrome.action.onClicked.addListener((tab) => {
  if (tab && tab.id) {
    sendMessageToTab(tab.id, { action: "TOGGLE_PANEL" });
  }
});

chrome.commands.onCommand.addListener(async (command) => {
  if (command === "translate-page") {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab && tab.id) {
      sendMessageToTab(tab.id, { action: "TRIGGER_TRANSLATE_PAGE" });
    }
  }
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  (async () => {
    try {
      if (!sender || sender.id !== chrome.runtime.id) {
        sendResponse({ ok: false, error: "Недоверенный отправитель сообщения" });
        return;
      }
      if (!msg || typeof msg !== "object" || typeof msg.action !== "string") {
        sendResponse({ ok: false, error: "Некорректный формат сообщения" });
        return;
      }
      switch (msg.action) {
        case "CHECK_HEALTH": {
          const data = await callLocalServer("/health", { method: "GET" }, 25000);
          sendResponse({ ok: true, data });
          break;
        }

        case "GET_ACTIVE_SERVER_BASE": {
          const baseUrl = await getActiveServerBase();
          sendResponse({ ok: true, data: { baseUrl } });
          break;
        }

        case "REQUEST_HOST_PERMISSION": {
          let pattern = String(msg.originPattern || "").trim();
          if (!pattern && typeof msg.url === "string" && msg.url.trim()) {
            try {
              const parsed = new URL(msg.url.trim());
              if (parsed.protocol === "https:" || parsed.protocol === "http:") {
                pattern = `${parsed.protocol}//${parsed.host}/*`;
              }
            } catch (_) {}
          }
          if (!/^https?:\/\/[^/\s]+\/\*$/.test(pattern) || !isSafeRemoteImageUrl(pattern.slice(0, -1))) {
            sendResponse({ ok: false, error: "Некорректный origin для разрешения CORS" });
            break;
          }
          const granted = await chrome.permissions.contains({ origins: [pattern] });
          if (granted) {
            sendResponse({ ok: true, data: { granted: true, originPattern: pattern } });
            break;
          }
          const grantUrl = `${chrome.runtime.getURL("grant.html")}?origin=${encodeURIComponent(pattern)}`;
          try {
            if (chrome.windows && chrome.windows.create) {
              await chrome.windows.create({
                url: grantUrl,
                type: "popup",
                width: 460,
                height: 280,
                focused: true,
              });
            } else {
              await chrome.tabs.create({ url: grantUrl });
            }
          } catch (_) {
            await chrome.tabs.create({ url: grantUrl });
          }
          sendResponse({
            ok: true,
            data: { granted: false, pendingPrompt: true, originPattern: pattern },
          });
          break;
        }

        case "CANCEL_TRANSLATE": {
          const tabPrefix = `${sender?.tab?.id ?? 0}:`;
          let cancelled = 0;
          if (msg.requestId) {
            const exactKey = `${tabPrefix}${String(msg.requestId)}`;
            const ac = activeTranslateControllers.get(exactKey);
            if (ac) {
              ac.abort();
              activeTranslateControllers.delete(exactKey);
              cancelled += 1;
            }
          } else {
            for (const [key, ac] of activeTranslateControllers.entries()) {
              if (key.startsWith(tabPrefix)) {
                ac.abort();
                activeTranslateControllers.delete(key);
                cancelled += 1;
              }
            }
          }
          // The tab owns only its own fetches. Chapter jobs have independent cancellation.
          sendResponse({ ok: true, data: { cancelled } });
          break;
        }

        case "GET_MODELS": {
          const refreshParam = msg.refresh ? "?refresh=true" : "?refresh=false";
          const data = await callLocalServer(`/models${refreshParam}`, { method: "GET" }, 25000);
          sendResponse({ ok: true, data });
          break;
        }

        case "SET_ACTIVE_MODEL": {
          const data = await callLocalServer(
            "/settings",
            {
              method: "POST",
              body: JSON.stringify({
                selected_model: msg.selectedModel || "auto",
              }),
            },
            25000
          );
          sendResponse({ ok: true, data });
          break;
        }

        case "SAVE_SERVER_SETTINGS": {
          const payload = {};
          if (typeof msg.unslothUrl === "string" && msg.unslothUrl.trim()) {
            payload.unsloth_url = msg.unslothUrl.trim();
          }
          if (msg.clearApiKey === true) {
            payload.clear_api_key = true;
          } else if (typeof msg.unslothApiKey === "string" && msg.unslothApiKey.trim()) {
            payload.unsloth_api_key = msg.unslothApiKey.trim();
          }
          if (typeof msg.selectedModel === "string" && msg.selectedModel.trim()) {
            payload.selected_model = msg.selectedModel.trim();
          }
          if (typeof msg.pipelineMode === "string" && msg.pipelineMode.trim()) {
            payload.pipeline_mode = msg.pipelineMode.trim();
          }
          if (msg.useImageContext !== undefined) {
            payload.use_image_context = Boolean(msg.useImageContext);
          }
          if (msg.autoSaveWeb !== undefined) {
            payload.auto_save_web_pages = Boolean(msg.autoSaveWeb);
          }
          if (msg.webSaveDir !== undefined) {
            payload.web_save_dir = typeof msg.webSaveDir === "string" ? msg.webSaveDir.trim() : "";
          }
          if (typeof msg.textFilterMode === "string" && msg.textFilterMode) {
            payload.text_filter_mode = msg.textFilterMode;
          }
          if (msg.skipSighs !== undefined) {
            payload.skip_sighs = Boolean(msg.skipSighs);
          }
          if (msg.skipSfx !== undefined) {
            payload.skip_sfx = Boolean(msg.skipSfx);
          }
          if (msg.detectFreeText !== undefined) {
            payload.detect_free_text = Boolean(msg.detectFreeText);
          }
          if (msg.minTextLength !== undefined) {
            payload.min_text_length = Number(msg.minTextLength) || 2;
          }
          if (msg.minFontSize !== undefined) {
            payload.min_font_size = Number(msg.minFontSize) || 12;
          }
          if (msg.maxFontSize !== undefined) {
            payload.max_font_size = Number(msg.maxFontSize) || 32;
          }
          if (msg.uppercase !== undefined) {
            payload.uppercase = Boolean(msg.uppercase);
          }
          if (typeof msg.overflowMode === "string" && msg.overflowMode) {
            payload.overflow_mode = msg.overflowMode;
          }
          if (msg.antiCensorshipPrompt !== undefined) {
            payload.anti_censorship_prompt = Boolean(msg.antiCensorshipPrompt);
          }
          if (msg.preflightNsfwSplit !== undefined) {
            payload.preflight_nsfw_split = Boolean(msg.preflightNsfwSplit);
          }
          if (msg.cloudOnlyNoLocalFallback !== undefined) {
            payload.cloud_only_no_local_fallback = Boolean(msg.cloudOnlyNoLocalFallback);
          }
          if (typeof msg.translationProfile === "string" && msg.translationProfile.trim()) {
            payload.translation_profile = msg.translationProfile.trim();
          }
          if (typeof msg.ultraProofreadMode === "string" && msg.ultraProofreadMode.trim()) {
            payload.ultra_proofread_mode = msg.ultraProofreadMode.trim();
          }

          const data = await callLocalServer(
            "/settings",
            {
              method: "POST",
              body: JSON.stringify(payload),
            },
            25000
          );
          sendResponse({ ok: true, data });
          break;
        }

        case "PULL_MODEL": {
          const data = await callLocalServer(
            "/pull_model",
            {
              method: "POST",
              body: JSON.stringify({
                model: msg.model,
                set_as_default: msg.setAsDefault !== false,
              }),
            },
            30000
          );
          sendResponse({ ok: true, data });
          break;
        }

        case "GET_PULL_STATUS": {
          const data = await callLocalServer("/pull_status", { method: "GET" }, 15000);
          sendResponse({ ok: true, data });
          break;
        }

        case "PICK_WEB_SAVE_FOLDER": {
          const data = await callLocalServer("/pick_web_save_folder", { method: "POST" }, 60000);
          sendResponse({ ok: true, data });
          break;
        }

        case "OPEN_WEB_SAVE_FOLDER": {
          const q = msg.path ? `?path=${encodeURIComponent(msg.path)}` : "";
          const data = await callLocalServer(`/open_web_save_folder${q}`, { method: "POST" }, 15000);
          sendResponse({ ok: true, data });
          break;
        }

        case "STOP_SERVER": {
          const data = await callLocalServer("/shutdown", { method: "POST" }, 5000);
          sendResponse({ ok: true, data });
          break;
        }

        case "TRANSLATE_IMAGE": {
          const reqKey = `${sender?.tab?.id ?? 0}:${String(msg.requestId || Date.now())}`;
          const translateAc = new AbortController();
          if (activeTranslateControllers.has(reqKey)) throw new Error("Этот перевод уже выполняется");
          activeTranslateControllers.set(reqKey, translateAc);
          try {
            let base64Image = msg.imageBase64 || null;
            if (!base64Image && msg.imageUrl) {
              try {
                base64Image = await fetchImageAsDataUrl(msg.imageUrl);
              } catch (dlErr) {
                if (dlErr.oversized) throw dlErr;
                console.warn(
              "[MangaTranslator] Скачивание в браузере не удалось, передаем URL на локальный сервер:",
              dlErr
                );
                base64Image = null;
              }
            }
            if (translateAc.signal.aborted) {
              throw new Error("Перевод остановлен пользователем");
            }
            if (!base64Image && !msg.imageUrl) {
              throw new Error("Не найден URL или данные картинки");
            }

            const cleanModel = msg.model && msg.model !== "auto" ? msg.model : null;

            const data = await translateJob({
              lang: msg.lang || "auto",
              reading_direction: msg.readingDirection || "auto",
              target_lang: msg.targetLang || "en",
              ollama_model: cleanModel,
              model: cleanModel,
              pipeline_mode: msg.pipelineMode || null,
              translation_profile: msg.translationProfile || null,
              use_image_context:
                msg.useImageContext !== undefined ? Boolean(msg.useImageContext) : null,
              anti_censorship_prompt:
                msg.antiCensorshipPrompt !== undefined ? Boolean(msg.antiCensorshipPrompt) : null,
              uppercase: Boolean(msg.uppercase),
              min_font_size: msg.minFontSize || 12,
              max_font_size: msg.maxFontSize || 32,
              overflow_mode: msg.overflowMode || "shrink",
              detect_free_text: Boolean(msg.detectFreeText),
              text_filter_mode: msg.textFilterMode || "dialogue_only",
              skip_sighs: msg.skipSighs !== false,
              skip_sfx: msg.skipSfx !== false,
              min_text_length: msg.minTextLength || 2,
              force_retranslate: Boolean(msg.forceRetranslate),
              return_image: true,
              image_format: "webp",
              save_debug: false,
              auto_save: msg.autoSave !== false,
              save_dir: msg.saveDir || null,
              chapter_title: msg.chapterTitle || null,
              page_url: msg.pageUrl || null,
              image_url: base64Image ? null : msg.imageUrl,
              page_index: msg.pageIndex || null,
            }, base64Image, translateAc.signal);
            sendResponse({ ok: true, data });
          } finally {
            if (activeTranslateControllers.get(reqKey) === translateAc) activeTranslateControllers.delete(reqKey);
          }
          break;
        }

        case "START_FOLDER_TRANSLATION": {
          const cleanModel = msg.model && msg.model !== "auto" ? msg.model : null;
          const targetLang = msg.targetLang || "en";
          let folderPath = typeof msg.folderPath === "string" ? msg.folderPath.trim() : "";
          if (!folderPath) {
            const pickRes = await callLocalServer(
              `/pick_folder?target_lang=${encodeURIComponent(targetLang)}`,
              { method: "POST" },
              190000
            );
            if (
              !pickRes ||
              pickRes.status === "cancelled" ||
              pickRes.status === "busy" ||
              pickRes.status === "timeout" ||
              pickRes.status === "error" ||
              !pickRes.source_dir
            ) {
              sendResponse({ ok: true, data: pickRes || { status: "cancelled" } });
              break;
            }
            folderPath = pickRes.source_dir;
          }
          const data = await callLocalServer(
            "/translate_folder",
            {
              method: "POST",
              body: JSON.stringify({
                folder_path: folderPath,
                lang: msg.lang || "auto",
                reading_direction: msg.readingDirection || "auto",
                target_lang: targetLang,
                ollama_model: cleanModel,
                model: cleanModel,
                pipeline_mode: msg.pipelineMode || null,
                translation_profile: msg.translationProfile || null,
                use_image_context:
                  msg.useImageContext !== undefined ? Boolean(msg.useImageContext) : null,
                anti_censorship_prompt:
                  msg.antiCensorshipPrompt !== undefined ? Boolean(msg.antiCensorshipPrompt) : null,
                uppercase: Boolean(msg.uppercase),
                min_font_size: msg.minFontSize || 12,
                max_font_size: msg.maxFontSize || 32,
                overflow_mode: msg.overflowMode || "shrink",
                detect_free_text: Boolean(msg.detectFreeText),
                text_filter_mode: msg.textFilterMode || "dialogue_only",
                skip_sighs: msg.skipSighs !== false,
                skip_sfx: msg.skipSfx !== false,
                min_text_length: msg.minTextLength || 2,
                skip_existing: true,
                open_when_done: true,
              }),
            },
            60000
          );
          sendResponse({ ok: true, data });
          break;
        }

        case "STOP_FOLDER_TRANSLATION": {
          const data = await callLocalServer("/folder_stop", { method: "POST" }, 10000);
          sendResponse({ ok: true, data });
          break;
        }

        case "GET_FOLDER_STATUS": {
          const data = await callLocalServer("/folder_status", { method: "GET" }, 10000);
          sendResponse({ ok: true, data });
          break;
        }

        default:
          sendResponse({ ok: false, error: `Неизвестная команда: ${msg.action}` });
      }
    } catch (err) {
      const actionName = msg && typeof msg === "object" && msg.action ? msg.action : "UNKNOWN";
      console.error(`[MangaTranslator BG Error] (${actionName}):`, err);
      sendResponse({
        ok: false,
        error: err && err.message ? err.message : String(err),
      });
    }
  })();

  return true;
});
