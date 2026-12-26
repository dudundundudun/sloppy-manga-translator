use miko_server::{build_router, AppState};
use std::net::SocketAddr;
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if let Some(exit_code) = miko_server::win_dialog::try_run_cli_dialog_from_args() {
        std::process::exit(exit_code);
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main())
}

async fn async_main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    std::env::set_var("NO_PROXY", "127.0.0.1,localhost,::1");
    std::env::set_var("no_proxy", "127.0.0.1,localhost,::1");
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8000;
    let mut base_dir: Option<PathBuf> = None;
    let mut open_browser: Option<bool> = None;
    let mut self_check = false;
    let mut auto_setup = true;
    let mut no_chat = false;
    let mut no_reading = false;
    let mut no_actions = false;
    let mut no_editorial = false;
    let mut no_vision = false;
    let mut no_qa = false;
    let mut no_memory = false;
    let mut no_layers = false;
    let mut no_smart = false;
    let mut no_workflows = false;
    let mut no_comfyui = false;
    let mut verify_onnx = None;
    let mut ocr_image: Option<PathBuf> = None;
    let mut clean_image: Option<PathBuf> = None;
    let mut translate_image: Option<PathBuf> = None;
    let mut translate_folder: Option<PathBuf> = None;
    let mut out_image: Option<PathBuf> = None;
    let mut target_lang: String = "ru".to_string();
    let mut mock_text: Option<String> = None;
    let mut repeat_n: usize = 1;

    let mut force_retranslate = false;
    let mut source = miko_ocr::SourceOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--force-retranslate" => force_retranslate = true,
            "--resume" => force_retranslate = false,
            "--host" => {
                if let Some(v) = args.next() {
                    host = v;
                }
            }
            "--port" => {
                if let Some(v) = args.next() {
                    if let Ok(p) = v.parse::<u16>() {
                        port = p;
                    }
                }
            }
            "--base-dir" => {
                if let Some(v) = args.next() {
                    base_dir = Some(PathBuf::from(v));
                }
            }
            "--open-browser" => {
                open_browser = Some(true);
            }
            "--no-browser" => {
                open_browser = Some(false);
            }
            "--no-auto-setup" => auto_setup = false,
            "--no-ai-chat" => no_chat = true,
            "--no-ai-reading" => no_reading = true,
            "--no-ai-actions" => no_actions = true,
            "--no-ai-editorial" => no_editorial = true,
            "--no-ai-vision" => no_vision = true,
            "--no-ai-qa" => no_qa = true,
            "--no-ai-memory" => no_memory = true,
            "--no-ai-layers" => no_layers = true,
            "--no-ai-smart" => no_smart = true,
            "--no-ai-workflows" => no_workflows = true,
            "--no-ai-comfyui" => no_comfyui = true,
            "--package-inventory" => {
                #[cfg(windows)]
                let dirs = miko_ort::auto_discover_cuda_dll_dirs();
                #[cfg(not(windows))]
                let dirs = Vec::<PathBuf>::new();
                println!(
                    "{}",
                    serde_json::json!({
                        "models":miko_server::bootstrap::REQUIRED_ONNX_MODELS,
                        "cuda_dirs":dirs
                    })
                );
                return Ok(());
            }
            "--self-check" => {
                self_check = true;
            }
            "--verify-onnx" | "--verify-onnx-cpu" | "--verify-onnx-cuda" => {
                verify_onnx = Some(arg);
            }
            "--ocr" => {
                if let Some(v) = args.next() {
                    ocr_image = Some(PathBuf::from(v));
                }
            }
            "--clean" => {
                if let Some(v) = args.next() {
                    clean_image = Some(PathBuf::from(v));
                }
            }
            "--out" => {
                if let Some(v) = args.next() {
                    out_image = Some(PathBuf::from(v));
                }
            }
            "--translate" => {
                if let Some(v) = args.next() {
                    translate_image = Some(PathBuf::from(v));
                }
            }
            "--translate-folder" => {
                if let Some(v) = args.next() {
                    translate_folder = Some(PathBuf::from(v));
                }
            }
            "--source-lang" => {
                source.lang = Some(args.next().ok_or("Укажите auto, ja, ko или zh")?)
            }
            "--reading-direction" => {
                source.reading_direction = Some(args.next().ok_or("Укажите auto, rtl или ltr")?)
            }
            "--target-lang" => {
                if let Some(v) = args.next() {
                    target_lang = v;
                }
            }
            "--mock-text" => {
                if let Some(v) = args.next() {
                    mock_text = Some(v);
                }
            }
            "--repeat" => {
                if let Some(v) = args.next() {
                    if let Ok(n) = v.parse::<usize>() {
                        repeat_n = n.max(1);
                    }
                }
            }
            _ => {}
        }
    }

    let ocr_plan = source.resolve();
    if let Some(message) = ocr_plan.warning {
        eprintln!("{message}")
    }
    let resolved_base = match base_dir {
        Some(b) => b,
        None => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            if cwd.join("web_studio.html").is_file() || cwd.join("Cargo.toml").is_file() {
                cwd
            } else if let Ok(exe_p) = std::env::current_exe() {
                if let Some(exe_dir) = exe_p.parent() {
                    if let Some(repo_cand) = exe_dir.parent().and_then(|p| p.parent()) {
                        if repo_cand.join("Cargo.toml").is_file()
                            && repo_cand.join("crates").is_dir()
                        {
                            repo_cand.to_path_buf()
                        } else {
                            exe_dir.to_path_buf()
                        }
                    } else {
                        exe_dir.to_path_buf()
                    }
                } else {
                    cwd
                }
            } else {
                cwd
            }
        }
    };

    let canon_base = std::fs::canonicalize(&resolved_base).unwrap_or(resolved_base);
    // canonicalize adds a verbatim prefix on Windows. Only normalize a local drive.
    #[cfg(windows)]
    let canon_base = if matches!(canon_base.components().next(), Some(std::path::Component::Prefix(p))
        if matches!(p.kind(), std::path::Prefix::VerbatimDisk(_)))
    {
        PathBuf::from(
            canon_base
                .to_str()
                .ok_or("Недопустимая папка студии")?
                .trim_start_matches(r"\\?\"),
        )
    } else {
        canon_base
    };
    miko_core::security::reject_unc_path(canon_base.to_str(), "base")?;
    let delegated = (!self_check || verify_onnx.is_some())
        && miko_server::device_process::reserve(verify_onnx.is_some())?;
    if let Some(mode) = verify_onnx {
        let verify = || {
            miko_server::verification::verify(
                &canon_base,
                mode != "--verify-onnx-cpu",
                mode == "--verify-onnx-cuda",
            )
        };
        if delegated {
            verify()?;
        } else {
            let db = miko_core::StudioDb::open(&canon_base.join(".miko/miko_studio.db"))?;
            let id = db.operations.begin(
                miko_core::storage::operations::Resource::Verify,
                std::process::id(),
            )?;
            let result = verify();
            use miko_core::storage::operations::Outcome;
            db.operations.finish(
                &id,
                if result.is_ok() {
                    Outcome::Done
                } else {
                    Outcome::Failed
                },
            )?;
            result?;
        }
        return Ok(());
    }
    let cfg_json_path = canon_base.join("config.json");
    let state = AppState::init(canon_base)?;
    if no_chat {
        state.disable_chat();
    }
    if no_reading {
        state.disable_reading();
    }
    if no_actions {
        state.disable_actions();
    }
    if no_editorial {
        state.disable_editorial();
    }
    if no_vision {
        state.disable_vision();
    }
    if no_qa {
        state.disable_qa();
    }
    if no_memory {
        state.disable_memory();
    }
    if no_layers {
        state.disable_layers_editor();
    }
    if no_smart {
        state.disable_smart_redraw();
    }
    if no_workflows {
        state.disable_workflows();
    }
    if no_comfyui {
        state.disable_comfyui();
    }
    if !cfg_json_path.exists() && !self_check {
        let _ = std::fs::write(&cfg_json_path, miko_server::EMBEDDED_CONFIG_EXAMPLE_JSON);
    }

    if self_check {
        let ui_exists = state.base_dir.join("web_studio.html").exists()
            || !miko_server::EMBEDDED_WEB_STUDIO_HTML.is_empty();
        let metrics = state.db.metrics()?;
        let inv = state.get_ort_inventory();
        println!(
            "SELF_CHECK OK | version={} | startup_ms={} | ui_exists={} | fonts={} | onnx_models={} | db_glossary={}",
            miko_server::APP_VERSION_RS,
            state.startup_ms,
            ui_exists,
            state.get_available_fonts().len(),
            inv.models.len(),
            metrics.glossary_rows
        );
        return Ok(());
    }

    let cli_lease = if ocr_image.is_some() || clean_image.is_some() {
        let lease = state.translator.llamacpp().acquire_device("CLI ONNX").await;
        lease.check_ready()?;
        Some(lease)
    } else {
        None
    };
    let cli_work = cli_lease
        .as_ref()
        .map(|lease| {
            lease.start(
                miko_core::storage::operations::Resource::Onnx,
                std::process::id(),
            )
        })
        .transpose()?;
    if let Some(img_path) = ocr_image {
        let t_load = std::time::Instant::now();
        let mut engine = miko_ocr::RustOcrEngine::load(&state.base_dir, true)?;
        let load_ms = t_load.elapsed().as_millis();
        let opts = miko_ocr::OcrOptions {
            rtl: ocr_plan.rtl,
            ..Default::default()
        };

        let mut last_res = None;
        for run_idx in 1..=repeat_n {
            let res = engine.process_image_path(&img_path, &opts)?;
            println!(
                "RUN {}/{} | ep={} | load={} ms | detect={} ms | seg={} ms | ocr={} ms | total={} ms | blocks={}",
                run_idx,
                repeat_n,
                res.timings.ep,
                load_ms,
                res.timings.detect_ms,
                res.timings.seg_ms,
                res.timings.ocr_ms,
                res.timings.total_ms,
                res.blocks.len()
            );
            last_res = Some(res);
        }
        if let Some(res) = last_res {
            for b in &res.blocks {
                let poly_pts = b.bubble_polygon.as_ref().map(|p| p.len()).unwrap_or(0);
                println!(
                    "  #{} | bbox={:?} | text_bbox={:?} | poly={} pts | conf={:.3} | text={}",
                    b.id, b.bbox, b.text_bbox, poly_pts, b.confidence, b.original_text
                );
            }
        }
        if let Some(work) = cli_work {
            work.finish(miko_core::storage::operations::Outcome::Done)?;
        }
        return Ok(());
    }

    if let Some(img_path) = clean_image {
        let t_ocr_load = std::time::Instant::now();
        let mut ocr = miko_ocr::RustOcrEngine::load(&state.base_dir, true)?;
        let ocr_load_ms = t_ocr_load.elapsed().as_millis();

        let t_clean_load = std::time::Instant::now();
        let mut cleaner = miko_cleaner::RustCleanerEngine::load(&state.base_dir, true);
        let clean_load_ms = t_clean_load.elapsed().as_millis();

        let rgb = image::open(&img_path)?.to_rgb8();
        let ocr_res = ocr.process_rgb_image(
            &rgb,
            &miko_ocr::OcrOptions {
                rtl: ocr_plan.rtl,
                ..Default::default()
            },
        )?;
        println!(
            "OCR READY | ep={} | load={} ms | ocr_total={} ms | blocks={}",
            ocr_res.timings.ep,
            ocr_load_ms,
            ocr_res.timings.total_ms,
            ocr_res.blocks.len()
        );

        let src_str = img_path.to_string_lossy().to_string();
        let mtime = std::fs::metadata(&img_path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let uncached_opts = miko_cleaner::CleanOptions {
            use_cache: false,
            ..Default::default()
        };
        let mut last_cleaned = None;
        for run_idx in 1..=repeat_n {
            let res = cleaner.clean_image(
                &rgb,
                &ocr_res.blocks,
                &uncached_opts,
                Some(&src_str),
                mtime,
            )?;
            println!(
                "CLEAN RUN {}/{} | ep={} | load={} ms | seg={} ms | mask={} ms | inpaint={} ms | total={} ms | blocks_cleaned={} | mask_px={}",
                run_idx,
                repeat_n,
                res.timings.ep,
                clean_load_ms,
                res.timings.seg_ms,
                res.timings.mask_ms,
                res.timings.inpaint_ms,
                res.timings.total_ms,
                res.blocks_cleaned,
                res.mask_nonzero
            );
            last_cleaned = Some(res.cleaned);
        }

        let cached_opts = miko_cleaner::CleanOptions {
            use_cache: true,
            ..Default::default()
        };
        let write_res =
            cleaner.clean_image(&rgb, &ocr_res.blocks, &cached_opts, Some(&src_str), mtime)?;
        cleaner.cache_mut().clear_ram();
        let read_res =
            cleaner.clean_image(&rgb, &ocr_res.blocks, &cached_opts, Some(&src_str), mtime)?;
        println!(
            "CACHE ROUNDTRIP | write_ms={} | disk_hit={} | read_ms={}",
            write_res.timings.total_ms, read_res.timings.cache_hit, read_res.timings.total_ms
        );

        if let (Some(op), Some(cleaned_img)) = (out_image, last_cleaned) {
            cleaned_img.save(&op)?;
            println!("SAVED CLEANED -> {}", op.display());
        }
        if let Some(work) = cli_work {
            work.finish(miko_core::storage::operations::Outcome::Done)?;
        }
        return Ok(());
    }
    drop(cli_work);
    drop(cli_lease);
    if let Some(img_path) = translate_image {
        let img_path = std::path::absolute(img_path)?;
        let input = std::fs::canonicalize(&img_path)?;
        if out_image
            .as_ref()
            .is_some_and(|op| op.canonicalize().ok().as_ref() == Some(&input))
        {
            return Err("Запись поверх оригинала запрещена".into());
        }
        for run_idx in 1..=repeat_n {
            let (data, rendered, count) = miko_server::studio::translate_cli(
                state.clone(),
                &img_path,
                target_lang.clone(),
                mock_text.clone(),
                force_retranslate,
                ocr_plan,
            )
            .await?;
            let times = &data["timings"];
            println!(
                "E2E RUN {run_idx}/{repeat_n} | ep_ocr={} | ep_clean={} | ocr={} ms | translate={} ms | clean={} ms | render={} ms | total={} ms | blocks={count} | {}",
                times["ep_ocr"].as_str().unwrap_or_default(), times["ep_clean"].as_str().unwrap_or_default(),
                times["ocr_ms"],times["translate_ms"],times["clean_ms"],times["render_ms"],times["total_ms"],data["applied"]
            );
            if let Some(op) = out_image.as_ref().filter(|_| run_idx == repeat_n) {
                rendered.save(op)?;
                println!("SAVED E2E RENDERED -> {}", op.display());
            }
            if run_idx == repeat_n && data["status"] == "partial" {
                return Err(format!(
                    "Перевод неполный. Пропущено реплик {}",
                    data["missing_blocks"]
                )
                .into());
            }
        }
        return Ok(());
    }

    if let Some(folder_dir) = translate_folder {
        let source_dir = miko_server::folder_job::unwrap_source_folder(&folder_dir);
        let output_dir = miko_server::folder_job::output_dir_for_folder(&source_dir, &target_lang);
        let images = miko_server::folder_job::collect_folder_images(&source_dir);
        let cfg = state.config.read().expect("cfg").clone();
        let report = miko_server::folder_job::process_chapter_folder_sync(
            state.clone(),
            miko_server::folder_job::BatchFolderOptions {
                ocr: ocr_plan,
                source_dir,
                output_dir,
                images,
                target_lang,
                model_override: None,
                detect_free_text: cfg.detect_free_text,
                text_filter_mode: cfg.text_filter_mode,
                skip_existing: !force_retranslate,
                force_retranslate,
                uppercase: cfg.uppercase,
                min_font_size: cfg.min_font_size as i32,
                max_font_size: cfg.max_font_size as i32,
                mock_text,
            },
        )
        .await?;
        let avg_ms = if report.processed > 0 {
            report.total_ms / (report.processed as u128)
        } else {
            0
        };
        println!(
            "CHAPTER DONE | status={} | total={} | processed={} | skipped={} | total_ms={} | avg_ms_per_page={} | out={}",
            report.status,
            report.total,
            report.processed,
            report.skipped,
            report.total_ms,
            avg_ms,
            report.output_dir
        );
        if report.status != "completed" {
            return Err(format!(
                "Глава не завершена. Ошибок {}, пропущено реплик {}",
                report.failed_files.len(),
                report.missing_blocks
            )
            .into());
        }
        return Ok(());
    }

    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let url = format!("http://{addr}");
    let app = build_router(state.clone());
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(bind_err) => {
            eprintln!(
                "Порт {addr} уже занят ({bind_err}) — открываем уже запущенную студию {url}..."
            );
            if open_browser.unwrap_or(true) {
                #[cfg(windows)]
                {
                    let _ = std::process::Command::new("cmd")
                        .args(["/C", "start", "", &url])
                        .spawn();
                }
            }
            return Ok(());
        }
    };
    miko_server::start_resource_monitor(&state);
    state.append_file_log(&format!("SERVER START | listening on {url}"));
    println!("==================================================================");
    println!("  Miko-chan Manga Studio (Rust Portable)");
    println!("  Студия открыта по адресу: {url}");
    println!("  Папка программы: {}", state.base_dir.display());
    println!("  (Не закрывайте это окно, пока переводите мангу)");
    println!("==================================================================");
    tracing::info!(
        "Miko-chan Manga Studio (Rust) listening on {} (startup {} ms)",
        url,
        state.startup_ms
    );

    if open_browser.unwrap_or(true) {
        let url_clone = url.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(350)).await;
            #[cfg(windows)]
            {
                let _ = std::process::Command::new("cmd")
                    .args(["/C", "start", "", &url_clone])
                    .spawn();
            }
        });
    }

    if auto_setup && state.db.operations.current()?.is_none() {
        tokio::spawn(async move {
            let client = reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(std::time::Duration::from_millis(900))
                .build()
                .expect("loopback Ollama client");
            if client
                .get("http://127.0.0.1:11434/api/tags")
                .send()
                .await
                .is_err()
            {
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                    let _ = std::process::Command::new("ollama")
                        .arg("serve")
                        .env("OLLAMA_HOST", "127.0.0.1:11434")
                        .env("LLAMA_ARG_CTX_CHECKPOINTS", "0")
                        .creation_flags(CREATE_NO_WINDOW)
                        .spawn();
                }
            }
        });

        let bg_state = state.clone();
        tokio::spawn(async move {
            let fonts_dir = bg_state.base_dir.join("fonts");
            if !miko_server::fonts::has_cyrillic_custom_font(&fonts_dir) {
                let base_ids: Vec<String> = miko_server::fonts::BASE_CYRILLIC_IDS
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect();
                let rep = miko_server::fonts::download_and_install_fonts(
                    &fonts_dir,
                    Some(&base_ids),
                    false,
                )
                .await;
                bg_state.refresh_fonts();
                tracing::info!(
                    "Автозагрузка базовых манга-шрифтов: installed={:?}, skipped={:?}, failed={:?}",
                    rep.installed,
                    rep.skipped,
                    rep.failed
                );
            }
        });
    }
    let shutdown_state = state.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = state.shutdown_notify.notified() => {},
                _ = tokio::signal::ctrl_c() => {},
            }
            state.disable_chat();
        })
        .await?;

    shutdown_state.translator.stop_llamacpp_server().await;
    Ok(())
}
