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
    let mut verify_onnx = false;
    let mut ocr_image: Option<PathBuf> = None;
    let mut clean_image: Option<PathBuf> = None;
    let mut translate_image: Option<PathBuf> = None;
    let mut translate_folder: Option<PathBuf> = None;
    let mut out_image: Option<PathBuf> = None;
    let mut target_lang: String = "ru".to_string();
    let mut mock_text: Option<String> = None;
    let mut repeat_n: usize = 1;

    let mut force_retranslate = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--force-retranslate" => force_retranslate = true,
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
            "--self-check" => {
                self_check = true;
            }
            "--verify-onnx" => {
                verify_onnx = true;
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
    let cfg_json_path = canon_base.join("config.json");
    if !cfg_json_path.exists() && !self_check {
        let _ = std::fs::write(&cfg_json_path, miko_server::EMBEDDED_CONFIG_EXAMPLE_JSON);
    }
    let state = AppState::init(canon_base)?;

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

    if verify_onnx {
        let inv = state.get_ort_inventory();
        println!(
            "ONNX INVENTORY | dir={} | models={} | cuda_compiled={} | dml_compiled={}",
            inv.onnx_dir,
            inv.models.len(),
            inv.cuda_ep_compiled,
            inv.directml_ep_compiled
        );
        for entry in &inv.models {
            match miko_ort::verify_onnx_model(std::path::Path::new(&entry.path), true) {
                Ok(rep) => {
                    println!(
                        "  [OK] {:24} | ep={:22} | load={} ms | infer={} ms | {} -> {}",
                        rep.model_name,
                        rep.ep,
                        rep.load_ms,
                        rep.infer_ms,
                        rep.inputs_summary,
                        rep.outputs_summary
                    );
                }
                Err(err) => {
                    println!("  [ERR] {:24} | {}", entry.name, err);
                }
            }
        }
        return Ok(());
    }

    if let Some(img_path) = ocr_image {
        let t_load = std::time::Instant::now();
        let mut engine = miko_ocr::RustOcrEngine::load(&state.base_dir, true)?;
        let load_ms = t_load.elapsed().as_millis();
        let opts = miko_ocr::OcrOptions::default();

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
        let ocr_res = ocr.process_rgb_image(&rgb, &miko_ocr::OcrOptions::default())?;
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
        return Ok(());
    }

    if let Some(img_path) = translate_image {
        let mut ocr = miko_ocr::RustOcrEngine::load(&state.base_dir, true)?;
        let mut cleaner = miko_cleaner::RustCleanerEngine::load(&state.base_dir, true);
        let cfg = state.config.read().expect("cfg").clone();
        let rgb = image::open(&img_path)?.to_rgb8();

        let mut last_rendered = None;
        for run_idx in 1..=repeat_n {
            let t_e2e = std::time::Instant::now();
            let ocr_res = ocr.process_rgb_image(&rgb, &miko_ocr::OcrOptions::default())?;
            let ocr_ms = ocr_res.timings.total_ms;

            let t_tr = std::time::Instant::now();
            let mut blocks = ocr_res.blocks;
            if let Some(ref mock) = mock_text {
                for b in &mut blocks {
                    b.translated_text = mock.clone();
                }
            } else {
                let tr_res = state
                    .translator
                    .translate_blocks(
                        miko_translator::TranslateBatchRequest {
                            blocks,
                            target_lang: target_lang.clone(),
                            model: cfg.selected_model.clone(),
                            fallback_model: cfg.local_fallback_model_multilang.clone(),
                            cloud_only_no_local_fallback: cfg.cloud_only_no_local_fallback,
                            cloud_url: cfg.unsloth_url.clone(),
                            cloud_api_key: cfg.unsloth_api_key.clone(),
                            glossary: state.db.load_glossary("global").unwrap_or_default(),
                            anti_censorship: cfg.anti_censorship_prompt,
                            adult_canon_en: cfg.adult_canon_en,
                            qa_linter_mode: miko_translator::QaMode::from_str_lossy(
                                &cfg.qa_linter_mode,
                            ),
                            canon_overrides: state
                                .db
                                .load_canon_overrides("en")
                                .unwrap_or_default(),
                            ..Default::default()
                        },
                        Some(&state.db),
                    )
                    .await?;
                blocks = tr_res.blocks;
            }
            let translate_ms = t_tr.elapsed().as_millis();

            let clean_res = cleaner.clean_image(
                &rgb,
                &blocks,
                &miko_cleaner::CleanOptions {
                    use_cache: false,
                    skip_untranslated: true,
                    ..Default::default()
                },
                None,
                0,
            )?;
            let clean_ms = clean_res.timings.total_ms;

            let render_res = state.renderer.render_page(
                &clean_res.cleaned,
                &mut blocks,
                &miko_renderer::RenderOptions {
                    min_font_size: cfg.min_font_size as i32,
                    max_font_size: cfg.max_font_size as i32,
                    uppercase: cfg.uppercase,
                    ..Default::default()
                },
            )?;
            let render_ms = render_res.timings.total_ms;
            let total_ms = t_e2e.elapsed().as_millis();
            println!(
                "E2E RUN {}/{} | ep_ocr={} | ep_clean={} | ocr={} ms | translate={} ms | clean={} ms | render={} ms | total={} ms | blocks={}",
                run_idx,
                repeat_n,
                ocr_res.timings.ep,
                clean_res.timings.ep,
                ocr_ms,
                translate_ms,
                clean_ms,
                render_ms,
                total_ms,
                blocks.len()
            );
            last_rendered = Some(render_res.rendered);
        }

        if let (Some(op), Some(final_img)) = (out_image, last_rendered) {
            final_img.save(&op)?;
            println!("SAVED E2E RENDERED -> {}", op.display());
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

    tokio::spawn(async move {
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_millis(900))
            .build()
            .unwrap_or_default();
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
            let rep =
                miko_server::fonts::download_and_install_fonts(&fonts_dir, Some(&base_ids), false)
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

    let shutdown_state = state.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = state.shutdown_notify.notified() => {},
                _ = tokio::signal::ctrl_c() => {},
            }
        })
        .await?;

    shutdown_state.translator.stop_llamacpp_server().await;
    Ok(())
}
