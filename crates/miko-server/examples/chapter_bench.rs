//! Offline chapter workload. Each process runs one case. Optional --cuda-clean uses local ONNX.
use image::{Rgb, RgbImage};
use miko_cleaner::{CleanOptions, RustCleanerEngine};
use miko_core::StudioDb;
use miko_server::{folder_job::*, AppState};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Default, Clone, Copy)]
struct Counters {
    read: u64,
    written: u64,
    peak: usize,
}
#[cfg(windows)]
fn counters() -> Counters {
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        size: u32,
        faults: u32,
        peak: usize,
        rest: [usize; 7],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessIoCounters(process: *mut c_void, stats: *mut [u64; 6]) -> i32;
        fn K32GetProcessMemoryInfo(process: *mut c_void, stats: *mut Memory, size: u32) -> i32;
    }
    let mut mem = Memory {
        size: std::mem::size_of::<Memory>() as u32,
        ..Default::default()
    };
    let mut io = [0; 6];
    // SAFETY: both outputs have the complete Win32 layout and are live across the calls.
    unsafe {
        let handle = GetCurrentProcess();
        assert_ne!(GetProcessIoCounters(handle, &mut io), 0);
        assert_ne!(K32GetProcessMemoryInfo(handle, &mut mem, mem.size), 0);
    }
    Counters {
        read: io[3],
        written: io[4],
        peak: mem.peak,
    }
}
#[cfg(not(windows))]
fn counters() -> Counters {
    Counters::default()
}

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn measure(start: Instant, before: Counters) -> serde_json::Value {
    let after = counters();
    json!({"ms":start.elapsed().as_millis(),"read":after.read.saturating_sub(before.read),
        "written":after.written.saturating_sub(before.written),"process_peak_bytes":after.peak})
}

fn database(root: &Path) {
    let db = root.join(".miko/miko_studio.db");
    drop(StudioDb::open(&db).unwrap());
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch(
        "WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<100000)
        INSERT INTO translation_cache SELECT printf('k%d',i),'source','en',
        CASE WHEN i%100=0 THEN '' ELSE printf('A short test message %d',i) END,'mock',i FROM n",
    )
    .unwrap();
    drop(conn);
    for phase in ["first", "reopen"] {
        let before = counters();
        let start = Instant::now();
        let app = AppState::init(root.to_owned()).unwrap();
        let result = measure(start, before);
        assert_eq!(app.db.metrics().unwrap().translation_cache_rows, 99_000);
        println!(
            "{}",
            json!({"case":"sqlite","phase":phase,"cost":result,"rows":99000})
        );
    }
}

fn pressure(root: &Path) {
    let mut engine = RustCleanerEngine::new_cv_only(root.join("cache"));
    let image = RgbImage::from_pixel(1650, 2400, Rgb([249, 249, 249]));
    for (phase, range) in [("fill", 0..48), ("hits", 40..48)] {
        let before = counters();
        let start = Instant::now();
        let mut hits = 0;
        for n in range {
            let result = engine
                .clean_image(
                    &image,
                    &[],
                    &CleanOptions::default(),
                    Some(&format!("{n}.png")),
                    1,
                )
                .unwrap();
            hits += usize::from(result.timings.cache_hit);
            assert_eq!(result.cleaned.get_pixel(0, 0), image.get_pixel(0, 0));
        }
        println!(
            "{}",
            json!({"case":"cache","phase":phase,"cost":measure(start,before),"hits":hits})
        );
        assert_eq!(hits, if phase == "fill" { 0 } else { 8 });
    }
}

async fn chapter(root: &Path, n: usize, cuda: bool) {
    let src = root.join("chapter");
    fs::create_dir(&src).unwrap();
    let out = output_dir_for_folder(&src, "en");
    let fonts = root.join("fonts");
    fs::create_dir(&fonts).unwrap();
    let face = "BalsamiqSans-Bold.ttf";
    fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fonts")
            .join(face),
        fonts.join(face),
    )
    .expect("Install BalsamiqSans-Bold.ttf");
    for i in 0..n {
        let (w, h) = [(320, 480), (448, 672), (512, 768)][i % 3];
        let mut image = RgbImage::from_pixel(w, h, Rgb([250, 250, 250]));
        for y in 60..68 {
            for x in 40..110 {
                image.put_pixel(x, y, Rgb([12, 12, 12]));
            }
        }
        image.put_pixel(0, 0, Rgb([i as u8, 0, 0]));
        image.save(src.join(format!("{i:04}.png"))).unwrap();
    }
    let state = AppState::init_in_memory(root.to_owned()).unwrap();
    state.allowed_roots.register_root(root).unwrap();
    let cleaner = if cuda {
        let base = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .unwrap();
        let start = Instant::now();
        miko_ort::init_ort_runtime(Some(&base)).unwrap();
        let mut engine = RustCleanerEngine::load(&base, true);
        *engine.cache_mut() = miko_cleaner::CleanDiskCache::new(root.join("clean"), 48, 240);
        assert_eq!(
            engine.ep, "CUDAExecutionProvider+LaMa",
            "{:?}",
            engine.warnings
        );
        assert!(engine.warnings.is_empty(), "{:?}", engine.warnings);
        println!(
            "{}",
            json!({"case":n,"phase":"init","cleaner":engine.ep,"ms":start.elapsed().as_millis()})
        );
        engine
    } else {
        RustCleanerEngine::new_cv_only(root.join("clean"))
    };
    *state.cleaner_engine.lock().unwrap() = Some(cleaner);
    for phase in ["first", "resume"] {
        let before = counters();
        let start = Instant::now();
        let opts = BatchFolderOptions {
            ocr: Default::default(),
            source_dir: src.clone(),
            output_dir: out.clone(),
            images: collect_folder_images(&src),
            target_lang: "en".into(),
            model_override: None,
            detect_free_text: false,
            text_filter_mode: "dialogue_only".into(),
            skip_existing: true,
            force_retranslate: false,
            uppercase: false,
            min_font_size: 12,
            max_font_size: 28,
            mock_text: Some("Keep going!".into()),
        };
        let mut phases = BTreeMap::<String, u128>::new();
        let mut watch = state.folder_tx.subscribe();
        let mut step = String::from("start");
        let mut last = Instant::now();
        let job = process_chapter_folder_sync(state.clone(), opts);
        tokio::pin!(job);
        let report = loop {
            tokio::select! {
                result=&mut job=>break result.unwrap(),
                Ok(())=watch.changed()=>{
                    *phases.entry(step).or_default()+=last.elapsed().as_micros();
                    step=state.folder_job.read().unwrap().phase.clone();
                    last=Instant::now();
                }
            }
        };
        *phases.entry(step).or_default() += last.elapsed().as_micros();
        let cost = measure(start, before);
        assert_eq!(report.status, "completed", "{:?}", report.failed_files);
        assert_eq!(report.missing_blocks, 0);
        let expected = if phase == "first" { n } else { n.div_ceil(25) };
        assert_eq!((report.processed, report.skipped), (expected, n - expected));
        if cuda {
            let guard = state.cleaner_engine.lock().unwrap();
            let engine = guard.as_ref().expect("missing cleaner");
            assert!(engine.warnings.is_empty(), "{:?}", engine.warnings);
        }
        let inspect_start = Instant::now();
        let overview = inspect_folder_pages_json(&state, &src, "en");
        let inspect_us = inspect_start.elapsed().as_micros();
        assert_eq!(overview["pages"].as_array().unwrap().len(), n);
        let size = serde_json::to_vec(&overview).unwrap().len();
        drop(overview);
        let compact_start = Instant::now();
        let compact = inspect_folder(&state, &src, "en", true);
        let compact_us = compact_start.elapsed().as_micros();
        assert_eq!(compact["pages"].as_array().unwrap().len(), n);
        let compact_bytes = serde_json::to_vec(&compact).unwrap().len();
        drop(compact);
        println!(
            "{}",
            json!({"case":n,"phase":phase,"cost":cost,"observed_phase_us":phases,"operations":report.timings,"missing":report.missing_blocks,"processed":report.processed,"skipped":report.skipped,"inspect_us":inspect_us,"overview_bytes":size,"summary_us":compact_us,"summary_bytes":compact_bytes})
        );
        let mut manifest = load_manifest(&out);
        if phase == "first" {
            let before = counters();
            let start = Instant::now();
            for i in (0..n).step_by(25) {
                manifest["pages"][format!("{i:04}.png")]["blocks"][0]["translated_text"] =
                    json!("Edited");
                save_manifest(&out, &manifest).unwrap();
                manifest = load_manifest(&out);
            }
            println!(
                "{}",
                json!({"case":n,"phase":"edit","count":n.div_ceil(25),"cost":measure(start,before)})
            );
        } else {
            for i in (0..n).step_by(25) {
                assert_eq!(
                    manifest["pages"][format!("{i:04}.png")]["blocks"][0]["translated_text"],
                    "Edited"
                );
            }
        }
    }
}
#[tokio::main]
async fn main() {
    let case = std::env::args()
        .nth(1)
        .expect("25, 100, 300, cache or sqlite");
    let root = std::env::temp_dir().join(format!(
        "miko-bench-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let temp = Temp(root);
    match case.as_str() {
        "cache" => pressure(&temp.0),
        "sqlite" => database(&temp.0),
        "25" | "100" | "300" => {
            chapter(
                &temp.0,
                case.parse().unwrap(),
                std::env::args().nth(2).as_deref() == Some("--cuda-clean"),
            )
            .await
        }
        _ => panic!("Expected 25, 100, 300, cache or sqlite"),
    }
}
