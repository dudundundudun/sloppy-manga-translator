//! MA-00. Synthetic books through the actual editor and chapter reader, without inference.
use super::Chapter;
use image::{GrayImage, Luma, Rgb, RgbImage};
use miko_cleaner::RustCleanerEngine;
use miko_server::folder_job::{
    collect_folder_images, inspect_folder_pages_json, load_manifest, manifest_path,
    output_dir_for_folder,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const FIRST: &str = "harbor/01";
const SECOND: &str = "harbor/02";
const OTHER: &str = "orchard/01";
const PARTIAL: &str = "cases/partial";
const REPLACED: &str = "cases/replaced";
const FONT: &str = "BalsamiqSans-Bold.ttf";
const BOX: [u32; 4] = [8, 8, 184, 74];

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

// A tiny lighthouse silhouette gives the silent page visible content, too.
fn draw_page(path: &Path, light: u32) {
    let mut image = RgbImage::from_pixel(192, 144, Rgb([255; 3]));
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        if y == 132 || ((96..132).contains(&y) && x.abs_diff(light) <= 5) {
            *pixel = Rgb([18; 3]);
        } else if (88..96).contains(&y) && x.abs_diff(light) <= 7 {
            *pixel = Rgb([255, 192, 24]);
        }
    }
    image.save(path).unwrap();
}

fn edit(src: &Path, name: &str, revision: u64, blocks: Value) -> Value {
    json!({
        "source_path": src.join(name),
        "dest_path": output_dir_for_folder(src, "ru").join(name),
        "target_lang": "ru", "default_font": FONT, "uppercase": false,
        "expected_revision": revision, "blocks": blocks
    })
}

fn dialogue(ja: &str, ru: &str) -> Value {
    json!({"id": 7, "bbox": BOX, "original_text": ja, "translated_text": ru})
}

async fn page(c: &Chapter, folder: &str, name: &str, light: u32, blocks: Value) -> Value {
    let src = c.root.join(folder);
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(output_dir_for_folder(&src, "ru")).unwrap();
    draw_page(&src.join(name), light);
    let saved = c
        .api("/save_edited_page", edit(&src, name, 0, blocks))
        .await;
    assert_eq!(saved["version"]["revision"], 1);
    saved
}

async fn book(c: &Chapter, src: &Path) -> (u16, Value) {
    let path =
        url::form_urlencoded::byte_serialize(src.to_string_lossy().as_bytes()).collect::<String>();
    c.send(
        "GET",
        &format!("/chapter_book?folder_path={path}&target_lang=ru&save_files=false"),
        Value::Null,
    )
    .await
}

async fn fixtures() -> Chapter {
    let c = Chapter::empty("ma00", FIRST, "ru");
    let fonts = c.root.join("fonts");
    fs::create_dir(&fonts).unwrap();
    let font = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fonts")
        .join(FONT);
    let bytes = fs::read(font).expect("MA-00 requires the local BalsamiqSans-Bold.ttf");
    assert_eq!(
        digest(&bytes),
        "a3302bd8424e6a37704eb5e20d5c5a3a2fd80feaf57e48a19d261f8e0c583621"
    );
    fs::write(fonts.join(FONT), bytes).unwrap();
    *c.state.cleaner_engine.lock().unwrap() =
        Some(RustCleanerEngine::new_cv_only(c.root.join("clean")));

    // Create out of order. The reader must sort numerically, not lexicographically.
    page(
        &c,
        FIRST,
        "10.png",
        114,
        json!([dialogue("鍵はどこ？", "Где ключ?")]),
    )
    .await;
    let lines = json!([
        dialogue("凛、灯台へ！", "Рин, к башне!"),
        {"id": 8, "bbox": [8, 80, 120, 128], "original_text": "待って！", "translated_text": "Стой!"}
    ]);
    let saved = page(&c, FIRST, "1.png", 32, lines).await;
    let mut blocks = saved["blocks"].clone();
    blocks[0]["translated_text"] = json!("Рин, к маяку!");
    blocks[1]["is_deleted"] = json!(true);
    let rev = saved["version"]["revision"].as_u64().unwrap();
    let changed = c
        .api("/save_edited_page", edit(&c.src, "1.png", rev, blocks))
        .await;
    assert_eq!(changed["version"]["revision"], 2);
    assert_eq!(changed["version"]["history"][0]["revision"], 1);
    page(&c, FIRST, "2.png", 76, json!([])).await;
    page(
        &c,
        SECOND,
        "1.png",
        148,
        json!([dialogue("凛が鍵を隠した。", "Ключ спрятала Рин.")]),
    )
    .await;
    page(
        &c,
        OTHER,
        "1.png",
        60,
        json!([dialogue("凛は庭師だ。", "Рин — садовник.")]),
    )
    .await;

    let partial = json!([
        dialogue("鍵はどこ？", "Где ключ?"),
        {"id": 9, "bbox": [8, 80, 120, 128], "original_text": "知らない。", "translated_text": ""}
    ]);
    page(&c, PARTIAL, "1.png", 148, partial).await;
    page(
        &c,
        REPLACED,
        "1.png",
        32,
        json!([dialogue("凛、灯台へ！", "Рин, к маяку!")]),
    )
    .await;
    // Keep the published revision but change the source length, even on coarse clocks.
    let original = c.root.join(REPLACED).join("1.png");
    let size = fs::metadata(&original).unwrap().len();
    let grid = c.root.join("grid");
    draw_grid(&grid);
    fs::copy(grid.join("marked.png"), &original).unwrap();
    assert_ne!(fs::metadata(original).unwrap().len(), size);
    c
}

// 96x64 RGB, one-pixel horizontal stroke over a dotted screen and 16px grid.
// Half-open rectangles. The hole between H and I must remain protected.
fn draw_grid(dir: &Path) {
    fs::create_dir(dir).unwrap();
    let clean = RgbImage::from_fn(96, 64, |x, y| {
        let tone = if y == 37 {
            48
        } else if x % 16 == 0 || y % 16 == 0 {
            192
        } else if x % 4 == 2 && y % 4 == 2 {
            112
        } else {
            250
        };
        Rgb([tone; 3])
    });
    let mut marked = clean.clone();
    for y in 22..43 {
        for x in 28..66 {
            let h = x < 43 && (!(31..40).contains(&x) || (31..34).contains(&y));
            let i = x >= 54 && (!(25..40).contains(&y) || (58..62).contains(&x));
            if h || i {
                marked.put_pixel(x, y, Rgb([0; 3]));
            }
        }
    }
    let mask = GrayImage::from_fn(96, 64, |x, y| {
        let inside = (22..74).contains(&x) && (14..50).contains(&y);
        let hole = (46..50).contains(&x) && (18..26).contains(&y);
        Luma([if inside && !hole { 255 } else { 0 }])
    });
    clean.save(dir.join("clean.png")).unwrap();
    marked.save(dir.join("marked.png")).unwrap();
    mask.save(dir.join("mask.png")).unwrap();
}

fn check_grid(root: &Path) {
    let dir = root.join("grid");
    let clean = image::open(dir.join("clean.png")).unwrap().to_rgb8();
    let marked = image::open(dir.join("marked.png")).unwrap().to_rgb8();
    let mask = image::open(dir.join("mask.png")).unwrap().to_luma8();
    assert_eq!(clean.dimensions(), (96, 64));
    assert_eq!(marked.dimensions(), clean.dimensions());
    assert_eq!(mask.dimensions(), clean.dimensions());
    assert_eq!(
        digest(clean.as_raw()),
        "e93d2fdbce97a4ead302601aa3326d115b13163baecefa8355a977dbfad94ec8"
    );
    assert_eq!(
        digest(marked.as_raw()),
        "6ccbdb59a3ec3bb0a4427645e038820e65c59d5f1782d594694f621301d1e4da"
    );
    assert_eq!(
        digest(mask.as_raw()),
        "129923de32c4e8655a2278bf29268df8d5f16692689ee7e67f3ed176d1a671b4"
    );
    for (x, y, bg, ink, allowed) in [
        (16, 3, 192, 192, 0),
        (22, 14, 112, 112, 255),
        (28, 37, 48, 0, 255),
        (47, 23, 250, 250, 0),
        (73, 49, 250, 250, 255),
        (74, 49, 250, 250, 0),
    ] {
        assert_eq!(clean[(x, y)], Rgb([bg; 3]));
        assert_eq!(marked[(x, y)], Rgb([ink; 3]));
        assert_eq!(mask[(x, y)], Luma([allowed]));
    }
    let mut changed = 0;
    for (x, y, pixel) in marked.enumerate_pixels() {
        if *pixel != clean[(x, y)] {
            assert_eq!(mask[(x, y)], Luma([255]), "ink outside mask at {x},{y}");
            changed += 1;
        }
    }
    assert_eq!(changed, 285);
    assert_eq!(mask.as_raw().iter().filter(|&&p| p == 255).count(), 1840);
}

async fn read_books(c: &Chapter) -> Value {
    let mut result = json!({});
    for folder in [FIRST, SECOND, OTHER] {
        let src = c.root.join(folder);
        let out = output_dir_for_folder(&src, "ru");
        let (status, response) = book(c, &src).await;
        assert_eq!(status, 200, "{response}");
        let bilingual = &response["bilingual_json"];
        assert_eq!(bilingual["target_lang"], "ru");
        let pages = bilingual["pages"].as_array().unwrap();
        let files = collect_folder_images(&src);
        assert_eq!(pages.len(), files.len());
        let manifest = load_manifest(&out);
        let mut images = Vec::new();
        for (page, file) in pages.iter().zip(files) {
            let name = file.file_name().unwrap().to_str().unwrap();
            assert_eq!(page["page"], name);
            let meta = &manifest["pages"][name];
            assert_eq!(page["revision"], meta["revision"]);
            if !page["blocks"].as_array().unwrap().is_empty() {
                assert_eq!(meta["blocks"][0]["bbox"], json!(BOX));
            }
            images.push(digest(image::open(file).unwrap().to_rgb8().as_raw()));
        }
        // The export header includes the absolute path and filesystem timestamps.
        result[folder] = json!({"pages": pages, "source_rgb": images});
        assert!(!out.join(".miko/_chapter_script_bilingual.json").exists());
    }
    result
}

#[tokio::test]
async fn reproducible_books() {
    let mut first = fixtures().await;
    let second = fixtures().await;
    assert_ne!(first.root, second.root);
    for c in [&first, &second] {
        check_grid(&c.root);
        let incomplete = inspect_folder_pages_json(&c.state, &c.root.join(PARTIAL), "ru");
        let page = &incomplete["pages"][0];
        assert_eq!(page["missing_blocks"], 1);
        assert_eq!(page["is_translated"], false);
        assert_eq!(page["blocks"][0]["original_text"], "鍵はどこ？");
        assert_eq!(page["blocks"][0]["translated_text"], "Где ключ?");
        assert_eq!(page["blocks"][1]["id"], 9);
        assert_eq!(page["blocks"][1]["original_text"], "知らない。");
        assert_eq!(page["blocks"][1]["translated_text"], "");
        let replaced = inspect_folder_pages_json(&c.state, &c.root.join(REPLACED), "ru");
        assert_eq!(replaced["pages"][0]["source_changed"], true);
        assert_eq!(replaced["pages"][0]["blocks"], json!([]));
    }
    let actual = read_books(&first).await;
    assert_eq!(actual, read_books(&second).await);
    let pages = &actual[FIRST]["pages"];
    assert_eq!(pages.as_array().unwrap().len(), 3);
    for (i, name) in ["1.png", "2.png", "10.png"].iter().enumerate() {
        assert_eq!(pages[i]["page"], *name);
    }
    assert_eq!(pages[0]["blocks"].as_array().unwrap().len(), 1);
    assert_eq!(pages[1]["blocks"], json!([]));
    for (folder, i, ja, ru) in [
        (FIRST, 0, "凛、灯台へ！", "Рин, к маяку!"),
        (FIRST, 2, "鍵はどこ？", "Где ключ?"),
        (SECOND, 0, "凛が鍵を隠した。", "Ключ спрятала Рин."),
        (OTHER, 0, "凛は庭師だ。", "Рин — садовник."),
    ] {
        let line = &actual[folder]["pages"][i]["blocks"][0];
        assert_eq!(line["id"], 7);
        assert_eq!(line["original_text"], ja);
        assert_eq!(line["translated_text"], ru);
    }
    let m = load_manifest(&first.out);
    assert_eq!(
        m["history"]["1.png"][0]["blocks"][0]["translated_text"],
        "Рин, к башне!"
    );
    assert_eq!(m["pages"]["1.png"]["blocks"][1]["is_deleted"], true);
    assert_eq!(
        m["pages"]["1.png"]["blocks"][1]["bbox"],
        json!([8, 80, 120, 128])
    );

    let bytes = serde_json::to_vec_pretty(&actual).unwrap();
    assert_eq!(
        digest(&bytes),
        "71442ef1b2d736cfe6c3efe7ccb3479e2c369d6c082f863da77f3367c4ea51fe"
    );
    println!("MA-00 books SHA-256 {}", digest(&bytes));
    if std::env::var("MIKO_MA00_KEEP").as_deref() == Ok("1") {
        fs::write(first.root.join("expected.json"), bytes).unwrap();
        first.keep = true;
        println!(
            "MA-00 saved under TMP: {}",
            first.root.file_name().unwrap().to_string_lossy()
        );
    }
}

#[tokio::test]
async fn stale_revision_and_replaced_source_preserve_published_bytes() {
    let c = fixtures().await;
    for folder in [FIRST, REPLACED] {
        let src = c.root.join(folder);
        let out = output_dir_for_folder(&src, "ru");
        let manifest = manifest_path(&out);
        let image = out.join("1.png");
        let before = fs::read(&manifest).unwrap();
        let pixels = fs::read(&image).unwrap();
        let m = load_manifest(&out);
        // First: stale blocks on a current source. Second: current revision on a new source.
        let displayed = if folder == FIRST {
            assert_eq!(m["pages"]["1.png"]["revision"], 2);
            &m["history"]["1.png"][0]
        } else {
            assert_eq!(book(&c, &src).await.0, 409);
            &m["pages"]["1.png"]
        };
        let rev = displayed["revision"].as_u64().unwrap();
        assert_eq!(rev, 1);
        let mut blocks = displayed["blocks"].clone();
        blocks[0]["translated_text"] = json!("Опоздавшая правка");
        let (code, _) = c
            .request("/save_edited_page", edit(&src, "1.png", rev, blocks))
            .await;
        assert_eq!(code, 409, "{folder}");
        assert_eq!(fs::read(&manifest).unwrap(), before);
        assert_eq!(fs::read(&image).unwrap(), pixels);
    }
}
