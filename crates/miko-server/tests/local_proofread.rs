use base64::{engine::general_purpose::STANDARD, Engine};
use image::{codecs::jpeg::JpegEncoder, Rgb, RgbImage};
use miko_core::TextBlock;
use miko_translator::{RustTranslator, TranslateBatchRequest};

#[tokio::test]
#[ignore = "Requires local Gemma 4 31B Heretic Q6, mmproj and llama-server"]
async fn local_gemma_vision_review() {
    // Run against a disposable profile when the local models are shared.
    let root = std::env::var_os("MIKO_TEST_MODEL_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
    miko_server::device_process::reserve(false).unwrap();
    let tr = RustTranslator::with_base_dir(None, Some(root));
    let journal = std::sync::Arc::new(miko_core::storage::operations::Journal::memory().unwrap());
    tr.llamacpp().bind_journal(journal.clone());
    let req = TranslateBatchRequest {
        model: "llamacpp::gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf".into(),
        target_lang: "en".into(),
        local_num_ctx: 8192,
        ..Default::default()
    };
    let mut page = [TextBlock {
        original_text: "赤だよ！".into(),
        translated_text: "It's blue!".into(),
        ..Default::default()
    }];
    let mut data = Vec::new();
    JpegEncoder::new(&mut data)
        .encode_image(&RgbImage::from_pixel(320, 320, Rgb([255, 0, 0])))
        .unwrap();
    let result = tr
        .proofread_local_page(&req, &mut page, &[true], Some(&STANDARD.encode(data)))
        .await;
    tr.llamacpp().stop().await;
    assert!(journal.current().unwrap().is_none());
    assert_eq!(result.unwrap(), 1);
    assert_eq!(journal.latest().unwrap().unwrap().state, "done");
    assert!(
        page[0].translated_text.to_lowercase().contains("red"),
        "{:?}",
        page[0].translated_text
    );
}
