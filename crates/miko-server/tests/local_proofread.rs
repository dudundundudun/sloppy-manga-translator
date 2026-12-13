use base64::{engine::general_purpose::STANDARD, Engine};
use image::{codecs::jpeg::JpegEncoder, Rgb, RgbImage};
use miko_core::TextBlock;
use miko_translator::{RustTranslator, TranslateBatchRequest};

#[tokio::test]
#[ignore = "Requires local Gemma 4 31B Heretic Q6, mmproj and llama-server"]
async fn local_gemma_vision_review() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tr = RustTranslator::with_base_dir(None, Some(root));
    tr.llamacpp().set_vision_enabled(true);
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
    assert_eq!(result.unwrap(), 1);
    assert!(
        page[0].translated_text.to_lowercase().contains("red"),
        "{:?}",
        page[0].translated_text
    );
}
