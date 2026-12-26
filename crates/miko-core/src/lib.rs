pub mod atomic;
pub mod models;
pub mod security;
pub mod storage;

pub use models::{
    clip_polygon_to_rect, complete_romaji, compute_l8_pixels_sha256,
    compute_predecessor_chain_sha256, compute_rgb_pixels_sha256, compute_sfx_exclusion_hash,
    compute_sfx_layers_hash, has_cjk_kana_or_hangul, is_cjk_kana_or_hangul_char,
    is_text_already_in_target_lang, is_translation_effectively_unchanged, make_redraw_candidate_id,
    normalize_clean_bbox, polygon_area_abs, sanitize_layer_params, suggested_sfx_exclusions,
    validate_comfyui_checkpoint_id, validate_comfyui_endpoint, validate_redraw_artifact_name,
    AppConfig, AutoFixRaw, CanonOverride, CleanBaseRef, FolderJobState, GlossaryEntry, MaskStroke,
    RedrawCandidate, RedrawCandidateKind, RedrawCandidateState, RedrawLayerRef, SfxExclusionRect,
    SfxLayerItem, SfxOutcome, TextBlock,
};
pub use security::{
    is_blocked_ip, is_filesystem_root, is_trusted_host_header, is_trusted_local_origin,
    is_trusted_referer, mask_api_key, reject_unc_path, AllowedRoots, SecurityError,
    PRIVILEGED_ENDPOINTS,
};
pub use storage::{StorageError, StudioDb};

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    use std::path::Path;

    #[test]
    fn provider_keys_follow_the_http_origin() {
        let mut cfg = AppConfig::default_with_base(Path::new("."));
        cfg.update_provider(Some("HTTPS://Gateway.Example:443/v1"), Some("demo"), false)
            .unwrap();
        cfg.update_provider(Some("https://gateway.example/api/v2/"), Some(" "), false)
            .unwrap();
        assert_eq!(cfg.unsloth_api_key, "demo");
        for bad in [
            "file:///test",
            "https://user:pass@example.org",
            "https://example.org/?key=demo",
            "/api",
        ] {
            assert!(cfg.update_provider(Some(bad), None, false).is_err());
            assert_eq!(cfg.unsloth_api_key, "demo");
        }
        for changed in [
            "http://gateway.example:443/v1",
            "http://gateway.example",
            "http://other.example",
        ] {
            cfg.update_provider(Some(changed), Some(""), false).unwrap();
            assert!(cfg.unsloth_api_key.is_empty());
            cfg.update_provider(None, Some("demo"), false).unwrap();
        }
        cfg.update_provider(Some(""), None, false).unwrap();
        assert!(cfg.unsloth_api_key.is_empty());
        assert!(cfg.update_provider(None, Some("demo"), false).is_err());
    }

    #[test]
    fn test_security_guards_and_masking() {
        assert_eq!(mask_api_key(Some("sk-1234567890abcd")), "sk-12...abcd");
        assert_eq!(mask_api_key(Some("short")), "***");
        assert_eq!(mask_api_key(Some("  ")), "");

        assert!(is_trusted_local_origin(Some("http://127.0.0.1:8000")));
        assert!(is_trusted_local_origin(Some(
            "chrome-extension://abcdef123"
        )));
        assert!(!is_trusted_local_origin(Some("https://evil.example.com")));
        assert!(!is_trusted_local_origin(Some("null")));

        assert!(is_trusted_host_header(Some("localhost:8000")));
        assert!(is_trusted_host_header(Some("[::1]:8000")));
        assert!(!is_trusted_host_header(Some("evil.com:8000")));

        assert!(is_trusted_referer(Some("http://127.0.0.1:8000/ui")));
        assert!(!is_trusted_referer(Some("http://attacker.local/page")));

        assert!(reject_unc_path(Some("//server/share"), "p").is_err());
        assert!(reject_unc_path(Some("\\\\server\\share"), "p").is_err());
        assert!(reject_unc_path(Some("abc\0def"), "p").is_err());
        assert!(reject_unc_path(Some("C:\\Manga\\ch01"), "p").is_ok());

        assert!(is_blocked_ip(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))));
        assert!(is_blocked_ip(IpAddr::V4(Ipv4Addr::new(100, 64, 1, 2))));
        assert!(is_blocked_ip(IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254))));
        assert!(is_blocked_ip(IpAddr::V6(Ipv6Addr::LOCALHOST)));
        assert!(!is_blocked_ip(IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1))));
    }

    #[test]
    fn test_normalize_clean_bbox_preserves_polygon_on_drag() {
        let poly = vec![[10, 10], [80, 10], [80, 80], [10, 80]];
        let mut blk = TextBlock {
            id: 1,
            bbox: [25, 30, 95, 100],
            clean_bbox: Some([10, 10, 80, 80]),
            bubble_polygon: Some(poly.clone()),
            mask_dilate: Some(12),
            ..Default::default()
        };
        normalize_clean_bbox(&mut blk);
        assert!(blk.bbox_modified);
        assert!(!blk.clean_bbox_modified);
        assert_eq!(blk.bubble_polygon, Some(poly));

        blk.clean_bbox_modified = true;
        normalize_clean_bbox(&mut blk);
        assert!(blk.bubble_polygon.is_none());
    }

    #[test]
    fn test_sqlite_wal_storage_roundtrip() {
        let db = StudioDb::open_in_memory().expect("db");
        db.put_cached_translation("k1", "こんにちは", "ru", "Привет", "grok-4.7")
            .expect("put");
        assert_eq!(
            db.get_cached_translation("k1").expect("get"),
            Some("Привет".to_string())
        );
        db.replace_glossary(
            "global",
            &[GlossaryEntry {
                src: "美咲".into(),
                dst: "Мисаки".into(),
                note: "героиня".into(),
            }],
        )
        .expect("glossary");
        assert_eq!(db.load_glossary("global").expect("load").len(), 1);
        db.save_page_state("p1", "hash123", &[TextBlock::default()])
            .expect("save page");
        let loaded = db.load_page_state("p1").expect("load page").unwrap();
        assert_eq!(loaded.0, "hash123");
        assert_eq!(loaded.1.len(), 1);
        let _ = Path::new(".");
    }

    #[test]
    fn test_sutherland_hodgman_clips_concave_polygon_without_hull_bleed() {
        // Невыпуклый «песочные часы» полигон: широкий вверху и внизу, узкая талия x=45..55 на y=45..55
        let hourglass = vec![[10, 10], [45, 50], [10, 90], [90, 90], [55, 50], [90, 10]];
        let waist_clip = clip_polygon_to_rect(&hourglass, [0, 46, 100, 54]);
        assert!(waist_clip.len() >= 3);
        // Внутри талии x не должен выходить далеко за 40..60 (выпуклая оболочка дала бы 10..90!)
        for &[px, py] in &waist_clip {
            assert!((46..=54).contains(&py));
            assert!((38..=62).contains(&px), "convex bleed at x={px}");
        }
    }

    #[test]
    fn test_already_in_target_lang_and_unchanged_guard() {
        assert!(is_text_already_in_target_lang("Family Restaurant", "en"));
        assert!(is_text_already_in_target_lang(
            "Ｆａｍｉｌｙ　Ｒｅｓｔａｕｒａｎｔ",
            "en"
        ));
        assert!(is_text_already_in_target_lang("OK! 100%", "en"));
        assert!(is_text_already_in_target_lang("2026", "ru"));
        assert!(is_text_already_in_target_lang("Семейный ресторан", "ru"));
        assert!(!is_text_already_in_target_lang("Family Restaurant", "ru"));
        assert!(!is_text_already_in_target_lang(
            "…マリー 聞いてんの？",
            "en"
        ));
        assert!(!is_text_already_in_target_lang("あー… A", "en"));
        assert!(!is_text_already_in_target_lang("...", "en"));

        let unchanged = TextBlock {
            original_text: "Family Restaurant".into(),
            translated_text: "FAMILY  RESTAURANT".into(),
            ..Default::default()
        };
        assert!(is_translation_effectively_unchanged(&unchanged));

        let translated = TextBlock {
            original_text: "Family Restaurant".into(),
            translated_text: "Семейный ресторан".into(),
            ..Default::default()
        };
        assert!(!is_translation_effectively_unchanged(&translated));

        let empty_orig = TextBlock {
            original_text: String::new(),
            translated_text: "Привет".into(),
            ..Default::default()
        };
        assert!(!is_translation_effectively_unchanged(&empty_orig));
    }
}
