//! Explicit, sequential ONNX checks. Polling endpoints only read metadata.
use crate::bootstrap::{compute_file_sha256, OnnxModelSpec, REQUIRED_ONNX_MODELS};
use crate::page_store::stamp;
use miko_ort::{ExecutionProviderKind, ModelVerifyReport};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::Path};

pub(crate) const REPORT: &str = ".miko/onnx-verification.json";

#[derive(Default, Debug, Serialize, Deserialize)]
pub(crate) struct Check {
    pub present: bool,
    stamp: Value,
    expected: String,
    actual: Option<String>,
    pub checksum_ok: Option<bool>,
    pub inference_ok: Option<bool>,
    pub provider: Option<String>,
    pub fallback_reason: Option<String>,
    pub error: Option<String>,
    load_ms: Option<u128>,
    infer_ms: Option<u128>,
}
impl Check {
    pub fn ready(&self) -> bool {
        self.present
            && self.checksum_ok == Some(true)
            && self.inference_ok == Some(true)
            && self.actual.as_ref() == Some(&self.expected)
            && self.provider.is_some()
            && self.error.is_none()
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Report {
    runtime: Value,
    models: BTreeMap<String, Check>,
}

fn runtime(base: &Path) -> Value {
    let Some(path) = miko_ort::find_ort_dylib(Some(base)) else {
        return Value::Null;
    };
    let mut files = BTreeMap::new();
    if let Some(dir) = path.parent() {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.to_lowercase().ends_with(".dll") {
                files.insert(name, stamp(&entry.path()));
            }
        }
    }
    json!([
        path.strip_prefix(base).unwrap_or(&path),
        stamp(&path),
        files
    ])
}

pub(crate) fn snapshot(base: &Path) -> Vec<Check> {
    let current = runtime(base);
    let mut report = fs::read(base.join(REPORT))
        .ok()
        .and_then(|b| serde_json::from_slice::<Report>(&b).ok())
        .filter(|r| r.runtime == current)
        .unwrap_or_default();
    REQUIRED_ONNX_MODELS
        .iter()
        .map(|spec| {
            let path = base.join("models/onnx").join(spec.filename);
            let stamp = stamp(&path);
            let present = path.is_file();
            report
                .models
                .remove(spec.filename)
                .filter(|c| {
                    present
                        && !stamp.is_null()
                        && stamp == c.stamp
                        && c.expected == spec.sha256
                        && (!current.is_null() || !c.ready())
                })
                .unwrap_or_else(|| Check {
                    present,
                    ..Default::default()
                })
        })
        .collect()
}

pub(crate) fn ready_count(base: &Path) -> usize {
    snapshot(base).iter().filter(|c| c.ready()).count()
}

fn check(
    path: &Path,
    spec: &OnnxModelSpec,
    probe: impl FnOnce() -> Result<ModelVerifyReport, String>,
) -> Check {
    let mut c = Check {
        present: path.is_file(),
        stamp: stamp(path),
        expected: spec.sha256.into(),
        ..Default::default()
    };
    let run = || -> Result<(), String> {
        if !c.present {
            return Err("Файл не найден".into());
        }
        c.actual = Some(compute_file_sha256(path)?);
        c.checksum_ok = Some(c.actual.as_ref() == Some(&c.expected));
        if c.checksum_ok != Some(true) {
            return Err("Не совпадает SHA-256".into());
        }
        c.inference_ok = Some(false);
        let result = probe()?;
        if c.stamp.is_null() || stamp(path) != c.stamp {
            return Err("Файл изменился во время проверки".into());
        }
        c.inference_ok = Some(true);
        c.provider = Some(result.ep.to_string());
        c.load_ms = Some(result.load_ms);
        c.infer_ms = Some(result.infer_ms);
        c.fallback_reason = result.fallback_reason;
        Ok(())
    };
    c.error = run().err();
    c
}

pub fn verify(base: &Path, prefer_gpu: bool, strict_cuda: bool) -> Result<String, String> {
    let mut report = Report {
        runtime: runtime(base),
        ..Default::default()
    };
    // An aborted probe must not leave a previous successful report active.
    miko_core::atomic::atomic_write(&base.join(REPORT), b"{}").map_err(|e| e.to_string())?;
    let mut failures = Vec::new();
    let mut providers = std::collections::BTreeSet::new();
    for spec in REQUIRED_ONNX_MODELS {
        let path = base.join("models/onnx").join(spec.filename);
        let c = check(&path, spec, || {
            miko_ort::verify_onnx_model(&path, prefer_gpu).map_err(|e| e.to_string())
        });
        if let Some(err) = &c.error {
            failures.push(format!("{} — {err}", spec.filename));
        } else if let Some(ep) = &c.provider {
            providers.insert(ep.clone());
            if strict_cuda && *ep != ExecutionProviderKind::Cuda.to_string() {
                failures.push(format!("{} — требуется CUDA, выбран {ep}", spec.filename));
            }
        }
        println!(
            "{} | SHA-256={:?} | {} | {} ms | {}",
            spec.filename,
            c.checksum_ok,
            c.provider.as_deref().unwrap_or("ERR"),
            c.infer_ms.unwrap_or(0),
            c.error
                .as_ref()
                .or(c.fallback_reason.as_ref())
                .map(String::as_str)
                .unwrap_or_default()
        );
        report.models.insert(spec.filename.to_owned(), c);
    }
    if report.runtime != runtime(base) {
        return Err("Среда ONNX изменилась во время проверки".into());
    }
    let bytes = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
    miko_core::atomic::atomic_write(&base.join(REPORT), &bytes).map_err(|e| e.to_string())?;
    if !failures.is_empty() {
        return Err(failures.join(" / "));
    }
    if ready_count(base) != REQUIRED_ONNX_MODELS.len() {
        return Err("Комплект ONNX изменился".into());
    }
    Ok(providers.into_iter().collect::<Vec<_>>().join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distinguish_invalid_files_execution_failure_and_cpu_fallback() {
        let base = std::env::temp_dir().join(format!("miko-check-{}", std::process::id()));
        fs::create_dir_all(base.join("models/onnx")).unwrap();
        let path = base.join("models/onnx/anime_lama.onnx");
        let mut spec = REQUIRED_ONNX_MODELS.last().unwrap().clone();
        assert!(!check(&path, &spec, || panic!()).present);
        fs::write(&path, vec![0; 1_100_000]).unwrap();
        assert!(verify(&base, true, false).is_err());
        let checks = snapshot(&base);
        let bad = checks.iter().find(|v| v.present).unwrap();
        assert_eq!(bad.checksum_ok, Some(false));
        assert_eq!(bad.inference_ok, None);
        assert_eq!(ready_count(&base), 0);
        fs::write(&path, b"abc").unwrap();
        assert!(snapshot(&base).iter().all(|v| v.checksum_ok.is_none()));
        spec.sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let failed = check(&path, &spec, || Err("inference".into()));
        assert_eq!(failed.inference_ok, Some(false));
        assert!(!failed.ready());
        let cpu = check(&path, &spec, || {
            Ok(ModelVerifyReport {
                model_name: spec.filename.into(),
                ep: ExecutionProviderKind::Cpu,
                fallback_reason: Some("CUDA unavailable".into()),
                load_ms: 3,
                infer_ms: 4,
                inputs_summary: String::new(),
                outputs_summary: String::new(),
            })
        });
        assert!(cpu.ready());
        assert_eq!(cpu.provider.unwrap(), "CPUExecutionProvider");
        assert!(cpu.fallback_reason.is_some());
        fs::remove_dir_all(base).unwrap();
    }
}
