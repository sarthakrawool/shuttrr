//! Qwen-Image-Edit request options, the same as the Python engine (shutter/adapters/qwenimage.py and
//! shutter/core/request_options.py): the picture(s) to edit (inputs image, image_2, image_3 or params.images, at most
//! 3), the portrait preset (skin LoRA + preserve_face full), preserve_face (off / full / detail, true = full),
//! skin_strength and skin_lora. The daemon checks them at submit and passes them to the worker unchanged; the adapter
//! applies them. GET /v1/models/<id>/request-options answers the app with the same shape as the Python engine.

use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub const ADAPTER: &str = "qwen-image-edit";
pub const MAX_PICTURES: usize = 3;
/// Same as PORTRAIT_SKIN_STRENGTH in the adapter (C20 won the Studio test, REPORT.md section 9).
pub const PORTRAIT_SKIN_STRENGTH: f64 = 0.6;
pub const SKIN_STRENGTH_MAX: f64 = 1.5;
pub const SKIN_LORA_NAME: &str = "qwen-edit-skin_1.1_000002750.safetensors";
const PRESETS: [&str; 2] = ["none", "portrait"];
const FACE_MODES: [&str; 2] = ["full", "detail"];

/// The configured adapter of a model, if any.
pub fn adapter_of(models: &Map<String, Value>, model: &str) -> Option<String> {
    models.get(model)?.get("adapter")?.as_str().map(String::from)
}

pub fn is_qwen(models: &Map<String, Value>, model: &str) -> bool {
    adapter_of(models, model).as_deref() == Some(ADAPTER)
}

/// The picture input names in the adapter's order: image, then image_2, image_3, ... by number.
fn picture_keys(inputs: &Map<String, Value>) -> Vec<String> {
    let mut keys: Vec<(u32, String)> = inputs
        .keys()
        .filter_map(|k| {
            if k == "image" {
                Some((1, k.clone()))
            } else {
                k.strip_prefix("image_").and_then(|n| n.parse::<u32>().ok()).map(|n| (n, k.clone()))
            }
        })
        .collect();
    keys.sort();
    keys.into_iter().map(|(_, k)| k).collect()
}

fn off(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => matches!(s.to_ascii_lowercase().as_str(), "" | "false" | "off" | "none" | "0"),
        _ => false,
    }
}

/// The preserve_face mode a request asks for (None = off), the adapter's `face_mode`. Err = refused value.
pub fn face_mode(params: &Map<String, Value>) -> Result<Option<String>, String> {
    let preset = preset(params)?;
    let v = match params.get("preserve_face") {
        Some(v) => v.clone(),
        None if preset == "portrait" => json!("full"),
        None => Value::Null,
    };
    if off(&v) {
        return Ok(None);
    }
    let mode = match &v {
        Value::Bool(true) => "full".to_string(),
        Value::Number(n) if n.as_f64() == Some(1.0) => "full".to_string(),
        Value::String(s) if matches!(s.to_ascii_lowercase().as_str(), "true" | "on" | "1") => "full".to_string(),
        Value::String(s) => s.to_ascii_lowercase(),
        _ => String::new(),
    };
    if FACE_MODES.contains(&mode.as_str()) {
        Ok(Some(mode))
    } else {
        Err("preserve_face must be off, full or detail".into())
    }
}

/// The preset a request asks for ("none" by default).
pub fn preset(params: &Map<String, Value>) -> Result<String, String> {
    let p = match params.get("preset") {
        None | Some(Value::Null) => "none".to_string(),
        Some(Value::String(s)) if s.is_empty() => "none".to_string(),
        Some(Value::String(s)) => s.to_ascii_lowercase(),
        Some(_) => return Err("preset must be a string: none or portrait".into()),
    };
    if PRESETS.contains(&p.as_str()) {
        Ok(p)
    } else {
        Err(format!("preset must be one of {}", PRESETS.join(", ")))
    }
}

/// Check a Qwen-Image-Edit request's pictures and options (the adapter's checks, so a bad request fails at submit
/// instead of after it waited in the queue). `inputs` are the resolved inputs; params.images paths must exist.
pub fn validate(params: &Map<String, Value>, inputs: &Map<String, Value>) -> Result<(), String> {
    preset(params)?;
    face_mode(params)?;
    if let Some(v) = params.get("skin_strength") {
        match v.as_f64() {
            Some(x) if (0.0..=SKIN_STRENGTH_MAX * 2.0).contains(&x) => {}
            _ => return Err(format!("skin_strength must be a number from 0 to {SKIN_STRENGTH_MAX}")),
        }
    }
    if let Some(v) = params.get("skin_lora") {
        if !(v.is_boolean() || v.is_string() || v.is_null()) {
            return Err("skin_lora must be true, false or the path of a LoRA file".into());
        }
        if let Some(p) = v.as_str().filter(|s| !off(&json!(s)) && !matches!(*s, "true" | "on")) {
            if !expand(p).is_file() {
                return Err(format!("skin_lora file not found: {p}"));
            }
        }
    }
    if let Some(v) = params.get("face_strength") {
        if !v.as_f64().is_some_and(|x| (0.0..=1.0).contains(&x)) {
            return Err("face_strength must be a number from 0 to 1".into());
        }
    }
    let mut count = picture_keys(inputs).len();
    match params.get("images") {
        None | Some(Value::Null) => {}
        Some(Value::Array(a)) => {
            for x in a {
                let Some(p) = x.as_str() else {
                    return Err("images must be a list of picture paths".into());
                };
                if !expand(p).is_file() {
                    return Err(format!("reference picture not found: {p}"));
                }
            }
            count += a.len();
        }
        Some(_) => return Err("images must be a list of picture paths".into()),
    }
    if count == 0 {
        return Err("Qwen-Image-Edit needs a reference picture (inputs.image)".into());
    }
    if count > MAX_PICTURES {
        return Err(format!("Qwen-Image-Edit takes at most {MAX_PICTURES} reference pictures (got {count})"));
    }
    Ok(())
}

fn expand(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Some(h) = std::env::var_os("HOME") {
            return Path::new(&h).join(rest);
        }
    }
    PathBuf::from(p)
}

/// Where the adapter finds the skin LoRA (its `skin_path`): the model option skin_lora, <build>/lora/<name>, the
/// shared LoRA folder in the Shuttrr home, or in ~/.shutter.
pub fn skin_lora_path(spec: &Value, home: &Path) -> Option<PathBuf> {
    let opts = spec.get("options");
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(p) = opts.and_then(|o| o.get("skin_lora")).and_then(Value::as_str) {
        cands.push(expand(p));
    }
    if let Some(d) = spec.get("dir").and_then(Value::as_str) {
        cands.push(expand(d).join("lora").join(SKIN_LORA_NAME));
    }
    cands.push(home.join("models/qwen-edit-loras/skin_v1.1.safetensors"));
    cands.push(expand("~/.shutter/models/qwen-edit-loras/skin_v1.1.safetensors"));
    cands.into_iter().find(|p| p.is_file())
}

/// GET /v1/models/<id>/request-options for a Qwen-Image-Edit model (the Python `_qwen_edit_options`).
pub fn request_options(model: &str, spec: &Value, home: &Path) -> Value {
    let opts = spec.get("options").cloned().unwrap_or_else(|| json!({}));
    let portrait_default = opts
        .get("default_preset")
        .and_then(Value::as_str)
        .is_some_and(|s| s.eq_ignore_ascii_case("portrait"));
    let skin = opts.get("skin_strength").and_then(Value::as_f64).unwrap_or(PORTRAIT_SKIN_STRENGTH);
    json!({
        "model": model, "kind": "image", "editable": false, "defaults": {}, "mac_defaults": {},
        "user_defaults": {}, "sizes": [],
        "limits": {"min_side": 256, "max_side": 2048, "steps_min": 1, "steps_max": 50, "guidance_min": 0.0,
                   "guidance_max": 20.0, "size_multiple": 16, "count_min": 1, "count_max": 4},
        "styles": [], "lora": true, "references": MAX_PICTURES, "references_required": true,
        "texture_fix": false, "texture_fix_default": false, "vae": null,
        "portrait": true, "portrait_default": portrait_default,
        "preserve_face_choices": [{"id": "off", "label": "Off"}, {"id": "full", "label": "Full"},
                                  {"id": "detail", "label": "Detail"}],
        "preserve_face_default": "off", "portrait_preserve_face": "full",
        "skin_strength_default": skin, "skin_strength_min": 0.0, "skin_strength_max": SKIN_STRENGTH_MAX,
        "skin_lora_installed": skin_lora_path(spec, home).is_some(), "estimate": null,
    })
}

/// One log line with the options a Qwen request asked for (engine log, at submit).
pub fn describe(params: &Map<String, Value>, inputs: &Map<String, Value>) -> String {
    let pictures = picture_keys(inputs).len() + params.get("images").and_then(Value::as_array).map_or(0, Vec::len);
    let face = face_mode(params).ok().flatten().unwrap_or_else(|| "off".into());
    let preset = preset(params).unwrap_or_else(|_| "?".into());
    let skin = if preset == "portrait" && !params.get("skin_lora").is_some_and(off) {
        format!("{}", params.get("skin_strength").and_then(Value::as_f64).unwrap_or(PORTRAIT_SKIN_STRENGTH))
    } else {
        "off".into()
    };
    format!("qwen-image-edit: {pictures} picture(s), preset {preset}, preserve_face {face}, skin LoRA {skin}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap()
    }

    fn pic(dir: &Path, name: &str) -> String {
        let p = dir.join(name);
        std::fs::write(&p, b"x").unwrap();
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn face_mode_values() {
        assert_eq!(face_mode(&m(json!({}))).unwrap(), None);
        assert_eq!(face_mode(&m(json!({"preserve_face": "off"}))).unwrap(), None);
        assert_eq!(face_mode(&m(json!({"preserve_face": false}))).unwrap(), None);
        assert_eq!(face_mode(&m(json!({"preserve_face": true}))).unwrap().as_deref(), Some("full"));
        assert_eq!(face_mode(&m(json!({"preserve_face": "Detail"}))).unwrap().as_deref(), Some("detail"));
        assert_eq!(face_mode(&m(json!({"preset": "portrait"}))).unwrap().as_deref(), Some("full"));
        assert_eq!(face_mode(&m(json!({"preset": "portrait", "preserve_face": "off"}))).unwrap(), None);
        assert!(face_mode(&m(json!({"preserve_face": "blurry"}))).is_err());
        assert!(preset(&m(json!({"preset": "anime"}))).is_err());
    }

    #[test]
    fn validate_pictures_and_options() {
        let t = tempfile::tempdir().unwrap();
        let a = pic(t.path(), "a.png");
        let b = pic(t.path(), "b.png");
        let c = pic(t.path(), "c.png");
        let d = pic(t.path(), "d.png");
        let one = m(json!({"image": a}));
        assert!(validate(&m(json!({"preset": "portrait", "skin_strength": 0.6})), &one).is_ok());
        assert!(validate(&m(json!({})), &m(json!({}))).unwrap_err().contains("needs a reference picture"));
        // image + image_2 + image_3 and params.images count together, at most 3
        let three = m(json!({"image": a, "image_2": b, "image_3": c}));
        assert!(validate(&m(json!({})), &three).is_ok());
        assert!(validate(&m(json!({"images": [d]})), &three).unwrap_err().contains("at most 3"));
        assert!(validate(&m(json!({"images": [b, c]})), &one).is_ok());
        assert!(validate(&m(json!({"images": [b, c, d]})), &one).unwrap_err().contains("at most 3"));
        assert!(validate(&m(json!({"images": ["/nope.png"]})), &one).unwrap_err().contains("not found"));
        assert!(validate(&m(json!({"images": "x"})), &one).is_err());
        assert!(validate(&m(json!({"skin_strength": "lots"})), &one).is_err());
        assert!(validate(&m(json!({"skin_strength": -1})), &one).is_err());
        assert!(validate(&m(json!({"preserve_face": "blurry"})), &one).is_err());
        assert!(validate(&m(json!({"skin_lora": 3})), &one).is_err());
        assert!(validate(&m(json!({"skin_lora": false})), &one).is_ok());
        assert!(validate(&m(json!({"face_strength": 2})), &one).is_err());
    }

    #[test]
    fn picture_order() {
        let i = m(json!({"image_3": "c", "image": "a", "audio": "x", "image_2": "b"}));
        assert_eq!(picture_keys(&i), vec!["image", "image_2", "image_3"]);
    }

    #[test]
    fn options_shape_matches_python() {
        let t = tempfile::tempdir().unwrap();
        let build = t.path().join("build");
        std::fs::create_dir_all(build.join("lora")).unwrap();
        let spec = json!({"adapter": ADAPTER, "dir": build.to_string_lossy(), "options": {}});
        let o = request_options("qwen", &spec, &t.path().join("home"));
        assert_eq!(o["kind"], "image");
        assert_eq!(o["editable"], false);
        assert_eq!(o["references"], 3);
        assert_eq!(o["references_required"], true);
        assert_eq!(o["portrait"], true);
        assert_eq!(o["portrait_default"], false);
        assert_eq!(o["skin_strength_default"], 0.6);
        assert_eq!(o["preserve_face_choices"].as_array().unwrap().len(), 3);
        std::fs::write(build.join("lora").join(SKIN_LORA_NAME), b"x").unwrap();
        let spec2 = json!({"adapter": ADAPTER, "dir": build.to_string_lossy(),
                           "options": {"default_preset": "portrait", "skin_strength": 0.8}});
        let o2 = request_options("qwen", &spec2, &t.path().join("home"));
        assert_eq!(o2["portrait_default"], true);
        assert_eq!(o2["skin_strength_default"], 0.8);
        assert_eq!(o2["skin_lora_installed"], true);
    }

    #[test]
    fn describe_line() {
        let s = describe(&m(json!({"preset": "portrait", "skin_strength": 0.6})), &m(json!({"image": "a"})));
        assert_eq!(s, "qwen-image-edit: 1 picture(s), preset portrait, preserve_face full, skin LoRA 0.6");
    }
}
