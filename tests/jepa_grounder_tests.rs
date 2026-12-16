use palito::manager::CancelFlag;
use palito_dive::agent::{Grounder, PlanStep};
use palito_dive::jepa::{
    JepaDecisionGrounder, JepaDecisionHead, JepaEncoder, PatchGrid, PatchLuminanceJepaEncoder,
    SafetensorsFile, SafetensorsVJepa2Encoder, TensorDtype, VJepa2Config,
};
use palito_dive::os::{CapturedFrame, NORMALIZED_MAX, RegionRect};
use serde_json::{Map, Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn make_frame_with_box(
    width: u32,
    height: u32,
    bg_rgb: [u8; 3],
    box_x0: u32,
    box_y0: u32,
    box_x1: u32,
    box_y1: u32,
    fg_rgb: [u8; 3],
) -> CapturedFrame {
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    for y in 0..height {
        for x in 0..width {
            let idx = ((y * width + x) as usize) * 4;
            let color = if x >= box_x0 && x < box_x1 && y >= box_y0 && y < box_y1 {
                fg_rgb
            } else {
                bg_rgb
            };
            rgba[idx] = color[0];
            rgba[idx + 1] = color[1];
            rgba[idx + 2] = color[2];
            rgba[idx + 3] = 255;
        }
    }
    CapturedFrame {
        width,
        height,
        rgba,
        region: RegionRect {
            x: 0.0,
            y: 0.0,
            width: width as f64,
            height: height as f64,
            scale: 1.0,
        },
        sequence: 1,
    }
}

#[test]
fn test_jepa_decision_grounder_locates_high_contrast_target_under_5ms() {
    // 1280x720 dark desktop with a bright high-contrast button centered at normalized (750, 250)
    // -> pixel center (960, 180).
    let width = 1280u32;
    let height = 720u32;
    let frame = make_frame_with_box(
        width,
        height,
        [16, 18, 22],
        920,
        150,
        1000,
        210,
        [250, 250, 250],
    );

    let grounder = JepaDecisionGrounder::new(PatchLuminanceJepaEncoder::new(16, 16));
    let plan = PlanStep {
        thought: "Click the bright button in the upper right".into(),
        target_desc: "Bright white high-contrast button".into(),
        action: "click".into(),
        text: None,
    };
    let cancel = CancelFlag::new();

    let start = Instant::now();
    let coord = grounder
        .ground(&plan, &frame, &cancel)
        .expect("JEPA grounder must succeed");
    let elapsed = start.elapsed();

    assert!(
        elapsed.as_secs_f64() * 1000.0 < 5.0,
        "JepaDecisionGrounder::ground must run in < 5 ms, took {:.3} ms",
        elapsed.as_secs_f64() * 1000.0
    );
    assert!(
        (coord.u as i32 - 750).abs() <= 40 && (coord.v as i32 - 250).abs() <= 40,
        "expected normalized coord near (750, 250), got ({}, {})",
        coord.u,
        coord.v
    );
}

#[test]
fn test_jepa_decision_grounder_distinguishes_color_targets() {
    // Two salient buttons on a dark canvas: red close button at top-left (~250, 250)
    // and green confirm button at bottom-right (~750, 750).
    let width = 640u32;
    let height = 360u32;
    let mut frame = make_frame_with_box(
        width,
        height,
        [12, 12, 12],
        130,
        65,
        190,
        115,
        [240, 24, 24],
    );
    for y in 245..295 {
        for x in 450..510 {
            let idx = ((y * width + x) as usize) * 4;
            frame.rgba[idx] = 24;
            frame.rgba[idx + 1] = 240;
            frame.rgba[idx + 2] = 24;
            frame.rgba[idx + 3] = 255;
        }
    }

    let grounder = JepaDecisionGrounder::new(PatchLuminanceJepaEncoder::new(16, 16));
    let cancel = CancelFlag::new();

    let red_plan = PlanStep {
        thought: "Close dialog".into(),
        target_desc: "Red close button".into(),
        action: "click".into(),
        text: None,
    };
    let red_coord = grounder
        .ground(&red_plan, &frame, &cancel)
        .expect("red target grounding must succeed");
    assert!(
        (red_coord.u as i32 - 250).abs() <= 50 && (red_coord.v as i32 - 250).abs() <= 50,
        "expected red target near (250, 250), got ({}, {})",
        red_coord.u,
        red_coord.v
    );

    let green_plan = PlanStep {
        thought: "Confirm dialog".into(),
        target_desc: "Green confirm button".into(),
        action: "click".into(),
        text: None,
    };
    let green_coord = grounder
        .ground(&green_plan, &frame, &cancel)
        .expect("green target grounding must succeed");
    assert!(
        (green_coord.u as i32 - 750).abs() <= 50 && (green_coord.v as i32 - 750).abs() <= 50,
        "expected green target near (750, 750), got ({}, {})",
        green_coord.u,
        green_coord.v
    );
}

#[test]
fn test_jepa_decision_head_scaled_dot_product_maps_patch_center() {
    // 4x2 patch grid, dim=2; make patch (gx=3, gy=1) match query [1.0, 2.0].
    let mut embeddings = vec![0.0f32; 4 * 2 * 2];
    let target_idx = (1 * 4 + 3) * 2;
    embeddings[target_idx] = 1.0;
    embeddings[target_idx + 1] = 2.0;

    let grid = PatchGrid {
        grid_w: 4,
        grid_h: 2,
        dim: 2,
        embeddings,
    };
    let head = JepaDecisionHead::new();
    let coord = head
        .predict_coord(&grid, &[1.0, 2.0])
        .expect("predict_coord must succeed");

    // Patch (3, 1) center in 4x2 grid: u = (3.5 / 4) * 1000 = 875, v = (1.5 / 2) * 1000 = 750.
    assert_eq!(coord.u, 875);
    assert_eq!(coord.v, 750);

    // Ensure custom JepaEncoder trait is object-safe/ergonomic for generic callers.
    let encoder = PatchLuminanceJepaEncoder::default();
    let q = encoder.encode_query("bright target", 8);
    assert_eq!(q.len(), 8);
}

fn unique_temp_path(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "palito_dive_{label}_{}_{nanos}.safetensors",
        std::process::id()
    ))
}

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = Map::new();
    header.insert("__metadata__".to_string(), json!({"format": "pt"}));

    let mut offset = 0usize;
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = offset;
        let end = start + bytes.len();
        header.insert(
            (*name).to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
        payload.extend_from_slice(bytes);
        offset = end;
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(path, file_bytes).expect("write synthetic safetensors");
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn test_safetensors_file_decodes_f32_f16_bf16() {
    let path = unique_temp_path("dtypes");

    let f32_vals = [1.5f32, -2.25, 0.0, 3.125];
    // IEEE 754 F16: 1.0 = 0x3C00, -2.0 = 0xC000, 0.5 = 0x3800, smallest subnormal 2^-24 = 0x0001
    let f16_bits: [u16; 4] = [0x3C00, 0xC000, 0x3800, 0x0001];
    let mut f16_bytes = Vec::with_capacity(8);
    for b in f16_bits {
        f16_bytes.extend_from_slice(&b.to_le_bytes());
    }
    // BF16: upper 16 bits of F32 (1.0 = 0x3F80, -3.5 = 0xC060)
    let bf16_bits: [u16; 2] = [0x3F80, 0xC060];
    let mut bf16_bytes = Vec::with_capacity(4);
    for b in bf16_bits {
        bf16_bytes.extend_from_slice(&b.to_le_bytes());
    }

    write_safetensors(
        &path,
        &[
            ("t_f32", "F32", vec![2, 2], f32_slice_to_le_bytes(&f32_vals)),
            ("t_f16", "F16", vec![4], f16_bytes),
            ("t_bf16", "BF16", vec![2], bf16_bytes),
        ],
    );

    let sf = SafetensorsFile::open(&path).expect("open synthetic safetensors");
    assert!(sf.contains("t_f32"));
    assert_eq!(sf.tensor_info("t_f16").unwrap().dtype, Some(TensorDtype::F16));
    assert_eq!(
        sf.tensor_info("t_bf16").unwrap().dtype,
        Some(TensorDtype::BF16)
    );

    let (shape32, data32) = sf.load_f32("t_f32").expect("decode F32");
    assert_eq!(shape32, vec![2, 2]);
    assert_eq!(data32, f32_vals);

    let (shape16, data16) = sf.load_f32("t_f16").expect("decode F16");
    assert_eq!(shape16, vec![4]);
    assert!((data16[0] - 1.0).abs() < 1e-6);
    assert!((data16[1] - (-2.0)).abs() < 1e-6);
    assert!((data16[2] - 0.5).abs() < 1e-6);
    assert!((data16[3] - 2.0f32.powi(-24)).abs() < 1e-10);

    let (shape_bf16, data_bf16) = sf.load_f32("t_bf16").expect("decode BF16");
    assert_eq!(shape_bf16, vec![2]);
    assert!((data_bf16[0] - 1.0).abs() < 1e-6);
    assert!((data_bf16[1] - (-3.5)).abs() < 1e-6);

    let _ = fs::remove_file(&path);
}

#[test]
fn test_safetensors_vjepa2_encoder_with_decision_head_grounds_under_10ms() {
    // Verify default config matches facebook/vjepa2-vitl-fpc64-256.
    let default_cfg = VJepa2Config::default();
    assert_eq!(default_cfg.image_size, 256);
    assert_eq!(default_cfg.patch_size, 16);
    assert_eq!(default_cfg.hidden_size, 1024);
    assert_eq!(default_cfg.tubelet_size, 2);

    // Compact 16x16 (256-patch) synthetic V-JEPA 2 config so the test runs well under 10 ms
    // even in unoptimized debug builds while exercising the full 5D Conv3d + DecisionHead path.
    let cfg = VJepa2Config {
        image_size: 64,
        patch_size: 4,
        hidden_size: 32,
        tubelet_size: 2,
    };
    let head_out_dim = 16usize;
    let query_in_dim = 16usize;

    // Build synthetic 5D patch-embedding weights [hidden_size, 3, tubelet_size, patch_size, patch_size].
    // Channel 0 of hidden_size responds positively to bright RGB patches.
    let spatial = cfg.patch_size * cfg.patch_size;
    let weight_len = cfg.hidden_size * 3 * cfg.tubelet_size * spatial;
    let mut proj_weight = vec![0.0f32; weight_len];
    for c in 0..3 {
        for t in 0..cfg.tubelet_size {
            let base = (c * cfg.tubelet_size + t) * spatial;
            for s in 0..spatial {
                proj_weight[base + s] = 1.0 / (3 * cfg.tubelet_size * spatial) as f32;
            }
        }
    }
    let proj_bias = vec![0.0f32; cfg.hidden_size];

    let model_path = unique_temp_path("vjepa2_model");
    write_safetensors(
        &model_path,
        &[
            (
                "encoder.embeddings.patch_embeddings.proj.weight",
                "F32",
                vec![
                    cfg.hidden_size,
                    3,
                    cfg.tubelet_size,
                    cfg.patch_size,
                    cfg.patch_size,
                ],
                f32_slice_to_le_bytes(&proj_weight),
            ),
            (
                "encoder.embeddings.patch_embeddings.proj.bias",
                "F32",
                vec![cfg.hidden_size],
                f32_slice_to_le_bytes(&proj_bias),
            ),
        ],
    );

    // Build synthetic DecisionHead weights:
    // head.patch_proj [head_out_dim, hidden_size] maps hidden[0] -> out[0].
    // head.query_proj [head_out_dim, query_in_dim] + bias maps any query -> positive out[0].
    let mut patch_proj = vec![0.0f32; head_out_dim * cfg.hidden_size];
    patch_proj[0] = 1.0;
    let query_proj = vec![0.0f32; head_out_dim * query_in_dim];
    let mut query_bias = vec![0.0f32; head_out_dim];
    // Sharp attention scale so soft-argmax concentrates probability mass on the bright target box.
    query_bias[0] = 10.0;

    let head_path = unique_temp_path("vjepa2_head");
    write_safetensors(
        &head_path,
        &[
            (
                "head.patch_proj",
                "F32",
                vec![head_out_dim, cfg.hidden_size],
                f32_slice_to_le_bytes(&patch_proj),
            ),
            (
                "head.query_proj",
                "F32",
                vec![head_out_dim, query_in_dim],
                f32_slice_to_le_bytes(&query_proj),
            ),
            (
                "head.query_proj.bias",
                "F32",
                vec![head_out_dim],
                f32_slice_to_le_bytes(&query_bias),
            ),
        ],
    );

    let encoder = SafetensorsVJepa2Encoder::from_safetensors(&model_path, cfg)
        .expect("load synthetic V-JEPA 2 safetensors")
        .with_decision_head(&head_path)
        .expect("load synthetic DecisionHead safetensors");

    // 1280x720 dark desktop with a bright target box centered around normalized (750, 250).
    let frame = make_frame_with_box(1280, 720, [10, 12, 16], 900, 140, 1020, 220, [250, 250, 250]);

    let grid = encoder.encode_frame(&frame).expect("encode_frame must succeed");
    assert_eq!(grid.grid_w, 16);
    assert_eq!(grid.grid_h, 16);
    assert_eq!(grid.patch_count(), 256);
    assert_eq!(grid.dim, head_out_dim);

    let grounder = JepaDecisionGrounder::new(encoder);
    let plan = PlanStep {
        thought: "Click the bright submit button".into(),
        target_desc: "Bright submit button".into(),
        action: "click".into(),
        text: None,
    };
    let cancel = CancelFlag::new();

    let start = Instant::now();
    let coord = grounder
        .ground(&plan, &frame, &cancel)
        .expect("V-JEPA 2 DecisionHead grounding must succeed");
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    assert!(
        coord.u <= NORMALIZED_MAX && coord.v <= NORMALIZED_MAX,
        "coord ({}, {}) out of [0, 1000] bounds",
        coord.u,
        coord.v
    );
    assert!(
        (coord.u as i32 - 750).abs() <= 65 && (coord.v as i32 - 250).abs() <= 65,
        "expected coord near (750, 250), got ({}, {})",
        coord.u,
        coord.v
    );
    assert!(
        elapsed_ms < 10.0,
        "SafetensorsVJepa2Encoder grounding must run in < 10 ms, took {elapsed_ms:.3} ms"
    );

    let _ = fs::remove_file(&model_path);
    let _ = fs::remove_file(&head_path);
}
