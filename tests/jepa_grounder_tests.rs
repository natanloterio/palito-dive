use palito::manager::CancelFlag;
use palito_dive::agent::{Grounder, PlanStep};
use palito_dive::jepa::{
    JepaDecisionGrounder, JepaDecisionHead, JepaEncoder, PatchGrid, PatchLuminanceJepaEncoder,
};
use palito_dive::os::{CapturedFrame, RegionRect};
use std::time::Instant;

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
