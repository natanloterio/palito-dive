use crate::agent::{AgentError, AgentResult, Grounder, PlanStep};
use crate::os::{CapturedFrame, NORMALIZED_MAX, NormalizedCoord};
use palito::manager::CancelFlag;

/// Row-major spatial grid of patch embeddings (`[grid_h * grid_w, dim]`) produced by a
/// JEPA / ViT visual encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchGrid {
    pub grid_w: usize,
    pub grid_h: usize,
    pub dim: usize,
    pub embeddings: Vec<f32>,
}

impl PatchGrid {
    /// Total number of spatial patches (`grid_w * grid_h`).
    pub fn patch_count(&self) -> usize {
        self.grid_w.saturating_mul(self.grid_h)
    }

    /// Borrow the embedding slice for patch `(gx, gy)` if within bounds.
    pub fn patch(&self, gx: usize, gy: usize) -> Option<&[f32]> {
        if gx >= self.grid_w || gy >= self.grid_h || self.dim == 0 {
            return None;
        }
        let start = (gy.checked_mul(self.grid_w)?.checked_add(gx)?).checked_mul(self.dim)?;
        let end = start.checked_add(self.dim)?;
        self.embeddings.get(start..end)
    }
}

/// Visual/text encoder interface for non-autoregressive JEPA patch-grid grounding.
pub trait JepaEncoder: Send + Sync {
    /// Encode a captured desktop frame into a spatial [`PatchGrid`].
    fn encode_frame(&self, frame: &CapturedFrame) -> AgentResult<PatchGrid>;

    /// Encode a semantic target description into a query vector of length `dim`.
    fn encode_query(&self, target_desc: &str, dim: usize) -> Vec<f32>;
}

/// Single-pass non-autoregressive decision head that scores every patch in a [`PatchGrid`]
/// via scaled dot-product attention against a query embedding and maps the winning patch
/// center directly to [`NormalizedCoord`] (`[0, 1000]`).
#[derive(Debug, Clone, Copy, Default)]
pub struct JepaDecisionHead;

impl JepaDecisionHead {
    pub fn new() -> Self {
        Self
    }

    /// Score all patches in `grid` via scaled dot-product attention (`dot(p, q) / sqrt(dim)`)
    /// and return `(best_gx, best_gy, best_score)` in one pass.
    pub fn select_patch(
        &self,
        grid: &PatchGrid,
        query: &[f32],
    ) -> AgentResult<(usize, usize, f32)> {
        if grid.grid_w == 0 || grid.grid_h == 0 || grid.dim == 0 {
            return Err(AgentError::InvalidAction(
                "JEPA patch grid must have non-zero dimensions".into(),
            ));
        }
        let expected_len = grid
            .grid_w
            .checked_mul(grid.grid_h)
            .and_then(|n| n.checked_mul(grid.dim))
            .ok_or_else(|| AgentError::InvalidAction("JEPA patch grid size overflow".into()))?;
        if grid.embeddings.len() < expected_len {
            return Err(AgentError::InvalidAction(format!(
                "JEPA patch grid embeddings too short: expected at least {expected_len}, got {}",
                grid.embeddings.len()
            )));
        }
        if query.len() < grid.dim {
            return Err(AgentError::InvalidAction(format!(
                "JEPA query embedding too short: expected at least {}, got {}",
                grid.dim,
                query.len()
            )));
        }

        let inv_scale = 1.0 / (grid.dim as f32).sqrt();
        let q = &query[..grid.dim];

        let mut best_gx = 0usize;
        let mut best_gy = 0usize;
        let mut best_score = f32::NEG_INFINITY;

        for gy in 0..grid.grid_h {
            let row_base = gy * grid.grid_w;
            for gx in 0..grid.grid_w {
                let offset = (row_base + gx) * grid.dim;
                let patch = &grid.embeddings[offset..offset + grid.dim];
                let mut dot = 0.0f32;
                for i in 0..grid.dim {
                    dot += patch[i] * q[i];
                }
                let score = dot * inv_scale;
                if score > best_score {
                    best_score = score;
                    best_gx = gx;
                    best_gy = gy;
                }
            }
        }

        if !best_score.is_finite() {
            return Err(AgentError::InvalidAction(
                "JEPA decision head produced non-finite attention scores".into(),
            ));
        }

        Ok((best_gx, best_gy, best_score))
    }

    /// Map the highest-scoring patch center to normalized `[0, 1000]` screen coordinates.
    pub fn predict_coord(&self, grid: &PatchGrid, query: &[f32]) -> AgentResult<NormalizedCoord> {
        let (gx, gy, _score) = self.select_patch(grid, query)?;
        let max_norm = NORMALIZED_MAX as f64;
        let u = (((gx as f64 + 0.5) / grid.grid_w as f64) * max_norm)
            .round()
            .clamp(0.0, max_norm) as u16;
        let v = (((gy as f64 + 0.5) / grid.grid_h as f64) * max_norm)
            .round()
            .clamp(0.0, max_norm) as u16;
        Ok(NormalizedCoord::clamped(u, v))
    }
}

/// Non-autoregressive [`Grounder`] powered by a [`JepaEncoder`] and [`JepaDecisionHead`].
pub struct JepaDecisionGrounder<E: JepaEncoder> {
    encoder: E,
    head: JepaDecisionHead,
}

impl<E: JepaEncoder> JepaDecisionGrounder<E> {
    pub fn new(encoder: E) -> Self {
        Self {
            encoder,
            head: JepaDecisionHead::new(),
        }
    }

    pub fn with_head(encoder: E, head: JepaDecisionHead) -> Self {
        Self { encoder, head }
    }

    pub fn encoder(&self) -> &E {
        &self.encoder
    }

    pub fn head(&self) -> &JepaDecisionHead {
        &self.head
    }
}

impl<E: JepaEncoder> Grounder for JepaDecisionGrounder<E> {
    fn ground(
        &self,
        plan: &PlanStep,
        frame: &CapturedFrame,
        cancel: &CancelFlag,
    ) -> AgentResult<NormalizedCoord> {
        if cancel.is_cancelled() {
            return Err(AgentError::Cancelled);
        }
        let grid = self.encoder.encode_frame(frame)?;
        let query = self.encoder.encode_query(&plan.target_desc, grid.dim);
        self.head.predict_coord(&grid, &query)
    }
}

/// Lightweight deterministic CPU reference [`JepaEncoder`] extracting 8-dimensional
/// per-patch luminance, contrast, and color-bias descriptors.
///
/// Useful for deterministic unit tests, latency benchmarks, and as a reference template
/// for plugging in a CUDA V-JEPA / ViT-S encoder.
#[derive(Debug, Clone, Copy)]
pub struct PatchLuminanceJepaEncoder {
    grid_w: usize,
    grid_h: usize,
}

impl Default for PatchLuminanceJepaEncoder {
    fn default() -> Self {
        Self {
            grid_w: 16,
            grid_h: 16,
        }
    }
}

impl PatchLuminanceJepaEncoder {
    pub const FEATURE_DIM: usize = 8;

    pub fn new(grid_w: usize, grid_h: usize) -> Self {
        Self {
            grid_w: grid_w.max(1),
            grid_h: grid_h.max(1),
        }
    }

    pub fn grid_w(&self) -> usize {
        self.grid_w
    }

    pub fn grid_h(&self) -> usize {
        self.grid_h
    }
}

impl JepaEncoder for PatchLuminanceJepaEncoder {
    fn encode_frame(&self, frame: &CapturedFrame) -> AgentResult<PatchGrid> {
        let frame_w = frame.width as usize;
        let frame_h = frame.height as usize;
        let expected_rgba = frame_w
            .checked_mul(frame_h)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| AgentError::InvalidAction("frame dimensions overflow".into()))?;
        if frame_w == 0 || frame_h == 0 || frame.rgba.len() < expected_rgba {
            return Err(AgentError::InvalidAction(format!(
                "invalid RGBA frame {}x{} (buffer len {}, expected >= {expected_rgba})",
                frame.width,
                frame.height,
                frame.rgba.len()
            )));
        }

        let grid_w = self.grid_w.min(frame_w);
        let grid_h = self.grid_h.min(frame_h);
        let dim = Self::FEATURE_DIM;
        let patch_count = grid_w * grid_h;
        let mut embeddings = vec![0.0f32; patch_count * dim];

        let row_stride = frame_w * 4;
        let mut luma_sum_global = 0.0f32;

        // Sample up to 8x8 evenly-spaced pixels per patch so encoding stays well under 1 ms
        // even on 4K frames in unoptimized debug builds.
        const MAX_SAMPLES_PER_AXIS: usize = 8;

        for gy in 0..grid_h {
            let y0 = (gy * frame_h) / grid_h;
            let y1 = (((gy + 1) * frame_h) / grid_h).max(y0 + 1).min(frame_h);
            let ph = y1 - y0;
            let sy_count = ph.min(MAX_SAMPLES_PER_AXIS);

            for gx in 0..grid_w {
                let x0 = (gx * frame_w) / grid_w;
                let x1 = (((gx + 1) * frame_w) / grid_w).max(x0 + 1).min(frame_w);
                let pw = x1 - x0;
                let sx_count = pw.min(MAX_SAMPLES_PER_AXIS);

                let mut r_sum = 0.0f32;
                let mut g_sum = 0.0f32;
                let mut b_sum = 0.0f32;
                let mut luma_sum = 0.0f32;
                let mut sat_sum = 0.0f32;
                let mut luma_min = 1.0f32;
                let mut luma_max = 0.0f32;
                let mut count = 0u32;

                for sy in 0..sy_count {
                    let py = y0 + (sy * ph) / sy_count;
                    let row_offset = py * row_stride;
                    for sx in 0..sx_count {
                        let px = x0 + (sx * pw) / sx_count;
                        let idx = row_offset + px * 4;
                        let r = frame.rgba[idx] as f32 * (1.0 / 255.0);
                        let g = frame.rgba[idx + 1] as f32 * (1.0 / 255.0);
                        let b = frame.rgba[idx + 2] as f32 * (1.0 / 255.0);

                        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                        let c_max = r.max(g).max(b);
                        let c_min = r.min(g).min(b);

                        r_sum += r;
                        g_sum += g;
                        b_sum += b;
                        luma_sum += luma;
                        sat_sum += c_max - c_min;
                        if luma < luma_min {
                            luma_min = luma;
                        }
                        if luma > luma_max {
                            luma_max = luma;
                        }
                        count += 1;
                    }
                }

                let inv_n = 1.0 / (count.max(1) as f32);
                let r_mean = r_sum * inv_n;
                let g_mean = g_sum * inv_n;
                let b_mean = b_sum * inv_n;
                let luma_mean = luma_sum * inv_n;
                let sat_mean = sat_sum * inv_n;
                let local_contrast = luma_max - luma_min;

                luma_sum_global += luma_mean;

                let base = (gy * grid_w + gx) * dim;
                embeddings[base] = luma_mean;
                embeddings[base + 1] = 1.0 - luma_mean;
                embeddings[base + 2] = 0.0; // Filled with global luminance contrast below.
                embeddings[base + 3] = local_contrast;
                embeddings[base + 4] = r_mean - 0.5 * (g_mean + b_mean);
                embeddings[base + 5] = g_mean - 0.5 * (r_mean + b_mean);
                embeddings[base + 6] = b_mean - 0.5 * (r_mean + g_mean);
                embeddings[base + 7] = sat_mean;
            }
        }

        let global_luma_mean = luma_sum_global / (patch_count as f32);
        for p in 0..patch_count {
            let base = p * dim;
            embeddings[base + 2] = (embeddings[base] - global_luma_mean).abs();
        }

        Ok(PatchGrid {
            grid_w,
            grid_h,
            dim,
            embeddings,
        })
    }

    fn encode_query(&self, target_desc: &str, dim: usize) -> Vec<f32> {
        let mut q = vec![0.0f32; dim];
        if dim == 0 {
            return q;
        }

        let desc = target_desc.to_ascii_lowercase();
        let mut base = [0.0f32; Self::FEATURE_DIM];
        // Default saliency: prefer patches with strong luminance contrast against background.
        base[2] = 1.0;
        base[3] = 0.5;

        if desc.contains("bright")
            || desc.contains("white")
            || desc.contains("light")
            || desc.contains("highlight")
        {
            base[0] += 1.5;
        }
        if desc.contains("dark") || desc.contains("black") || desc.contains("shadow") {
            base[1] += 1.5;
        }
        if desc.contains("red")
            || desc.contains("close")
            || desc.contains("danger")
            || desc.contains("stop")
            || desc.contains("error")
        {
            base[4] += 2.0;
            base[7] += 0.5;
        }
        if desc.contains("green")
            || desc.contains("confirm")
            || desc.contains("submit")
            || desc.contains("play")
        {
            base[5] += 2.0;
            base[7] += 0.5;
        }
        if desc.contains("blue")
            || desc.contains("link")
            || desc.contains("primary")
            || desc.contains("info")
        {
            base[6] += 2.0;
            base[7] += 0.5;
        }
        if desc.contains("contrast")
            || desc.contains("button")
            || desc.contains("icon")
            || desc.contains("target")
        {
            base[2] += 1.0;
            base[3] += 0.5;
        }

        let copy_len = dim.min(Self::FEATURE_DIM);
        q[..copy_len].copy_from_slice(&base[..copy_len]);
        q
    }
}
