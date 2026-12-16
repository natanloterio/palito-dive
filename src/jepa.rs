use crate::agent::{AgentError, AgentResult, Grounder, PlanStep};
use crate::os::{CapturedFrame, NORMALIZED_MAX, NormalizedCoord};
use palito::manager::CancelFlag;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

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

    /// Whether [`JepaDecisionGrounder`] should regress sub-patch coordinates via soft-argmax
    /// (`true` when trained decision head weights are loaded) rather than discrete argmax.
    fn uses_soft_argmax(&self) -> bool {
        false
    }

    /// Optional algebraically exact single-pass grounding shortcut that folds linear
    /// projections into the query vector before scanning patches (`O(patches * patch_dim)`).
    fn ground_fused(
        &self,
        _frame: &CapturedFrame,
        _target_desc: &str,
    ) -> Option<AgentResult<NormalizedCoord>> {
        None
    }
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

    /// Regress sub-patch normalized `[0, 1000]` coordinates via differentiable soft-argmax
    /// over scaled dot-product patch logits, matching `VJepa2DecisionHead.forward`.
    pub fn predict_coord_soft_argmax(
        &self,
        grid: &PatchGrid,
        query: &[f32],
    ) -> AgentResult<NormalizedCoord> {
        if grid.grid_w == 0 || grid.grid_h == 0 || grid.dim == 0 {
            return Err(AgentError::InvalidAction(
                "JEPA patch grid must have non-zero dimensions".into(),
            ));
        }
        let patch_count = grid
            .grid_w
            .checked_mul(grid.grid_h)
            .ok_or_else(|| AgentError::InvalidAction("JEPA patch grid size overflow".into()))?;
        let expected_len = patch_count
            .checked_mul(grid.dim)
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

        let inv_scale = 1.0f32 / (grid.dim as f32).sqrt();
        let q = &query[..grid.dim];
        let mut logits = Vec::with_capacity(patch_count);
        let mut max_logit = f32::NEG_INFINITY;

        for idx in 0..patch_count {
            let offset = idx * grid.dim;
            let patch = &grid.embeddings[offset..offset + grid.dim];
            let logit = dot_f32(patch, q) * inv_scale;
            if !logit.is_finite() {
                return Err(AgentError::InvalidAction(
                    "JEPA decision head produced non-finite attention scores".into(),
                ));
            }
            if logit > max_logit {
                max_logit = logit;
            }
            logits.push(logit);
        }

        let mut weight_sum = 0.0f64;
        let mut u_sum = 0.0f64;
        let mut v_sum = 0.0f64;
        let inv_w = 1.0 / (grid.grid_w as f64);
        let inv_h = 1.0 / (grid.grid_h as f64);

        for gy in 0..grid.grid_h {
            let v_center = (gy as f64 + 0.5) * inv_h;
            let row_base = gy * grid.grid_w;
            for gx in 0..grid.grid_w {
                let w = ((logits[row_base + gx] - max_logit) as f64).exp();
                let u_center = (gx as f64 + 0.5) * inv_w;
                weight_sum += w;
                u_sum += w * u_center;
                v_sum += w * v_center;
            }
        }

        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            return Err(AgentError::InvalidAction(
                "JEPA decision head produced degenerate softmax weights".into(),
            ));
        }

        let max_norm = NORMALIZED_MAX as f64;
        let u = ((u_sum / weight_sum) * max_norm)
            .round()
            .clamp(0.0, max_norm) as u16;
        let v = ((v_sum / weight_sum) * max_norm)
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
        if let Some(res) = self.encoder.ground_fused(frame, &plan.target_desc) {
            return res;
        }
        let grid = self.encoder.encode_frame(frame)?;
        let query = self.encoder.encode_query(&plan.target_desc, grid.dim);
        if self.encoder.uses_soft_argmax() {
            self.head.predict_coord_soft_argmax(&grid, &query)
        } else {
            self.head.predict_coord(&grid, &query)
        }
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

/// Supported floating-point tensor dtypes decoded by [`SafetensorsFile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    F32,
    F16,
    BF16,
}

impl TensorDtype {
    fn from_header_str(s: &str) -> Option<Self> {
        match s {
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::BF16),
            _ => None,
        }
    }

    fn bytes_per_element(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
}

/// Metadata for a single tensor entry inside a `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: Option<TensorDtype>,
    pub dtype_raw: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

/// Lightweight zero-dependency `.safetensors` reader supporting `F32`, `F16`, and `BF16`
/// decoding into `Vec<f32>`.
///
/// Reads only the 8-byte header length and UTF-8 JSON metadata on [`SafetensorsFile::open`],
/// then seeks directly to requested tensor slices so multi-gigabyte checkpoints (such as
/// `facebook/vjepa2-vitl-fpc64-256/model.safetensors`) open in milliseconds.
#[derive(Debug, Clone)]
pub struct SafetensorsFile {
    path: PathBuf,
    data_start: u64,
    tensors: HashMap<String, TensorInfo>,
}

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

impl SafetensorsFile {
    /// Open a `.safetensors` file and parse its UTF-8 JSON tensor header.
    pub fn open(path: &Path) -> AgentResult<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Err(AgentError::InvalidAction(format!(
                "safetensors file '{}' too small ({file_len} bytes)",
                path.display()
            )));
        }

        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(AgentError::InvalidAction(format!(
                "invalid safetensors header length {header_len} in '{}'",
                path.display()
            )));
        }
        let data_start = 8u64.checked_add(header_len).ok_or_else(|| {
            AgentError::InvalidAction("safetensors header length overflow".into())
        })?;
        if data_start > file_len {
            return Err(AgentError::InvalidAction(format!(
                "safetensors header ({data_start} bytes) exceeds file size ({file_len} bytes)"
            )));
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)?;
        let header_val: serde_json::Value = serde_json::from_slice(&header_bytes)?;
        let header_obj = header_val.as_object().ok_or_else(|| {
            AgentError::InvalidAction("safetensors header must be a JSON object".into())
        })?;

        let data_len = (file_len - data_start) as usize;
        let mut tensors = HashMap::with_capacity(header_obj.len());

        for (name, entry) in header_obj {
            if name == "__metadata__" {
                continue;
            }
            let obj = entry.as_object().ok_or_else(|| {
                AgentError::InvalidAction(format!(
                    "safetensors entry '{name}' must be a JSON object"
                ))
            })?;
            let dtype_raw = obj
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    AgentError::InvalidAction(format!(
                        "safetensors entry '{name}' missing string 'dtype'"
                    ))
                })?
                .to_string();
            let dtype = TensorDtype::from_header_str(&dtype_raw);

            let shape_arr = obj
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    AgentError::InvalidAction(format!(
                        "safetensors entry '{name}' missing array 'shape'"
                    ))
                })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim.as_u64().ok_or_else(|| {
                    AgentError::InvalidAction(format!(
                        "safetensors entry '{name}' has non-integer shape dimension"
                    ))
                })? as usize;
                shape.push(d);
            }

            let offsets_arr = obj
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    AgentError::InvalidAction(format!(
                        "safetensors entry '{name}' missing array 'data_offsets'"
                    ))
                })?;
            if offsets_arr.len() != 2 {
                return Err(AgentError::InvalidAction(format!(
                    "safetensors entry '{name}' data_offsets must have length 2"
                )));
            }
            let start = offsets_arr[0].as_u64().ok_or_else(|| {
                AgentError::InvalidAction(format!(
                    "safetensors entry '{name}' invalid start offset"
                ))
            })? as usize;
            let end = offsets_arr[1].as_u64().ok_or_else(|| {
                AgentError::InvalidAction(format!(
                    "safetensors entry '{name}' invalid end offset"
                ))
            })? as usize;
            if start > end || end > data_len {
                return Err(AgentError::InvalidAction(format!(
                    "safetensors entry '{name}' offsets [{start}, {end}] out of bounds (data len {data_len})"
                )));
            }

            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    dtype_raw,
                    shape,
                    data_offsets: [start, end],
                },
            );
        }

        Ok(Self {
            path: path.to_path_buf(),
            data_start,
            tensors,
        })
    }

    /// Return `true` if a tensor with `name` exists in the header.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Inspect tensor metadata by name.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Iterate over all tensor names in the header.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Decode a tensor (`F32`, `F16`, or `BF16`) into `(shape, Vec<f32>)`.
    pub fn load_f32(&self, name: &str) -> AgentResult<(Vec<usize>, Vec<f32>)> {
        let info = self.tensors.get(name).ok_or_else(|| {
            AgentError::InvalidAction(format!(
                "tensor '{name}' not found in '{}'",
                self.path.display()
            ))
        })?;
        let dtype = info.dtype.ok_or_else(|| {
            AgentError::InvalidAction(format!(
                "unsupported safetensors dtype '{}' for tensor '{name}' (expected F32, F16, or BF16)",
                info.dtype_raw
            ))
        })?;

        let elem_count = info.shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| {
            AgentError::InvalidAction(format!("tensor '{name}' shape overflow"))
        })?;
        let expected_bytes = elem_count
            .checked_mul(dtype.bytes_per_element())
            .ok_or_else(|| {
                AgentError::InvalidAction(format!("tensor '{name}' byte size overflow"))
            })?;
        let [start, end] = info.data_offsets;
        let actual_bytes = end - start;
        if actual_bytes != expected_bytes {
            return Err(AgentError::InvalidAction(format!(
                "tensor '{name}' byte length mismatch: expected {expected_bytes}, got {actual_bytes}"
            )));
        }

        let mut file = File::open(&self.path)?;
        let seek_pos = self.data_start.checked_add(start as u64).ok_or_else(|| {
            AgentError::InvalidAction(format!("tensor '{name}' seek offset overflow"))
        })?;
        file.seek(SeekFrom::Start(seek_pos))?;
        let mut raw = vec![0u8; actual_bytes];
        file.read_exact(&mut raw)?;

        let mut out = Vec::with_capacity(elem_count);
        match dtype {
            TensorDtype::F32 => {
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            TensorDtype::F16 => {
                for chunk in raw.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            }
            TensorDtype::BF16 => {
                for chunk in raw.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            }
        }

        Ok((info.shape.clone(), out))
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127u32 - 15 + 1;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        let f32_exp = exp + (127 - 15);
        f32::from_bits(sign | (f32_exp << 23) | (mant << 13))
    }
}

/// Architecture parameters for a V-JEPA 2 ViT visual encoder.
///
/// Defaults match `facebook/vjepa2-vitl-fpc64-256`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VJepa2Config {
    pub image_size: usize,
    pub patch_size: usize,
    pub hidden_size: usize,
    pub tubelet_size: usize,
}

impl Default for VJepa2Config {
    fn default() -> Self {
        Self {
            image_size: 256,
            patch_size: 16,
            hidden_size: 1024,
            tubelet_size: 2,
        }
    }
}

#[derive(Debug, Clone)]
struct LinearProjection {
    out_dim: usize,
    in_dim: usize,
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl LinearProjection {
    fn project(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        for (o, out_val) in output.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias.as_ref().map_or(0.0f32, |b| b[o]);
            acc += dot_f32(row, input);
            *out_val = acc;
        }
    }
}

#[derive(Debug, Clone)]
struct TrainedDecisionHeadWeights {
    patch_proj: LinearProjection,
    query_proj: LinearProjection,
}

const VJEPA2_PATCH_WEIGHT_KEY: &str = "encoder.embeddings.patch_embeddings.proj.weight";
const VJEPA2_PATCH_BIAS_KEY: &str = "encoder.embeddings.patch_embeddings.proj.bias";

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_INV_STD: [f32; 3] = [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225];

/// Pure-Rust V-JEPA 2 [`JepaEncoder`] backed by `.safetensors` patch-embedding weights
/// (`encoder.embeddings.patch_embeddings.proj.weight` + optional bias) and optional trained
/// `DecisionHead` projection weights (`head.query_proj`, `head.patch_proj`).
#[derive(Debug, Clone)]
pub struct SafetensorsVJepa2Encoder {
    config: VJepa2Config,
    grid_size: usize,
    patch_input_dim: usize,
    /// Collapsed `[hidden_size, 3 * patch_size * patch_size]` patch-embedding projection
    /// (for 5D Conv3d weights, summed across `tubelet_size`, which is mathematically identical
    /// to duplicating a static desktop frame across the temporal tubelet).
    proj_weight: Vec<f32>,
    proj_bias: Option<Vec<f32>>,
    decision_head: Option<TrainedDecisionHeadWeights>,
}

impl SafetensorsVJepa2Encoder {
    /// Load V-JEPA 2 patch-embedding weights from a `.safetensors` checkpoint.
    pub fn from_safetensors(model_path: &Path, config: VJepa2Config) -> AgentResult<Self> {
        if config.image_size == 0
            || config.patch_size == 0
            || config.hidden_size == 0
            || config.tubelet_size == 0
        {
            return Err(AgentError::InvalidAction(
                "VJepa2Config dimensions must all be non-zero".into(),
            ));
        }
        if config.image_size % config.patch_size != 0 {
            return Err(AgentError::InvalidAction(format!(
                "VJepa2Config image_size ({}) must be divisible by patch_size ({})",
                config.image_size, config.patch_size
            )));
        }

        let sf = SafetensorsFile::open(model_path)?;
        let (w_shape, w_data) = sf.load_f32(VJEPA2_PATCH_WEIGHT_KEY)?;

        let p = config.patch_size;
        let t = config.tubelet_size;
        let h = config.hidden_size;
        let patch_input_dim = 3 * p * p;

        let proj_weight = collapse_patch_embedding_weight(&w_shape, &w_data, h, t, p)?;

        let proj_bias = if sf.contains(VJEPA2_PATCH_BIAS_KEY) {
            let (b_shape, b_data) = sf.load_f32(VJEPA2_PATCH_BIAS_KEY)?;
            if b_shape != [h] {
                return Err(AgentError::InvalidAction(format!(
                    "expected '{VJEPA2_PATCH_BIAS_KEY}' shape [{h}], got {b_shape:?}"
                )));
            }
            Some(b_data)
        } else {
            None
        };

        Ok(Self {
            config,
            grid_size: config.image_size / config.patch_size,
            patch_input_dim,
            proj_weight,
            proj_bias,
            decision_head: None,
        })
    }

    /// Attach trained `DecisionHead` projection weights (`head.query_proj` and `head.patch_proj`,
    /// or their `.weight` / optional `.bias` counterparts) from a `.safetensors` file.
    pub fn with_decision_head(mut self, path: &Path) -> AgentResult<Self> {
        let sf = SafetensorsFile::open(path)?;
        let patch_proj = load_linear_projection(&sf, "head.patch_proj")?;
        let query_proj = load_linear_projection(&sf, "head.query_proj")?;

        if patch_proj.in_dim != self.config.hidden_size {
            return Err(AgentError::InvalidAction(format!(
                "head.patch_proj input dim ({}) must match VJepa2Config hidden_size ({})",
                patch_proj.in_dim, self.config.hidden_size
            )));
        }
        if patch_proj.out_dim != query_proj.out_dim {
            return Err(AgentError::InvalidAction(format!(
                "head.patch_proj out_dim ({}) must match head.query_proj out_dim ({})",
                patch_proj.out_dim, query_proj.out_dim
            )));
        }

        self.decision_head = Some(TrainedDecisionHeadWeights {
            patch_proj,
            query_proj,
        });
        Ok(self)
    }

    /// Load both V-JEPA 2 patch-embedding weights (`encoder.embeddings.patch_embeddings.proj.*`)
    /// and trained `DecisionHead` weights (`head.{patch_proj,query_proj}.*`) from a single
    /// bundled `.safetensors` file.
    pub fn from_bundled_safetensors(path: &Path, config: VJepa2Config) -> AgentResult<Self> {
        Self::from_safetensors(path, config)?.with_decision_head(path)
    }

    /// Return `true` if trained `DecisionHead` projection weights are attached.
    pub fn has_decision_head(&self) -> bool {
        self.decision_head.is_some()
    }

    /// Return the encoder configuration.
    pub fn config(&self) -> VJepa2Config {
        self.config
    }

    /// Output embedding dimension produced by [`JepaEncoder::encode_frame`].
    pub fn output_dim(&self) -> usize {
        self.decision_head
            .as_ref()
            .map_or(self.config.hidden_size, |dh| dh.patch_proj.out_dim)
    }
}

fn collapse_patch_embedding_weight(
    shape: &[usize],
    data: &[f32],
    hidden_size: usize,
    tubelet_size: usize,
    patch_size: usize,
) -> AgentResult<Vec<f32>> {
    let spatial = patch_size * patch_size;
    let patch_input_dim = 3 * spatial;

    // 5D Conv3d weight: [hidden_size, 3, tubelet_size, patch_size, patch_size]
    if shape == [hidden_size, 3, tubelet_size, patch_size, patch_size] {
        let mut collapsed = vec![0.0f32; hidden_size * patch_input_dim];
        for o in 0..hidden_size {
            for c in 0..3 {
                let dst_base = o * patch_input_dim + c * spatial;
                for t in 0..tubelet_size {
                    let src_base = ((o * 3 + c) * tubelet_size + t) * spatial;
                    for s in 0..spatial {
                        collapsed[dst_base + s] += data[src_base + s];
                    }
                }
            }
        }
        return Ok(collapsed);
    }

    // 4D Conv2d weight: [hidden_size, 3, patch_size, patch_size]
    if shape == [hidden_size, 3, patch_size, patch_size] {
        return Ok(data.to_vec());
    }

    // 2D flattened weight: [hidden_size, 3 * tubelet_size * patch_size * patch_size]
    if shape == [hidden_size, 3 * tubelet_size * spatial] {
        let mut collapsed = vec![0.0f32; hidden_size * patch_input_dim];
        for o in 0..hidden_size {
            for c in 0..3 {
                let dst_base = o * patch_input_dim + c * spatial;
                for t in 0..tubelet_size {
                    let src_base = ((o * 3 + c) * tubelet_size + t) * spatial;
                    for s in 0..spatial {
                        collapsed[dst_base + s] += data[src_base + s];
                    }
                }
            }
        }
        return Ok(collapsed);
    }

    // 2D flattened 2D-patch weight: [hidden_size, 3 * patch_size * patch_size]
    if shape == [hidden_size, patch_input_dim] {
        return Ok(data.to_vec());
    }

    Err(AgentError::InvalidAction(format!(
        "unexpected '{VJEPA2_PATCH_WEIGHT_KEY}' shape {shape:?}; expected [{hidden_size}, 3, {tubelet_size}, {patch_size}, {patch_size}] or [{hidden_size}, 3, {patch_size}, {patch_size}]"
    )))
}

fn load_linear_projection(sf: &SafetensorsFile, base_name: &str) -> AgentResult<LinearProjection> {
    let weight_key_alt = format!("{base_name}.weight");
    let weight_key = if sf.contains(base_name) {
        base_name
    } else if sf.contains(&weight_key_alt) {
        weight_key_alt.as_str()
    } else {
        return Err(AgentError::InvalidAction(format!(
            "decision head tensor '{base_name}' (or '{weight_key_alt}') not found"
        )));
    };

    let (w_shape, weight) = sf.load_f32(weight_key)?;
    if w_shape.len() != 2 || w_shape[0] == 0 || w_shape[1] == 0 {
        return Err(AgentError::InvalidAction(format!(
            "decision head tensor '{weight_key}' must be non-empty 2D [out_dim, in_dim], got {w_shape:?}"
        )));
    }
    let out_dim = w_shape[0];
    let in_dim = w_shape[1];

    let bias_key = format!("{base_name}.bias");
    let bias = if sf.contains(&bias_key) {
        let (b_shape, b_data) = sf.load_f32(&bias_key)?;
        if b_shape != [out_dim] {
            return Err(AgentError::InvalidAction(format!(
                "decision head bias '{bias_key}' expected shape [{out_dim}], got {b_shape:?}"
            )));
        }
        Some(b_data)
    } else {
        None
    };

    Ok(LinearProjection {
        out_dim,
        in_dim,
        weight,
        bias,
    })
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = len / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..len {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Encode a target description into a deterministic L2-normalized `dim`-d query vector.
///
/// Matches `training/train_vjepa_head.py::encode_query_features` bit-for-bit:
/// signed 64-bit FNV-1a feature hashing over lowercase whitespace-normalized `w:<word>` tokens
/// and `c:<3-char>` character trigrams over `format!(" {text} ")`, followed by L2 normalization
/// when `norm > 1e-8`. Returns all-zeros when `target_desc` is empty/whitespace or `dim == 0`.
pub fn encode_query_features(target_desc: &str, dim: usize) -> Vec<f32> {
    let mut vec = vec![0.0f32; dim];
    if dim == 0 {
        return vec;
    }

    let lowered = target_desc.trim().to_lowercase();
    let words: Vec<&str> = lowered.split_whitespace().collect();
    if words.is_empty() {
        return vec;
    }

    let text = words.join(" ");
    let dim_u64 = dim as u64;
    let mut feat_buf = String::new();

    for word in &words {
        feat_buf.clear();
        feat_buf.push_str("w:");
        feat_buf.push_str(word);
        let digest = fnv1a_64(feat_buf.as_bytes());
        let bucket = (digest % dim_u64) as usize;
        let sign = if ((digest >> 63) & 1) == 0 {
            1.0f32
        } else {
            -1.0f32
        };
        vec[bucket] += sign;
    }

    let padded = format!(" {text} ");
    let chars: Vec<char> = padded.chars().collect();
    if chars.len() >= 3 {
        for win in chars.windows(3) {
            feat_buf.clear();
            feat_buf.push_str("c:");
            feat_buf.push(win[0]);
            feat_buf.push(win[1]);
            feat_buf.push(win[2]);
            let digest = fnv1a_64(feat_buf.as_bytes());
            let bucket = (digest % dim_u64) as usize;
            let sign = if ((digest >> 63) & 1) == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            vec[bucket] += sign;
        }
    }

    let norm = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in &mut vec {
            *x /= norm;
        }
    }
    vec
}

impl JepaEncoder for SafetensorsVJepa2Encoder {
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

        let img_size = self.config.image_size;
        let patch_size = self.config.patch_size;
        let hidden_size = self.config.hidden_size;
        let grid_size = self.grid_size;
        let spatial = patch_size * patch_size;
        let out_dim = self.output_dim();

        // Precompute source pixel coordinates for fast resize to `image_size x image_size`.
        let mut src_x = Vec::with_capacity(img_size);
        let mut src_y = Vec::with_capacity(img_size);
        for x in 0..img_size {
            src_x.push(((x * frame_w) / img_size).min(frame_w - 1) * 4);
        }
        for y in 0..img_size {
            src_y.push(((y * frame_h) / img_size).min(frame_h - 1) * frame_w * 4);
        }

        let patch_count = grid_size * grid_size;
        let mut embeddings = vec![0.0f32; patch_count * out_dim];
        let mut patch_buf = vec![0.0f32; self.patch_input_dim];
        let mut hidden_buf = if self.decision_head.is_some() {
            vec![0.0f32; hidden_size]
        } else {
            Vec::new()
        };

        let inv_255 = 1.0f32 / 255.0;

        for gy in 0..grid_size {
            let py_base = gy * patch_size;
            for gx in 0..grid_size {
                let px_base = gx * patch_size;

                // Extract normalized CHW patch `[3, patch_size, patch_size]` with ImageNet mean/std.
                for py in 0..patch_size {
                    let row_offset = src_y[py_base + py];
                    let dst_row = py * patch_size;
                    for px in 0..patch_size {
                        let idx = row_offset + src_x[px_base + px];
                        let r = (frame.rgba[idx] as f32 * inv_255 - IMAGENET_MEAN[0])
                            * IMAGENET_INV_STD[0];
                        let g = (frame.rgba[idx + 1] as f32 * inv_255 - IMAGENET_MEAN[1])
                            * IMAGENET_INV_STD[1];
                        let b = (frame.rgba[idx + 2] as f32 * inv_255 - IMAGENET_MEAN[2])
                            * IMAGENET_INV_STD[2];

                        let s = dst_row + px;
                        patch_buf[s] = r;
                        patch_buf[spatial + s] = g;
                        patch_buf[2 * spatial + s] = b;
                    }
                }

                let dst_slice = &mut embeddings
                    [(gy * grid_size + gx) * out_dim..(gy * grid_size + gx + 1) * out_dim];

                if let Some(dh) = &self.decision_head {
                    for (o, h_val) in hidden_buf.iter_mut().enumerate() {
                        let row = &self.proj_weight
                            [o * self.patch_input_dim..(o + 1) * self.patch_input_dim];
                        let bias = self.proj_bias.as_ref().map_or(0.0f32, |b| b[o]);
                        *h_val = bias + dot_f32(row, &patch_buf);
                    }
                    dh.patch_proj.project(&hidden_buf, dst_slice);
                } else {
                    for (o, out_val) in dst_slice.iter_mut().enumerate() {
                        let row = &self.proj_weight
                            [o * self.patch_input_dim..(o + 1) * self.patch_input_dim];
                        let bias = self.proj_bias.as_ref().map_or(0.0f32, |b| b[o]);
                        *out_val = bias + dot_f32(row, &patch_buf);
                    }
                }
            }
        }

        Ok(PatchGrid {
            grid_w: grid_size,
            grid_h: grid_size,
            dim: out_dim,
            embeddings,
        })
    }

    fn encode_query(&self, target_desc: &str, dim: usize) -> Vec<f32> {
        if dim == 0 {
            return Vec::new();
        }
        if let Some(dh) = &self.decision_head {
            let raw = encode_query_features(target_desc, dh.query_proj.in_dim);
            let mut projected = vec![0.0f32; dh.query_proj.out_dim];
            dh.query_proj.project(&raw, &mut projected);
            projected.resize(dim, 0.0);
            projected
        } else {
            encode_query_features(target_desc, dim)
        }
    }

    fn uses_soft_argmax(&self) -> bool {
        self.has_decision_head()
    }

    fn ground_fused(
        &self,
        frame: &CapturedFrame,
        target_desc: &str,
    ) -> Option<AgentResult<NormalizedCoord>> {
        let dh = self.decision_head.as_ref()?;
        Some(self.ground_fused_with_head(frame, target_desc, dh))
    }
}

impl SafetensorsVJepa2Encoder {
    /// Algebraically exact single-pass grounding for linear `patch_embeddings.proj` +
    /// `head.patch_proj` + `head.query_proj` + soft-argmax:
    ///
    /// Computes `u = W_p^T q_proj` and `w_eff = W_e^T u`, then scores each normalized patch
    /// with a single `dot(patch, w_eff)` — ~200x fewer FLOPs than materializing `[256, 1024]`.
    fn ground_fused_with_head(
        &self,
        frame: &CapturedFrame,
        target_desc: &str,
        dh: &TrainedDecisionHeadWeights,
    ) -> AgentResult<NormalizedCoord> {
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

        let img_size = self.config.image_size;
        let patch_size = self.config.patch_size;
        let hidden_size = self.config.hidden_size;
        let grid_size = self.grid_size;
        let spatial = patch_size * patch_size;
        let out_dim = dh.patch_proj.out_dim;

        // 1. Project query: q_proj = W_q * q + b_q  [out_dim]
        let raw_q = encode_query_features(target_desc, dh.query_proj.in_dim);
        let mut q_proj = vec![0.0f32; out_dim];
        dh.query_proj.project(&raw_q, &mut q_proj);

        // 2. Fold patch_proj^T: u = W_p^T * q_proj  [hidden_size]
        let mut u = vec![0.0f32; hidden_size];
        for (o, &q_val) in q_proj.iter().enumerate() {
            if q_val == 0.0 {
                continue;
            }
            let row = &dh.patch_proj.weight[o * hidden_size..(o + 1) * hidden_size];
            for (dst, &w) in u.iter_mut().zip(row.iter()) {
                *dst += q_val * w;
            }
        }

        // 3. Fold patch_embeddings.proj^T: w_eff = W_e^T * u  [patch_input_dim]
        let mut w_eff = vec![0.0f32; self.patch_input_dim];
        for (h, &u_val) in u.iter().enumerate() {
            if u_val == 0.0 {
                continue;
            }
            let row = &self.proj_weight[h * self.patch_input_dim..(h + 1) * self.patch_input_dim];
            for (dst, &w) in w_eff.iter_mut().zip(row.iter()) {
                *dst += u_val * w;
            }
        }

        // Constant bias dot term (identical across all patches, preserved for exact logit parity).
        let b_e_dot = self
            .proj_bias
            .as_ref()
            .map_or(0.0f32, |b| dot_f32(b, &u));
        let b_p_dot = dh
            .patch_proj
            .bias
            .as_ref()
            .map_or(0.0f32, |b| dot_f32(b, &q_proj));
        let bias_const = b_e_dot + b_p_dot;

        // 4. Precompute nearest-neighbor source pixel offsets matching `encode_frame`.
        let mut src_x = Vec::with_capacity(img_size);
        let mut src_y = Vec::with_capacity(img_size);
        for x in 0..img_size {
            src_x.push(((x * frame_w) / img_size).min(frame_w - 1) * 4);
        }
        for y in 0..img_size {
            src_y.push(((y * frame_h) / img_size).min(frame_h - 1) * frame_w * 4);
        }

        // 5. Score every patch in one pass and compute soft-argmax `(u, v)`.
        let patch_count = grid_size * grid_size;
        let inv_scale = 1.0f32 / (out_dim as f32).sqrt();
        let inv_255 = 1.0f32 / 255.0;
        let mut logits = Vec::with_capacity(patch_count);
        let mut max_logit = f32::NEG_INFINITY;

        let w_r = &w_eff[..spatial];
        let w_g = &w_eff[spatial..2 * spatial];
        let w_b = &w_eff[2 * spatial..3 * spatial];

        for gy in 0..grid_size {
            let py_base = gy * patch_size;
            for gx in 0..grid_size {
                let px_base = gx * patch_size;
                let mut dot = bias_const;
                for py in 0..patch_size {
                    let row_offset = src_y[py_base + py];
                    let dst_row = py * patch_size;
                    for px in 0..patch_size {
                        let idx = row_offset + src_x[px_base + px];
                        let r = (frame.rgba[idx] as f32 * inv_255 - IMAGENET_MEAN[0])
                            * IMAGENET_INV_STD[0];
                        let g = (frame.rgba[idx + 1] as f32 * inv_255 - IMAGENET_MEAN[1])
                            * IMAGENET_INV_STD[1];
                        let b = (frame.rgba[idx + 2] as f32 * inv_255 - IMAGENET_MEAN[2])
                            * IMAGENET_INV_STD[2];
                        let s = dst_row + px;
                        dot += r * w_r[s] + g * w_g[s] + b * w_b[s];
                    }
                }
                let logit = dot * inv_scale;
                if !logit.is_finite() {
                    return Err(AgentError::InvalidAction(
                        "JEPA decision head produced non-finite attention scores".into(),
                    ));
                }
                if logit > max_logit {
                    max_logit = logit;
                }
                logits.push(logit);
            }
        }

        let mut weight_sum = 0.0f64;
        let mut u_sum = 0.0f64;
        let mut v_sum = 0.0f64;
        let inv_grid = 1.0 / (grid_size as f64);

        for gy in 0..grid_size {
            let v_center = (gy as f64 + 0.5) * inv_grid;
            let row_base = gy * grid_size;
            for gx in 0..grid_size {
                let w = ((logits[row_base + gx] - max_logit) as f64).exp();
                let u_center = (gx as f64 + 0.5) * inv_grid;
                weight_sum += w;
                u_sum += w * u_center;
                v_sum += w * v_center;
            }
        }

        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            return Err(AgentError::InvalidAction(
                "JEPA decision head produced degenerate softmax weights".into(),
            ));
        }

        let max_norm = NORMALIZED_MAX as f64;
        let u_coord = ((u_sum / weight_sum) * max_norm)
            .round()
            .clamp(0.0, max_norm) as u16;
        let v_coord = ((v_sum / weight_sum) * max_norm)
            .round()
            .clamp(0.0, max_norm) as u16;
        Ok(NormalizedCoord::clamped(u_coord, v_coord))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os::RegionRect;
    use serde_json::{Map, Value, json};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "palito_dive_unit_{label}_{}_{nanos}.safetensors",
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

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_encode_query_features_matches_python_fnv1a_reference() {
        let dim = 256usize;
        let vec = encode_query_features("Click Red Close Button", dim);
        assert_eq!(vec.len(), dim);

        let norm = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "expected unit L2 norm (~1.0), got {norm}"
        );

        // Independently reproduce Python's exact feature list and FNV-1a hashing.
        let mut expected = vec![0.0f32; dim];
        let text = "click red close button";
        let mut features: Vec<String> = text.split(' ').map(|w| format!("w:{w}")).collect();
        let padded = format!(" {text} ");
        let chars: Vec<char> = padded.chars().collect();
        for win in chars.windows(3) {
            let tri: String = win.iter().collect();
            features.push(format!("c:{tri}"));
        }
        for feat in &features {
            let mut h: u64 = 0xcbf29ce484222325;
            for &b in feat.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            let bucket = (h % (dim as u64)) as usize;
            let sign = if ((h >> 63) & 1) == 0 { 1.0f32 } else { -1.0f32 };
            expected[bucket] += sign;
        }
        let exp_norm = expected.iter().map(|&x| x * x).sum::<f32>().sqrt();
        for x in &mut expected {
            *x /= exp_norm;
        }

        let max_abs_diff = vec
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff < 1e-6,
            "Rust encode_query_features diverged from Python reference: max_abs_diff={max_abs_diff}"
        );

        // Whitespace-only input must return all-zeros with no NaN.
        let empty_vec = encode_query_features("   ", dim);
        assert_eq!(empty_vec.len(), dim);
        assert!(empty_vec.iter().all(|&x| x == 0.0 && x.is_finite()));

        // Zero dim must return empty vec.
        assert!(encode_query_features("Click", 0).is_empty());
    }

    #[test]
    fn test_predict_coord_soft_argmax_subpatch_interpolation() {
        // 2x2 grid, dim=2:
        // Top-left (0,0) center=(250, 250) and top-right (1,0) center=(750, 250)
        // both carry equal high embeddings [20.0, 0.0]; bottom row carries [0.0, 0.0].
        let grid = PatchGrid {
            grid_w: 2,
            grid_h: 2,
            dim: 2,
            embeddings: vec![
                20.0, 0.0, // (0, 0)
                20.0, 0.0, // (1, 0)
                0.0, 0.0,  // (0, 1)
                0.0, 0.0,  // (1, 1)
            ],
        };
        let head = JepaDecisionHead::new();
        let coord = head
            .predict_coord_soft_argmax(&grid, &[1.0, 0.0])
            .expect("soft-argmax must succeed");

        assert_eq!(
            coord.u, 500,
            "expected smooth midpoint u=500 between (0,0) and (1,0), got {}",
            coord.u
        );
        assert_eq!(
            coord.v, 250,
            "expected v=250 on top row, got {}",
            coord.v
        );

        // All-zero query must produce uniform softmax -> center (500, 500), never NaN.
        let center = head
            .predict_coord_soft_argmax(&grid, &[0.0, 0.0])
            .expect("zero-query soft-argmax must succeed");
        assert_eq!(center.u, 500);
        assert_eq!(center.v, 500);
    }

    #[test]
    fn test_bundled_safetensors_roundtrip_and_grounder_uses_soft_argmax() {
        // 2x2 patch grid (image_size=8, patch_size=4), hidden_size=4, head_dim=4, query_dim=4.
        let cfg = VJepa2Config {
            image_size: 8,
            patch_size: 4,
            hidden_size: 4,
            tubelet_size: 2,
        };
        let spatial = cfg.patch_size * cfg.patch_size;
        let patch_in_dim = 3 * spatial;

        // Collapsed 2D patch weight [hidden_size, 3 * patch_size * patch_size]:
        // hidden[0] responds positively to mean brightness.
        let mut enc_weight = vec![0.0f32; cfg.hidden_size * patch_in_dim];
        for i in 0..patch_in_dim {
            enc_weight[i] = 1.0 / (patch_in_dim as f32);
        }
        let enc_bias = vec![0.0f32; cfg.hidden_size];

        // head.patch_proj [4, 4]: amplifies hidden[0] by 10.0 so softmax is sharp.
        let mut patch_proj_w = vec![0.0f32; 4 * 4];
        patch_proj_w[0] = 10.0;
        let patch_proj_b = vec![0.0f32; 4];

        // head.query_proj [4, 4] + bias: maps any query to [1.0, 0, 0, 0].
        let query_proj_w = vec![0.0f32; 4 * 4];
        let query_proj_b = vec![1.0f32, 0.0, 0.0, 0.0];

        let bundled_path = unique_temp_path("bundled");
        write_safetensors(
            &bundled_path,
            &[
                (
                    "encoder.embeddings.patch_embeddings.proj.weight",
                    "F32",
                    vec![cfg.hidden_size, patch_in_dim],
                    f32_to_le_bytes(&enc_weight),
                ),
                (
                    "encoder.embeddings.patch_embeddings.proj.bias",
                    "F32",
                    vec![cfg.hidden_size],
                    f32_to_le_bytes(&enc_bias),
                ),
                (
                    "head.patch_proj.weight",
                    "F32",
                    vec![4, cfg.hidden_size],
                    f32_to_le_bytes(&patch_proj_w),
                ),
                (
                    "head.patch_proj.bias",
                    "F32",
                    vec![4],
                    f32_to_le_bytes(&patch_proj_b),
                ),
                (
                    "head.query_proj.weight",
                    "F32",
                    vec![4, 4],
                    f32_to_le_bytes(&query_proj_w),
                ),
                (
                    "head.query_proj.bias",
                    "F32",
                    vec![4],
                    f32_to_le_bytes(&query_proj_b),
                ),
            ],
        );

        let encoder = SafetensorsVJepa2Encoder::from_bundled_safetensors(&bundled_path, cfg)
            .expect("from_bundled_safetensors must succeed");
        assert!(encoder.has_decision_head());
        assert!(encoder.uses_soft_argmax());

        // 8x8 frame: entire top half (both top-left and top-right patches) is bright white,
        // bottom half is dark. Soft-argmax must interpolate horizontally to u=500, v=250.
        let mut rgba = vec![0u8; 8 * 8 * 4];
        for y in 0..8usize {
            let val = if y < 4 { 255u8 } else { 0u8 };
            for x in 0..8usize {
                let idx = (y * 8 + x) * 4;
                rgba[idx] = val;
                rgba[idx + 1] = val;
                rgba[idx + 2] = val;
                rgba[idx + 3] = 255;
            }
        }
        let frame = CapturedFrame {
            width: 8,
            height: 8,
            rgba,
            region: RegionRect {
                x: 0.0,
                y: 0.0,
                width: 8.0,
                height: 8.0,
                scale: 1.0,
            },
            sequence: 1,
        };

        let grounder = JepaDecisionGrounder::new(encoder);
        let plan = PlanStep {
            thought: "Click top bar".into(),
            target_desc: "Top bright bar".into(),
            action: "click".into(),
            text: None,
        };
        let cancel = CancelFlag::new();
        let c1 = grounder
            .ground(&plan, &frame, &cancel)
            .expect("bundled grounder must succeed");
        let c2 = grounder
            .ground(&plan, &frame, &cancel)
            .expect("bundled grounder must be deterministic");
        assert_eq!(c1, c2);
        assert_eq!(
            c1.u, 500,
            "expected soft-argmax midpoint u=500 across bright top row, got {}",
            c1.u
        );
        assert_eq!(
            c1.v, 250,
            "expected soft-argmax v=250 on bright top row, got {}",
            c1.v
        );

        let _ = fs::remove_file(&bundled_path);
    }
}
