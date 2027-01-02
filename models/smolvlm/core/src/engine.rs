//! Pure-Rust `#![forbid(unsafe_code)]` edge Vision-Language VQA engine for
//! `HuggingFaceTB/SmolVLM-256M-Instruct` (`Idefics3ForConditionalGeneration`, Apache-2.0):
//! - Vision tower: 12-layer SigLIP ViT (`512×512`, `patch=16`, `768d`, `12` heads, `3072` GELU-tanh MLP)
//! - Connector: `4×4` Pixel-Shuffle (`[32, 32, 768] -> [8, 8, 12288]`, 64 visual tokens)
//!   + `modality_projection.proj` (`12288 -> 576`)
//! - Text LLM: 30-layer Llama-GQA (`576d`, `9Q`/`3KV` heads, `head_dim=64`, `1536` SwiGLU,
//!   Half-Split RoPE `theta=100K`, RMSNorm, persistent KV-cache, untied `lm_head`, 49280 ByteBPE)
//!
//! Built directly on `tensa-zoo-rt` / `tensa-cpu-kernels` (`Q4Linear` 4-row packed SDOT,
//! `vision_io`, `linear_batch`, `layer_norm_inplace`, `gelu_tanh_inplace`, `rms_norm_inplace`,
//! `rope_apply_cos_sin_half_split_f32`, `sdpa_mha_strided_f32`, `sdpa_mha_kv_cache_f32`,
//! `swiglu_inplace_f32`, `sample_top_k_top_p`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::attn::{
    MhaSdpaParams, rope_apply_cos_sin_half_split_f32, sdpa_mha_kv_cache_f32, sdpa_mha_strided_f32,
};
use tensa_zoo_rt::math::{powf_fast, sin_cos_fast};
use tensa_zoo_rt::nn::{
    Q4Linear, SampleParams, SplitMix64, prepare_q4_batch_activations_i8, sample_logits,
};
use tensa_zoo_rt::norm::{rms_norm_inplace, rms_norm_into};
use tensa_zoo_rt::quant::{QuantizedActivationsI8, prepare_q4_activations_i8};
use tensa_zoo_rt::simd::{
    add_slice_f32, gelu_tanh_inplace, layer_norm_inplace, linear_batch, sample_top_k_top_p,
    swiglu_inplace_f32,
};
use tensa_zoo_rt::tokenizer::ByteBpeTokenizer;
use tensa_zoo_rt::vision_io::{RgbaNorm, rgba_to_chw_bilinear_norm};

const MAGIC: &[u8; 4] = b"SVLM";
const FORMAT_VERSION: u16 = 1;
const PRECISION_Q4_GROUP64: u16 = 3;
const Q4_GROUP_SIZE: usize = 64;
const BASE_VOCAB_LIMIT: u32 = 49_152;

#[derive(Debug, Clone)]
struct SiglipLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q_w: Q4Linear,
    q_b: Vec<f32>,
    k_w: Q4Linear,
    k_b: Vec<f32>,
    v_w: Q4Linear,
    v_b: Vec<f32>,
    o_w: Q4Linear,
    o_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1_w: Q4Linear,
    fc1_b: Vec<f32>,
    fc2_w: Q4Linear,
    fc2_b: Vec<f32>,
}

impl SiglipLayer {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Self, &'static str> {
        let ln1_w = r.vec_f32(hidden)?;
        let ln1_b = r.vec_f32(hidden)?;
        let q_w = Q4Linear::from_reader(r, hidden, hidden, Q4_GROUP_SIZE, true)?;
        let q_b = r.vec_f32(hidden)?;
        let k_w = Q4Linear::from_reader(r, hidden, hidden, Q4_GROUP_SIZE, true)?;
        let k_b = r.vec_f32(hidden)?;
        let v_w = Q4Linear::from_reader(r, hidden, hidden, Q4_GROUP_SIZE, true)?;
        let v_b = r.vec_f32(hidden)?;
        let o_w = Q4Linear::from_reader(r, hidden, hidden, Q4_GROUP_SIZE, true)?;
        let o_b = r.vec_f32(hidden)?;
        let ln2_w = r.vec_f32(hidden)?;
        let ln2_b = r.vec_f32(hidden)?;
        let fc1_w = Q4Linear::from_reader(r, intermediate, hidden, Q4_GROUP_SIZE, true)?;
        let fc1_b = r.vec_f32(intermediate)?;
        let fc2_w = Q4Linear::from_reader(r, hidden, intermediate, Q4_GROUP_SIZE, true)?;
        let fc2_b = r.vec_f32(hidden)?;
        Ok(Self {
            ln1_w,
            ln1_b,
            q_w,
            q_b,
            k_w,
            k_b,
            v_w,
            v_b,
            o_w,
            o_b,
            ln2_w,
            ln2_b,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
        })
    }
}

#[derive(Debug, Clone)]
struct LlamaLayer {
    in_norm_w: Vec<f32>,
    q_w: Q4Linear,
    k_w: Q4Linear,
    v_w: Q4Linear,
    o_w: Q4Linear,
    post_norm_w: Vec<f32>,
    gate_w: Q4Linear,
    up_w: Q4Linear,
    down_w: Q4Linear,
}

#[derive(Debug, Clone)]
struct DecodeScratch {
    h: Vec<f32>,
    x_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    xq: QuantizedActivationsI8,
    xq_mid: QuantizedActivationsI8,
}

impl DecodeScratch {
    fn new(hidden: usize, kv_dim: usize, intermediate: usize, vocab_size: usize) -> Self {
        Self {
            h: vec![0.0; hidden],
            x_norm: vec![0.0; hidden],
            q: vec![0.0; hidden],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            ctx: vec![0.0; hidden],
            proj: vec![0.0; hidden],
            gate: vec![0.0; intermediate],
            up: vec![0.0; intermediate],
            logits: vec![0.0; vocab_size],
            scores: Vec::with_capacity(256),
            xq: QuantizedActivationsI8::default(),
            xq_mid: QuantizedActivationsI8::default(),
        }
    }
}

/// Pure-Rust `HuggingFaceTB/SmolVLM-256M-Instruct` multimodal VQA engine
/// (12-layer SigLIP-512 ViT + 4×4 Pixel-Shuffle connector + 30-layer Llama-GQA LLM).
#[derive(Debug, Clone)]
pub struct SmolVlmEngine {
    // Vision hyperparameters
    image_size: usize,
    patch_size: usize,
    vision_hidden: usize,
    vision_heads: usize,
    vision_intermediate: usize,
    scale_factor: usize,
    vision_ln_eps: f32,
    visual_tokens: usize,
    // Text LLM hyperparameters
    vocab_size: usize,
    max_pos: usize,
    text_hidden: usize,
    text_heads: usize,
    text_kv_heads: usize,
    text_head_dim: usize,
    text_kv_dim: usize,
    text_intermediate: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    eot_token_id: u32,
    im_end_token_id: u32,
    image_token_id: u32,
    fake_image_token_id: u32,
    global_img_token_id: u32,
    rms_norm_eps: f32,
    text_attn_scale: f32,
    inv_freqs: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    rope_len: usize,
    // Tokenizer
    tokenizer: ByteBpeTokenizer,
    // Vision weights
    vision_patch_w: Vec<f32>,
    vision_patch_b: Vec<f32>,
    vision_pos_emb: Vec<f32>,
    vision_layers: Vec<SiglipLayer>,
    vision_post_ln_w: Vec<f32>,
    vision_post_ln_b: Vec<f32>,
    // Modality projection connector
    modality_proj: Q4Linear,
    // Text LLM weights
    embed_tokens: Q4Linear,
    text_layers: Vec<LlamaLayer>,
    final_norm_w: Vec<f32>,
    lm_head: Q4Linear,
    // Persistent KV-cache & autoregressive state
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    kv_len: usize,
    pending_token: Option<u32>,
    scratch: DecodeScratch,
}

impl SmolVlmEngine {
    /// Parses an `SVLM` v1 `.svlm` compact binary checkpoint (embedded ByteBPE + Q4Group64
    /// SigLIP vision tower, pixel-shuffle connector, and 30-layer Llama-GQA decoder).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinaryReader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("svlm: invalid magic header");
        }
        if r.u16()? != FORMAT_VERSION {
            return Err("svlm: unsupported format version");
        }
        if r.u16()? != PRECISION_Q4_GROUP64 {
            return Err("svlm: unsupported weight precision");
        }

        let image_size = usize::from(r.u16()?);
        let patch_size = usize::from(r.u16()?);
        let vision_hidden = usize::from(r.u16()?);
        let vision_num_layers = usize::from(r.u16()?);
        let vision_heads = usize::from(r.u16()?);
        let vision_intermediate = usize::from(r.u16()?);
        let scale_factor = usize::from(r.u16()?);
        let vision_ln_eps = r.f32()?;

        let vocab_size = r.u32()? as usize;
        let max_pos = usize::from(r.u16()?);
        let text_hidden = usize::from(r.u16()?);
        let text_num_layers = usize::from(r.u16()?);
        let text_heads = usize::from(r.u16()?);
        let text_kv_heads = usize::from(r.u16()?);
        let text_intermediate = usize::from(r.u16()?);
        let bos_token_id = r.u32()?;
        let eos_token_id = r.u32()?;
        let eot_token_id = r.u32()?;
        let im_end_token_id = r.u32()?;
        let image_token_id = r.u32()?;
        let fake_image_token_id = r.u32()?;
        let global_img_token_id = r.u32()?;
        let rope_theta = r.f32()?;
        let rms_norm_eps = r.f32()?;

        if image_size == 0
            || patch_size == 0
            || !image_size.is_multiple_of(patch_size)
            || vision_hidden == 0
            || vision_num_layers == 0
            || vision_heads == 0
            || vision_intermediate == 0
            || !vision_hidden.is_multiple_of(vision_heads)
            || scale_factor == 0
        {
            return Err("svlm: invalid vision hyperparameters");
        }
        let grid = image_size / patch_size;
        if !grid.is_multiple_of(scale_factor) {
            return Err("svlm: vision patch grid not divisible by scale_factor");
        }
        let num_patches = grid.checked_mul(grid).ok_or("svlm: patch count overflow")?;
        let out_grid = grid / scale_factor;
        let visual_tokens = out_grid
            .checked_mul(out_grid)
            .ok_or("svlm: visual token count overflow")?;
        let proj_in_dim = vision_hidden
            .checked_mul(scale_factor)
            .and_then(|v| v.checked_mul(scale_factor))
            .ok_or("svlm: connector dim overflow")?;

        if vocab_size == 0
            || max_pos == 0
            || text_hidden == 0
            || text_num_layers == 0
            || text_heads == 0
            || text_kv_heads == 0
            || text_intermediate == 0
            || !text_hidden.is_multiple_of(text_heads)
            || !text_heads.is_multiple_of(text_kv_heads)
        {
            return Err("svlm: invalid text hyperparameters");
        }
        let text_head_dim = text_hidden / text_heads;
        if !text_head_dim.is_multiple_of(2) {
            return Err("svlm: text head_dim must be even");
        }
        let text_kv_dim = text_kv_heads * text_head_dim;
        let text_attn_scale = 1.0 / (text_head_dim as f32).sqrt();

        // 1. Embedded tokenizer
        let tokenizer = ByteBpeTokenizer::from_reader(&mut r)?;

        // 2. SigLIP vision encoder
        let patch_in_dim = 3usize
            .checked_mul(patch_size)
            .and_then(|v| v.checked_mul(patch_size))
            .ok_or("svlm: patch dim overflow")?;
        let patch_elems = vision_hidden
            .checked_mul(patch_in_dim)
            .ok_or("svlm: patch weight overflow")?;
        let vision_patch_w = r.vec_f16_as_f32(patch_elems)?;
        let vision_patch_b = r.vec_f32(vision_hidden)?;
        let vision_pos_emb = r.vec_f16_as_f32(
            num_patches
                .checked_mul(vision_hidden)
                .ok_or("svlm: vision pos overflow")?,
        )?;

        let mut vision_layers = Vec::with_capacity(vision_num_layers);
        for _ in 0..vision_num_layers {
            vision_layers.push(SiglipLayer::from_reader(
                &mut r,
                vision_hidden,
                vision_intermediate,
            )?);
        }
        let vision_post_ln_w = r.vec_f32(vision_hidden)?;
        let vision_post_ln_b = r.vec_f32(vision_hidden)?;

        // 3. Modality projection connector
        let modality_proj =
            Q4Linear::from_reader(&mut r, text_hidden, proj_in_dim, Q4_GROUP_SIZE, true)?;

        // 4. Text LLM (untied embed_tokens & lm_head)
        let embed_tokens =
            Q4Linear::from_reader(&mut r, vocab_size, text_hidden, Q4_GROUP_SIZE, true)?;
        let mut text_layers = Vec::with_capacity(text_num_layers);
        for _ in 0..text_num_layers {
            let in_norm_w = r.vec_f32(text_hidden)?;
            let q_w = Q4Linear::from_reader(&mut r, text_hidden, text_hidden, Q4_GROUP_SIZE, true)?;
            let k_w = Q4Linear::from_reader(&mut r, text_kv_dim, text_hidden, Q4_GROUP_SIZE, true)?;
            let v_w = Q4Linear::from_reader(&mut r, text_kv_dim, text_hidden, Q4_GROUP_SIZE, true)?;
            let o_w = Q4Linear::from_reader(&mut r, text_hidden, text_hidden, Q4_GROUP_SIZE, true)?;
            let post_norm_w = r.vec_f32(text_hidden)?;
            let gate_w =
                Q4Linear::from_reader(&mut r, text_intermediate, text_hidden, Q4_GROUP_SIZE, true)?;
            let up_w =
                Q4Linear::from_reader(&mut r, text_intermediate, text_hidden, Q4_GROUP_SIZE, true)?;
            let down_w =
                Q4Linear::from_reader(&mut r, text_hidden, text_intermediate, Q4_GROUP_SIZE, true)?;
            text_layers.push(LlamaLayer {
                in_norm_w,
                q_w,
                k_w,
                v_w,
                o_w,
                post_norm_w,
                gate_w,
                up_w,
                down_w,
            });
        }
        let final_norm_w = r.vec_f32(text_hidden)?;
        let lm_head = Q4Linear::from_reader(&mut r, vocab_size, text_hidden, Q4_GROUP_SIZE, true)?;

        let half = text_head_dim / 2;
        let inv_dim = 1.0 / (text_head_dim as f32);
        let inv_freqs: Vec<f32> = (0..half)
            .map(|i| 1.0 / powf_fast(rope_theta, (2 * i) as f32 * inv_dim))
            .collect();

        let init_cap = 256usize.min(max_pos) * text_kv_dim;
        let kv_k = (0..text_num_layers)
            .map(|_| Vec::with_capacity(init_cap))
            .collect();
        let kv_v = (0..text_num_layers)
            .map(|_| Vec::with_capacity(init_cap))
            .collect();
        let scratch = DecodeScratch::new(text_hidden, text_kv_dim, text_intermediate, vocab_size);

        let mut engine = Self {
            image_size,
            patch_size,
            vision_hidden,
            vision_heads,
            vision_intermediate,
            scale_factor,
            vision_ln_eps,
            visual_tokens,
            vocab_size,
            max_pos,
            text_hidden,
            text_heads,
            text_kv_heads,
            text_head_dim,
            text_kv_dim,
            text_intermediate,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            im_end_token_id,
            image_token_id,
            fake_image_token_id,
            global_img_token_id,
            rms_norm_eps,
            text_attn_scale,
            inv_freqs,
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            rope_len: 0,
            tokenizer,
            vision_patch_w,
            vision_patch_b,
            vision_pos_emb,
            vision_layers,
            vision_post_ln_w,
            vision_post_ln_b,
            modality_proj,
            embed_tokens,
            text_layers,
            final_norm_w,
            lm_head,
            kv_k,
            kv_v,
            kv_len: 0,
            pending_token: None,
            scratch,
        };
        engine.ensure_rope_table(512.min(max_pos));
        Ok(engine)
    }

    fn ensure_rope_table(&mut self, needed_len: usize) {
        let target = needed_len.min(self.max_pos);
        if target <= self.rope_len {
            return;
        }
        let half = self.text_head_dim / 2;
        self.rope_cos.reserve((target - self.rope_len) * half);
        self.rope_sin.reserve((target - self.rope_len) * half);
        for pos in self.rope_len..target {
            let pos_f = pos as f32;
            for &freq in &self.inv_freqs {
                let (s, c) = sin_cos_fast(pos_f * freq);
                self.rope_cos.push(c);
                self.rope_sin.push(s);
            }
        }
        self.rope_len = target;
    }

    /// Vocabulary size (`49280`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Maximum text context length (`8192`).
    #[must_use]
    pub const fn max_position_embeddings(&self) -> usize {
        self.max_pos
    }

    /// Square vision input resolution (`512`).
    #[must_use]
    pub const fn image_size(&self) -> usize {
        self.image_size
    }

    /// Number of projected visual tokens per global image (`64`).
    #[must_use]
    pub const fn visual_token_count(&self) -> usize {
        self.visual_tokens
    }

    /// Text hidden dimensionality (`576`).
    #[must_use]
    pub const fn text_hidden(&self) -> usize {
        self.text_hidden
    }

    /// `<|im_start|>` BOS token ID (`1`).
    #[must_use]
    pub const fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    /// `<end_of_utterance>` primary EOS token ID (`49279`).
    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// `<image>` visual placeholder token ID (`49190`).
    #[must_use]
    pub const fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    /// Current number of cached tokens in the text KV-cache.
    #[must_use]
    pub const fn cached_len(&self) -> usize {
        self.kv_len
    }

    /// Returns `true` if `token_id` is a generation stop token
    /// (`<end_of_utterance>`, `<|im_end|>`, or `<|endoftext|>`).
    #[must_use]
    pub const fn is_stop_token(&self, token_id: u32) -> bool {
        token_id == self.eos_token_id
            || token_id == self.im_end_token_id
            || token_id == self.eot_token_id
    }

    /// Clears the KV-cache and pending token to start a fresh VQA session.
    pub fn reset(&mut self) {
        for k in &mut self.kv_k {
            k.clear();
        }
        for v in &mut self.kv_v {
            v.clear();
        }
        self.kv_len = 0;
        self.pending_token = None;
    }

    /// Encodes an RGBA8 image (`width × height × 4` bytes) into projected visual embeddings
    /// (`[visual_token_count, text_hidden]` = `[64, 576]` flattened `f32` values).
    ///
    /// Runs bilinear resize to `512×512` + symmetric `[-1, 1]` normalization (`mean=0.5, std=0.5`),
    /// patch embedding (`16×16` + bias) + learned position embeddings, 12 bidirectional SigLIP
    /// encoder layers (`LayerNorm(1e-6)` + `GELU-tanh` + Q4 SDOT), `post_layernorm`, `4×4`
    /// pixel-shuffle (`[32, 32, 768] -> [8, 8, 12288]`), and `modality_projection.proj` (`12288 -> 576`).
    pub fn encode_image_rgba(
        &self,
        rgba: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, &'static str> {
        if width == 0 || height == 0 {
            return Err("svlm: image dimensions must be positive");
        }
        let expected_bytes = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(4))
            .ok_or("svlm: image byte length overflow")?;
        if rgba.len() < expected_bytes {
            return Err("svlm: rgba buffer shorter than width * height * 4");
        }

        let target = self.image_size;
        let ps = self.patch_size;
        let grid = target / ps;
        let num_patches = grid * grid;
        let d = self.vision_hidden;
        let inter = self.vision_intermediate;
        let heads = self.vision_heads;
        let head_dim = d / heads;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        // 1. Fused bilinear resize -> [3, 512, 512] normalized to [-1, 1]
        let mut chw = vec![0.0f32; 3 * target * target];
        rgba_to_chw_bilinear_norm(
            rgba,
            width,
            height,
            target,
            target,
            &RgbaNorm::MINUS1_1,
            true,
            &mut chw,
        );

        // 2. Non-overlapping 16x16 patch extraction into [num_patches, 3*ps*ps] + linear_batch
        let patch_in_dim = 3 * ps * ps;
        let hw = target * target;
        let mut patches = vec![0.0f32; num_patches * patch_in_dim];
        for py in 0..grid {
            let y0 = py * ps;
            for px in 0..grid {
                let x0 = px * ps;
                let dst_patch = &mut patches[(py * grid + px) * patch_in_dim..][..patch_in_dim];
                for c in 0..3 {
                    let plane = &chw[c * hw..(c + 1) * hw];
                    let c_off = c * ps * ps;
                    for ky in 0..ps {
                        let src_row = &plane[(y0 + ky) * target + x0..][..ps];
                        dst_patch[c_off + ky * ps..][..ps].copy_from_slice(src_row);
                    }
                }
            }
        }
        drop(chw);

        let mut tokens = vec![0.0f32; num_patches * d];
        linear_batch(
            &patches,
            patch_in_dim,
            num_patches,
            patch_in_dim,
            &self.vision_patch_w,
            d,
            &self.vision_patch_b,
            &mut tokens,
            false,
        );
        drop(patches);
        add_slice_f32(&mut tokens, &self.vision_pos_emb);

        // 3. 12 bidirectional SigLIP Vision Transformer layers
        let mut norm_buf = vec![0.0f32; num_patches * d];
        let mut q = vec![0.0f32; num_patches * d];
        let mut k = vec![0.0f32; num_patches * d];
        let mut v = vec![0.0f32; num_patches * d];
        let mut ctx = vec![0.0f32; num_patches * d];
        let mut proj = vec![0.0f32; num_patches * d];
        let mut mid = vec![0.0f32; num_patches * inter];
        let mut scores = vec![0.0f32; num_patches];
        let mut xq_buf = QuantizedActivationsI8::default();
        let mut scratch = Vec::new();

        for layer in &self.vision_layers {
            // Pre-LayerNorm 1 + Bidirectional Self-Attention
            norm_buf.copy_from_slice(&tokens);
            for t in 0..num_patches {
                layer_norm_inplace(
                    &mut norm_buf[t * d..(t + 1) * d],
                    &layer.ln1_w,
                    &layer.ln1_b,
                    self.vision_ln_eps,
                );
            }

            prepare_q4_batch_activations_i8(
                &norm_buf,
                d,
                num_patches,
                d,
                Q4_GROUP_SIZE,
                &mut xq_buf,
            );
            layer.q_w.linear_batch_prequant(
                &norm_buf,
                &xq_buf,
                Some(&layer.q_b),
                &mut q,
                &mut scratch,
            );
            layer.k_w.linear_batch_prequant(
                &norm_buf,
                &xq_buf,
                Some(&layer.k_b),
                &mut k,
                &mut scratch,
            );
            layer.v_w.linear_batch_prequant(
                &norm_buf,
                &xq_buf,
                Some(&layer.v_b),
                &mut v,
                &mut scratch,
            );

            sdpa_mha_strided_f32(
                &q,
                &k,
                &v,
                None,
                MhaSdpaParams {
                    q_len: num_patches,
                    kv_len: num_patches,
                    num_heads: heads,
                    num_kv_heads: heads,
                    head_dim,
                    scale: attn_scale,
                    causal: false,
                    query_pos_offset: 0,
                },
                &mut ctx,
                &mut scores,
            );

            layer.o_w.linear_batch_with_xq(
                &ctx,
                num_patches,
                Some(&layer.o_b),
                &mut proj,
                &mut xq_buf,
                &mut scratch,
            );
            add_slice_f32(&mut tokens, &proj);

            // Pre-LayerNorm 2 + GELU-tanh MLP
            norm_buf.copy_from_slice(&tokens);
            for t in 0..num_patches {
                layer_norm_inplace(
                    &mut norm_buf[t * d..(t + 1) * d],
                    &layer.ln2_w,
                    &layer.ln2_b,
                    self.vision_ln_eps,
                );
            }

            layer.fc1_w.linear_batch_with_xq(
                &norm_buf,
                num_patches,
                Some(&layer.fc1_b),
                &mut mid,
                &mut xq_buf,
                &mut scratch,
            );
            gelu_tanh_inplace(&mut mid);
            layer.fc2_w.linear_batch_with_xq(
                &mid,
                num_patches,
                Some(&layer.fc2_b),
                &mut proj,
                &mut xq_buf,
                &mut scratch,
            );
            add_slice_f32(&mut tokens, &proj);
        }

        // 4. SigLIP post_layernorm over all 1024 patch tokens
        for t in 0..num_patches {
            layer_norm_inplace(
                &mut tokens[t * d..(t + 1) * d],
                &self.vision_post_ln_w,
                &self.vision_post_ln_b,
                self.vision_ln_eps,
            );
        }

        // 5. Idefics3 4x4 Pixel-Shuffle: [grid, grid, d] -> [out_grid * out_grid, sf * sf * d]
        // Matches HuggingFace Idefics3Connector.pixel_shuffle:
        //   out[h_out * out_grid + w_out, (s_h * sf + s_w) * d ..] =
        //     tokens[(h_out * sf + s_h) * grid + (w_out * sf + s_w), ..]
        let sf = self.scale_factor;
        let out_grid = grid / sf;
        let proj_in_dim = sf * sf * d;
        let mut shuffled = vec![0.0f32; self.visual_tokens * proj_in_dim];
        for h_out in 0..out_grid {
            for w_out in 0..out_grid {
                let dst_tok = (h_out * out_grid + w_out) * proj_in_dim;
                for s_h in 0..sf {
                    let src_h = h_out * sf + s_h;
                    for s_w in 0..sf {
                        let src_w = w_out * sf + s_w;
                        let src_off = (src_h * grid + src_w) * d;
                        let dst_off = dst_tok + (s_h * sf + s_w) * d;
                        shuffled[dst_off..dst_off + d]
                            .copy_from_slice(&tokens[src_off..src_off + d]);
                    }
                }
            }
        }

        // 6. Modality projection: [64, 12288] -> [64, 576] (bias = None)
        let mut visual_embeds = vec![0.0f32; self.visual_tokens * self.text_hidden];
        self.modality_proj.linear_batch_with_xq(
            &shuffled,
            self.visual_tokens,
            None,
            &mut visual_embeds,
            &mut xq_buf,
            &mut scratch,
        );
        Ok(visual_embeds)
    }

    /// Splits ASCII digits individually (matching SmolLM2/SmolVLM `Digits { individual_digits: true }`
    /// before `ByteLevel` BPE) and appends token IDs into `out`.
    fn encode_regular_into(&self, text: &str, out: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() && out.len() < self.max_pos {
            if bytes[i].is_ascii_digit() {
                if i > start {
                    let rem = self.max_pos - out.len();
                    out.extend_from_slice(&self.tokenizer.encode(&text[start..i], rem));
                }
                if out.len() < self.max_pos {
                    let digit_str = &text[i..i + 1];
                    if let Some(id) = self.tokenizer.token_id(digit_str) {
                        out.push(id);
                    }
                }
                i += 1;
                start = i;
            } else {
                i += 1;
            }
        }
        if start < bytes.len() && out.len() < self.max_pos {
            let rem = self.max_pos - out.len();
            out.extend_from_slice(&self.tokenizer.encode(&text[start..], rem));
        }
    }

    /// Builds exact SmolVLM single-global-image prompt token IDs:
    /// `<|im_start|>User:<fake_token_around_image><global-img><image>×64<fake_token_around_image>{question}<end_of_utterance>\nAssistant:`
    #[must_use]
    pub fn build_image_prompt_ids(&self, question: &str) -> Vec<u32> {
        let q = question.trim();
        let mut ids = Vec::with_capacity(self.visual_tokens + q.len() + 24);
        ids.push(self.bos_token_id);
        self.encode_regular_into("User:", &mut ids);
        ids.push(self.fake_image_token_id);
        ids.push(self.global_img_token_id);
        ids.resize(ids.len() + self.visual_tokens, self.image_token_id);
        ids.push(self.fake_image_token_id);
        self.encode_regular_into(q, &mut ids);
        ids.push(self.eos_token_id);
        self.encode_regular_into("\nAssistant:", &mut ids);
        ids
    }

    /// Resets KV-cache, encodes `rgba` through the SigLIP vision tower + connector, and
    /// batch-prefills the multimodal prompt into the 30-layer Llama-GQA KV-cache.
    ///
    /// Call [`Self::generate_next_token`] in a loop to stream the answer token-by-token.
    pub fn prefill_with_image(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        question: &str,
    ) -> Result<Vec<u32>, &'static str> {
        let visual_tokens = self.encode_image_rgba(rgba, width, height)?;
        self.prefill_with_visual_tokens(&visual_tokens, question)
    }

    /// Resets KV-cache and batch-prefills a VQA prompt using pre-computed visual embeddings
    /// (`[visual_token_count * text_hidden]`, returned by [`Self::encode_image_rgba`]).
    ///
    /// Reusing cached visual embeddings lets callers ask multiple independent questions about
    /// the same image without re-running the 12-layer SigLIP vision encoder.
    pub fn prefill_with_visual_tokens(
        &mut self,
        visual_tokens: &[f32],
        question: &str,
    ) -> Result<Vec<u32>, &'static str> {
        let expected_len = self.visual_tokens * self.text_hidden;
        if visual_tokens.len() != expected_len {
            return Err("svlm: visual_tokens length mismatch");
        }
        self.reset();
        let ids = self.build_image_prompt_ids(question);
        if ids.len() > 1 {
            self.prefill_append_ids_with_vision(&ids[..ids.len() - 1], Some(visual_tokens));
        }
        self.pending_token = ids.last().copied();
        Ok(ids)
    }

    /// Appends a follow-up text question onto an active KV-cache VQA conversation
    /// (`<end_of_utterance>\nUser: {question}<end_of_utterance>\nAssistant:`).
    pub fn ask_followup(&mut self, question: &str) -> Vec<u32> {
        let q = question.trim();
        let mut ids = Vec::with_capacity(q.len() + 20);
        ids.push(self.eos_token_id);
        self.encode_regular_into("\nUser: ", &mut ids);
        self.encode_regular_into(q, &mut ids);
        ids.push(self.eos_token_id);
        self.encode_regular_into("\nAssistant:", &mut ids);
        if ids.len() > 1 {
            self.prefill_append_ids_with_vision(&ids[..ids.len() - 1], None);
        }
        self.pending_token = ids.last().copied();
        ids
    }

    /// Batch-prefills `new_ids` starting at `self.kv_len`, substituting projected visual
    /// embeddings wherever `token_id == self.image_token_id`.
    fn prefill_append_ids_with_vision(&mut self, new_ids: &[u32], visual_tokens: Option<&[f32]>) {
        let avail = self.max_pos.saturating_sub(self.kv_len);
        let seq_len = new_ids.len().min(avail);
        if seq_len == 0 {
            return;
        }
        let pos_offset = self.kv_len;
        let total_kv = pos_offset + seq_len;
        self.ensure_rope_table(total_kv);

        let d = self.text_hidden;
        let kv_d = self.text_kv_dim;
        let heads = self.text_heads;
        let kv_heads = self.text_kv_heads;
        let hd = self.text_head_dim;
        let half = hd / 2;
        let inter = self.text_intermediate;

        let mut h = vec![0.0f32; seq_len * d];
        let mut vis_idx = 0usize;
        for (t, &raw_id) in new_ids[..seq_len].iter().enumerate() {
            let dst = &mut h[t * d..(t + 1) * d];
            if raw_id == self.image_token_id
                && let Some(vis) = visual_tokens
                && vis_idx < self.visual_tokens
            {
                dst.copy_from_slice(&vis[vis_idx * d..(vis_idx + 1) * d]);
                vis_idx += 1;
            } else {
                let id = (raw_id as usize).min(self.vocab_size - 1);
                self.embed_tokens.dequant_row(id, dst);
            }
        }

        let mut x_norm = vec![0.0f32; seq_len * d];
        let mut q = vec![0.0f32; seq_len * d];
        let mut k_new = vec![0.0f32; seq_len * kv_d];
        let mut v_new = vec![0.0f32; seq_len * kv_d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut proj = vec![0.0f32; seq_len * d];
        let mut gate = vec![0.0f32; seq_len * inter];
        let mut up = vec![0.0f32; seq_len * inter];
        let mut scores = Vec::with_capacity(total_kv);
        let mut q_scratch = Vec::new();
        let mut xq_buf = QuantizedActivationsI8::default();

        for (layer_idx, layer) in self.text_layers.iter().enumerate() {
            for t in 0..seq_len {
                rms_norm_into(
                    &h[t * d..(t + 1) * d],
                    &mut x_norm[t * d..(t + 1) * d],
                    Some(&layer.in_norm_w),
                    self.rms_norm_eps,
                );
            }

            prepare_q4_batch_activations_i8(&x_norm, d, seq_len, d, Q4_GROUP_SIZE, &mut xq_buf);
            layer
                .q_w
                .linear_batch_prequant(&x_norm, &xq_buf, None, &mut q, &mut q_scratch);
            layer
                .k_w
                .linear_batch_prequant(&x_norm, &xq_buf, None, &mut k_new, &mut q_scratch);
            layer
                .v_w
                .linear_batch_prequant(&x_norm, &xq_buf, None, &mut v_new, &mut q_scratch);

            for t in 0..seq_len {
                let pos = pos_offset + t;
                let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                let q_row = t * d;
                for head in 0..heads {
                    let off = q_row + head * hd;
                    rope_apply_cos_sin_half_split_f32(&mut q[off..off + hd], cos, sin, false);
                }
                let k_row = t * kv_d;
                for kv_h in 0..kv_heads {
                    let off = k_row + kv_h * hd;
                    rope_apply_cos_sin_half_split_f32(&mut k_new[off..off + hd], cos, sin, false);
                }
            }

            let k_cache = &mut self.kv_k[layer_idx];
            let v_cache = &mut self.kv_v[layer_idx];
            k_cache.extend_from_slice(&k_new);
            v_cache.extend_from_slice(&v_new);

            sdpa_mha_strided_f32(
                &q,
                k_cache,
                v_cache,
                None,
                MhaSdpaParams {
                    q_len: seq_len,
                    kv_len: total_kv,
                    num_heads: heads,
                    num_kv_heads: kv_heads,
                    head_dim: hd,
                    scale: self.text_attn_scale,
                    causal: true,
                    query_pos_offset: pos_offset,
                },
                &mut ctx,
                &mut scores,
            );

            layer.o_w.linear_batch_with_xq(
                &ctx,
                seq_len,
                None,
                &mut proj,
                &mut xq_buf,
                &mut q_scratch,
            );
            add_slice_f32(&mut h, &proj);

            for t in 0..seq_len {
                rms_norm_into(
                    &h[t * d..(t + 1) * d],
                    &mut x_norm[t * d..(t + 1) * d],
                    Some(&layer.post_norm_w),
                    self.rms_norm_eps,
                );
            }
            prepare_q4_batch_activations_i8(&x_norm, d, seq_len, d, Q4_GROUP_SIZE, &mut xq_buf);
            layer
                .gate_w
                .linear_batch_prequant(&x_norm, &xq_buf, None, &mut gate, &mut q_scratch);
            layer
                .up_w
                .linear_batch_prequant(&x_norm, &xq_buf, None, &mut up, &mut q_scratch);
            swiglu_inplace_f32(&mut gate, &up);
            layer.down_w.linear_batch_with_xq(
                &gate,
                seq_len,
                None,
                &mut proj,
                &mut xq_buf,
                &mut q_scratch,
            );
            add_slice_f32(&mut h, &proj);
        }

        self.kv_len = total_kv;
    }

    /// Runs a single autoregressive KV-cache decode step for `token_id`, appends its K/V states
    /// to all 30 text layers, and returns the vocabulary logits `[vocab_size]` via untied `lm_head`.
    pub fn forward_token_logits(&mut self, token_id: u32) -> &[f32] {
        let pos = self.kv_len.min(self.max_pos.saturating_sub(1));
        self.ensure_rope_table(pos + 1);

        let d = self.text_hidden;
        let kv_d = self.text_kv_dim;
        let inter = self.text_intermediate;
        let heads = self.text_heads;
        let kv_heads = self.text_kv_heads;
        let hd = self.text_head_dim;
        let half = hd / 2;
        let id = (token_id as usize).min(self.vocab_size - 1);

        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin = &self.rope_sin[pos * half..(pos + 1) * half];

        let sc = &mut self.scratch;
        self.embed_tokens.dequant_row(id, &mut sc.h);

        let new_kv_len = self.kv_len + 1;
        let append_kv = self.kv_len < self.max_pos;

        for (layer_idx, layer) in self.text_layers.iter().enumerate() {
            rms_norm_into(
                &sc.h,
                &mut sc.x_norm,
                Some(&layer.in_norm_w),
                self.rms_norm_eps,
            );

            prepare_q4_activations_i8(&sc.x_norm, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
            layer
                .q_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, None, &mut sc.q);
            layer
                .k_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, None, &mut sc.k);
            layer
                .v_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, None, &mut sc.v);

            for head in 0..heads {
                let off = head * hd;
                rope_apply_cos_sin_half_split_f32(&mut sc.q[off..off + hd], cos, sin, false);
            }
            for kv_h in 0..kv_heads {
                let off = kv_h * hd;
                rope_apply_cos_sin_half_split_f32(&mut sc.k[off..off + hd], cos, sin, false);
            }

            let k_cache = &mut self.kv_k[layer_idx];
            let v_cache = &mut self.kv_v[layer_idx];
            let effective_kv_len = if append_kv {
                k_cache.extend_from_slice(&sc.k);
                v_cache.extend_from_slice(&sc.v);
                new_kv_len
            } else {
                let last_off = (self.max_pos - 1) * kv_d;
                k_cache[last_off..last_off + kv_d].copy_from_slice(&sc.k);
                v_cache[last_off..last_off + kv_d].copy_from_slice(&sc.v);
                self.max_pos
            };

            sdpa_mha_kv_cache_f32(
                &sc.q,
                k_cache,
                v_cache,
                effective_kv_len,
                heads,
                kv_heads,
                hd,
                self.text_attn_scale,
                0,
                &mut sc.ctx,
                &mut sc.scores,
            );

            prepare_q4_activations_i8(&sc.ctx, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
            layer
                .o_w
                .linear_vec_prequant(&sc.ctx, &sc.xq, None, &mut sc.proj);
            add_slice_f32(&mut sc.h, &sc.proj);

            rms_norm_into(
                &sc.h,
                &mut sc.x_norm,
                Some(&layer.post_norm_w),
                self.rms_norm_eps,
            );
            prepare_q4_activations_i8(&sc.x_norm, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
            layer
                .gate_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, None, &mut sc.gate);
            layer
                .up_w
                .linear_vec_prequant(&sc.x_norm, &sc.xq, None, &mut sc.up);
            swiglu_inplace_f32(&mut sc.gate, &sc.up);
            prepare_q4_activations_i8(&sc.gate, inter, 1, inter, Q4_GROUP_SIZE, &mut sc.xq_mid);
            layer
                .down_w
                .linear_vec_prequant(&sc.gate, &sc.xq_mid, None, &mut sc.proj);
            add_slice_f32(&mut sc.h, &sc.proj);
        }

        if append_kv {
            self.kv_len = new_kv_len;
        }

        rms_norm_inplace(&mut sc.h, Some(&self.final_norm_w), self.rms_norm_eps);
        prepare_q4_activations_i8(&sc.h, d, 1, d, Q4_GROUP_SIZE, &mut sc.xq);
        self.lm_head
            .linear_vec_prequant(&sc.h, &sc.xq, None, &mut sc.logits);
        &sc.logits
    }

    /// Consumes the pending token staged by [`Self::prefill_with_image`] /
    /// [`Self::prefill_with_visual_tokens`] / [`Self::ask_followup`] (or the previous decode step),
    /// samples the next token ID, and stages it for the following step.
    pub fn generate_next_token(
        &mut self,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        u01: f32,
    ) -> u32 {
        let cur = self.pending_token.unwrap_or(self.bos_token_id);
        let next = self.step_token(cur, temperature, top_k, top_p, u01);
        self.pending_token = Some(next);
        next
    }

    /// Advances the KV-cache by `token_id` and samples the next token ID
    /// (`temperature <= 1e-6` or `top_k == 1` performs deterministic greedy argmax).
    pub fn step_token(
        &mut self,
        token_id: u32,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        u01: f32,
    ) -> u32 {
        if self.kv_len >= self.max_pos {
            return self.eos_token_id;
        }
        let logits = self.forward_token_logits(token_id);
        sample_top_k_top_p(logits, temperature, top_k, top_p, u01) as u32
    }

    /// Decodes a single token ID into UTF-8 text (omitting special/multimodal control tokens).
    #[must_use]
    pub fn decode_token(&self, id: u32) -> String {
        if self.is_control_token(id) {
            return String::new();
        }
        self.tokenizer.decode(&[id])
    }

    /// Decodes a sequence of token IDs into UTF-8 text (omitting control tokens).
    #[must_use]
    pub fn decode_ids(&self, ids: &[u32]) -> String {
        let filtered: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| !self.is_control_token(id))
            .collect();
        self.tokenizer.decode(&filtered)
    }

    #[inline]
    const fn is_control_token(&self, id: u32) -> bool {
        id == self.bos_token_id
            || id == self.eos_token_id
            || id == self.eot_token_id
            || id == self.im_end_token_id
            || id >= BASE_VOCAB_LIMIT
    }

    /// Runs greedy end-to-end visual question answering on an RGBA8 image and returns the
    /// decoded English answer string.
    pub fn ask_image(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        question: &str,
        max_tokens: usize,
    ) -> Result<String, &'static str> {
        self.ask_image_with_sampling(rgba, width, height, question, max_tokens, 0.0, 1, 1.0, 42)
    }

    /// Runs end-to-end visual question answering on an RGBA8 image with configurable Top-K /
    /// Top-P sampling parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn ask_image_with_sampling(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        question: &str,
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
    ) -> Result<String, &'static str> {
        let _ = self.prefill_with_image(rgba, width, height, question)?;
        let mut gen_ids = Vec::with_capacity(max_tokens.min(256));
        let mut rng = SplitMix64::new(seed);
        let sample = SampleParams {
            temperature,
            top_k,
            top_p,
        };

        for _ in 0..max_tokens {
            if self.kv_len >= self.max_pos {
                break;
            }
            let cur = self.pending_token.unwrap_or(self.bos_token_id);
            let logits = self.forward_token_logits(cur);
            let next_id = sample_logits(logits, &sample, &mut rng) as u32;
            self.pending_token = Some(next_id);
            if self.is_stop_token(next_id) {
                break;
            }
            gen_ids.push(next_id);
        }
        Ok(self.decode_ids(&gen_ids).trim().to_owned())
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    fn find_model_path() -> Option<PathBuf> {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let candidates = [
            manifest_dir.join("../../../studio/public/models/smolvlm_256m_q4.svlm"),
            manifest_dir.join("../../../../tensa-zoo/studio/public/models/smolvlm_256m_q4.svlm"),
        ];
        candidates.into_iter().find(|p| p.exists())
    }

    fn make_red_apple_scene(w: usize, h: usize) -> Vec<u8> {
        let mut rgba = vec![0u8; w * h * 4];
        let cx = (w as f32) * 0.5;
        let cy = (h as f32) * 0.55;
        let rad = (w.min(h) as f32) * 0.28;
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let (mut r, mut g, mut b) = (242u8, 242u8, 236u8);
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < rad {
                    // Shaded red apple body
                    let shade = 1.0 - 0.35 * (dist / rad);
                    r = (225.0 * shade).clamp(0.0, 255.0) as u8;
                    g = (28.0 * shade).clamp(0.0, 255.0) as u8;
                    b = (26.0 * shade).clamp(0.0, 255.0) as u8;
                }
                // Brown stem
                if (x as f32 - cx).abs() < (w as f32) * 0.018
                    && (y as f32) < cy - rad * 0.85
                    && (y as f32) > cy - rad * 1.35
                {
                    (r, g, b) = (96, 62, 32);
                }
                // Green leaf
                let lx = (x as f32 - (cx + rad * 0.32)) / (rad * 0.38);
                let ly = (y as f32 - (cy - rad * 1.15)) / (rad * 0.16);
                if lx * lx + ly * ly < 1.0 {
                    (r, g, b) = (44, 158, 56);
                }
                rgba[i] = r;
                rgba[i + 1] = g;
                rgba[i + 2] = b;
                rgba[i + 3] = 255;
            }
        }
        rgba
    }

    #[test]
    fn rejects_invalid_header() {
        assert!(SmolVlmEngine::from_bytes(b"NOPE").is_err());
        assert!(SmolVlmEngine::from_bytes(b"SVLM\x02\x00\x03\x00").is_err());
        assert!(SmolVlmEngine::from_bytes(b"SVLM\x01\x00\x09\x00").is_err());
    }

    #[test]
    fn smolvlm_real_weights_answer_vqa_coherently() {
        if cfg!(debug_assertions) {
            return;
        }
        let Some(model_path) = find_model_path() else {
            return;
        };
        let Ok(bytes) = std::fs::read(&model_path) else {
            return;
        };
        let Ok(mut engine) = SmolVlmEngine::from_bytes(&bytes) else {
            panic!("failed to load smolvlm_256m_q4.svlm");
        };

        assert_eq!(engine.vocab_size(), 49_280);
        assert_eq!(engine.image_size(), 512);
        assert_eq!(engine.visual_token_count(), 64);
        assert_eq!(engine.text_hidden(), 576);
        assert_eq!(engine.bos_token_id(), 1);
        assert_eq!(engine.eos_token_id(), 49_279);
        assert_eq!(engine.image_token_id(), 49_190);

        // Synthetic red apple on off-white background (256x256 -> resized to 512x512)
        let rgba = make_red_apple_scene(256, 256);
        let vis = engine.encode_image_rgba(&rgba, 256, 256);
        assert!(vis.is_ok(), "vision encode failed: {:?}", vis.err());
        let Ok(vis) = vis else { return };
        assert_eq!(vis.len(), 64 * 576);
        assert!(vis.iter().all(|v| v.is_finite()));

        // Q1: Prefill with cached visual tokens & stream greedy decode
        let prefill_res =
            engine.prefill_with_visual_tokens(&vis, "Describe this image in one sentence.");
        assert!(
            prefill_res.is_ok(),
            "prefill failed: {:?}",
            prefill_res.err()
        );
        let mut gen_ids = Vec::new();
        for _ in 0..48 {
            let next_id = engine.generate_next_token(0.0, 1, 1.0, 0.5);
            if engine.is_stop_token(next_id) {
                break;
            }
            gen_ids.push(next_id);
        }
        let ans = engine.decode_ids(&gen_ids).trim().to_owned();
        let lower = ans.to_lowercase();
        assert!(
            ans.len() >= 12
                && (lower.contains("red")
                    || lower.contains("apple")
                    || lower.contains("green")
                    || lower.contains("circle")),
            "expected coherent VQA description of red apple scene, got: {ans}"
        );

        // Q2: Follow-up question reusing active KV-cache (0 ms vision encode!)
        let _ = engine.ask_followup("What is the main color of the object in the center?");
        let mut q2_ids = Vec::new();
        for _ in 0..32 {
            let next_id = engine.generate_next_token(0.0, 1, 1.0, 0.5);
            if engine.is_stop_token(next_id) {
                break;
            }
            q2_ids.push(next_id);
        }
        let ans2 = engine.decode_ids(&q2_ids).trim().to_owned();
        assert!(
            ans2.to_lowercase().contains("red"),
            "expected 'red' in follow-up VQA answer, got: {ans2}"
        );
    }
}
