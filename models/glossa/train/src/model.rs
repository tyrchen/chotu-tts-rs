//! Batched differentiable `tensa 0.21+` GPU training graph for Glossa, strictly matching
//! `glossa-core::engine` tensor-for-tensor:
//! - Factorized Shared Vocab (`V x r -> d_model`) via GPU `index_select` + `linear`
//! - `2x3` Looped Deep Encoder (fused `rms_norm`, half-split `rope_1d`, batched `fused_encoder_self_attn`,
//!   fused `swiglu_mlp`, `enc_step_emb` & `enc_step_scale`)
//! - 2-layer Pointer-SSRU Decoder (`O(log T)` fused affine recurrence scan, Cross-Attention with
//!   padding mask, fused `swiglu_mlp`, explicit Pointer-Copy Gate over `<G>...</T>` gloss spans)
//! - Chunked output head + label-smoothed NLL loss so `[B, T, V]` never OOMs, with full
//!   `AutocastPolicy::Bf16` mixed-precision Tensor Core support.

use std::{collections::BTreeMap, sync::Arc};

use glossa_core::{
    GlossaWeights, ModelConfig,
    weights::{DecoderLayerWeights, EncoderLayerWeights},
};
use tensa_autograd::{
    FusedAppleCceFn, FusedAppleCceOptions, FusedSwiGluFn, Variable, autocast_compute_dtype,
    is_grad_enabled, no_grad, rms_norm, swiglu, swiglu_mlp,
};
use tensa_core::DType;
use tensa_nn::{Module, Parameter, join_prefix};
use tensa_ops::{SharedTrainOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    data::TokenizedBatch,
    ops::{
        ChunkedLossSpec, bshd_cross_pv_apply, bshd_cross_qk_scores, chunked_factorized_copy_loss,
        chunked_seq_avg_logprobs, fake_quant_act_i8_ste, fake_quant_q4_g64_ste,
        fused_encoder_self_attn, guided_alignment_loss, masked_sdpa_bshd, ssru_parallel_scan,
    },
};

const RMS_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10_000.0;

/// Residual output projection scale applied to newly appended decoder layers during `2L -> 4L`
/// warm-expansion so the expanded model starts functionally identical to its parent without an
/// initial loss spike.
pub const WARM_EXPAND_RESIDUAL_SCALE: f32 = 1e-4;

/// Result alias for `glossa-train` model operations.
pub type TrainResult<T> = std::result::Result<T, String>;

/// Quantization-Aware Training (QAT) Straight-Through Estimator mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QatMode {
    /// Standard full-precision FP32/BF16 forward pass.
    #[default]
    Off,
    /// Symmetric `Q4_G64` STE fake quantization on `embed_low` and Encoder/Decoder SwiGLU FFN
    /// weights (`ffn_gate_w`, `ffn_up_w`, `ffn_down_w`).
    Q4G64FfnEmbed,
    /// Symmetric `Q4_G64` STE fake quantization on `embed_low`, Encoder/Decoder SwiGLU FFN,
    /// Encoder `qkv_w`/`out_w`, and Decoder `ssru_wf`/`ssru_wc`/`cross_{q,k,v,o}_w` (keeping
    /// `embed_proj`, norms, biases, and `copy_gate_w` unquantized).
    Q4G64All2D,
}

impl QatMode {
    /// Short CLI/logging label for this QAT mode.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Q4G64FfnEmbed => "q4-g64",
            Self::Q4G64All2D => "q4-all-2d",
        }
    }
}

/// Adapts loaded `--init-from` [`GlossaWeights`] to `target_cfg`, supporting:
/// - Exact architectural match (or `max_seq_len`-only override, e.g. `256 -> 320` for V5 `<PREV>`),
/// - Zero-residual decoder layer warm-expansion (`src.config.dec_layers < target_cfg.dec_layers`
///   when `direction`, `vocab_size`, `embed_rank`, `d_model`, `enc_phys_layers`, `enc_loops`,
///   `n_heads`, `d_ff`, `has_copy_gate`, and `use_ssru_decoder` match): copies all shared weights,
///   all encoder layers, and `dec_layers[0..src_dec_layers]` verbatim, and initializes newly added
///   `dec_layers[src_dec_layers..]` normally except scaling their residual output projections
///   (`ssru_wc`, `cross_o_w`, `ffn_down_w`) by [`WARM_EXPAND_RESIDUAL_SCALE`] (`1e-4`).
///
/// Returns `(adapted_weights, was_dec_expanded)`.
pub fn adapt_init_weights(
    mut src: GlossaWeights,
    target_cfg: ModelConfig,
    seed: u64,
) -> TrainResult<(GlossaWeights, bool)> {
    let sc = src.config;
    let core_dims_match = sc.direction == target_cfg.direction
        && sc.vocab_size == target_cfg.vocab_size
        && sc.embed_rank == target_cfg.embed_rank
        && sc.d_model == target_cfg.d_model
        && sc.enc_phys_layers == target_cfg.enc_phys_layers
        && sc.enc_loops == target_cfg.enc_loops
        && sc.n_heads == target_cfg.n_heads
        && sc.d_ff == target_cfg.d_ff
        && sc.has_copy_gate == target_cfg.has_copy_gate
        && sc.use_ssru_decoder == target_cfg.use_ssru_decoder;

    if !core_dims_match || sc.dec_layers > target_cfg.dec_layers {
        return Err(format!(
            "--init-from config mismatch: checkpoint={sc:?} vs requested={target_cfg:?}"
        ));
    }

    if sc.dec_layers == target_cfg.dec_layers {
        src.config = target_cfg;
        return Ok((src, false));
    }

    let fresh = GlossaWeights::deterministic_init(target_cfg, seed);
    let src_dec = sc.dec_layers;
    src.dec_layers.reserve(target_cfg.dec_layers - src_dec);
    for mut new_layer in fresh.dec_layers.into_iter().skip(src_dec) {
        for v in &mut new_layer.ssru_wc {
            *v *= WARM_EXPAND_RESIDUAL_SCALE;
        }
        for v in &mut new_layer.cross_o_w {
            *v *= WARM_EXPAND_RESIDUAL_SCALE;
        }
        for v in &mut new_layer.ffn_down_w {
            *v *= WARM_EXPAND_RESIDUAL_SCALE;
        }
        src.dec_layers.push(new_layer);
    }
    src.config = target_cfg;
    Ok((src, true))
}

fn map_err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

/// One physical encoder Transformer layer in `tensa-autograd`.
#[derive(Debug, Clone)]
pub struct TrainEncoderLayer<B: PrimBackend> {
    /// Pre-attention RMSNorm `[d]`.
    pub norm1_w: Parameter<B>,
    /// QKV projection `[3*d, d]`.
    pub qkv_w: Parameter<B>,
    /// Output projection `[d, d]`.
    pub out_w: Parameter<B>,
    /// Pre-FFN RMSNorm `[d]`.
    pub norm2_w: Parameter<B>,
    /// SwiGLU gate `[d_ff, d]`.
    pub ffn_gate_w: Parameter<B>,
    /// SwiGLU up `[d_ff, d]`.
    pub ffn_up_w: Parameter<B>,
    /// SwiGLU down `[d, d_ff]`.
    pub ffn_down_w: Parameter<B>,
}

impl<B: PrimBackend> TrainEncoderLayer<B> {
    fn from_weights(
        dev: &Device<B>,
        w: &EncoderLayerWeights,
        d: usize,
        ff: usize,
    ) -> TrainResult<Self> {
        Ok(Self {
            norm1_w: param_1d(dev, &w.norm1_w)?,
            qkv_w: param_2d(dev, &w.qkv_w, 3 * d, d)?,
            out_w: param_2d(dev, &w.out_w, d, d)?,
            norm2_w: param_1d(dev, &w.norm2_w)?,
            ffn_gate_w: param_2d(dev, &w.ffn_gate_w, ff, d)?,
            ffn_up_w: param_2d(dev, &w.ffn_up_w, ff, d)?,
            ffn_down_w: param_2d(dev, &w.ffn_down_w, d, ff)?,
        })
    }

    fn export(&self) -> TrainResult<EncoderLayerWeights> {
        Ok(EncoderLayerWeights {
            norm1_w: to_vec(&self.norm1_w)?,
            qkv_w: to_vec(&self.qkv_w)?,
            out_w: to_vec(&self.out_w)?,
            norm2_w: to_vec(&self.norm2_w)?,
            ffn_gate_w: to_vec(&self.ffn_gate_w)?,
            ffn_up_w: to_vec(&self.ffn_up_w)?,
            ffn_down_w: to_vec(&self.ffn_down_w)?,
        })
    }
}

impl<B: PrimBackend> Module<B> for TrainEncoderLayer<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "norm1_w"), self.norm1_w.clone());
        out.insert(join_prefix(prefix, "qkv_w"), self.qkv_w.clone());
        out.insert(join_prefix(prefix, "out_w"), self.out_w.clone());
        out.insert(join_prefix(prefix, "norm2_w"), self.norm2_w.clone());
        out.insert(join_prefix(prefix, "ffn_gate_w"), self.ffn_gate_w.clone());
        out.insert(join_prefix(prefix, "ffn_up_w"), self.ffn_up_w.clone());
        out.insert(join_prefix(prefix, "ffn_down_w"), self.ffn_down_w.clone());
    }
}

/// One shallow Pointer-SSRU decoder layer in `tensa-autograd`.
#[derive(Debug, Clone)]
pub struct TrainDecoderLayer<B: PrimBackend> {
    /// Pre-SSRU RMSNorm `[d]`.
    pub norm1_w: Parameter<B>,
    /// SSRU forget gate matrix `[d, d]`.
    pub ssru_wf: Parameter<B>,
    /// SSRU forget gate bias `[d]`.
    pub ssru_bf: Parameter<B>,
    /// SSRU candidate projection `[d, d]`.
    pub ssru_wc: Parameter<B>,
    /// Pre-cross-attention RMSNorm `[d]`.
    pub norm2_w: Parameter<B>,
    /// Cross-attention Q `[d, d]`.
    pub cross_q_w: Parameter<B>,
    /// Cross-attention K `[d, d]`.
    pub cross_k_w: Parameter<B>,
    /// Cross-attention V `[d, d]`.
    pub cross_v_w: Parameter<B>,
    /// Cross-attention O `[d, d]`.
    pub cross_o_w: Parameter<B>,
    /// Pre-FFN RMSNorm `[d]`.
    pub norm3_w: Parameter<B>,
    /// SwiGLU gate `[d_ff, d]`.
    pub ffn_gate_w: Parameter<B>,
    /// SwiGLU up `[d_ff, d]`.
    pub ffn_up_w: Parameter<B>,
    /// SwiGLU down `[d, d_ff]`.
    pub ffn_down_w: Parameter<B>,
}

impl<B: PrimBackend> TrainDecoderLayer<B> {
    fn from_weights(
        dev: &Device<B>,
        w: &DecoderLayerWeights,
        d: usize,
        ff: usize,
    ) -> TrainResult<Self> {
        Ok(Self {
            norm1_w: param_1d(dev, &w.norm1_w)?,
            ssru_wf: param_2d(dev, &w.ssru_wf, d, d)?,
            ssru_bf: param_1d(dev, &w.ssru_bf)?,
            ssru_wc: param_2d(dev, &w.ssru_wc, d, d)?,
            norm2_w: param_1d(dev, &w.norm2_w)?,
            cross_q_w: param_2d(dev, &w.cross_q_w, d, d)?,
            cross_k_w: param_2d(dev, &w.cross_k_w, d, d)?,
            cross_v_w: param_2d(dev, &w.cross_v_w, d, d)?,
            cross_o_w: param_2d(dev, &w.cross_o_w, d, d)?,
            norm3_w: param_1d(dev, &w.norm3_w)?,
            ffn_gate_w: param_2d(dev, &w.ffn_gate_w, ff, d)?,
            ffn_up_w: param_2d(dev, &w.ffn_up_w, ff, d)?,
            ffn_down_w: param_2d(dev, &w.ffn_down_w, d, ff)?,
        })
    }

    fn export(&self) -> TrainResult<DecoderLayerWeights> {
        Ok(DecoderLayerWeights {
            norm1_w: to_vec(&self.norm1_w)?,
            ssru_wf: to_vec(&self.ssru_wf)?,
            ssru_bf: to_vec(&self.ssru_bf)?,
            ssru_wc: to_vec(&self.ssru_wc)?,
            norm2_w: to_vec(&self.norm2_w)?,
            cross_q_w: to_vec(&self.cross_q_w)?,
            cross_k_w: to_vec(&self.cross_k_w)?,
            cross_v_w: to_vec(&self.cross_v_w)?,
            cross_o_w: to_vec(&self.cross_o_w)?,
            norm3_w: to_vec(&self.norm3_w)?,
            ffn_gate_w: to_vec(&self.ffn_gate_w)?,
            ffn_up_w: to_vec(&self.ffn_up_w)?,
            ffn_down_w: to_vec(&self.ffn_down_w)?,
        })
    }
}

impl<B: PrimBackend> Module<B> for TrainDecoderLayer<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "norm1_w"), self.norm1_w.clone());
        out.insert(join_prefix(prefix, "ssru_wf"), self.ssru_wf.clone());
        out.insert(join_prefix(prefix, "ssru_bf"), self.ssru_bf.clone());
        out.insert(join_prefix(prefix, "ssru_wc"), self.ssru_wc.clone());
        out.insert(join_prefix(prefix, "norm2_w"), self.norm2_w.clone());
        out.insert(join_prefix(prefix, "cross_q_w"), self.cross_q_w.clone());
        out.insert(join_prefix(prefix, "cross_k_w"), self.cross_k_w.clone());
        out.insert(join_prefix(prefix, "cross_v_w"), self.cross_v_w.clone());
        out.insert(join_prefix(prefix, "cross_o_w"), self.cross_o_w.clone());
        out.insert(join_prefix(prefix, "norm3_w"), self.norm3_w.clone());
        out.insert(join_prefix(prefix, "ffn_gate_w"), self.ffn_gate_w.clone());
        out.insert(join_prefix(prefix, "ffn_up_w"), self.ffn_up_w.clone());
        out.insert(join_prefix(prefix, "ffn_down_w"), self.ffn_down_w.clone());
    }
}

/// Complete batched differentiable Glossa training model backed by `tensa 0.17.1`.
#[derive(Debug, Clone)]
pub struct GlossaTrainModel<B: PrimBackend> {
    /// Model configuration shared with `glossa-core`.
    pub config: ModelConfig,
    /// Shared low-rank embedding table `[vocab_size, embed_rank]`.
    pub embed_low: Parameter<B>,
    /// Shared projection `[d_model, embed_rank]`.
    pub embed_proj: Parameter<B>,
    /// Output bias `[vocab_size]`.
    pub out_bias: Parameter<B>,
    /// Per-loop step embeddings `[enc_loops, d_model]`.
    pub enc_step_emb: Parameter<B>,
    /// Per-loop residual scales `[enc_loops, d_model]`.
    pub enc_step_scale: Parameter<B>,
    /// Physical encoder layers (`enc_phys_layers`).
    pub enc_layers: Vec<TrainEncoderLayer<B>>,
    /// Final encoder RMSNorm `[d_model]`.
    pub enc_final_norm: Parameter<B>,
    /// Shallow decoder layers (`dec_layers`).
    pub dec_layers: Vec<TrainDecoderLayer<B>>,
    /// Final decoder RMSNorm `[d_model]`.
    pub dec_final_norm: Parameter<B>,
    /// Optional Pointer-Copy Gate weights `[3 * d_model]`.
    pub copy_gate_w: Option<Parameter<B>>,
    /// Optional Pointer-Copy Gate scalar bias `[1]`.
    pub copy_gate_b: Option<Parameter<B>>,
    /// Precomputed RoPE cosine table `[max_seq_len, head_dim / 2]`.
    rope_cos: Tensor<B>,
    /// Precomputed RoPE sine table `[max_seq_len, head_dim / 2]`.
    rope_sin: Tensor<B>,
    /// Optional compiled backend `SharedTrainOps` enabling 1 MiB tiled BF16 `FusedAppleCceFn`
    /// on non-copy-gate rows (zero `[chunk, V]` HBM materialization).
    train_ops: Option<Arc<SharedTrainOps<B>>>,
    /// Active QAT Straight-Through Estimator mode (`Off`, `Q4G64FfnEmbed`, `Q4G64All2D`).
    pub qat_mode: QatMode,
    /// Enable symmetric per-token INT8 activation STE fake quantization (`W4A8` QAT).
    pub qat_act_i8: bool,
}

/// Intermediate pre-vocabulary decoder outputs shared by [`GlossaTrainModel::forward_batch_loss`]
/// and [`GlossaTrainModel::forward_batch_probs`].
struct DecoderReadout<B: PrimBackend> {
    /// Flattened low-rank decoder readout `u = h_final @ embed_proj` (`[B * T, r]`).
    u_flat: Variable<B>,
    /// Optional effective copy gate (`[N_copy, 1]`) and normalized gloss attention (`[N_copy, S]`),
    /// where `N_copy` is either `bare_suffix_start * T` (prefix-only fast path) or `B * T`.
    copy_state: Option<(Variable<B>, Variable<B>)>,
    /// Optional head-averaged last-layer cross-attention `[B, T, S]` for Guided Alignment.
    last_cross_attn: Option<Variable<B>>,
}

/// Output of a forward loss pass including `FusedAppleCceFn` routing telemetry.
#[derive(Debug)]
pub struct BatchLossOutput<B: PrimBackend> {
    /// Differentiable scalar training loss.
    pub loss: Variable<B>,
    /// Number of decoder rows routed through the 1 MiB tiled BF16 `FusedAppleCceFn` fast path.
    pub bare_cce_rows: usize,
    /// Total decoder rows (`B * T`) in this batch.
    pub total_rows: usize,
}

impl<B: PrimBackend + TrainBackend> GlossaTrainModel<B> {
    /// Initializes a trainable `tensa` model from `GlossaWeights`.
    pub fn from_weights(dev: &Device<B>, w: &GlossaWeights) -> TrainResult<Self> {
        let cfg = w.config;
        let d = cfg.d_model;
        let r = cfg.embed_rank;
        let ff = cfg.d_ff;

        let mut enc_layers = Vec::with_capacity(cfg.enc_phys_layers);
        for l in &w.enc_layers {
            enc_layers.push(TrainEncoderLayer::from_weights(dev, l, d, ff)?);
        }
        let mut dec_layers = Vec::with_capacity(cfg.dec_layers);
        for l in &w.dec_layers {
            dec_layers.push(TrainDecoderLayer::from_weights(dev, l, d, ff)?);
        }

        let (copy_gate_w, copy_gate_b) = if cfg.has_copy_gate {
            (
                Some(param_1d(dev, &w.copy_gate_w)?),
                Some(param_1d(dev, &[w.copy_gate_b])?),
            )
        } else {
            (None, None)
        };

        let (rope_cos, rope_sin) = build_rope_tables(dev, cfg.max_seq_len.max(1), cfg.head_dim())?;
        let train_ops = dev.backend().load_train_ops().ok().map(Arc::new);

        Ok(Self {
            config: cfg,
            embed_low: param_2d(dev, &w.embed_low, cfg.vocab_size, r)?,
            embed_proj: param_2d(dev, &w.embed_proj, d, r)?,
            out_bias: param_1d(dev, &w.out_bias)?,
            enc_step_emb: param_2d(dev, &w.enc_step_emb, cfg.enc_loops, d)?,
            enc_step_scale: param_2d(dev, &w.enc_step_scale, cfg.enc_loops, d)?,
            enc_layers,
            enc_final_norm: param_1d(dev, &w.enc_final_norm)?,
            dec_layers,
            dec_final_norm: param_1d(dev, &w.dec_final_norm)?,
            copy_gate_w,
            copy_gate_b,
            rope_cos,
            rope_sin,
            train_ops,
            qat_mode: QatMode::Off,
            qat_act_i8: false,
        })
    }

    /// Configures the active QAT mode on this model (builder style).
    #[must_use]
    pub const fn with_qat_mode(mut self, mode: QatMode) -> Self {
        self.qat_mode = mode;
        self
    }

    /// Enables or disables symmetric per-token INT8 activation STE fake quantization (`W4A8` QAT).
    #[must_use]
    pub const fn with_qat_act_i8(mut self, enabled: bool) -> Self {
        self.qat_act_i8 = enabled;
        self
    }

    fn qat_act(&self, x: &Variable<B>) -> TrainResult<Variable<B>> {
        if self.qat_act_i8 {
            fake_quant_act_i8_ste(x)
        } else {
            Ok(x.clone())
        }
    }

    fn qat_ffn_or_embed(&self, p: &Parameter<B>) -> TrainResult<Variable<B>> {
        let w = p.var();
        match self.qat_mode {
            QatMode::Off => Ok(w),
            QatMode::Q4G64FfnEmbed | QatMode::Q4G64All2D => fake_quant_q4_g64_ste(&w),
        }
    }

    fn qat_attn_or_ssru(&self, p: &Parameter<B>) -> TrainResult<Variable<B>> {
        let w = p.var();
        match self.qat_mode {
            QatMode::Q4G64All2D => fake_quant_q4_g64_ste(&w),
            QatMode::Off | QatMode::Q4G64FfnEmbed => Ok(w),
        }
    }

    fn apply_swiglu_mlp(
        &self,
        x: &Variable<B>,
        w_gate: &Variable<B>,
        w_up: &Variable<B>,
        w_down: &Variable<B>,
    ) -> TrainResult<Variable<B>> {
        if autocast_compute_dtype() == Some(DType::BF16) {
            let gate = x.linear(w_gate, None).map_err(map_err)?;
            let up = x.linear(w_up, None).map_err(map_err)?;
            let act = if let Some(train_ops) = &self.train_ops {
                FusedSwiGluFn::apply(Arc::clone(train_ops), &gate, &up).map_err(map_err)?
            } else {
                let g32 = gate.to_dtype(DType::F32).map_err(map_err)?;
                let u32 = up.to_dtype(DType::F32).map_err(map_err)?;
                swiglu(&g32, &u32)
                    .map_err(map_err)?
                    .to_dtype(DType::BF16)
                    .map_err(map_err)?
            };
            act.linear(w_down, None).map_err(map_err)
        } else {
            swiglu_mlp(x, w_gate, w_up, w_down).map_err(map_err)
        }
    }

    /// Exports trainable `tensa` parameters back into `GlossaWeights` (ready for `.glm` export).
    pub fn export_weights(&self) -> TrainResult<GlossaWeights> {
        let mut enc_layers = Vec::with_capacity(self.enc_layers.len());
        for l in &self.enc_layers {
            enc_layers.push(l.export()?);
        }
        let mut dec_layers = Vec::with_capacity(self.dec_layers.len());
        for l in &self.dec_layers {
            dec_layers.push(l.export()?);
        }
        let copy_gate_w = match &self.copy_gate_w {
            Some(p) => to_vec(p)?,
            None => Vec::new(),
        };
        let copy_gate_b = match &self.copy_gate_b {
            Some(p) => to_vec(p)?.first().copied().unwrap_or(0.0),
            None => 0.0,
        };
        Ok(GlossaWeights {
            config: self.config,
            embed_low: to_vec(&self.embed_low)?,
            embed_proj: to_vec(&self.embed_proj)?,
            out_bias: to_vec(&self.out_bias)?,
            enc_step_emb: to_vec(&self.enc_step_emb)?,
            enc_step_scale: to_vec(&self.enc_step_scale)?,
            enc_layers,
            enc_final_norm: to_vec(&self.enc_final_norm)?,
            dec_layers,
            dec_final_norm: to_vec(&self.dec_final_norm)?,
            copy_gate_w,
            copy_gate_b,
        })
    }

    /// Runs the full batched encoder-decoder forward pass + chunked output head + Pointer-Copy
    /// Gate + masked label-smoothed NLL loss (eval / zero-dropout defaults).
    pub fn forward_batch_loss(
        &self,
        dev: &Device<B>,
        batch: &TokenizedBatch,
        label_smoothing: f32,
        head_chunk_size: usize,
    ) -> TrainResult<Variable<B>> {
        self.forward_batch_loss_with_options(
            dev,
            batch,
            label_smoothing,
            head_chunk_size,
            0.0,
            false,
            0.0,
        )
    }

    /// Runs the full batched encoder-decoder forward pass with optional residual dropout and
    /// Mozilla-style Guided Alignment cross-attention supervision (`guided_align_weight > 0.0`).
    ///
    /// When training (`is_grad_enabled()`) on GPU/CPU with `SharedTrainOps` available and
    /// non-negative token weights, automatically routes the contiguous bare (non-gloss) sequence
    /// suffix (`bare_suffix_start..B`) through `tensa`'s 1 MiB tiled BF16 `FusedAppleCceFn`
    /// (zero `[chunk, V]` HBM materialization!) while preserving exact Pointer-Copy Gate loss on
    /// gloss-bearing sequences (`0..bare_suffix_start`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_loss_with_options(
        &self,
        dev: &Device<B>,
        batch: &TokenizedBatch,
        label_smoothing: f32,
        head_chunk_size: usize,
        dropout: f32,
        training: bool,
        guided_align_weight: f32,
    ) -> TrainResult<Variable<B>> {
        Ok(self
            .forward_batch_loss_with_stats(
                dev,
                batch,
                label_smoothing,
                head_chunk_size,
                dropout,
                training,
                guided_align_weight,
            )?
            .loss)
    }

    /// Like [`Self::forward_batch_loss_with_options`], also returning `FusedAppleCceFn` routing
    /// statistics (`bare_cce_rows`, `total_rows`) for `--bench-steps` telemetry.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_loss_with_stats(
        &self,
        dev: &Device<B>,
        batch: &TokenizedBatch,
        label_smoothing: f32,
        head_chunk_size: usize,
        dropout: f32,
        training: bool,
        guided_align_weight: f32,
    ) -> TrainResult<BatchLossOutput<B>> {
        let need_align = guided_align_weight > 0.0;
        let embed_low_w = self.qat_ffn_or_embed(&self.embed_low)?;
        let readout = self.forward_decoder_readout(
            dev,
            batch,
            &embed_low_w,
            dropout,
            training,
            need_align,
            true,
        )?;
        let t_len = batch.tgt_len;
        let s_len = batch.src_len;
        let b = batch.batch_size;
        let bare_start_seq = if self.config.has_copy_gate && batch.batch_has_gloss {
            batch.bare_suffix_start.min(b)
        } else {
            0
        };
        let bare_row_start = bare_start_seq * t_len;
        let total_rows = b * t_len;
        let bare_rows = total_rows.saturating_sub(bare_row_start);

        let can_fused_cce = is_grad_enabled()
            && self.train_ops.is_some()
            && self.config.vocab_size >= 1024
            && bare_rows > 0
            && batch.tok_weights[bare_row_start..]
                .iter()
                .all(|&w| w >= 0.0)
            && batch.tok_weights[bare_row_start..].iter().any(|&w| w > 0.0);

        let mut bare_cce_rows = 0usize;
        let mut total = if can_fused_cce && let Some(train_ops) = &self.train_ops {
            bare_cce_rows = bare_rows;
            let max_id = (self.config.vocab_size - 1) as i32;
            let bare_slice = &batch.tgt_ids[bare_row_start..];
            let bare_tw_slice = &batch.tok_weights[bare_row_start..];
            let u_bare_full = if bare_row_start == 0 {
                readout.u_flat.clone()
            } else {
                readout
                    .u_flat
                    .narrow(0, bare_row_start, bare_rows)
                    .map_err(map_err)?
            };
            // Compact out zero-weight (PAD) rows before `FusedAppleCceFn` so tiled BF16 CCE
            // never wastes FLOPs on padded decoder positions.
            let active_bare_count = bare_tw_slice.iter().filter(|&&w| w > 0.0).count();
            let (u_bare, bare_tgt_t, bare_tw_t) = if active_bare_count < bare_rows {
                let mut act_idx = Vec::with_capacity(active_bare_count);
                let mut act_tgt = Vec::with_capacity(active_bare_count);
                let mut act_tw = Vec::with_capacity(active_bare_count);
                for i in 0..bare_rows {
                    let w = bare_tw_slice[i];
                    if w > 0.0 {
                        act_idx.push(i as i32);
                        act_tgt.push(bare_slice[i].clamp(0, max_id));
                        act_tw.push(w);
                    }
                }
                let idx_t =
                    Tensor::from_slice_i32(dev, &act_idx, [active_bare_count]).map_err(map_err)?;
                let u_act = u_bare_full.index_select(0, &idx_t).map_err(map_err)?;
                let tgt_t =
                    Tensor::from_slice_i32(dev, &act_tgt, [active_bare_count]).map_err(map_err)?;
                let tw_t =
                    Tensor::from_slice_f32(dev, &act_tw, [active_bare_count]).map_err(map_err)?;
                (u_act, tgt_t, tw_t)
            } else {
                let tgt_t = if bare_slice.iter().all(|&id| (0..=max_id).contains(&id)) {
                    Tensor::from_slice_i32(dev, bare_slice, [bare_rows]).map_err(map_err)?
                } else {
                    let clamped: Vec<i32> =
                        bare_slice.iter().map(|&id| id.clamp(0, max_id)).collect();
                    Tensor::from_slice_i32(dev, &clamped, [bare_rows]).map_err(map_err)?
                };
                let tw_t =
                    Tensor::from_slice_f32(dev, bare_tw_slice, [bare_rows]).map_err(map_err)?;
                (u_bare_full, tgt_t, tw_t)
            };
            let embed_w = &embed_low_w;
            let bias_w = self.out_bias.var();
            let cce_loss = FusedAppleCceFn::apply_with_options(
                Arc::clone(train_ops),
                &u_bare,
                embed_w,
                &bare_tgt_t,
                FusedAppleCceOptions {
                    softcap: 0.0,
                    temperature: 1.0,
                    label_smoothing: label_smoothing.clamp(0.0, 0.2),
                    bias: Some(&bias_w),
                    token_weights: Some(&bare_tw_t),
                },
            )
            .map_err(map_err)?;

            if bare_row_start == 0 {
                cce_loss
            } else {
                let u_gloss = readout
                    .u_flat
                    .narrow(0, 0, bare_row_start)
                    .map_err(map_err)?;
                // `readout.copy_state` was already computed strictly on `0..bare_start_seq`.
                let copy_refs = readout.copy_state.as_ref().map(|(g, nc)| (g, nc));
                let gloss_src_end = bare_start_seq * s_len;
                let spec = ChunkedLossSpec {
                    tgt_ids: batch.tgt_ids[..bare_row_start].to_vec(),
                    tok_weights: batch.tok_weights[..bare_row_start].to_vec(),
                    src_ids: batch.src_ids[..gloss_src_end].to_vec(),
                    gloss_mask: batch.gloss_mask[..gloss_src_end].to_vec(),
                    src_len: s_len,
                    tgt_len: t_len,
                    label_smoothing,
                    chunk_size: head_chunk_size,
                };
                let copy_loss =
                    chunked_factorized_copy_loss(&u_gloss, embed_w, &bias_w, copy_refs, spec)?;
                cce_loss.add(&copy_loss).map_err(map_err)?
            }
        } else if bare_row_start > 0 && bare_rows > 0 && readout.copy_state.is_some() {
            // Even when `FusedAppleCceFn` is unavailable (eval or tiny vocab), keep bare suffix
            // on the pure-generation fast path with zero copy-gate overhead.
            let embed_w = &embed_low_w;
            let bias_w = self.out_bias.var();
            let u_gloss = readout
                .u_flat
                .narrow(0, 0, bare_row_start)
                .map_err(map_err)?;
            let copy_refs = readout.copy_state.as_ref().map(|(g, nc)| (g, nc));
            let gloss_src_end = bare_start_seq * s_len;
            let gloss_spec = ChunkedLossSpec {
                tgt_ids: batch.tgt_ids[..bare_row_start].to_vec(),
                tok_weights: batch.tok_weights[..bare_row_start].to_vec(),
                src_ids: batch.src_ids[..gloss_src_end].to_vec(),
                gloss_mask: batch.gloss_mask[..gloss_src_end].to_vec(),
                src_len: s_len,
                tgt_len: t_len,
                label_smoothing,
                chunk_size: head_chunk_size,
            };
            let copy_loss =
                chunked_factorized_copy_loss(&u_gloss, embed_w, &bias_w, copy_refs, gloss_spec)?;

            let u_bare = readout
                .u_flat
                .narrow(0, bare_row_start, bare_rows)
                .map_err(map_err)?;
            let bare_spec = ChunkedLossSpec {
                tgt_ids: batch.tgt_ids[bare_row_start..].to_vec(),
                tok_weights: batch.tok_weights[bare_row_start..].to_vec(),
                src_ids: Vec::new(),
                gloss_mask: Vec::new(),
                src_len: s_len,
                tgt_len: t_len,
                label_smoothing,
                chunk_size: head_chunk_size,
            };
            let bare_loss =
                chunked_factorized_copy_loss(&u_bare, embed_w, &bias_w, None, bare_spec)?;
            copy_loss.add(&bare_loss).map_err(map_err)?
        } else {
            let copy_refs = readout.copy_state.as_ref().map(|(g, nc)| (g, nc));
            let spec = ChunkedLossSpec {
                tgt_ids: batch.tgt_ids.clone(),
                tok_weights: batch.tok_weights.clone(),
                src_ids: if copy_refs.is_some() {
                    batch.src_ids.clone()
                } else {
                    Vec::new()
                },
                gloss_mask: if copy_refs.is_some() {
                    batch.gloss_mask.clone()
                } else {
                    Vec::new()
                },
                src_len: s_len,
                tgt_len: t_len,
                label_smoothing,
                chunk_size: head_chunk_size,
            };
            chunked_factorized_copy_loss(
                &readout.u_flat,
                &embed_low_w,
                &self.out_bias.var(),
                copy_refs,
                spec,
            )?
        };
        if need_align && let Some(attn_bts) = &readout.last_cross_attn {
            let align_loss = guided_alignment_loss(attn_bts, batch, dev)?;
            total = total
                .add(
                    &align_loss
                        .mul_scalar(guided_align_weight)
                        .map_err(map_err)?,
                )
                .map_err(map_err)?;
        }
        Ok(BatchLossOutput {
            loss: total,
            bare_cce_rows,
            total_rows,
        })
    }

    /// Computes length-normalized per-sequence average log-probabilities `[B]` under `no_grad`
    /// in bounded `[head_chunk_size, V]` memory chunks (used by Stage-3 CPO).
    pub fn forward_batch_seq_avg_logprobs(
        &self,
        dev: &Device<B>,
        batch: &TokenizedBatch,
        head_chunk_size: usize,
    ) -> TrainResult<Vec<f32>> {
        no_grad(|| {
            let embed_low_w = self.qat_ffn_or_embed(&self.embed_low)?;
            let readout =
                self.forward_decoder_readout(dev, batch, &embed_low_w, 0.0, false, false, false)?;
            let u_t = readout.u_flat.data().contiguous().map_err(map_err)?;
            let el_t = embed_low_w.data().contiguous().map_err(map_err)?;
            let ob_t = self.out_bias.data().contiguous().map_err(map_err)?;
            let copy_tensors = match &readout.copy_state {
                Some((g, nc)) => Some((
                    g.data().contiguous().map_err(map_err)?,
                    nc.data().contiguous().map_err(map_err)?,
                )),
                None => None,
            };
            let copy_refs = copy_tensors.as_ref().map(|(g, nc)| (g, nc));
            let spec = ChunkedLossSpec {
                tgt_ids: batch.tgt_ids.clone(),
                tok_weights: batch.tok_weights.clone(),
                src_ids: batch.src_ids.clone(),
                gloss_mask: batch.gloss_mask.clone(),
                src_len: batch.src_len,
                tgt_len: batch.tgt_len,
                label_smoothing: 0.0,
                chunk_size: head_chunk_size,
            };
            chunked_seq_avg_logprobs(&u_t, &el_t, &ob_t, copy_refs, &spec, batch.batch_size)
        })
    }

    /// Evaluates the exact length-normalized Stage-3 CPO loss (ALMA-R / SimPO):
    /// `L = mean_i [ -log sigmoid(beta * (avg_lp_w[i] - avg_lp_l[i])) - nll_weight * avg_lp_w[i] ]`,
    /// returning `(cpo_loss, win_acc)`. When `backward` is `true`, accumulates the exact analytical
    /// CPO gradients into all model parameters in bounded `[head_chunk_size, V]` VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cpo_step(
        &self,
        dev: &Device<B>,
        winner: &TokenizedBatch,
        loser: &TokenizedBatch,
        beta: f32,
        nll_weight: f32,
        head_chunk_size: usize,
        backward: bool,
    ) -> TrainResult<(f32, f32)> {
        let b = winner.batch_size;
        if b == 0 || b != loser.batch_size {
            return Err(format!(
                "CPO batch size mismatch: winner={b}, loser={}",
                loser.batch_size
            ));
        }
        let avg_w = self.forward_batch_seq_avg_logprobs(dev, winner, head_chunk_size)?;
        let avg_l = self.forward_batch_seq_avg_logprobs(dev, loser, head_chunk_size)?;

        let mut total_loss = 0.0f64;
        let mut wins = 0usize;
        let mut s_vals = Vec::with_capacity(b);
        for bi in 0..b {
            let diff = avg_w[bi] - avg_l[bi];
            if diff > 0.0 {
                wins += 1;
            }
            let margin = f64::from(beta) * f64::from(diff);
            // Numerically stable `-log sigmoid(margin) = softplus(-margin)`.
            let neg_m = -margin;
            let pref_loss = if neg_m > 20.0 {
                neg_m
            } else if neg_m < -20.0 {
                neg_m.exp()
            } else {
                (1.0 + neg_m.exp()).ln()
            };
            total_loss += pref_loss - f64::from(nll_weight) * f64::from(avg_w[bi]);
            let s_i = (1.0 / (1.0 + margin.exp())) as f32;
            s_vals.push(s_i);
        }
        let cpo_loss = (total_loss / (b as f64)) as f32;
        let win_acc = (wins as f32) / (b as f32);

        if backward {
            let pad_id = i32::from(glossa_core::special::PAD);
            let mut w_batch = winner.clone();
            w_batch.tok_weights.fill(0.0);
            for (bi, &s_i) in s_vals.iter().enumerate() {
                let base = bi * w_batch.tgt_len;
                let valid = (0..w_batch.tgt_len)
                    .filter(|&ti| w_batch.tgt_ids[base + ti] != pad_id)
                    .count()
                    .max(1) as f32;
                let weight = (beta * s_i + nll_weight) / ((b as f32) * valid);
                for ti in 0..w_batch.tgt_len {
                    if w_batch.tgt_ids[base + ti] != pad_id {
                        w_batch.tok_weights[base + ti] = weight;
                    }
                }
            }
            let surr_w = self.forward_batch_loss(dev, &w_batch, 0.0, head_chunk_size)?;
            surr_w.backward().map_err(map_err)?;

            let mut l_batch = loser.clone();
            l_batch.tok_weights.fill(0.0);
            for (bi, &s_i) in s_vals.iter().enumerate() {
                let base = bi * l_batch.tgt_len;
                let valid = (0..l_batch.tgt_len)
                    .filter(|&ti| l_batch.tgt_ids[base + ti] != pad_id)
                    .count()
                    .max(1) as f32;
                let weight = -(beta * s_i) / ((b as f32) * valid);
                for ti in 0..l_batch.tgt_len {
                    if l_batch.tgt_ids[base + ti] != pad_id {
                        l_batch.tok_weights[base + ti] = weight;
                    }
                }
            }
            let surr_l = self.forward_batch_loss(dev, &l_batch, 0.0, head_chunk_size)?;
            surr_l.backward().map_err(map_err)?;
        }

        Ok((cpo_loss, win_acc))
    }

    /// Computes full `[B, T, V]` probability distributions for Gate-3 `glossa-core` parity tests.
    pub fn forward_batch_probs(
        &self,
        dev: &Device<B>,
        batch: &TokenizedBatch,
    ) -> TrainResult<Variable<B>> {
        let embed_low_w = self.qat_ffn_or_embed(&self.embed_low)?;
        let readout =
            self.forward_decoder_readout(dev, batch, &embed_low_w, 0.0, false, false, false)?;
        let b = batch.batch_size;
        let t_len = batch.tgt_len;
        let s_len = batch.src_len;
        let v_size = self.config.vocab_size;
        let n_rows = b * t_len;

        let logits = readout
            .u_flat
            .linear(&embed_low_w, Some(&self.out_bias.var()))
            .map_err(map_err)?; // [B*T, V]
        let logits_f32 = if logits.dtype() != DType::F32 {
            logits.to_dtype(DType::F32).map_err(map_err)?
        } else {
            logits
        };
        let mut probs = logits_f32.softmax(-1).map_err(map_err)?;

        if let Some((g_eff, norm_copy)) = &readout.copy_state {
            let mut copy_src_pos = Vec::new();
            let mut copy_dst_idx = Vec::new();
            for row in 0..n_rows {
                let bi = row / t_len;
                let s_base = bi * s_len;
                for si in 0..s_len {
                    if batch.gloss_mask[s_base + si] > 0.5 {
                        let sid = batch.src_ids[s_base + si].clamp(0, (v_size - 1) as i32) as usize;
                        copy_src_pos.push((row * s_len + si) as i32);
                        copy_dst_idx.push((row * v_size + sid) as i32);
                    }
                }
            }
            if !copy_dst_idx.is_empty() {
                let k_len = copy_dst_idx.len();
                let src_pos_t =
                    Tensor::from_slice_i32(dev, &copy_src_pos, [k_len]).map_err(map_err)?;
                let dst_idx_t =
                    Tensor::from_slice_i32(dev, &copy_dst_idx, [k_len]).map_err(map_err)?;
                let vals = norm_copy
                    .data()
                    .contiguous()
                    .map_err(map_err)?
                    .reshape([n_rows * s_len])
                    .map_err(map_err)?
                    .index_select(0, &src_pos_t)
                    .map_err(map_err)?;
                let p_copy_t = Tensor::zeros(dev, [n_rows * v_size], DType::F32)
                    .map_err(map_err)?
                    .index_add(0, &dst_idx_t, &vals)
                    .map_err(map_err)?
                    .reshape([n_rows, v_size])
                    .map_err(map_err)?;
                let one_minus_g = g_eff.affine(-1.0, 1.0).map_err(map_err)?;
                probs = probs
                    .mul(&one_minus_g)
                    .map_err(map_err)?
                    .add(&Variable::constant(p_copy_t).mul(g_eff).map_err(map_err)?)
                    .map_err(map_err)?;
            }
        }
        probs.reshape([b, t_len, v_size]).map_err(map_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_decoder_readout(
        &self,
        dev: &Device<B>,
        batch: &TokenizedBatch,
        embed_low_w: &Variable<B>,
        dropout: f32,
        training: bool,
        need_guided_align: bool,
        copy_prefix_only: bool,
    ) -> TrainResult<DecoderReadout<B>> {
        let cfg = self.config;
        let b = batch.batch_size;
        let s_len = batch.src_len;
        let t_len = batch.tgt_len;
        let d = cfg.d_model;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let use_drop = training && dropout > 0.0;

        // 1. Batched factorized encoder embeddings: [B, S, d].
        let mut x = self.embed_ids_batched(dev, &batch.src_ids, b, s_len, embed_low_w)?;
        let (cos, sin) = if s_len <= self.rope_cos.dims()[0] {
            (
                self.rope_cos.narrow(0, 0, s_len).map_err(map_err)?,
                self.rope_sin.narrow(0, 0, s_len).map_err(map_err)?,
            )
        } else {
            build_rope_tables(dev, s_len, hd)?
        };
        let src_attn_bias = if batch.src_has_pad {
            Some(
                Tensor::from_slice_f32(dev, &batch.src_attn_bias, [b, 1, 1, s_len])
                    .map_err(map_err)?,
            )
        } else {
            None
        };

        // Pre-prepare QAT-wrapped physical encoder weights once across loop iterations.
        let mut enc_layer_weights = Vec::with_capacity(self.enc_layers.len());
        for layer in &self.enc_layers {
            enc_layer_weights.push((
                self.qat_attn_or_ssru(&layer.qkv_w)?,
                self.qat_attn_or_ssru(&layer.out_w)?,
                self.qat_ffn_or_embed(&layer.ffn_gate_w)?,
                self.qat_ffn_or_embed(&layer.ffn_up_w)?,
                self.qat_ffn_or_embed(&layer.ffn_down_w)?,
            ));
        }

        // 2. Looped Deep Encoder (`enc_loops x enc_phys_layers`).
        for loop_idx in 0..cfg.enc_loops {
            let step_e_f32 = self
                .enc_step_emb
                .var()
                .narrow(0, loop_idx, 1)
                .map_err(map_err)?
                .reshape([1, 1, d])
                .map_err(map_err)?;
            let step_s_f32 = self
                .enc_step_scale
                .var()
                .narrow(0, loop_idx, 1)
                .map_err(map_err)?
                .reshape([1, 1, d])
                .map_err(map_err)?;
            let step_e = if x.dtype() != DType::F32 {
                step_e_f32.to_dtype(x.dtype()).map_err(map_err)?
            } else {
                step_e_f32
            };
            let step_s = if x.dtype() != DType::F32 {
                step_s_f32.to_dtype(x.dtype()).map_err(map_err)?
            } else {
                step_s_f32
            };
            x = x.add(&step_e).map_err(map_err)?;

            for (layer, (qkv_w, out_w, gate_w, up_w, down_w)) in
                self.enc_layers.iter().zip(enc_layer_weights.iter())
            {
                let n1 = rms_norm(&x, Some(&layer.norm1_w.var()), RMS_EPS).map_err(map_err)?;
                let n1_q = self.qat_act(&n1)?;
                let attn_proj = fused_encoder_self_attn(
                    &n1_q,
                    qkv_w,
                    out_w,
                    &cos,
                    &sin,
                    src_attn_bias.as_ref(),
                    h,
                    inv_sqrt_hd,
                )?;
                let attn_proj = if use_drop {
                    attn_proj.dropout(dropout, true).map_err(map_err)?
                } else {
                    attn_proj
                };
                x = x
                    .add(&attn_proj.mul(&step_s).map_err(map_err)?)
                    .map_err(map_err)?;

                let n2 = rms_norm(&x, Some(&layer.norm2_w.var()), RMS_EPS).map_err(map_err)?;
                let n2_q = self.qat_act(&n2)?;
                let ffn = self.apply_swiglu_mlp(&n2_q, gate_w, up_w, down_w)?;
                let ffn = if use_drop {
                    ffn.dropout(dropout, true).map_err(map_err)?
                } else {
                    ffn
                };
                x = x
                    .add(&ffn.mul(&step_s).map_err(map_err)?)
                    .map_err(map_err)?;
            }
        }
        let enc_hidden =
            rms_norm(&x, Some(&self.enc_final_norm.var()), RMS_EPS).map_err(map_err)?;
        // Pre-quantize encoder output once across all decoder layers (matches `glossa-core`).
        let enc_hidden_q = self.qat_act(&enc_hidden)?;

        // 3. Shallow Pointer-SSRU Decoder (`dec_layers`).
        let dec_emb = self.embed_ids_batched(dev, &batch.dec_in_ids, b, t_len, embed_low_w)?; // [B, T, d]
        let mut h_dec = dec_emb.clone();
        let need_copy_attn = cfg.has_copy_gate && batch.batch_has_gloss;
        let need_last_attn = need_copy_attn || need_guided_align;
        let mut last_cross_attn: Option<Variable<B>> = None; // [B, T, S]
        let mut last_ctx_proj: Option<Variable<B>> = None; // [B, T, d]

        for (layer_idx, layer) in self.dec_layers.iter().enumerate() {
            // 3a. Pre-norm + FP32 fused affine recurrence SSRU scan.
            let n1 = rms_norm(&h_dec, Some(&layer.norm1_w.var()), RMS_EPS).map_err(map_err)?;
            let n1_q = self.qat_act(&n1)?;
            let ssru_wf = self.qat_attn_or_ssru(&layer.ssru_wf)?;
            let ssru_wc = self.qat_attn_or_ssru(&layer.ssru_wc)?;
            let f_pre = n1_q
                .linear(&ssru_wf, Some(&layer.ssru_bf.var()))
                .map_err(map_err)?; // [B, T, d]
            let f_all = if f_pre.dtype() != DType::F32 {
                f_pre.to_dtype(DType::F32).map_err(map_err)?
            } else {
                f_pre
            }
            .sigmoid()
            .map_err(map_err)?; // [B, T, d] in FP32
            let c_all = n1_q.linear(&ssru_wc, None).map_err(map_err)?; // [B, T, d]
            let ssru_out = ssru_parallel_scan(&f_all, &c_all)?; // [B, T, d]
            let ssru_out = if use_drop {
                ssru_out.dropout(dropout, true).map_err(map_err)?
            } else {
                ssru_out
            };
            h_dec = h_dec.add(&ssru_out).map_err(map_err)?;

            // 3b. Pre-norm + Zero-Transpose Batched Multi-Head Cross-Attention (`[B, S, H, hd]`).
            let n2 = rms_norm(&h_dec, Some(&layer.norm2_w.var()), RMS_EPS).map_err(map_err)?;
            let n2_q = self.qat_act(&n2)?;
            let cross_q_w = self.qat_attn_or_ssru(&layer.cross_q_w)?;
            let cross_k_w = self.qat_attn_or_ssru(&layer.cross_k_w)?;
            let cross_v_w = self.qat_attn_or_ssru(&layer.cross_v_w)?;
            let cross_o_w = self.qat_attn_or_ssru(&layer.cross_o_w)?;
            let q = n2_q
                .linear(&cross_q_w, None)
                .map_err(map_err)?
                .reshape([b, t_len, h, hd])
                .map_err(map_err)?; // [B, T, H, hd]
            let k = enc_hidden_q
                .linear(&cross_k_w, None)
                .map_err(map_err)?
                .reshape([b, s_len, h, hd])
                .map_err(map_err)?; // [B, S, H, hd]
            let v = enc_hidden_q
                .linear(&cross_v_w, None)
                .map_err(map_err)?
                .reshape([b, s_len, h, hd])
                .map_err(map_err)?; // [B, S, H, hd]

            let is_last_dec = layer_idx + 1 == cfg.dec_layers;
            let ctx = if is_last_dec && need_last_attn {
                let mut scores = bshd_cross_qk_scores(&q, &k, inv_sqrt_hd)?; // [B, H, T, S]
                if let Some(bias) = &src_attn_bias {
                    scores = scores
                        .add(&Variable::constant(bias.clone()))
                        .map_err(map_err)?;
                }
                let attn_w = scores.softmax(-1).map_err(map_err)?; // [B, H, T, S]
                last_cross_attn = Some(attn_w.mean_dim(1, false).map_err(map_err)?); // [B, T, S]
                bshd_cross_pv_apply(&attn_w, &v)?
            } else {
                masked_sdpa_bshd(&q, &k, &v, src_attn_bias.as_ref(), inv_sqrt_hd)?
            };

            let ctx_proj = ctx
                .reshape([b, t_len, d])
                .map_err(map_err)?
                .linear(&cross_o_w, None)
                .map_err(map_err)?;
            let ctx_res = if use_drop {
                ctx_proj.dropout(dropout, true).map_err(map_err)?
            } else {
                ctx_proj.clone()
            };
            h_dec = h_dec.add(&ctx_res).map_err(map_err)?;
            if is_last_dec && need_copy_attn {
                last_ctx_proj = Some(ctx_proj);
            }

            // 3c. Pre-norm + Fused SwiGLU FFN.
            let n3 = rms_norm(&h_dec, Some(&layer.norm3_w.var()), RMS_EPS).map_err(map_err)?;
            let n3_q = self.qat_act(&n3)?;
            let ffn_gate_w = self.qat_ffn_or_embed(&layer.ffn_gate_w)?;
            let ffn_up_w = self.qat_ffn_or_embed(&layer.ffn_up_w)?;
            let ffn_down_w = self.qat_ffn_or_embed(&layer.ffn_down_w)?;
            let ffn = self.apply_swiglu_mlp(&n3_q, &ffn_gate_w, &ffn_up_w, &ffn_down_w)?;
            let ffn = if use_drop {
                ffn.dropout(dropout, true).map_err(map_err)?
            } else {
                ffn
            };
            h_dec = h_dec.add(&ffn).map_err(map_err)?;
        }

        // 4. Final RMSNorm -> Factorized low-rank readout `u = h_final @ embed_proj` (`[B*T, r]`).
        let h_final =
            rms_norm(&h_dec, Some(&self.dec_final_norm.var()), RMS_EPS).map_err(map_err)?;
        let n_rows = b * t_len;
        let u_flat_raw = h_final
            .reshape([n_rows, d])
            .map_err(map_err)?
            .matmul(&self.embed_proj.var())
            .map_err(map_err)?; // [B*T, r]
        let u_flat = self.qat_act(&u_flat_raw)?;

        // 5. Optional Pointer-Copy Gate features (`g_eff: [N_copy, 1]`, `norm_copy: [N_copy, S]`).
        //    When `copy_prefix_only` is true, compute strictly on the gloss prefix `0..gloss_b`
        //    so bare sequences (`gloss_b..B`) skip the `[bare_B, T, 3*d]` cat/linear/sigmoid and
        //    `[bare_B, T, S]` copy-attention graph entirely.
        let gloss_b = if copy_prefix_only {
            batch.bare_suffix_start.min(b)
        } else {
            b
        };
        let copy_state = if need_copy_attn
            && gloss_b > 0
            && let (Some(cg_w), Some(cg_b), Some(attn_bts), Some(ctx_btd)) = (
                &self.copy_gate_w,
                &self.copy_gate_b,
                &last_cross_attn,
                &last_ctx_proj,
            ) {
            let copy_rows = gloss_b * t_len;
            let (h_c, ctx_c, dec_c, attn_c) = if gloss_b < b {
                (
                    h_final.narrow(0, 0, gloss_b).map_err(map_err)?,
                    ctx_btd.narrow(0, 0, gloss_b).map_err(map_err)?,
                    dec_emb.narrow(0, 0, gloss_b).map_err(map_err)?,
                    attn_bts.narrow(0, 0, gloss_b).map_err(map_err)?,
                )
            } else {
                (h_final, ctx_btd.clone(), dec_emb, attn_bts.clone())
            };
            let cat_dtype = h_c.dtype();
            let ctx_c = if ctx_c.dtype() != cat_dtype {
                ctx_c.to_dtype(cat_dtype).map_err(map_err)?
            } else {
                ctx_c
            };
            let dec_c = if dec_c.dtype() != cat_dtype {
                dec_c.to_dtype(cat_dtype).map_err(map_err)?
            } else {
                dec_c
            };
            let feat = Variable::cat(&[&h_c, &ctx_c, &dec_c], -1).map_err(map_err)?; // [gloss_b, T, 3*d]
            let w_row = cg_w.var().reshape([1, 3 * d]).map_err(map_err)?;
            let g_pre = feat.linear(&w_row, Some(&cg_b.var())).map_err(map_err)?;
            let g_raw = if g_pre.dtype() != DType::F32 {
                g_pre.to_dtype(DType::F32).map_err(map_err)?
            } else {
                g_pre
            }
            .sigmoid()
            .map_err(map_err)?; // [gloss_b, T, 1] in FP32
            let all_gloss_active = batch.has_gloss[..gloss_b].iter().all(|&v| v > 0.5);
            let g_eff = if all_gloss_active {
                g_raw.reshape([copy_rows, 1]).map_err(map_err)?
            } else {
                let has_g_t = Variable::constant(
                    Tensor::from_slice_f32(dev, &batch.has_gloss[..gloss_b], [gloss_b, 1, 1])
                        .map_err(map_err)?,
                );
                g_raw
                    .mul(&has_g_t)
                    .map_err(map_err)?
                    .reshape([copy_rows, 1])
                    .map_err(map_err)?
            };

            let mask_t = Variable::constant(
                Tensor::from_slice_f32(
                    dev,
                    &batch.gloss_mask[..gloss_b * s_len],
                    [gloss_b, 1, s_len],
                )
                .map_err(map_err)?,
            );
            let masked_attn = attn_c.mul(&mask_t).map_err(map_err)?; // [gloss_b, T, S]
            let denom = masked_attn
                .sum_dim(-1, true)
                .map_err(map_err)?
                .add_scalar(1e-8)
                .map_err(map_err)?;
            let norm_copy = masked_attn
                .div(&denom)
                .map_err(map_err)?
                .reshape([copy_rows, s_len])
                .map_err(map_err)?;
            Some((g_eff, norm_copy))
        } else {
            None
        };

        Ok(DecoderReadout {
            u_flat,
            copy_state,
            last_cross_attn,
        })
    }

    fn embed_ids_batched(
        &self,
        dev: &Device<B>,
        flat_ids: &[i32],
        batch_size: usize,
        seq_len: usize,
        embed_low_w: &Variable<B>,
    ) -> TrainResult<Variable<B>> {
        let max_id = (self.config.vocab_size - 1) as i32;
        let idx_t = if flat_ids.iter().all(|&id| (0..=max_id).contains(&id)) {
            Tensor::from_slice_i32(dev, flat_ids, [batch_size * seq_len]).map_err(map_err)?
        } else {
            let clamped: Vec<i32> = flat_ids.iter().map(|&id| id.clamp(0, max_id)).collect();
            Tensor::from_slice_i32(dev, &clamped, [batch_size * seq_len]).map_err(map_err)?
        };
        let e_low = embed_low_w.index_select(0, &idx_t).map_err(map_err)?; // [B*L, r]
        e_low
            .linear(&self.embed_proj.var(), None)
            .map_err(map_err)?
            .reshape([batch_size, seq_len, self.config.d_model])
            .map_err(map_err)
    }
}

impl<B: PrimBackend> Module<B> for GlossaTrainModel<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "embed_low"), self.embed_low.clone());
        out.insert(join_prefix(prefix, "embed_proj"), self.embed_proj.clone());
        out.insert(join_prefix(prefix, "out_bias"), self.out_bias.clone());
        out.insert(
            join_prefix(prefix, "enc_step_emb"),
            self.enc_step_emb.clone(),
        );
        out.insert(
            join_prefix(prefix, "enc_step_scale"),
            self.enc_step_scale.clone(),
        );
        for (i, l) in self.enc_layers.iter().enumerate() {
            l.named_parameters(&join_prefix(prefix, &format!("enc.{i}")), out);
        }
        out.insert(
            join_prefix(prefix, "enc_final_norm"),
            self.enc_final_norm.clone(),
        );
        for (i, l) in self.dec_layers.iter().enumerate() {
            l.named_parameters(&join_prefix(prefix, &format!("dec.{i}")), out);
        }
        out.insert(
            join_prefix(prefix, "dec_final_norm"),
            self.dec_final_norm.clone(),
        );
        if let Some(p) = &self.copy_gate_w {
            out.insert(join_prefix(prefix, "copy_gate_w"), p.clone());
        }
        if let Some(p) = &self.copy_gate_b {
            out.insert(join_prefix(prefix, "copy_gate_b"), p.clone());
        }
    }
}

fn build_rope_tables<B: PrimBackend>(
    dev: &Device<B>,
    seq_len: usize,
    head_dim: usize,
) -> TrainResult<(Tensor<B>, Tensor<B>)> {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(seq_len * half);
    let mut sin_v = Vec::with_capacity(seq_len * half);
    let d_f = (half * 2) as f32;
    for pos in 0..seq_len {
        let p_f = pos as f32;
        for i in 0..half {
            let inv_freq = ROPE_THETA.powf(-((2 * i) as f32) / d_f);
            let angle = p_f * inv_freq;
            cos_v.push(angle.cos());
            sin_v.push(angle.sin());
        }
    }
    let cos_t = Tensor::from_slice_f32(dev, &cos_v, [seq_len, half]).map_err(map_err)?;
    let sin_t = Tensor::from_slice_f32(dev, &sin_v, [seq_len, half]).map_err(map_err)?;
    Ok((cos_t, sin_t))
}

fn param_1d<B: PrimBackend>(dev: &Device<B>, data: &[f32]) -> TrainResult<Parameter<B>> {
    Ok(Parameter::new(
        Tensor::from_slice_f32(dev, data, [data.len()]).map_err(map_err)?,
    ))
}

fn param_2d<B: PrimBackend>(
    dev: &Device<B>,
    data: &[f32],
    rows: usize,
    cols: usize,
) -> TrainResult<Parameter<B>> {
    Ok(Parameter::new(
        Tensor::from_slice_f32(dev, data, [rows, cols]).map_err(map_err)?,
    ))
}

fn to_vec<B: PrimBackend>(p: &Parameter<B>) -> TrainResult<Vec<f32>> {
    p.data().to_vec_f32().map_err(map_err)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glossa_core::{AblationPreset, Direction, GlossaTokenizer, special};
    use tensa_cpu::CpuContext;

    use super::*;
    use crate::data::TokenizedExample;

    #[test]
    fn padding_mask_invariance_matches_unpadded_single_example() -> TrainResult<()> {
        let dev = Device::new(Arc::new(CpuContext::new())).map_err(map_err)?;
        let cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        let init_w = GlossaWeights::deterministic_init(cfg, 77);
        let model = GlossaTrainModel::from_weights(&dev, &init_w)?;
        let tok = GlossaTokenizer::minimal(cfg.vocab_size);

        let src_ids = tok.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs. <EOS>");
        let gloss_mask: Vec<f32> = GlossaTokenizer::gloss_span_mask(&src_ids)
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect();
        let ex_short = TokenizedExample {
            src_ids,
            dec_in_ids: vec![special::BOS, 95, 96, 97],
            tgt_ids: vec![95, 96, 97, special::EOS],
            gloss_mask,
        };
        let b_single = TokenizedBatch::collate(std::slice::from_ref(&ex_short))?;
        let loss_single = model
            .forward_batch_loss(&dev, &b_single, 0.05, 8)?
            .data()
            .item_f32()
            .map_err(map_err)?;

        // Pad the exact same example with a longer dummy sequence whose target tokens are masked.
        let mut ex_dummy = TokenizedExample {
            src_ids: tok.encode("<2zh> <CUR> A much longer dummy sentence for padding test. <EOS>"),
            dec_in_ids: vec![special::BOS, 90, 91, 92, 93, 94, 95, 96],
            tgt_ids: vec![special::PAD; 8],
            gloss_mask: Vec::new(),
        };
        ex_dummy.gloss_mask = vec![0.0; ex_dummy.src_ids.len()];
        let b_padded = TokenizedBatch::collate(&[ex_short.clone(), ex_dummy])?;
        assert!(b_padded.src_has_pad);
        let loss_padded = model
            .forward_batch_loss(&dev, &b_padded, 0.05, 8)?
            .data()
            .item_f32()
            .map_err(map_err)?;

        assert!(
            (loss_single - loss_padded).abs() < 1e-4,
            "padding invariance violated: unpadded={loss_single} vs padded={loss_padded}"
        );

        let b_aligned = TokenizedBatch::collate_aligned(&[ex_short], 32, cfg.max_seq_len)?;
        assert_eq!(b_aligned.src_len, 32);
        assert_eq!(b_aligned.tgt_len, 32);
        let loss_aligned = model
            .forward_batch_loss(&dev, &b_aligned, 0.05, 8)?
            .data()
            .item_f32()
            .map_err(map_err)?;
        assert!(
            (loss_single - loss_aligned).abs() < 1e-4,
            "32-aligned padding invariance violated: raw={loss_single} vs aligned={loss_aligned}"
        );
        Ok(())
    }

    #[test]
    fn fused_cce_mixed_gloss_bare_partition_matches_chunked_loss() -> TrainResult<()> {
        let dev = Device::new(Arc::new(CpuContext::new())).map_err(map_err)?;
        let mut cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        cfg.vocab_size = 1024;
        let init_w = GlossaWeights::deterministic_init(cfg, 99);
        let model_cce = GlossaTrainModel::from_weights(&dev, &init_w)?;
        let mut model_ref = GlossaTrainModel::from_weights(&dev, &init_w)?;
        model_ref.train_ops = None;

        let tok = GlossaTokenizer::minimal(cfg.vocab_size);
        let src_gloss = tok.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>");
        let gm_gloss: Vec<f32> = GlossaTokenizer::gloss_span_mask(&src_gloss)
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect();
        let ex_gloss = TokenizedExample {
            src_ids: src_gloss,
            dec_in_ids: vec![special::BOS, 95, 96, 97],
            tgt_ids: vec![95, 96, 97, special::EOS],
            gloss_mask: gm_gloss,
        };
        let src_bare = tok.encode("<2zh> <CUR> Memory safety prevents crashes. <EOS>");
        let ex_bare = TokenizedExample {
            gloss_mask: vec![0.0; src_bare.len()],
            src_ids: src_bare,
            dec_in_ids: vec![special::BOS, 80, 81, 82, 83],
            tgt_ids: vec![80, 81, 82, 83, special::EOS],
        };
        let batch = TokenizedBatch::collate(&[ex_gloss, ex_bare])?;
        assert_eq!(batch.bare_suffix_start, 1);

        let l_cce =
            model_cce.forward_batch_loss_with_options(&dev, &batch, 0.05, 8, 0.0, true, 0.05)?;
        let v_cce = l_cce.data().item_f32().map_err(map_err)?;
        l_cce.backward().map_err(map_err)?;

        let l_ref =
            model_ref.forward_batch_loss_with_options(&dev, &batch, 0.05, 8, 0.0, true, 0.05)?;
        let v_ref = l_ref.data().item_f32().map_err(map_err)?;
        l_ref.backward().map_err(map_err)?;

        assert!(
            (v_cce - v_ref).abs() < 2e-2,
            "FusedAppleCCE mixed-batch loss mismatch: cce={v_cce:.5} vs ref={v_ref:.5}"
        );
        let g_cce = model_cce
            .embed_low
            .grad()
            .expect("cce grad")
            .to_vec_f32()
            .map_err(map_err)?;
        let g_ref = model_ref
            .embed_low
            .grad()
            .expect("ref grad")
            .to_vec_f32()
            .map_err(map_err)?;
        let max_g_diff = g_cce
            .iter()
            .zip(g_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_g_diff < 2e-2,
            "FusedAppleCCE embed_low grad max diff too large: {max_g_diff:.5}"
        );
        Ok(())
    }

    #[test]
    fn partitioned_loss_and_grads_match_unsorted_naive_baseline() -> TrainResult<()> {
        let dev = Device::new(Arc::new(CpuContext::new())).map_err(map_err)?;
        let mut cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        cfg.vocab_size = 1024;
        let init_w = GlossaWeights::deterministic_init(cfg, 2026);
        let tok = GlossaTokenizer::minimal(cfg.vocab_size);

        let mk_gloss = |text: &str, tgts: &[u16]| -> TokenizedExample {
            let src = tok.encode(text);
            let gm: Vec<f32> = GlossaTokenizer::gloss_span_mask(&src)
                .into_iter()
                .map(|b| if b { 1.0 } else { 0.0 })
                .collect();
            let mut dec = vec![special::BOS];
            dec.extend_from_slice(&tgts[..tgts.len() - 1]);
            TokenizedExample {
                src_ids: src,
                dec_in_ids: dec,
                tgt_ids: tgts.to_vec(),
                gloss_mask: gm,
            }
        };
        let mk_bare = |text: &str, tgts: &[u16]| -> TokenizedExample {
            let src = tok.encode(text);
            let mut dec = vec![special::BOS];
            dec.extend_from_slice(&tgts[..tgts.len() - 1]);
            TokenizedExample {
                gloss_mask: vec![0.0; src.len()],
                src_ids: src,
                dec_in_ids: dec,
                tgt_ids: tgts.to_vec(),
            }
        };

        // Intentionally unsorted: [bare, gloss, bare, gloss, bare] (60% bare!).
        let unsorted_examples = vec![
            mk_bare(
                "<2zh> <CUR> Memory safety prevents crashes. <EOS>",
                &[80, 81, 82, special::EOS],
            ),
            mk_gloss(
                "<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>",
                &[95, 96, 97, special::EOS],
            ),
            mk_bare(
                "<2zh> <CUR> Zero copy IO is fast. <EOS>",
                &[70, 71, special::EOS],
            ),
            mk_gloss(
                "<2zh> <CUR> Use <T>mutex<G>互斥锁</T> safely. <EOS>",
                &[88, 89, 90, 91, special::EOS],
            ),
            mk_bare(
                "<2zh> <CUR> Rust compiles cleanly. <EOS>",
                &[60, 61, 62, special::EOS],
            ),
        ];

        // 1. Partitioned batch from `collate_aligned`: bare_suffix_start must be 2 (60% bare!).
        let partitioned = TokenizedBatch::collate_aligned(&unsorted_examples, 8, cfg.max_seq_len)?;
        assert_eq!(partitioned.bare_suffix_start, 2);

        // 2. Construct an unpartitioned baseline batch preserving the original unsorted order
        //    with `bare_suffix_start = B` (100% fallback to naive `chunked_factorized_copy_loss`).
        let mut unpartitioned = partitioned.clone();
        let b = unsorted_examples.len();
        let s = unpartitioned.src_len;
        let t = unpartitioned.tgt_len;
        unpartitioned.src_ids.fill(i32::from(special::PAD));
        unpartitioned.src_attn_bias.fill(-1e9);
        unpartitioned.gloss_mask.fill(0.0);
        unpartitioned.has_gloss.fill(0.0);
        unpartitioned.dec_in_ids.fill(i32::from(special::PAD));
        unpartitioned.tgt_ids.fill(i32::from(special::PAD));
        unpartitioned.tok_weights.fill(0.0);
        unpartitioned.valid_src_lens.clear();
        unpartitioned.valid_tgt_lens.clear();
        unpartitioned.seq_gloss_offsets.clear();
        unpartitioned.seq_gloss_entries.clear();
        let inv_v = 1.0 / (partitioned.valid_tgt_tokens as f32);
        for (bi, ex) in unsorted_examples.iter().enumerate() {
            unpartitioned.valid_src_lens.push(ex.src_ids.len());
            let mut g_any = false;
            for (si, &id) in ex.src_ids.iter().enumerate() {
                unpartitioned.src_ids[bi * s + si] = i32::from(id);
                unpartitioned.src_attn_bias[bi * s + si] = 0.0;
                if ex.gloss_mask[si] > 0.5 {
                    unpartitioned.gloss_mask[bi * s + si] = 1.0;
                    g_any = true;
                }
            }
            if g_any {
                unpartitioned.has_gloss[bi] = 1.0;
            }
            let mut vt = 0usize;
            for ti in 0..ex.tgt_ids.len() {
                unpartitioned.dec_in_ids[bi * t + ti] = i32::from(ex.dec_in_ids[ti]);
                unpartitioned.tgt_ids[bi * t + ti] = i32::from(ex.tgt_ids[ti]);
                if ex.tgt_ids[ti] != special::PAD {
                    unpartitioned.tok_weights[bi * t + ti] = inv_v;
                    vt += 1;
                }
            }
            unpartitioned.valid_tgt_lens.push(vt);
        }
        unpartitioned.bare_suffix_start = b;

        // 3. Exact FP32 parity: partitioned split (copy prefix + bare suffix) vs unsorted naive.
        let mut m_naive = GlossaTrainModel::from_weights(&dev, &init_w)?;
        m_naive.train_ops = None;
        let out_naive = m_naive.forward_batch_loss_with_stats(
            &dev,
            &unpartitioned,
            0.05,
            8,
            0.0,
            true,
            0.05,
        )?;
        assert_eq!(out_naive.bare_cce_rows, 0);
        let l_naive = out_naive.loss.data().item_f32().map_err(map_err)?;
        out_naive.loss.backward().map_err(map_err)?;

        let mut m_part_fp32 = GlossaTrainModel::from_weights(&dev, &init_w)?;
        m_part_fp32.train_ops = None;
        let out_part_fp32 = m_part_fp32.forward_batch_loss_with_stats(
            &dev,
            &partitioned,
            0.05,
            8,
            0.0,
            true,
            0.05,
        )?;
        let l_part_fp32 = out_part_fp32.loss.data().item_f32().map_err(map_err)?;
        out_part_fp32.loss.backward().map_err(map_err)?;

        assert!(
            (l_naive - l_part_fp32).abs() < 1e-4,
            "partitioned FP32 loss mismatch: part={l_part_fp32:.6} vs naive={l_naive:.6}"
        );
        let mut named_naive = BTreeMap::new();
        let mut named_part = BTreeMap::new();
        m_naive.named_parameters("", &mut named_naive);
        m_part_fp32.named_parameters("", &mut named_part);
        for (name, p_n) in &named_naive {
            let gn = p_n
                .grad()
                .expect("naive grad")
                .to_vec_f32()
                .map_err(map_err)?;
            let gp = named_part[name]
                .grad()
                .expect("part grad")
                .to_vec_f32()
                .map_err(map_err)?;
            let diff = gn
                .iter()
                .zip(gp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-4,
                "partitioned FP32 grad mismatch on {name}: max_diff={diff:.6}"
            );
        }

        // 4. FusedAppleCceFn fast-path routing check (60% of rows hit CCE!) + BF16 numerical parity.
        let m_cce = GlossaTrainModel::from_weights(&dev, &init_w)?;
        let out_cce =
            m_cce.forward_batch_loss_with_stats(&dev, &partitioned, 0.05, 8, 0.0, true, 0.05)?;
        assert_eq!(out_cce.bare_cce_rows, 3 * t);
        assert_eq!(out_cce.total_rows, 5 * t);
        let l_cce = out_cce.loss.data().item_f32().map_err(map_err)?;
        out_cce.loss.backward().map_err(map_err)?;
        assert!(
            (l_cce - l_naive).abs() < 2e-2,
            "partitioned FusedAppleCCE loss mismatch: cce={l_cce:.5} vs naive={l_naive:.5}"
        );
        let g_el_cce = m_cce
            .embed_low
            .grad()
            .expect("cce embed_low grad")
            .to_vec_f32()
            .map_err(map_err)?;
        let g_el_naive = m_naive
            .embed_low
            .grad()
            .expect("naive embed_low grad")
            .to_vec_f32()
            .map_err(map_err)?;
        let max_g_diff = g_el_cce
            .iter()
            .zip(g_el_naive.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_g_diff < 2e-2,
            "partitioned FusedAppleCCE embed_low grad diff too large: {max_g_diff:.5}"
        );
        Ok(())
    }

    #[test]
    fn qat_q4_g64_modes_quantize_forward_and_backprop_all_params() -> TrainResult<()> {
        let dev = Device::new(Arc::new(CpuContext::new())).map_err(map_err)?;
        let mut cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        // Set `embed_rank = 64` so `embed_low`, FFN, and attn/SSRU 2D weights all satisfy K % 64 == 0.
        cfg.embed_rank = 64;
        cfg.d_model = 64;
        cfg.d_ff = 128;
        let init_w = GlossaWeights::deterministic_init(cfg, 303);
        let tok = GlossaTokenizer::minimal(cfg.vocab_size);

        let src_gloss = tok.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>");
        let gm_gloss: Vec<f32> = GlossaTokenizer::gloss_span_mask(&src_gloss)
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect();
        let ex_gloss = TokenizedExample {
            src_ids: src_gloss,
            dec_in_ids: vec![special::BOS, 95, 96, 97],
            tgt_ids: vec![95, 96, 97, special::EOS],
            gloss_mask: gm_gloss,
        };
        let batch = TokenizedBatch::collate(&[ex_gloss])?;

        let m_off = GlossaTrainModel::from_weights(&dev, &init_w)?;
        let m_ffn =
            GlossaTrainModel::from_weights(&dev, &init_w)?.with_qat_mode(QatMode::Q4G64FfnEmbed);
        let m_all =
            GlossaTrainModel::from_weights(&dev, &init_w)?.with_qat_mode(QatMode::Q4G64All2D);

        let l_off = m_off
            .forward_batch_loss(&dev, &batch, 0.05, 8)?
            .data()
            .item_f32()
            .map_err(map_err)?;
        let l_ffn_var = m_ffn.forward_batch_loss(&dev, &batch, 0.05, 8)?;
        let l_ffn = l_ffn_var.data().item_f32().map_err(map_err)?;
        l_ffn_var.backward().map_err(map_err)?;

        let l_all_var = m_all.forward_batch_loss(&dev, &batch, 0.05, 8)?;
        let l_all = l_all_var.data().item_f32().map_err(map_err)?;
        l_all_var.backward().map_err(map_err)?;

        assert!(l_ffn.is_finite() && l_all.is_finite());
        assert!(
            (l_ffn - l_off).abs() > 1e-5,
            "Q4G64FfnEmbed must perturb forward loss relative to FP32: off={l_off} ffn={l_ffn}"
        );
        assert!(
            (l_all - l_ffn).abs() > 1e-5,
            "Q4G64All2D must additionally quantize attn/SSRU weights: ffn={l_ffn} all={l_all}"
        );

        for (label, model) in [("q4-g64", &m_ffn), ("q4-all-2d", &m_all)] {
            let mut named = BTreeMap::new();
            model.named_parameters("", &mut named);
            for (name, p) in &named {
                let g = p
                    .grad()
                    .ok_or_else(|| format!("{label}: missing grad on {name}"))?
                    .to_vec_f32()
                    .map_err(map_err)?;
                assert!(
                    g.iter().all(|x| x.is_finite()),
                    "{label}: non-finite grad on {name}"
                );
                let max_g = g.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                assert!(max_g > 0.0, "{label}: zero grad on {name}");
            }
        }
        Ok(())
    }

    #[test]
    fn warm_expand_2l_to_4l_preserves_parent_weights_and_initial_loss() -> TrainResult<()> {
        let dev = Device::new(Arc::new(CpuContext::new())).map_err(map_err)?;
        let cfg_2l = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        let mut cfg_4l = cfg_2l;
        cfg_4l.dec_layers = 4;
        cfg_4l.max_seq_len = 320;

        let parent_w = GlossaWeights::deterministic_init(cfg_2l, 515);
        let (expanded_w, did_expand) = adapt_init_weights(parent_w.clone(), cfg_4l, 999)?;
        assert!(did_expand);
        assert_eq!(expanded_w.config, cfg_4l);
        assert_eq!(expanded_w.dec_layers.len(), 4);

        // Shared weights, encoder layers, and dec_layers[0..2] must copy verbatim.
        assert_eq!(expanded_w.embed_low, parent_w.embed_low);
        assert_eq!(expanded_w.embed_proj, parent_w.embed_proj);
        assert_eq!(expanded_w.out_bias, parent_w.out_bias);
        assert_eq!(expanded_w.enc_layers[0].qkv_w, parent_w.enc_layers[0].qkv_w);
        assert_eq!(
            expanded_w.dec_layers[0].cross_o_w,
            parent_w.dec_layers[0].cross_o_w
        );
        assert_eq!(
            expanded_w.dec_layers[1].ffn_down_w,
            parent_w.dec_layers[1].ffn_down_w
        );

        // Newly appended dec_layers[2..4] have near-zero residual output projections (1e-4 scale).
        for (idx, l) in expanded_w.dec_layers.iter().enumerate().skip(2) {
            let max_cross_o = l.cross_o_w.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let max_ffn_down = l.ffn_down_w.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let max_ssru_wc = l.ssru_wc.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let max_ffn_gate = l.ffn_gate_w.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert!(
                max_cross_o < 1e-4,
                "layer {idx} cross_o_w too large: {max_cross_o}"
            );
            assert!(
                max_ffn_down < 1e-4,
                "layer {idx} ffn_down_w too large: {max_ffn_down}"
            );
            assert!(
                max_ssru_wc < 1e-4,
                "layer {idx} ssru_wc too large: {max_ssru_wc}"
            );
            assert!(
                max_ffn_gate > 1e-2,
                "layer {idx} ffn_gate_w should remain normal init"
            );
        }

        // Initial forward loss on a bare batch must closely match the 2L parent (no loss spike).
        let tok = GlossaTokenizer::minimal(cfg_2l.vocab_size);
        let src_bare = tok.encode("<2zh> <CUR> Memory safety prevents crashes. <EOS>");
        let ex_bare = TokenizedExample {
            gloss_mask: vec![0.0; src_bare.len()],
            src_ids: src_bare,
            dec_in_ids: vec![special::BOS, 80, 81, 82, 83],
            tgt_ids: vec![80, 81, 82, 83, special::EOS],
        };
        let batch = TokenizedBatch::collate(&[ex_bare])?;

        let m_2l = GlossaTrainModel::from_weights(&dev, &parent_w)?;
        let m_4l = GlossaTrainModel::from_weights(&dev, &expanded_w)?;
        let loss_2l = m_2l
            .forward_batch_loss(&dev, &batch, 0.05, 8)?
            .data()
            .item_f32()
            .map_err(map_err)?;
        let loss_4l_var = m_4l.forward_batch_loss(&dev, &batch, 0.05, 8)?;
        let loss_4l = loss_4l_var.data().item_f32().map_err(map_err)?;
        assert!(
            (loss_4l - loss_2l).abs() < 5e-3,
            "2L->4L zero-residual warm expansion caused loss spike: 2L={loss_2l:.5} vs 4L={loss_4l:.5}"
        );

        // Verify all 4 decoder layers receive non-zero finite gradients in backward.
        loss_4l_var.backward().map_err(map_err)?;
        for (idx, layer) in m_4l.dec_layers.iter().enumerate() {
            let g_down = layer
                .ffn_down_w
                .grad()
                .expect("dec ffn_down grad")
                .to_vec_f32()
                .map_err(map_err)?;
            let max_g = g_down.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert!(
                max_g > 0.0 && max_g.is_finite(),
                "dec.{idx}.ffn_down_w grad={max_g}"
            );
        }

        // Shrinking dec_layers or changing d_model must be rejected.
        let mut bad_cfg = cfg_2l;
        bad_cfg.dec_layers = 1;
        assert!(adapt_init_weights(parent_w.clone(), bad_cfg, 1).is_err());
        let mut bad_d = cfg_2l;
        bad_d.d_model = 128;
        assert!(adapt_init_weights(parent_w, bad_d, 1).is_err());
        Ok(())
    }

    #[test]
    fn qat_act_i8_perturbs_forward_loss_and_backprops_all_params() -> TrainResult<()> {
        let dev = Device::new(Arc::new(CpuContext::new())).map_err(map_err)?;
        let mut cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        cfg.embed_rank = 64;
        cfg.d_model = 64;
        cfg.d_ff = 128;
        let init_w = GlossaWeights::deterministic_init(cfg, 606);
        let tok = GlossaTokenizer::minimal(cfg.vocab_size);

        let src_gloss = tok.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>");
        let gm_gloss: Vec<f32> = GlossaTokenizer::gloss_span_mask(&src_gloss)
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect();
        let ex_gloss = TokenizedExample {
            src_ids: src_gloss,
            dec_in_ids: vec![special::BOS, 95, 96, 97],
            tgt_ids: vec![95, 96, 97, special::EOS],
            gloss_mask: gm_gloss,
        };
        let batch = TokenizedBatch::collate(&[ex_gloss])?;

        let m_w4_only = GlossaTrainModel::from_weights(&dev, &init_w)?
            .with_qat_mode(QatMode::Q4G64All2D)
            .with_qat_act_i8(false);
        let m_w4a8 = GlossaTrainModel::from_weights(&dev, &init_w)?
            .with_qat_mode(QatMode::Q4G64All2D)
            .with_qat_act_i8(true);

        let l_w4 = m_w4_only
            .forward_batch_loss(&dev, &batch, 0.05, 8)?
            .data()
            .item_f32()
            .map_err(map_err)?;
        let l_w4a8_var = m_w4a8.forward_batch_loss(&dev, &batch, 0.05, 8)?;
        let l_w4a8 = l_w4a8_var.data().item_f32().map_err(map_err)?;
        l_w4a8_var.backward().map_err(map_err)?;

        assert!(l_w4.is_finite() && l_w4a8.is_finite());
        assert!(
            (l_w4a8 - l_w4).abs() > 1e-6,
            "with_qat_act_i8(true) must perturb forward loss relative to false: w4={l_w4} w4a8={l_w4a8}"
        );

        let mut named = BTreeMap::new();
        m_w4a8.named_parameters("", &mut named);
        for (name, p) in &named {
            let g = p
                .grad()
                .ok_or_else(|| format!("W4A8: missing grad on {name}"))?
                .to_vec_f32()
                .map_err(map_err)?;
            assert!(
                g.iter().all(|x| x.is_finite()),
                "W4A8: non-finite grad on {name}"
            );
            let max_g = g.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert!(max_g > 0.0, "W4A8: zero grad on {name}");
        }
        Ok(())
    }

    #[test]
    fn amp_bf16_autocast_forward_backward_step_and_epoch_bump_work_with_and_without_qat()
    -> TrainResult<()> {
        use tensa_core::amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch};
        use tensa_optim::{AdamW, Optimizer, ParamGroup};

        use crate::ops::clip_grad_norm_fast;

        let dev = Device::new(Arc::new(CpuContext::new())).map_err(map_err)?;
        let mut cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        cfg.vocab_size = 1024;
        cfg.embed_rank = 64;
        cfg.d_model = 64;
        cfg.d_ff = 128;
        let init_w = GlossaWeights::deterministic_init(cfg, 808);
        let tok = GlossaTokenizer::minimal(cfg.vocab_size);

        let src_gloss = tok.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>");
        let gm_gloss: Vec<f32> = GlossaTokenizer::gloss_span_mask(&src_gloss)
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect();
        let ex_gloss = TokenizedExample {
            src_ids: src_gloss,
            dec_in_ids: vec![special::BOS, 95, 96, 97],
            tgt_ids: vec![95, 96, 97, special::EOS],
            gloss_mask: gm_gloss,
        };
        let src_bare = tok.encode("<2zh> <CUR> Memory safety prevents crashes. <EOS>");
        let ex_bare = TokenizedExample {
            gloss_mask: vec![0.0; src_bare.len()],
            src_ids: src_bare,
            dec_in_ids: vec![special::BOS, 80, 81, 82, 83],
            tgt_ids: vec![80, 81, 82, 83, special::EOS],
        };
        // Mixed gloss + bare batch exercises BOTH `ChunkedFactorizedCopyLossFn` AND `FusedAppleCceFn`
        // AND `guided_alignment_loss` AND padding masks under `AutocastPolicy::Bf16`.
        let batch = TokenizedBatch::collate(&[ex_gloss, ex_bare])?;
        assert_eq!(batch.bare_suffix_start, 1);

        for (label, qat_mode, qat_act_i8) in [
            ("amp_bf16_fp", QatMode::Off, false),
            ("amp_bf16_w4a8_qat", QatMode::Q4G64All2D, true),
        ] {
            let model = GlossaTrainModel::from_weights(&dev, &init_w)?
                .with_qat_mode(qat_mode)
                .with_qat_act_i8(qat_act_i8);
            let mut named = BTreeMap::new();
            model.named_parameters("", &mut named);
            let params: Vec<Parameter<CpuContext>> = named.values().cloned().collect();
            let mut opt = AdamW::new(ParamGroup::split_decay_groups(params.clone(), 3e-3, 0.01));

            // Step 1 under BF16 autocast: forward + backward.
            let loss1_val = {
                let _guard = AutocastGuard::enter(AutocastPolicy::Bf16);
                let out1 =
                    model.forward_batch_loss_with_stats(&dev, &batch, 0.05, 8, 0.0, true, 0.05)?;
                assert!(
                    out1.bare_cce_rows > 0,
                    "{label}: expected FusedAppleCceFn to run on bare suffix"
                );
                let lv = out1.loss.data().item_f32().map_err(map_err)?;
                assert!(lv.is_finite(), "{label}: non-finite step-1 loss {lv}");
                out1.loss.backward().map_err(map_err)?;
                lv
            };

            // Verify EVERY trainable parameter received a finite, non-zero FP32 master gradient.
            for (name, p) in &named {
                let g = p
                    .grad()
                    .ok_or_else(|| format!("{label}: missing grad on {name}"))?;
                assert_eq!(
                    g.dtype(),
                    DType::F32,
                    "{label}: expected FP32 master grad on {name}, got {:?}",
                    g.dtype()
                );
                let gv = g.to_vec_f32().map_err(map_err)?;
                assert!(
                    gv.iter().all(|x| x.is_finite()),
                    "{label}: non-finite grad on {name}"
                );
                let max_g = gv.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                assert!(max_g > 0.0, "{label}: zero grad on {name}");
            }

            // FP32 clip + AdamW step + bump_autocast_epoch().
            let gnorm = clip_grad_norm_fast(&params, 1.0)?;
            assert!(gnorm.is_finite(), "{label}: non-finite grad norm {gnorm}");
            opt.step().map_err(map_err)?;
            bump_autocast_epoch();
            opt.zero_grad();

            // Step 2 under BF16 autocast: must see updated weights & strictly lower loss.
            let loss2_val = {
                let _guard = AutocastGuard::enter(AutocastPolicy::Bf16);
                let out2 =
                    model.forward_batch_loss_with_stats(&dev, &batch, 0.05, 8, 0.0, true, 0.05)?;
                let lv = out2.loss.data().item_f32().map_err(map_err)?;
                assert!(lv.is_finite(), "{label}: non-finite step-2 loss {lv}");
                out2.loss.backward().map_err(map_err)?;
                lv
            };

            assert!(
                loss2_val < loss1_val,
                "{label}: expected strictly lower BF16 loss on step 2: {loss1_val:.5} -> {loss2_val:.5}"
            );
            for (name, p) in &named {
                let g = p
                    .grad()
                    .ok_or_else(|| format!("{label}: missing step-2 grad on {name}"))?;
                assert_eq!(g.dtype(), DType::F32);
                let gv = g.to_vec_f32().map_err(map_err)?;
                assert!(
                    gv.iter().all(|x| x.is_finite()),
                    "{label}: non-finite step-2 grad on {name}"
                );
            }
        }
        Ok(())
    }
}
