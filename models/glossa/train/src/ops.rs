//! Custom GPU-fused differentiable super-ops for `glossa-train` (`tensa 0.21+`):
//! - [`masked_sdpa`]: Batched 4D SDPA with optional additive padding bias, BF16 Tensor Core GEMMs
//!   under `AutocastPolicy::Bf16`, and single-kernel FP32 `Tensor::softmax_bwd`.
//! - [`ssru_parallel_scan`]: Single-kernel FP32 fused affine recurrence scan for the Glossa SSRU
//!   recurrence `s_t = f_t * s_{t-1} + (1 - f_t) * c_t` with exact reverse-scan backward.
//! - [`chunked_factorized_copy_loss`]: Memory-bounded chunked factorized output head +
//!   Pointer-Copy Gate + label-smoothed NLL loss (BF16 Tensor Core projection + FP32 logits/loss)
//!   so `[B, T, 16000]` is never materialized across the full batch.
//! - [`clip_grad_norm_fast`]: Single-synchronization global L2 gradient clipping across all
//!   model parameters (1 GPU sync per step instead of `N_params` syncs).

use tensa_autograd::{
    CustomFunction, FunctionCtx, Variable, apply_custom, autocast_compute_dtype, autocast_var,
    cached_autocast_tensor, is_grad_enabled, no_grad,
};
use tensa_core::DType;
use tensa_nn::Parameter;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{data::TokenizedBatch, model::TrainResult};

fn map_err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn ensure_f32<B: PrimBackend>(t: &Tensor<B>) -> tensa_tensor::Result<Tensor<B>> {
    if t.dtype() == DType::F32 {
        t.contiguous()
    } else {
        t.to_dtype(DType::F32)?.contiguous()
    }
}

fn ensure_dtype<B: PrimBackend>(t: &Tensor<B>, target: DType) -> tensa_tensor::Result<Tensor<B>> {
    if t.dtype() == target {
        t.contiguous()
    } else {
        t.to_dtype(target)?.contiguous()
    }
}

// ================================================================================================
// 1. Batched Masked SDPA with fused `Tensor::softmax_bwd`
// ================================================================================================

#[derive(Debug)]
struct MaskedSdpaFn<B: PrimBackend> {
    attn_bias: Option<Tensor<B>>,
    scale: f32,
    save_for_bwd: bool,
}

impl<B: PrimBackend> CustomFunction<B> for MaskedSdpaFn<B> {
    fn name(&self) -> &'static str {
        "GlossaMaskedSdpa"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let q = inputs[0].contiguous()?;
        let k = inputs[1].contiguous()?;
        let v = inputs[2].contiguous()?;
        let is_bf16 =
            q.dtype() == DType::BF16 && k.dtype() == DType::BF16 && v.dtype() == DType::BF16;

        let mut scores = if is_bf16 {
            q.matmul_transposed_scaled_f32_out(&k, false, true, self.scale)?
        } else {
            q.matmul_transposed_scaled(&k, false, true, self.scale)?
        };
        if let Some(bias) = &self.attn_bias {
            scores = scores.add(bias)?;
        }
        let probs_f32 = scores.softmax(-1)?;
        let probs_mm = if is_bf16 {
            probs_f32.to_dtype(DType::BF16)?
        } else {
            probs_f32.clone()
        };
        let out = probs_mm.matmul(&v)?;
        if self.save_for_bwd {
            ctx.save_for_backward(vec![q, k, v, probs_f32]);
        }
        Ok(out)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let q = &saved[0];
        let k = &saved[1];
        let v = &saved[2];
        let probs_f32 = &saved[3];
        let is_bf16 = q.dtype() == DType::BF16;

        let g = if is_bf16 {
            ensure_dtype(grad_output.data(), DType::BF16)?
        } else {
            grad_output.data().contiguous()?
        };
        let probs_mm = if is_bf16 {
            probs_f32.to_dtype(DType::BF16)?
        } else {
            probs_f32.clone()
        };
        let dv = probs_mm.matmul_transposed(&g, true, false)?;
        let dp = if is_bf16 {
            g.matmul_transposed_scaled_f32_out(v, false, true, 1.0)?
        } else {
            g.matmul_transposed(v, false, true)?
        };
        let ds_f32 = Tensor::softmax_bwd(&dp, probs_f32, self.scale)?;
        let ds_mm = if is_bf16 {
            ds_f32.to_dtype(DType::BF16)?
        } else {
            ds_f32
        };
        let dq = ds_mm.matmul(k)?;
        let dk = ds_mm.matmul_transposed(q, true, false)?;

        Ok(vec![
            Some(Variable::constant(dq)),
            Some(Variable::constant(dk)),
            Some(Variable::constant(dv)),
        ])
    }
}

/// Differentiable batched 4D SDPA (`[B, H, S_q, hd]` x `[B, H, S_kv, hd]`) with optional
/// additive padding bias `[B, 1, 1, S_kv]` and fused `Tensor::softmax_bwd`.
#[allow(dead_code)]
pub fn masked_sdpa<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    attn_bias: Option<&Tensor<B>>,
    scale: f32,
) -> TrainResult<Variable<B>> {
    let (q_in, k_in, v_in) = if autocast_compute_dtype() == Some(DType::BF16) {
        (
            autocast_var(q, DType::BF16).map_err(map_err)?,
            autocast_var(k, DType::BF16).map_err(map_err)?,
            autocast_var(v, DType::BF16).map_err(map_err)?,
        )
    } else {
        (q.clone(), k.clone(), v.clone())
    };
    let save_for_bwd =
        is_grad_enabled() && (q_in.requires_grad() || k_in.requires_grad() || v_in.requires_grad());
    apply_custom(
        MaskedSdpaFn {
            attn_bias: attn_bias.cloned(),
            scale,
            save_for_bwd,
        },
        &[&q_in, &k_in, &v_in],
    )
    .map_err(map_err)
}

#[derive(Debug)]
struct MaskedSdpaBshdFn<B: PrimBackend> {
    attn_bias: Option<Tensor<B>>,
    scale: f32,
    save_for_bwd: bool,
}

impl<B: PrimBackend> CustomFunction<B> for MaskedSdpaBshdFn<B> {
    fn name(&self) -> &'static str {
        "GlossaMaskedSdpaBshd"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let q = inputs[0].contiguous()?; // [B, T, H, hd]
        let k = inputs[1].contiguous()?; // [B, S, H, hd]
        let v = inputs[2].contiguous()?; // [B, S, H, hd]
        let is_bf16 =
            q.dtype() == DType::BF16 && k.dtype() == DType::BF16 && v.dtype() == DType::BF16;
        let (b, t, h, hd) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let s = k.dims()[1];
        let q_bhr = (t * h * hd, hd, h * hd);
        let k_bhr = (s * h * hd, hd, h * hd);
        let p_bhr = (h * t * s, t * s, s);

        let mut scores = if is_bf16 {
            q.bmm_strided_f32_out(
                &k,
                [b, h, t, s],
                b,
                h,
                t,
                s,
                hd,
                false,
                true,
                q_bhr,
                k_bhr,
                p_bhr,
                self.scale,
            )?
        } else {
            q.bmm_strided(
                &k,
                [b, h, t, s],
                b,
                h,
                t,
                s,
                hd,
                false,
                true,
                q_bhr,
                k_bhr,
                p_bhr,
                self.scale,
            )?
        };
        if let Some(bias) = &self.attn_bias {
            scores = scores.add(bias)?;
        }
        let probs_f32 = scores.softmax(-1)?;
        let probs_mm = if is_bf16 {
            probs_f32.to_dtype(DType::BF16)?
        } else {
            probs_f32.clone()
        };
        let out = probs_mm.bmm_strided(
            &v,
            [b, t, h, hd],
            b,
            h,
            t,
            hd,
            s,
            false,
            false,
            p_bhr,
            k_bhr,
            q_bhr,
            1.0,
        )?;
        if self.save_for_bwd {
            ctx.save_for_backward(vec![q, k, v, probs_f32]);
        }
        Ok(out)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let q = &saved[0];
        let k = &saved[1];
        let v = &saved[2];
        let probs_f32 = &saved[3];
        let is_bf16 = q.dtype() == DType::BF16;
        let (b, t, h, hd) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let s = k.dims()[1];
        let q_bhr = (t * h * hd, hd, h * hd);
        let k_bhr = (s * h * hd, hd, h * hd);
        let p_bhr = (h * t * s, t * s, s);

        let g = if is_bf16 {
            ensure_dtype(grad_output.data(), DType::BF16)?
        } else {
            grad_output.data().contiguous()?
        };
        let probs_mm = if is_bf16 {
            probs_f32.to_dtype(DType::BF16)?
        } else {
            probs_f32.clone()
        };
        let dv = probs_mm.bmm_strided(
            &g,
            [b, s, h, hd],
            b,
            h,
            s,
            hd,
            t,
            true,
            false,
            p_bhr,
            q_bhr,
            k_bhr,
            1.0,
        )?;
        let dp = if is_bf16 {
            g.bmm_strided_f32_out(
                v,
                [b, h, t, s],
                b,
                h,
                t,
                s,
                hd,
                false,
                true,
                q_bhr,
                k_bhr,
                p_bhr,
                1.0,
            )?
        } else {
            g.bmm_strided(
                v,
                [b, h, t, s],
                b,
                h,
                t,
                s,
                hd,
                false,
                true,
                q_bhr,
                k_bhr,
                p_bhr,
                1.0,
            )?
        };
        let ds_f32 = Tensor::softmax_bwd(&dp, probs_f32, self.scale)?;
        let ds_mm = if is_bf16 {
            ds_f32.to_dtype(DType::BF16)?
        } else {
            ds_f32
        };
        let dq = ds_mm.bmm_strided(
            k,
            [b, t, h, hd],
            b,
            h,
            t,
            hd,
            s,
            false,
            false,
            p_bhr,
            k_bhr,
            q_bhr,
            1.0,
        )?;
        let dk = ds_mm.bmm_strided(
            q,
            [b, s, h, hd],
            b,
            h,
            s,
            hd,
            t,
            true,
            false,
            p_bhr,
            q_bhr,
            k_bhr,
            1.0,
        )?;
        Ok(vec![
            Some(Variable::constant(dq)),
            Some(Variable::constant(dk)),
            Some(Variable::constant(dv)),
        ])
    }
}

/// Zero-transpose batched 4D SDPA directly in `[B, S, H, hd]` layout (`q: [B, T, H, hd]`,
/// `k, v: [B, S, H, hd] -> [B, T, H, hd]`) using `bmm_strided` + fused `Tensor::softmax_bwd`.
pub fn masked_sdpa_bshd<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    attn_bias: Option<&Tensor<B>>,
    scale: f32,
) -> TrainResult<Variable<B>> {
    let (q_in, k_in, v_in) = if autocast_compute_dtype() == Some(DType::BF16) {
        (
            autocast_var(q, DType::BF16).map_err(map_err)?,
            autocast_var(k, DType::BF16).map_err(map_err)?,
            autocast_var(v, DType::BF16).map_err(map_err)?,
        )
    } else {
        (q.clone(), k.clone(), v.clone())
    };
    let save_for_bwd =
        is_grad_enabled() && (q_in.requires_grad() || k_in.requires_grad() || v_in.requires_grad());
    apply_custom(
        MaskedSdpaBshdFn {
            attn_bias: attn_bias.cloned(),
            scale,
            save_for_bwd,
        },
        &[&q_in, &k_in, &v_in],
    )
    .map_err(map_err)
}

#[derive(Debug)]
struct BshdCrossQkFn {
    scale: f32,
    save_for_bwd: bool,
}

impl<B: PrimBackend> CustomFunction<B> for BshdCrossQkFn {
    fn name(&self) -> &'static str {
        "GlossaBshdCrossQk"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let q = inputs[0].contiguous()?; // [B, T, H, hd]
        let k = inputs[1].contiguous()?; // [B, S, H, hd]
        let is_bf16 = q.dtype() == DType::BF16 && k.dtype() == DType::BF16;
        let (b, t, h, hd) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let s = k.dims()[1];
        let q_bhr = (t * h * hd, hd, h * hd);
        let k_bhr = (s * h * hd, hd, h * hd);
        let p_bhr = (h * t * s, t * s, s);
        let scores = if is_bf16 {
            q.bmm_strided_f32_out(
                &k,
                [b, h, t, s],
                b,
                h,
                t,
                s,
                hd,
                false,
                true,
                q_bhr,
                k_bhr,
                p_bhr,
                self.scale,
            )?
        } else {
            q.bmm_strided(
                &k,
                [b, h, t, s],
                b,
                h,
                t,
                s,
                hd,
                false,
                true,
                q_bhr,
                k_bhr,
                p_bhr,
                self.scale,
            )?
        };
        if self.save_for_bwd {
            ctx.save_for_backward(vec![q, k]);
        }
        Ok(scores)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let q = &saved[0];
        let k = &saved[1];
        let is_bf16 = q.dtype() == DType::BF16;
        let (b, t, h, hd) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let s = k.dims()[1];
        let q_bhr = (t * h * hd, hd, h * hd);
        let k_bhr = (s * h * hd, hd, h * hd);
        let p_bhr = (h * t * s, t * s, s);
        let ds = if is_bf16 {
            ensure_dtype(grad_output.data(), DType::BF16)?
        } else {
            grad_output.data().contiguous()?
        };
        let dq = ds.bmm_strided(
            k,
            [b, t, h, hd],
            b,
            h,
            t,
            hd,
            s,
            false,
            false,
            p_bhr,
            k_bhr,
            q_bhr,
            self.scale,
        )?;
        let dk = ds.bmm_strided(
            q,
            [b, s, h, hd],
            b,
            h,
            s,
            hd,
            t,
            true,
            false,
            p_bhr,
            q_bhr,
            k_bhr,
            self.scale,
        )?;
        Ok(vec![
            Some(Variable::constant(dq)),
            Some(Variable::constant(dk)),
        ])
    }
}

/// Zero-transpose cross-attention QK^T * scale (`q: [B, T, H, hd]`, `k: [B, S, H, hd]` -> `[B, H, T, S]`).
pub fn bshd_cross_qk_scores<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    scale: f32,
) -> TrainResult<Variable<B>> {
    let (q_in, k_in) = if autocast_compute_dtype() == Some(DType::BF16) {
        (
            autocast_var(q, DType::BF16).map_err(map_err)?,
            autocast_var(k, DType::BF16).map_err(map_err)?,
        )
    } else {
        (q.clone(), k.clone())
    };
    let save_for_bwd = is_grad_enabled() && (q_in.requires_grad() || k_in.requires_grad());
    apply_custom(
        BshdCrossQkFn {
            scale,
            save_for_bwd,
        },
        &[&q_in, &k_in],
    )
    .map_err(map_err)
}

#[derive(Debug)]
struct BshdCrossPvFn {
    save_for_bwd: bool,
}

impl<B: PrimBackend> CustomFunction<B> for BshdCrossPvFn {
    fn name(&self) -> &'static str {
        "GlossaBshdCrossPv"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let probs_orig = inputs[0].contiguous()?; // [B, H, T, S] (FP32 from softmax)
        let v = inputs[1].contiguous()?; // [B, S, H, hd] (BF16 under autocast)
        let is_bf16 = v.dtype() == DType::BF16;
        let probs_was_f32 = probs_orig.dtype() == DType::F32;
        let probs = if is_bf16 && probs_orig.dtype() != DType::BF16 {
            probs_orig.to_dtype(DType::BF16)?
        } else {
            probs_orig
        };
        let (b, h, t, s) = (
            probs.dims()[0],
            probs.dims()[1],
            probs.dims()[2],
            probs.dims()[3],
        );
        let hd = v.dims()[3];
        let q_bhr = (t * h * hd, hd, h * hd);
        let k_bhr = (s * h * hd, hd, h * hd);
        let p_bhr = (h * t * s, t * s, s);
        let out = probs.bmm_strided(
            &v,
            [b, t, h, hd],
            b,
            h,
            t,
            hd,
            s,
            false,
            false,
            p_bhr,
            k_bhr,
            q_bhr,
            1.0,
        )?;
        if self.save_for_bwd {
            ctx.save_for_backward(vec![probs, v]);
            ctx.push_u64(u64::from(probs_was_f32));
        }
        Ok(out)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let probs = &saved[0];
        let v = &saved[1];
        let is_bf16 = v.dtype() == DType::BF16;
        let probs_was_f32 = ctx.saved_u64()[0] != 0;
        let (b, h, t, s) = (
            probs.dims()[0],
            probs.dims()[1],
            probs.dims()[2],
            probs.dims()[3],
        );
        let hd = v.dims()[3];
        let q_bhr = (t * h * hd, hd, h * hd);
        let k_bhr = (s * h * hd, hd, h * hd);
        let p_bhr = (h * t * s, t * s, s);
        let g = if is_bf16 {
            ensure_dtype(grad_output.data(), DType::BF16)?
        } else {
            grad_output.data().contiguous()?
        };
        let dp = if is_bf16 && probs_was_f32 {
            g.bmm_strided_f32_out(
                v,
                [b, h, t, s],
                b,
                h,
                t,
                s,
                hd,
                false,
                true,
                q_bhr,
                k_bhr,
                p_bhr,
                1.0,
            )?
        } else {
            g.bmm_strided(
                v,
                [b, h, t, s],
                b,
                h,
                t,
                s,
                hd,
                false,
                true,
                q_bhr,
                k_bhr,
                p_bhr,
                1.0,
            )?
        };
        let dv = probs.bmm_strided(
            &g,
            [b, s, h, hd],
            b,
            h,
            s,
            hd,
            t,
            true,
            false,
            p_bhr,
            q_bhr,
            k_bhr,
            1.0,
        )?;
        Ok(vec![
            Some(Variable::constant(dp)),
            Some(Variable::constant(dv)),
        ])
    }
}

/// Zero-transpose cross-attention `probs @ V` (`probs: [B, H, T, S]`, `v: [B, S, H, hd]` -> `[B, T, H, hd]`).
pub fn bshd_cross_pv_apply<B: PrimBackend>(
    probs: &Variable<B>,
    v: &Variable<B>,
) -> TrainResult<Variable<B>> {
    let v_in = if autocast_compute_dtype() == Some(DType::BF16) {
        autocast_var(v, DType::BF16).map_err(map_err)?
    } else {
        v.clone()
    };
    let save_for_bwd = is_grad_enabled() && (probs.requires_grad() || v_in.requires_grad());
    apply_custom(BshdCrossPvFn { save_for_bwd }, &[probs, &v_in]).map_err(map_err)
}

#[derive(Debug)]
struct FusedEncoderSelfAttnFn<B: PrimBackend> {
    cos: Tensor<B>,
    sin: Tensor<B>,
    attn_bias: Option<Tensor<B>>,
    n_heads: usize,
    scale: f32,
    save_for_bwd: bool,
}

impl<B: PrimBackend> CustomFunction<B> for FusedEncoderSelfAttnFn<B> {
    fn name(&self) -> &'static str {
        "GlossaFusedEncoderSelfAttn"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let x = &inputs[0]; // [B, S, d]
        let qkv_w = inputs[1].contiguous()?; // [3*d, d]
        let out_w = inputs[2].contiguous()?; // [d, d]
        let is_bf16 = x.dtype() == DType::BF16
            && qkv_w.dtype() == DType::BF16
            && out_w.dtype() == DType::BF16;
        let (b, s, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let h = self.n_heads;
        let hd = d / h;
        let m = b * s;

        let x2d = x.contiguous()?.reshape([m, d])?;
        let qkv = x2d
            .matmul_transposed(&qkv_w, false, true)?
            .reshape([b, s, 3 * d])?;
        let q_bshd = qkv.narrow(-1, 0, d)?.reshape([b, s, h, hd])?.contiguous()?;
        let k_bshd = qkv.narrow(-1, d, d)?.reshape([b, s, h, hd])?.contiguous()?;
        let v = qkv
            .narrow(-1, 2 * d, d)?
            .reshape([b, s, h, hd])?
            .contiguous()?;
        drop(qkv);

        // Single-kernel fused half-split RoPE (FP32) + zero-transpose strided BMM directly on
        // `[B, S, H, hd]` (BF16 Tensor Cores when autocast is active, FP32 softmax).
        let q_rot_f32 = q_bshd.rope_half_split_bshd(&self.cos, &self.sin, false)?;
        let k_rot_f32 = k_bshd.rope_half_split_bshd(&self.cos, &self.sin, false)?;
        drop(q_bshd);
        drop(k_bshd);
        let (q_rot, k_rot) = if is_bf16 {
            (
                q_rot_f32.to_dtype(DType::BF16)?,
                k_rot_f32.to_dtype(DType::BF16)?,
            )
        } else {
            (q_rot_f32, k_rot_f32)
        };

        let q_bhr = (s * h * hd, hd, h * hd);
        let s_bhr = (h * s * s, s * s, s);
        let mut scores = if is_bf16 {
            q_rot.bmm_strided_f32_out(
                &k_rot,
                [b, h, s, s],
                b,
                h,
                s,
                s,
                hd,
                false,
                true,
                q_bhr,
                q_bhr,
                s_bhr,
                self.scale,
            )?
        } else {
            q_rot.bmm_strided(
                &k_rot,
                [b, h, s, s],
                b,
                h,
                s,
                s,
                hd,
                false,
                true,
                q_bhr,
                q_bhr,
                s_bhr,
                self.scale,
            )?
        };
        if let Some(bias) = &self.attn_bias {
            scores = scores.add(bias)?;
        }
        let probs_f32 = scores.softmax(-1)?;
        drop(scores);
        let probs_mm = if is_bf16 {
            probs_f32.to_dtype(DType::BF16)?
        } else {
            probs_f32.clone()
        };

        let ctx2d = probs_mm
            .bmm_strided(
                &v,
                [b, s, h, hd],
                b,
                h,
                s,
                hd,
                s,
                false,
                false,
                s_bhr,
                q_bhr,
                q_bhr,
                1.0,
            )?
            .reshape([m, d])?;
        let out = ctx2d
            .matmul_transposed(&out_w, false, true)?
            .reshape([b, s, d])?;

        if self.save_for_bwd {
            ctx.save_for_backward(vec![x2d, q_rot, k_rot, v, probs_f32, ctx2d, qkv_w, out_w]);
            ctx.push_u64(b as u64);
            ctx.push_u64(s as u64);
            ctx.push_u64(d as u64);
        }
        Ok(out)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let x2d = &saved[0];
        let q_rot = &saved[1];
        let k_rot = &saved[2];
        let v = &saved[3];
        let probs_f32 = &saved[4];
        let ctx2d = &saved[5];
        let qkv_w = &saved[6];
        let out_w = &saved[7];
        let is_bf16 = x2d.dtype() == DType::BF16;
        let b = ctx.saved_u64()[0] as usize;
        let s = ctx.saved_u64()[1] as usize;
        let d = ctx.saved_u64()[2] as usize;
        let h = self.n_heads;
        let hd = d / h;
        let m = b * s;
        let q_bhr = (s * h * hd, hd, h * hd);
        let s_bhr = (h * s * s, s * s, s);

        let g2d = if is_bf16 {
            ensure_dtype(grad_output.data(), DType::BF16)?.reshape([m, d])?
        } else {
            grad_output.data().contiguous()?.reshape([m, d])?
        };
        let d_ctx2d = g2d.matmul(out_w)?;
        let d_out_w = g2d.matmul_transposed(ctx2d, true, false)?;

        let d_ctx4 = d_ctx2d.reshape([b, s, h, hd])?;
        let probs_mm = if is_bf16 {
            probs_f32.to_dtype(DType::BF16)?
        } else {
            probs_f32.clone()
        };
        let dv = probs_mm.bmm_strided(
            &d_ctx4,
            [b, s, h, hd],
            b,
            h,
            s,
            hd,
            s,
            true,
            false,
            s_bhr,
            q_bhr,
            q_bhr,
            1.0,
        )?;
        let dp = if is_bf16 {
            d_ctx4.bmm_strided_f32_out(
                v,
                [b, h, s, s],
                b,
                h,
                s,
                s,
                hd,
                false,
                true,
                q_bhr,
                q_bhr,
                s_bhr,
                1.0,
            )?
        } else {
            d_ctx4.bmm_strided(
                v,
                [b, h, s, s],
                b,
                h,
                s,
                s,
                hd,
                false,
                true,
                q_bhr,
                q_bhr,
                s_bhr,
                1.0,
            )?
        };
        let ds_f32 = Tensor::softmax_bwd(&dp, probs_f32, self.scale)?;
        let ds_mm = if is_bf16 {
            ds_f32.to_dtype(DType::BF16)?
        } else {
            ds_f32
        };
        let dq_rot = ds_mm.bmm_strided(
            k_rot,
            [b, s, h, hd],
            b,
            h,
            s,
            hd,
            s,
            false,
            false,
            s_bhr,
            q_bhr,
            q_bhr,
            1.0,
        )?;
        let dk_rot = ds_mm.bmm_strided(
            q_rot,
            [b, s, h, hd],
            b,
            h,
            s,
            hd,
            s,
            true,
            false,
            s_bhr,
            q_bhr,
            q_bhr,
            1.0,
        )?;

        let dq2_f32 = dq_rot
            .rope_half_split_bshd(&self.cos, &self.sin, true)?
            .reshape([m, d])?;
        let dk2_f32 = dk_rot
            .rope_half_split_bshd(&self.cos, &self.sin, true)?
            .reshape([m, d])?;
        let (dq2, dk2) = if is_bf16 {
            (
                dq2_f32.to_dtype(DType::BF16)?,
                dk2_f32.to_dtype(DType::BF16)?,
            )
        } else {
            (dq2_f32, dk2_f32)
        };
        let dv2 = dv.reshape([m, d])?;
        let d_qkv2d = Tensor::cat(&[&dq2, &dk2, &dv2], 1)?;

        let d_x = d_qkv2d.matmul(qkv_w)?.reshape([b, s, d])?;
        let d_qkv_w = d_qkv2d.matmul_transposed(x2d, true, false)?;

        Ok(vec![
            Some(Variable::constant(d_x)),
            Some(Variable::constant(d_qkv_w)),
            Some(Variable::constant(d_out_w)),
        ])
    }
}

/// Fused Encoder Self-Attention (`QKV + split + half-split RoPE + masked SDPA + out_proj`)
/// under a single [`CustomFunction`] node — eliminates 32 intermediate `GradNode`s, 18 RoPE
/// activation tensors, and 3 giant `narrow`-backward zero-pad tensors per encoder pass.
#[allow(clippy::too_many_arguments)]
pub fn fused_encoder_self_attn<B: PrimBackend>(
    x_norm: &Variable<B>,
    qkv_w: &Variable<B>,
    out_w: &Variable<B>,
    cos: &Tensor<B>,
    sin: &Tensor<B>,
    attn_bias: Option<&Tensor<B>>,
    n_heads: usize,
    scale: f32,
) -> TrainResult<Variable<B>> {
    let (x_in, qkv_in, out_in) = if autocast_compute_dtype() == Some(DType::BF16) {
        (
            autocast_var(x_norm, DType::BF16).map_err(map_err)?,
            autocast_var(qkv_w, DType::BF16).map_err(map_err)?,
            autocast_var(out_w, DType::BF16).map_err(map_err)?,
        )
    } else {
        (x_norm.clone(), qkv_w.clone(), out_w.clone())
    };
    let save_for_bwd = is_grad_enabled()
        && (x_in.requires_grad() || qkv_in.requires_grad() || out_in.requires_grad());
    apply_custom(
        FusedEncoderSelfAttnFn {
            cos: cos.clone(),
            sin: sin.clone(),
            attn_bias: attn_bias.cloned(),
            n_heads,
            scale,
            save_for_bwd,
        },
        &[&x_in, &qkv_in, &out_in],
    )
    .map_err(map_err)
}

// ================================================================================================
// 2. Single-Kernel Fused Affine Recurrence Scan for SSRU (`tensa_autograd::affine_scan_1d`)
// ================================================================================================

/// Differentiable single-kernel fused affine scan for Glossa SSRU (`tyrchen/tensa#268`):
/// `s_0 = (1 - f_0) * c_0`, `s_t = f_t * s_{t-1} + (1 - f_t) * c_t` on `[B, T, D]`.
/// Keeps the full recurrence forward and backward in FP32 master precision even when BF16
/// autocast is active, then restores the candidate activation dtype.
pub fn ssru_parallel_scan<B: PrimBackend>(
    f_gate: &Variable<B>,
    c_cand: &Variable<B>,
) -> TrainResult<Variable<B>> {
    let out_dtype = c_cand.dtype();
    let f32_gate = if f_gate.dtype() != DType::F32 {
        f_gate.to_dtype(DType::F32).map_err(map_err)?
    } else {
        f_gate.clone()
    };
    let c32_cand = if c_cand.dtype() != DType::F32 {
        c_cand.to_dtype(DType::F32).map_err(map_err)?
    } else {
        c_cand.clone()
    };
    let one_minus_f = f32_gate.affine(-1.0, 1.0).map_err(map_err)?;
    let u = one_minus_f.mul(&c32_cand).map_err(map_err)?;
    let out_f32 = f32_gate.affine_scan_1d(&u).map_err(map_err)?;
    if out_dtype != DType::F32 {
        out_f32.to_dtype(out_dtype).map_err(map_err)
    } else {
        Ok(out_f32)
    }
}

// ================================================================================================
// 3. Chunked Factorized Output Head + Pointer-Copy Gate + Label-Smoothed NLL Loss
// ================================================================================================

/// Metadata describing targets, valid-token weights, and optional inline gloss spans for
/// [`chunked_factorized_copy_loss`].
#[derive(Debug, Clone)]
pub struct ChunkedLossSpec {
    /// Flattened target token IDs `[B * T]`.
    pub tgt_ids: Vec<i32>,
    /// Per-position loss weights `[B * T]` (`1 / valid_tokens` for valid positions, `0.0` for pad).
    pub tok_weights: Vec<f32>,
    /// Flattened source token IDs `[B * S]` (used when Pointer-Copy Gate is active).
    pub src_ids: Vec<i32>,
    /// Flattened binary gloss mask `[B * S]` (`1.0` inside `<G>...</T>`).
    pub gloss_mask: Vec<f32>,
    /// Source sequence length `S`.
    pub src_len: usize,
    /// Target sequence length `T`.
    pub tgt_len: usize,
    /// Label smoothing factor `eps in [0.0, 0.2]`.
    pub label_smoothing: f32,
    /// Maximum decoder rows projected to `[chunk, V]` at once.
    pub chunk_size: usize,
}

#[derive(Debug)]
struct ChunkedFactorizedCopyLossFn {
    spec: ChunkedLossSpec,
    has_copy: bool,
    needs_grad: bool,
}

impl<B: PrimBackend> CustomFunction<B> for ChunkedFactorizedCopyLossFn {
    fn name(&self) -> &'static str {
        "GlossaChunkedFactorizedCopyLoss"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let u = inputs[0].contiguous()?; // [N, r]
        let embed_low = inputs[1].contiguous()?; // [V, r]
        let out_bias = inputs[2].contiguous()?; // [V]
        let orig_u_dtype = u.dtype();
        let orig_el_dtype = embed_low.dtype();
        let orig_b_dtype = out_bias.dtype();
        let use_bf16 = autocast_compute_dtype() == Some(DType::BF16) || orig_u_dtype == DType::BF16;
        let out_bias_f32 = ensure_f32(&out_bias)?;
        let dev = embed_low.device();

        let n_rows = u.dims()[0];
        let v_size = embed_low.dims()[0];
        let r_dim = embed_low.dims()[1];
        let v_f = v_size as f32;
        let eps = self.spec.label_smoothing.clamp(0.0, 0.2);
        let one_minus_eps = 1.0 - eps;
        let smooth_val = eps / v_f;
        let chunk_sz = self.spec.chunk_size.max(1);
        let s_len = self.spec.src_len;
        let t_len = self.spec.tgt_len.max(1);

        let orig_g_dtype = if self.has_copy {
            inputs[3].dtype()
        } else {
            DType::F32
        };
        let orig_nc_dtype = if self.has_copy {
            inputs[4].dtype()
        } else {
            DType::F32
        };
        let g_all = if self.has_copy {
            Some(ensure_f32(&inputs[3])?)
        } else {
            None
        };
        let norm_copy_all = if self.has_copy {
            Some(ensure_f32(&inputs[4])?)
        } else {
            None
        };

        // Compact out zero-weight (PAD) rows before projecting to `[C, V]`: PAD rows contribute
        // identically 0.0 to both loss and all gradients, so skipping them eliminates wasted
        // `[C, V]` matmuls, softmaxes, and copy-gate sweeps.
        let active_rows: Vec<usize> = (0..n_rows)
            .filter(|&r| self.spec.tok_weights[r] != 0.0)
            .collect();
        if active_rows.is_empty() {
            let zero_loss = Tensor::zeros(dev, [], DType::F32)?;
            if self.needs_grad {
                let mut saved = vec![
                    Tensor::zeros(dev, [n_rows, r_dim], orig_u_dtype)?,
                    Tensor::zeros(dev, [v_size, r_dim], orig_el_dtype)?,
                    Tensor::zeros(dev, [v_size], orig_b_dtype)?,
                ];
                if self.has_copy {
                    saved.push(Tensor::zeros(dev, [n_rows, 1], orig_g_dtype)?);
                    saved.push(Tensor::zeros(dev, [n_rows, s_len], orig_nc_dtype)?);
                }
                ctx.save_for_backward(saved);
            }
            return Ok(zero_loss);
        }
        let is_compacted = active_rows.len() < n_rows;
        let active_idx_t = if is_compacted {
            let idx_i32: Vec<i32> = active_rows.iter().map(|&r| r as i32).collect();
            Some(Tensor::from_slice_i32(dev, &idx_i32, [active_rows.len()])?)
        } else {
            None
        };
        let u_selected = match &active_idx_t {
            Some(idx) => u.index_select(0, idx)?,
            None => u,
        };
        let (u_work, embed_low_bf16) = if use_bf16 {
            (
                ensure_dtype(&u_selected, DType::BF16)?,
                Some(cached_autocast_tensor(&embed_low, DType::BF16)?),
            )
        } else {
            (u_selected, None)
        };
        let g_work = match (&g_all, &active_idx_t) {
            (Some(g), Some(idx)) => Some(g.index_select(0, idx)?),
            (Some(g), None) => Some(g.clone()),
            (None, _) => None,
        };
        let nc_work = match (&norm_copy_all, &active_idx_t) {
            (Some(nc), Some(idx)) => Some(nc.index_select(0, idx)?),
            (Some(nc), None) => Some(nc.clone()),
            (None, _) => None,
        };
        let work_rows = active_rows.len();

        let mut loss_acc = Tensor::zeros(dev, [], DType::F32)?;
        let mut d_u_chunks: Vec<Tensor<B>> = Vec::new();
        let mut d_g_chunks: Vec<Tensor<B>> = Vec::new();
        let mut d_nc_chunks: Vec<Tensor<B>> = Vec::new();
        let mut d_embed_low = if self.needs_grad {
            Some(Tensor::zeros(dev, [v_size, r_dim], DType::F32)?)
        } else {
            None
        };
        let mut d_out_bias = if self.needs_grad {
            Some(Tensor::zeros(dev, [v_size], DType::F32)?)
        } else {
            None
        };

        // Precompute sparse per-sequence gloss CSR once (`O(B * S)`) instead of re-scanning
        // `gloss_mask` on every decoder position inside the chunk loop (`O(B * T * S)`).
        let num_seqs = n_rows.div_ceil(t_len);
        let mut seq_gloss_offsets = Vec::new();
        let mut seq_gloss_entries: Vec<(usize, usize)> = Vec::new();
        let max_vid = (v_size - 1) as i32;
        if self.has_copy {
            seq_gloss_offsets.reserve(num_seqs + 1);
            seq_gloss_offsets.push(0);
            for b_idx in 0..num_seqs {
                let src_base = b_idx * s_len;
                let src_end = (src_base + s_len).min(self.spec.gloss_mask.len());
                for (si, &gm) in self.spec.gloss_mask[src_base..src_end].iter().enumerate() {
                    if gm > 0.5 {
                        let sid = self.spec.src_ids[src_base + si].clamp(0, max_vid) as usize;
                        seq_gloss_entries.push((si, sid));
                    }
                }
                seq_gloss_offsets.push(seq_gloss_entries.len());
            }
        }

        // Reuse tiny per-chunk host staging buffers across chunks (zero per-chunk heap churn).
        let mut flat_y = Vec::with_capacity(chunk_sz);
        let mut w_pos = Vec::with_capacity(chunk_sz);
        let mut neg_w = Vec::with_capacity(chunk_sz);
        let mut copy_row_idx: Vec<i32> = Vec::new();
        let mut copy_src_pos: Vec<i32> = Vec::new();
        let mut copy_dst_idx: Vec<i32> = Vec::new();

        let mut start = 0usize;
        while start < work_rows {
            let c_len = chunk_sz.min(work_rows - start);
            let u_c = u_work.narrow(0, start, c_len)?;

            // Build tiny per-chunk host index & weight vectors (O(C), never O(C * V)).
            flat_y.clear();
            w_pos.clear();
            neg_w.clear();
            for local_i in 0..c_len {
                let orig_row = active_rows[start + local_i];
                let tid = self.spec.tgt_ids[orig_row].clamp(0, max_vid) as usize;
                flat_y.push((local_i * v_size + tid) as i32);
                let w = self.spec.tok_weights[orig_row];
                w_pos.push(w);
                neg_w.push(-w);
            }
            let flat_y_t = Tensor::from_slice_i32(dev, &flat_y, [c_len])?;
            let w_t = Tensor::from_slice_f32(dev, &w_pos, [c_len])?;
            let neg_w_t = Tensor::from_slice_f32(dev, &neg_w, [c_len])?;

            // Collect sparse gloss scatter indices for this chunk via O(gloss_hits) CSR lookup.
            copy_row_idx.clear();
            copy_src_pos.clear();
            copy_dst_idx.clear();
            if self.has_copy && !seq_gloss_entries.is_empty() {
                for local_i in 0..c_len {
                    let b_idx = active_rows[start + local_i] / t_len;
                    let g_lo = seq_gloss_offsets[b_idx];
                    let g_hi = seq_gloss_offsets[b_idx + 1];
                    if g_lo < g_hi {
                        let s_row_off = local_i * s_len;
                        let v_row_off = local_i * v_size;
                        for &(si, sid) in &seq_gloss_entries[g_lo..g_hi] {
                            copy_row_idx.push(local_i as i32);
                            copy_src_pos.push((s_row_off + si) as i32);
                            copy_dst_idx.push((v_row_off + sid) as i32);
                        }
                    }
                }
            }

            let logits = if let Some(ref el_bf16) = embed_low_bf16 {
                u_c.matmul_transposed_scaled_f32_out(el_bf16, false, true, 1.0)?
                    .add(&out_bias_f32)?
            } else {
                u_c.linear_nt_bias(&embed_low, &out_bias_f32)?
            }; // [C, V] in FP32

            if self.has_copy && !copy_dst_idx.is_empty() {
                let g_c = g_work
                    .as_ref()
                    .expect("g_work present when has_copy")
                    .narrow(0, start, c_len)?; // [C, 1]
                let nc_c = nc_work
                    .as_ref()
                    .expect("nc_work present when has_copy")
                    .narrow(0, start, c_len)?; // [C, S]
                let k_len = copy_dst_idx.len();
                let row_idx_t = Tensor::from_slice_i32(dev, &copy_row_idx, [k_len])?;
                let src_pos_t = Tensor::from_slice_i32(dev, &copy_src_pos, [k_len])?;
                let dst_idx_t = Tensor::from_slice_i32(dev, &copy_dst_idx, [k_len])?;

                // Sparse copy-gate blend: scatter `g_r * nc[r, si]` directly onto
                // `p_gen * (1 - g_r) + 1e-7`, eliminating dense `[C, V]` `p_copy` materialization,
                // `p_copy * g`, `p_copy - p_gen`, and `d_p * g` sweeps (6 full `[C, V]` buffers!).
                let p_gen = logits.softmax(-1)?; // [C, V]
                drop(logits);
                let nc_vals = nc_c.reshape([c_len * s_len])?.index_select(0, &src_pos_t)?;
                let g_at_k = g_c.reshape([c_len])?.index_select(0, &row_idx_t)?;
                let scaled_nc = nc_vals.mul(&g_at_k)?;

                let one_minus_g = g_c.affine(-1.0, 1.0)?;
                let p_safe = p_gen
                    .mul(&one_minus_g)?
                    .add_scalar(1e-7)?
                    .reshape([c_len * v_size])?
                    .index_add(0, &dst_idx_t, &scaled_nc)?
                    .reshape([c_len, v_size])?;
                drop(scaled_nc);
                let log_p = p_safe.log()?;

                let log_py = log_p
                    .reshape([c_len * v_size])?
                    .index_select(0, &flat_y_t)?;
                let mean_log_p = log_p.mean_dim(-1, false)?;
                drop(log_p);
                let tok_loss = log_py
                    .mul_scalar(one_minus_eps)?
                    .add(&mean_log_p.mul_scalar(eps)?)?
                    .mul(&neg_w_t)?;
                loss_acc = loss_acc.add(&tok_loss.sum_all()?)?;

                if self.needs_grad {
                    let neg_w_base = if eps > 0.0 {
                        neg_w_t
                            .mul_scalar(smooth_val)?
                            .unsqueeze(1)?
                            .broadcast_to(&[c_len, v_size])?
                            .contiguous()?
                            .reshape([c_len * v_size])?
                    } else {
                        Tensor::zeros(dev, [c_len * v_size], DType::F32)?
                    };
                    let neg_w_on = neg_w_t.mul_scalar(one_minus_eps)?;
                    let neg_w_q = neg_w_base
                        .index_add(0, &flat_y_t, &neg_w_on)?
                        .reshape([c_len, v_size])?;
                    drop(neg_w_base);
                    let d_p = neg_w_q.div(&p_safe)?;
                    drop(neg_w_q);
                    drop(p_safe);

                    // Sparse gradients for `nc` and `p_copy` side of `d_g` in O(K) instead of O(C*V).
                    let d_p_at_k = d_p.reshape([c_len * v_size])?.index_select(0, &dst_idx_t)?;
                    let d_nc_vals = d_p_at_k.mul(&g_at_k)?;
                    let d_nc_c = Tensor::zeros(dev, [c_len * s_len], DType::F32)?
                        .index_add(0, &src_pos_t, &d_nc_vals)?
                        .reshape([c_len, s_len])?;
                    d_nc_chunks.push(d_nc_c);

                    let dp_dot_pcopy = Tensor::zeros(dev, [c_len], DType::F32)?
                        .index_add(0, &row_idx_t, &d_p_at_k.mul(&nc_vals)?)?
                        .unsqueeze(1)?;
                    let dp_dot_pgen = d_p.mul(&p_gen)?.sum_dim(-1, true)?;
                    d_g_chunks.push(dp_dot_pcopy.sub(&dp_dot_pgen)?);

                    let d_p_gen = d_p.mul(&one_minus_g)?;
                    drop(d_p);
                    let d_logits = Tensor::softmax_bwd(&d_p_gen, &p_gen, 1.0)?;
                    drop(d_p_gen);
                    drop(p_gen);

                    if let Some(ref el_bf16) = embed_low_bf16 {
                        let d_logits_bf16 = d_logits.to_dtype(DType::BF16)?;
                        d_u_chunks.push(d_logits_bf16.matmul(el_bf16)?);
                        if let Some(d_el) = d_embed_low.take() {
                            let d_el_c = d_logits_bf16
                                .matmul_transposed_scaled_f32_out(&u_c, true, false, 1.0)?;
                            d_embed_low = Some(d_el.add(&d_el_c)?);
                        }
                    } else {
                        d_u_chunks.push(d_logits.matmul(&embed_low)?);
                        if let Some(d_el) = &d_embed_low {
                            d_logits.matmul_add_inplace(&u_c, d_el, true, false)?;
                        }
                    }
                    if let Some(d_b) = d_out_bias.take() {
                        d_out_bias = Some(d_b.add(&d_logits.sum_dim(0, false)?)?);
                    }
                }
            } else {
                // Fast pure-generation path (exact log_softmax + direct d_logits = w * (p - q)).
                let log_p = logits.log_softmax(-1)?; // [C, V]
                drop(logits);
                let log_py = log_p
                    .reshape([c_len * v_size])?
                    .index_select(0, &flat_y_t)?;
                let mean_log_p = log_p.mean_dim(-1, false)?;
                let tok_loss = log_py
                    .mul_scalar(one_minus_eps)?
                    .add(&mean_log_p.mul_scalar(eps)?)?
                    .mul(&neg_w_t)?;
                loss_acc = loss_acc.add(&tok_loss.sum_all()?)?;

                if self.needs_grad {
                    let probs = log_p.exp()?;
                    drop(log_p);
                    let w_col = w_t.unsqueeze(1)?;
                    let d_logits_base = probs.sub_scalar(smooth_val)?.mul(&w_col)?;
                    drop(probs);
                    let neg_on = neg_w_t.mul_scalar(one_minus_eps)?;
                    let d_logits = d_logits_base
                        .reshape([c_len * v_size])?
                        .index_add(0, &flat_y_t, &neg_on)?
                        .reshape([c_len, v_size])?;
                    drop(d_logits_base);

                    if let Some(ref el_bf16) = embed_low_bf16 {
                        let d_logits_bf16 = d_logits.to_dtype(DType::BF16)?;
                        d_u_chunks.push(d_logits_bf16.matmul(el_bf16)?);
                        if let Some(d_el) = d_embed_low.take() {
                            let d_el_c = d_logits_bf16
                                .matmul_transposed_scaled_f32_out(&u_c, true, false, 1.0)?;
                            d_embed_low = Some(d_el.add(&d_el_c)?);
                        }
                    } else {
                        d_u_chunks.push(d_logits.matmul(&embed_low)?);
                        if let Some(d_el) = &d_embed_low {
                            d_logits.matmul_add_inplace(&u_c, d_el, true, false)?;
                        }
                    }
                    if let Some(d_b) = d_out_bias.take() {
                        d_out_bias = Some(d_b.add(&d_logits.sum_dim(0, false)?)?);
                    }
                    if self.has_copy {
                        d_g_chunks.push(Tensor::zeros(dev, [c_len, 1], DType::F32)?);
                        d_nc_chunks.push(Tensor::zeros(dev, [c_len, s_len], DType::F32)?);
                    }
                }
            }
            // Flush every 2 chunks so `[C, V]` intermediates recycle promptly in CachingAllocator.
            if work_rows > chunk_sz && ((start / chunk_sz) & 1) == 1 {
                dev.flush()?;
            }

            start += c_len;
        }

        if self.needs_grad {
            let d_u_act = if d_u_chunks.len() == 1 {
                d_u_chunks.pop().expect("single chunk")
            } else {
                let refs: Vec<&Tensor<B>> = d_u_chunks.iter().collect();
                Tensor::cat(&refs, 0)?
            };
            let d_u = match &active_idx_t {
                Some(idx) => Tensor::zeros(dev, [n_rows, r_dim], orig_u_dtype)?
                    .index_add(0, idx, &d_u_act)?,
                None => ensure_dtype(&d_u_act, orig_u_dtype)?,
            };
            let d_el = ensure_dtype(&d_embed_low.expect("d_embed_low"), orig_el_dtype)?;
            let d_b = ensure_dtype(&d_out_bias.expect("d_out_bias"), orig_b_dtype)?;
            let mut saved = vec![d_u, d_el, d_b];
            if self.has_copy {
                let d_g_act = if d_g_chunks.len() == 1 {
                    d_g_chunks.pop().expect("single chunk")
                } else {
                    let refs: Vec<&Tensor<B>> = d_g_chunks.iter().collect();
                    Tensor::cat(&refs, 0)?
                };
                let d_nc_act = if d_nc_chunks.len() == 1 {
                    d_nc_chunks.pop().expect("single chunk")
                } else {
                    let refs: Vec<&Tensor<B>> = d_nc_chunks.iter().collect();
                    Tensor::cat(&refs, 0)?
                };
                let (d_g, d_nc) = match &active_idx_t {
                    Some(idx) => (
                        Tensor::zeros(dev, [n_rows, 1], orig_g_dtype)?
                            .index_add(0, idx, &d_g_act)?,
                        Tensor::zeros(dev, [n_rows, s_len], orig_nc_dtype)?
                            .index_add(0, idx, &d_nc_act)?,
                    ),
                    None => (
                        ensure_dtype(&d_g_act, orig_g_dtype)?,
                        ensure_dtype(&d_nc_act, orig_nc_dtype)?,
                    ),
                };
                saved.push(d_g);
                saved.push(d_nc);
            }
            ctx.save_for_backward(saved);
        }

        Ok(loss_acc)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let mut out = Vec::with_capacity(saved.len());
        for t in saved {
            out.push(Some(Variable::constant(t.clone()).mul(grad_output)?));
        }
        Ok(out)
    }
}

/// Computes exact label-smoothed NLL loss (and optional Pointer-Copy Gate blending) in bounded
/// `[chunk_size, V]` memory chunks with exact analytical GPU backward.
pub fn chunked_factorized_copy_loss<B: PrimBackend>(
    u: &Variable<B>,
    embed_low: &Variable<B>,
    out_bias: &Variable<B>,
    copy_inputs: Option<(&Variable<B>, &Variable<B>)>,
    spec: ChunkedLossSpec,
) -> TrainResult<Variable<B>> {
    match copy_inputs {
        Some((g_eff, norm_copy)) => {
            let needs_grad = is_grad_enabled()
                && (u.requires_grad()
                    || embed_low.requires_grad()
                    || out_bias.requires_grad()
                    || g_eff.requires_grad()
                    || norm_copy.requires_grad());
            apply_custom(
                ChunkedFactorizedCopyLossFn {
                    spec,
                    has_copy: true,
                    needs_grad,
                },
                &[u, embed_low, out_bias, g_eff, norm_copy],
            )
            .map_err(map_err)
        }
        None => {
            let needs_grad = is_grad_enabled()
                && (u.requires_grad() || embed_low.requires_grad() || out_bias.requires_grad());
            apply_custom(
                ChunkedFactorizedCopyLossFn {
                    spec,
                    has_copy: false,
                    needs_grad,
                },
                &[u, embed_low, out_bias],
            )
            .map_err(map_err)
        }
    }
}

/// Computes length-normalized per-sequence average log-probabilities `[B]` over non-PAD target
/// tokens in bounded `[chunk_size, V]` memory chunks (including optional Pointer-Copy Gate
/// blending), intended for `no_grad` Stage-3 CPO margin evaluation.
pub fn chunked_seq_avg_logprobs<B: PrimBackend>(
    u: &Tensor<B>,
    embed_low: &Tensor<B>,
    out_bias: &Tensor<B>,
    copy_inputs: Option<(&Tensor<B>, &Tensor<B>)>,
    spec: &ChunkedLossSpec,
    batch_size: usize,
) -> TrainResult<Vec<f32>> {
    let n_rows = u.dims()[0];
    let v_size = embed_low.dims()[0];
    let chunk_sz = spec.chunk_size.max(1);
    let s_len = spec.src_len;
    let t_len = spec.tgt_len.max(1);
    let dev = u.device();
    let use_bf16 = autocast_compute_dtype() == Some(DType::BF16) || u.dtype() == DType::BF16;
    let out_bias_f32 = ensure_f32(out_bias).map_err(map_err)?;
    let (u_work, embed_low_bf16) = if use_bf16 {
        (
            ensure_dtype(u, DType::BF16).map_err(map_err)?,
            Some(cached_autocast_tensor(embed_low, DType::BF16).map_err(map_err)?),
        )
    } else {
        (u.clone(), None)
    };
    let copy_f32 = match copy_inputs {
        Some((g, nc)) => Some((
            ensure_f32(g).map_err(map_err)?,
            ensure_f32(nc).map_err(map_err)?,
        )),
        None => None,
    };

    let mut seq_sum = vec![0.0f64; batch_size];
    let mut seq_cnt = vec![0usize; batch_size];

    let num_seqs = n_rows.div_ceil(t_len);
    let mut seq_gloss_offsets = Vec::new();
    let mut seq_gloss_entries: Vec<(usize, usize)> = Vec::new();
    let max_vid = (v_size - 1) as i32;
    if copy_inputs.is_some() {
        seq_gloss_offsets.reserve(num_seqs + 1);
        seq_gloss_offsets.push(0);
        for b_idx in 0..num_seqs {
            let src_base = b_idx * s_len;
            let src_end = (src_base + s_len).min(spec.gloss_mask.len());
            for (si, &gm) in spec.gloss_mask[src_base..src_end].iter().enumerate() {
                if gm > 0.5 {
                    let sid = spec.src_ids[src_base + si].clamp(0, max_vid) as usize;
                    seq_gloss_entries.push((si, sid));
                }
            }
            seq_gloss_offsets.push(seq_gloss_entries.len());
        }
    }

    let mut flat_y = Vec::with_capacity(chunk_sz);
    let mut copy_src_pos = Vec::new();
    let mut copy_dst_idx = Vec::new();

    let mut start = 0usize;
    while start < n_rows {
        let c_len = chunk_sz.min(n_rows - start);
        let u_c = u_work.narrow(0, start, c_len).map_err(map_err)?;

        flat_y.clear();
        for local_i in 0..c_len {
            let row = start + local_i;
            let tid = spec.tgt_ids[row].clamp(0, max_vid) as usize;
            flat_y.push((local_i * v_size + tid) as i32);
        }
        let flat_y_t = Tensor::from_slice_i32(dev, &flat_y, [c_len]).map_err(map_err)?;

        copy_src_pos.clear();
        copy_dst_idx.clear();
        if copy_f32.is_some() && !seq_gloss_entries.is_empty() {
            for local_i in 0..c_len {
                let b_idx = (start + local_i) / t_len;
                let g_lo = seq_gloss_offsets[b_idx];
                let g_hi = seq_gloss_offsets[b_idx + 1];
                if g_lo < g_hi {
                    let s_row_off = local_i * s_len;
                    let v_row_off = local_i * v_size;
                    for &(si, sid) in &seq_gloss_entries[g_lo..g_hi] {
                        copy_src_pos.push((s_row_off + si) as i32);
                        copy_dst_idx.push((v_row_off + sid) as i32);
                    }
                }
            }
        }

        let logits = if let Some(ref el_bf16) = embed_low_bf16 {
            u_c.matmul_transposed_scaled_f32_out(el_bf16, false, true, 1.0)
                .map_err(map_err)?
                .add(&out_bias_f32)
                .map_err(map_err)?
        } else {
            u_c.linear_nt_bias(embed_low, &out_bias_f32)
                .map_err(map_err)?
        };
        let log_py = if let Some((g_all, nc_all)) = &copy_f32
            && !copy_dst_idx.is_empty()
        {
            let g_c = g_all.narrow(0, start, c_len).map_err(map_err)?;
            let nc_c = nc_all.narrow(0, start, c_len).map_err(map_err)?;
            let k_len = copy_dst_idx.len();
            let src_pos_t = Tensor::from_slice_i32(dev, &copy_src_pos, [k_len]).map_err(map_err)?;
            let dst_idx_t = Tensor::from_slice_i32(dev, &copy_dst_idx, [k_len]).map_err(map_err)?;

            let p_gen = logits.softmax(-1).map_err(map_err)?;
            let nc_vals = nc_c
                .reshape([c_len * s_len])
                .map_err(map_err)?
                .index_select(0, &src_pos_t)
                .map_err(map_err)?;
            let p_copy = Tensor::zeros(dev, [c_len * v_size], DType::F32)
                .map_err(map_err)?
                .index_add(0, &dst_idx_t, &nc_vals)
                .map_err(map_err)?
                .reshape([c_len, v_size])
                .map_err(map_err)?;
            let one_minus_g = g_c.affine(-1.0, 1.0).map_err(map_err)?;
            let p_safe = p_gen
                .mul(&one_minus_g)
                .map_err(map_err)?
                .add(&p_copy.mul(&g_c).map_err(map_err)?)
                .map_err(map_err)?
                .add_scalar(1e-7)
                .map_err(map_err)?;
            p_safe
                .log()
                .map_err(map_err)?
                .reshape([c_len * v_size])
                .map_err(map_err)?
                .index_select(0, &flat_y_t)
                .map_err(map_err)?
        } else {
            logits
                .log_softmax(-1)
                .map_err(map_err)?
                .reshape([c_len * v_size])
                .map_err(map_err)?
                .index_select(0, &flat_y_t)
                .map_err(map_err)?
        };

        let lp_vec = log_py.to_vec_f32().map_err(map_err)?;
        for (local_i, &lp) in lp_vec.iter().enumerate() {
            let row = start + local_i;
            if spec.tgt_ids[row] != i32::from(glossa_core::special::PAD) {
                let bi = row / t_len;
                if bi < batch_size {
                    seq_sum[bi] += f64::from(lp);
                    seq_cnt[bi] += 1;
                }
            }
        }
        start += c_len;
    }

    Ok(seq_sum
        .into_iter()
        .zip(seq_cnt)
        .map(|(s, c)| (s / c.max(1) as f64) as f32)
        .collect())
}

// ================================================================================================
// 4. Single-Sync Global L2 Gradient Clipping
// ================================================================================================

/// Clips global L2 gradient norm across `params` using `tensa-optim`'s cached single-sync
/// fused kernel (`clade:IDEA-666`). Returns the pre-clip global L2 norm.
pub fn clip_grad_norm_fast<B: PrimBackend>(
    params: &[Parameter<B>],
    max_norm: f32,
) -> TrainResult<f32> {
    tensa_optim::clip_grad_norm(params, max_norm).map_err(map_err)
}

// ================================================================================================
// 5. Mozilla-Style Guided Alignment Cross-Attention Loss (Zero Inference Overhead)
// ================================================================================================

/// Computes a differentiable soft Guided Alignment cross-entropy regularizer over the last
/// decoder layer's head-averaged cross-attention distribution `attn_bts: [B, T, S]` directly
/// **on-device** without allocating or uploading a dense `[B * T * S]` host tensor:
/// - Uploads only tiny `[B]` length vectors (`valid_s`, `valid_t`, `inv_2sig2` = ~2 KB total)
///   and broadcasts `[1, T, 1]` vs `[1, 1, S]` on-device to build the monotonic Gaussian band
///   (`sigma = max(0.25 * valid_s, 1.5)`);
/// - Applies sparse exact-match gloss overrides only on the few `(bi, ti)` rows whose target
///   token matches an inline `<G>...</T>` gloss token in `src_ids`.
///
/// Adds **0** inference parameters and **0** `.glm` bytes.
pub fn guided_alignment_loss<B: PrimBackend>(
    attn_bts: &Variable<B>,
    batch: &TokenizedBatch,
    dev: &Device<B>,
) -> TrainResult<Variable<B>> {
    let b = batch.batch_size;
    let t_len = batch.tgt_len;
    let s_len = batch.src_len;
    let pad_id = i32::from(glossa_core::special::PAD);

    let mut valid_s_f = Vec::with_capacity(b);
    let mut valid_t_denom_f = Vec::with_capacity(b);
    let mut raw_valid_t_f = Vec::with_capacity(b);
    let mut inv_2sig2_f = Vec::with_capacity(b);
    let mut active_rows = 0usize;

    let has_precomputed_lens = batch.valid_src_lens.len() == b && batch.valid_tgt_lens.len() == b;
    for bi in 0..b {
        let valid_s = if has_precomputed_lens {
            batch.valid_src_lens[bi].max(1)
        } else {
            let s_base = bi * s_len;
            (0..s_len)
                .filter(|&si| batch.src_attn_bias[s_base + si] >= -1.0)
                .count()
                .max(1)
        };
        let raw_valid_t = if has_precomputed_lens {
            batch.valid_tgt_lens[bi]
        } else {
            let t_base = bi * t_len;
            (0..t_len)
                .filter(|&ti| batch.tgt_ids[t_base + ti] != pad_id)
                .count()
        };
        active_rows += raw_valid_t;
        let vs_f = valid_s as f32;
        let sigma = (0.25 * vs_f).max(1.5);
        valid_s_f.push(vs_f);
        valid_t_denom_f.push(raw_valid_t.max(1) as f32);
        raw_valid_t_f.push(raw_valid_t as f32);
        inv_2sig2_f.push(0.5 / (sigma * sigma));
    }

    // 1. On-device monotonic Gaussian alignment prior `[B, T, S]` from O(B) host metadata.
    let t_idx = Tensor::arange(dev, 0.0, t_len as f32, 1.0)
        .map_err(map_err)?
        .reshape([1, t_len, 1])
        .map_err(map_err)?;
    let s_idx = Tensor::arange(dev, 0.0, s_len as f32, 1.0)
        .map_err(map_err)?
        .reshape([1, 1, s_len])
        .map_err(map_err)?;
    let vs_t = Tensor::from_slice_f32(dev, &valid_s_f, [b, 1, 1]).map_err(map_err)?;
    let vt_denom_t = Tensor::from_slice_f32(dev, &valid_t_denom_f, [b, 1, 1]).map_err(map_err)?;
    let inv_2sig2_t = Tensor::from_slice_f32(dev, &inv_2sig2_f, [b, 1, 1]).map_err(map_err)?;

    let center = t_idx
        .add_scalar(0.5)
        .map_err(map_err)?
        .div(&vt_denom_t)
        .map_err(map_err)?
        .mul(&vs_t)
        .map_err(map_err)?
        .sub_scalar(0.5)
        .map_err(map_err)?; // [B, T, 1]
    let diff = s_idx.sub(&center).map_err(map_err)?; // [B, T, S]
    let raw_w = diff
        .square()
        .map_err(map_err)?
        .mul(&inv_2sig2_t)
        .map_err(map_err)?
        .neg()
        .map_err(map_err)?
        .exp()
        .map_err(map_err)?; // [B, T, S]
    let s_mask = s_idx.lt(&vs_t).map_err(map_err)?; // [B, 1, S]
    let masked_w = raw_w.mul(&s_mask).map_err(map_err)?;
    let row_sum = masked_w
        .sum_dim(-1, true)
        .map_err(map_err)?
        .clamp(1e-8, f32::MAX)
        .map_err(map_err)?;
    let mut q_t = masked_w.div(&row_sum).map_err(map_err)?;

    // Mask padded target positions to 0.0 (prefix-padded fast path uploads only [B] floats).
    let t_mask = if batch.tgt_is_prefix_padded && has_precomputed_lens {
        let raw_vt_t = Tensor::from_slice_f32(dev, &raw_valid_t_f, [b, 1, 1]).map_err(map_err)?;
        t_idx.lt(&raw_vt_t).map_err(map_err)?
    } else {
        let mask_v: Vec<f32> = batch
            .tgt_ids
            .iter()
            .map(|&tid| if tid != pad_id { 1.0 } else { 0.0 })
            .collect();
        Tensor::from_slice_f32(dev, &mask_v, [b, t_len, 1]).map_err(map_err)?
    };
    q_t = q_t.mul(&t_mask).map_err(map_err)?;

    // 2. Sparse exact-gloss overrides (uploaded ONLY for the few (bi, ti) rows with exact hits).
    if batch.batch_has_gloss {
        let has_csr = batch.seq_gloss_offsets.len() == b + 1;
        let gloss_b = batch.bare_suffix_start.min(b);
        let mut override_rows: Vec<i32> = Vec::new();
        let mut override_flat_idxs: Vec<i32> = Vec::new();
        let mut override_vals: Vec<f32> = Vec::new();
        let mut hit_positions: Vec<usize> = Vec::new();

        let scan_end = if has_csr && gloss_b > 0 { gloss_b } else { b };
        for bi in 0..scan_end {
            if batch.has_gloss[bi] <= 0.5 {
                continue;
            }
            let valid_s = valid_s_f[bi] as usize;
            let t_base = bi * t_len;
            let s_base = bi * s_len;
            let g_slice = if has_csr {
                Some(
                    &batch.seq_gloss_entries
                        [batch.seq_gloss_offsets[bi]..batch.seq_gloss_offsets[bi + 1]],
                )
            } else {
                None
            };
            if let Some(entries) = g_slice
                && entries.is_empty()
            {
                continue;
            }
            for ti in 0..t_len {
                let tid = batch.tgt_ids[t_base + ti];
                if tid == pad_id {
                    continue;
                }
                hit_positions.clear();
                if let Some(entries) = g_slice {
                    for &(si_u16, sid) in entries {
                        let si = usize::from(si_u16);
                        if si < valid_s && sid == tid {
                            hit_positions.push(si);
                        }
                    }
                } else {
                    for si in 0..valid_s {
                        if batch.gloss_mask[s_base + si] > 0.5 && batch.src_ids[s_base + si] == tid
                        {
                            hit_positions.push(si);
                        }
                    }
                }
                if !hit_positions.is_empty() {
                    let row = bi * t_len + ti;
                    override_rows.push(row as i32);
                    let w = 1.0 / (hit_positions.len() as f32);
                    let row_off = row * s_len;
                    for &si in &hit_positions {
                        override_flat_idxs.push((row_off + si) as i32);
                        override_vals.push(w);
                    }
                }
            }
        }

        if !override_rows.is_empty() {
            let k_rows = override_rows.len();
            let row_idx_t =
                Tensor::from_slice_i32(dev, &override_rows, [k_rows]).map_err(map_err)?;
            let neg_ones = Tensor::full(dev, [k_rows], -1.0).map_err(map_err)?;
            let keep_rows = Tensor::ones(dev, [b * t_len], DType::F32)
                .map_err(map_err)?
                .index_add(0, &row_idx_t, &neg_ones)
                .map_err(map_err)?
                .reshape([b, t_len, 1])
                .map_err(map_err)?;
            q_t = q_t.mul(&keep_rows).map_err(map_err)?;

            let k_hits = override_flat_idxs.len();
            let flat_idx_t =
                Tensor::from_slice_i32(dev, &override_flat_idxs, [k_hits]).map_err(map_err)?;
            let vals_t = Tensor::from_slice_f32(dev, &override_vals, [k_hits]).map_err(map_err)?;
            q_t = q_t
                .reshape([b * t_len * s_len])
                .map_err(map_err)?
                .index_add(0, &flat_idx_t, &vals_t)
                .map_err(map_err)?
                .reshape([b, t_len, s_len])
                .map_err(map_err)?;
        }
    }

    let attn_f32 = if attn_bts.dtype() != DType::F32 {
        attn_bts.to_dtype(DType::F32).map_err(map_err)?
    } else {
        attn_bts.clone()
    };
    let log_a = attn_f32
        .add_scalar(1e-7)
        .map_err(map_err)?
        .log()
        .map_err(map_err)?;
    let ce = log_a
        .mul(&Variable::constant(q_t))
        .map_err(map_err)?
        .sum_all()
        .map_err(map_err)?
        .mul_scalar(-1.0 / (active_rows.max(1) as f32))
        .map_err(map_err)?;
    Ok(ce)
}

/// Pure-Rust differentiable symmetric `Q4_G64` (`group_size = 64`, quantized to `[-7, 7]`)
/// Straight-Through Estimator (STE) fake quantization using `tensa-tensor` + `tensa-autograd`
/// primitives only (works identically on CPU, Metal, and CUDA).
///
/// - If `w` is not 2D or its inner dimension `K` is not divisible by `64`, returns `Ok(w.clone())`
///   gracefully so tiny smoke configs continue working unchanged.
/// - Forward sees exact symmetric `Q4_G64` dequantized weights; backward passes `dL/dw = dL/dq`
///   straight through with exact STE Jacobian `1.0`.
pub fn fake_quant_q4_g64_ste<B: PrimBackend>(w: &Variable<B>) -> Result<Variable<B>, String> {
    let dims = w.dims();
    if dims.len() != 2 {
        return Ok(w.clone());
    }
    let (m, k) = (dims[0], dims[1]);
    if k == 0 || !k.is_multiple_of(64) {
        return Ok(w.clone());
    }
    let groups = k / 64;
    let orig_dtype = w.dtype();
    let delta = no_grad(|| -> TrainResult<Tensor<B>> {
        let w_detached = ensure_f32(w.data()).map_err(map_err)?;
        let w_blk = w_detached.reshape([m, groups, 64]).map_err(map_err)?;
        let scale = w_blk
            .abs()
            .map_err(map_err)?
            .max_dim(-1, true)
            .map_err(map_err)?
            .div_scalar(7.0)
            .map_err(map_err)?
            .clamp(1e-8, 1e30)
            .map_err(map_err)?;
        let scaled = w_blk.div(&scale).map_err(map_err)?;
        // Exact symmetric round-half-away-from-zero: sign(x) * floor(|x| + 0.5).
        let abs_rounded = scaled
            .abs()
            .map_err(map_err)?
            .add_scalar(0.5)
            .map_err(map_err)?
            .floor()
            .map_err(map_err)?;
        let rounded = scaled
            .sign()
            .map_err(map_err)?
            .mul(&abs_rounded)
            .map_err(map_err)?;
        let q = rounded
            .clamp(-7.0, 7.0)
            .map_err(map_err)?
            .mul(&scale)
            .map_err(map_err)?
            .reshape([m, k])
            .map_err(map_err)?;
        let d_f32 = q.sub(&w_detached).map_err(map_err)?;
        ensure_dtype(&d_f32, orig_dtype).map_err(map_err)
    })?;
    w.add(&Variable::constant(delta)).map_err(map_err)
}

/// Pure-Rust differentiable per-token symmetric INT8 activation (`[-127, 127]`) Straight-Through
/// Estimator (STE) fake quantization matching `glossa-core::simd::quantize_vec_i8`:
/// `scale = max(|x|, dim=-1, keepdim=true) / 127.0`, clamped to `[1e-8, 1e30]`,
/// `q = clamp(sign(x) * floor(|x / scale| + 0.5), -127.0, 127.0) * scale`.
///
/// Forward sees exact per-token INT8 dequantized activations; backward passes `dL/dx = dL/dq`
/// straight through with exact STE Jacobian `1.0`.
pub fn fake_quant_act_i8_ste<B: PrimBackend>(x: &Variable<B>) -> Result<Variable<B>, String> {
    let dims = x.dims();
    if dims.is_empty() || *dims.last().unwrap_or(&0) == 0 {
        return Ok(x.clone());
    }
    let orig_dtype = x.dtype();
    let delta = no_grad(|| -> TrainResult<Tensor<B>> {
        let x_detached = ensure_f32(x.data()).map_err(map_err)?;
        let scale = x_detached
            .abs()
            .map_err(map_err)?
            .max_dim(-1, true)
            .map_err(map_err)?
            .div_scalar(127.0)
            .map_err(map_err)?
            .clamp(1e-8, 1e30)
            .map_err(map_err)?;
        let scaled = x_detached.div(&scale).map_err(map_err)?;
        // Exact symmetric round-half-away-from-zero: sign(x) * floor(|x| + 0.5).
        let abs_rounded = scaled
            .abs()
            .map_err(map_err)?
            .add_scalar(0.5)
            .map_err(map_err)?
            .floor()
            .map_err(map_err)?;
        let rounded = scaled
            .sign()
            .map_err(map_err)?
            .mul(&abs_rounded)
            .map_err(map_err)?;
        let q = rounded
            .clamp(-127.0, 127.0)
            .map_err(map_err)?
            .mul(&scale)
            .map_err(map_err)?;
        let d_f32 = q.sub(&x_detached).map_err(map_err)?;
        ensure_dtype(&d_f32, orig_dtype).map_err(map_err)
    })?;
    x.add(&Variable::constant(delta)).map_err(map_err)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;
    use tensa_tensor::Device;

    use super::*;

    fn cpu_dev() -> Device<CpuContext> {
        Device::new(Arc::new(CpuContext::new())).expect("cpu device")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn ssru_parallel_scan_matches_sequential_forward_and_backward() -> TrainResult<()> {
        let dev = cpu_dev();
        let (b, t_len, d) = (3, 13, 8);
        let f_data: Vec<f32> = (0..b * t_len * d)
            .map(|i| 0.2 + 0.6 * ((i * 17 % 97) as f32 / 97.0))
            .collect();
        let c_data: Vec<f32> = (0..b * t_len * d)
            .map(|i| ((i * 31 % 89) as f32 / 44.5) - 1.0)
            .collect();
        let w_data: Vec<f32> = (0..b * t_len * d)
            .map(|i| ((i * 13 % 71) as f32 / 35.5) - 1.0)
            .collect();

        // Reference sequential autograd recurrence.
        let f_ref = Variable::new(
            Tensor::from_slice_f32(&dev, &f_data, [b, t_len, d]).map_err(map_err)?,
            true,
        );
        let c_ref = Variable::new(
            Tensor::from_slice_f32(&dev, &c_data, [b, t_len, d]).map_err(map_err)?,
            true,
        );
        let w_v = Variable::constant(
            Tensor::from_slice_f32(&dev, &w_data, [b, t_len, d]).map_err(map_err)?,
        );
        let mut state =
            Variable::constant(Tensor::zeros(&dev, [b, 1, d], DType::F32).map_err(map_err)?);
        let mut steps = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let ft = f_ref.narrow(1, t, 1).map_err(map_err)?;
            let ct = c_ref.narrow(1, t, 1).map_err(map_err)?;
            let omf = ft.affine(-1.0, 1.0).map_err(map_err)?;
            state = ft
                .mul(&state)
                .map_err(map_err)?
                .add(&omf.mul(&ct).map_err(map_err)?)
                .map_err(map_err)?;
            steps.push(state.clone());
        }
        let refs: Vec<&Variable<CpuContext>> = steps.iter().collect();
        let out_ref = Variable::cat(&refs, 1).map_err(map_err)?;
        let loss_ref = out_ref
            .mul(&w_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?;
        loss_ref.backward().map_err(map_err)?;

        // Parallel Hillis-Steele custom op.
        let f_par = Variable::new(
            Tensor::from_slice_f32(&dev, &f_data, [b, t_len, d]).map_err(map_err)?,
            true,
        );
        let c_par = Variable::new(
            Tensor::from_slice_f32(&dev, &c_data, [b, t_len, d]).map_err(map_err)?,
            true,
        );
        let out_par = ssru_parallel_scan(&f_par, &c_par)?;
        let loss_par = out_par
            .mul(&w_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?;
        loss_par.backward().map_err(map_err)?;

        let fwd_diff = max_abs_diff(
            &out_ref.data().to_vec_f32().map_err(map_err)?,
            &out_par.data().to_vec_f32().map_err(map_err)?,
        );
        let df_diff = max_abs_diff(
            &f_ref
                .grad()
                .expect("f_ref grad")
                .to_vec_f32()
                .map_err(map_err)?,
            &f_par
                .grad()
                .expect("f_par grad")
                .to_vec_f32()
                .map_err(map_err)?,
        );
        let dc_diff = max_abs_diff(
            &c_ref
                .grad()
                .expect("c_ref grad")
                .to_vec_f32()
                .map_err(map_err)?,
            &c_par
                .grad()
                .expect("c_par grad")
                .to_vec_f32()
                .map_err(map_err)?,
        );
        assert!(fwd_diff < 1e-5, "ssru fwd diff {fwd_diff}");
        assert!(df_diff < 1e-4, "ssru df diff {df_diff}");
        assert!(dc_diff < 1e-4, "ssru dc diff {dc_diff}");
        Ok(())
    }

    #[test]
    fn masked_sdpa_matches_naive_forward_and_backward() -> TrainResult<()> {
        let dev = cpu_dev();
        let (b, h, sq, sk, hd) = (2, 3, 5, 7, 4);
        let scale = 1.0 / (hd as f32).sqrt();
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 29 + seed * 13) % 101) as f32 / 50.5) - 1.0)
                .collect()
        };
        let qd = mk(b * h * sq * hd, 1);
        let kd = mk(b * h * sk * hd, 2);
        let vd = mk(b * h * sk * hd, 3);
        let gd = mk(b * h * sq * hd, 4);
        let bias_d = vec![
            0.0, 0.0, 0.0, 0.0, -1e9, -1e9, -1e9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1e9,
        ];
        let bias_t = Tensor::from_slice_f32(&dev, &bias_d, [b, 1, 1, sk]).map_err(map_err)?;
        let g_v =
            Variable::constant(Tensor::from_slice_f32(&dev, &gd, [b, h, sq, hd]).map_err(map_err)?);

        let q1 = Variable::new(
            Tensor::from_slice_f32(&dev, &qd, [b, h, sq, hd]).map_err(map_err)?,
            true,
        );
        let k1 = Variable::new(
            Tensor::from_slice_f32(&dev, &kd, [b, h, sk, hd]).map_err(map_err)?,
            true,
        );
        let v1 = Variable::new(
            Tensor::from_slice_f32(&dev, &vd, [b, h, sk, hd]).map_err(map_err)?,
            true,
        );
        let out1 = q1
            .matmul_transposed(&k1, false, true)
            .map_err(map_err)?
            .mul_scalar(scale)
            .map_err(map_err)?
            .add(&Variable::constant(bias_t.clone()))
            .map_err(map_err)?
            .softmax(-1)
            .map_err(map_err)?
            .matmul(&v1)
            .map_err(map_err)?;
        out1.mul(&g_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?
            .backward()
            .map_err(map_err)?;

        let q2 = Variable::new(
            Tensor::from_slice_f32(&dev, &qd, [b, h, sq, hd]).map_err(map_err)?,
            true,
        );
        let k2 = Variable::new(
            Tensor::from_slice_f32(&dev, &kd, [b, h, sk, hd]).map_err(map_err)?,
            true,
        );
        let v2 = Variable::new(
            Tensor::from_slice_f32(&dev, &vd, [b, h, sk, hd]).map_err(map_err)?,
            true,
        );
        let out2 = masked_sdpa(&q2, &k2, &v2, Some(&bias_t), scale)?;
        out2.mul(&g_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?
            .backward()
            .map_err(map_err)?;

        assert!(
            max_abs_diff(
                &out1.data().to_vec_f32().map_err(map_err)?,
                &out2.data().to_vec_f32().map_err(map_err)?
            ) < 1e-5
        );
        assert!(
            max_abs_diff(
                &q1.grad().expect("q1").to_vec_f32().map_err(map_err)?,
                &q2.grad().expect("q2").to_vec_f32().map_err(map_err)?
            ) < 1e-5
        );
        assert!(
            max_abs_diff(
                &k1.grad().expect("k1").to_vec_f32().map_err(map_err)?,
                &k2.grad().expect("k2").to_vec_f32().map_err(map_err)?
            ) < 1e-5
        );
        assert!(
            max_abs_diff(
                &v1.grad().expect("v1").to_vec_f32().map_err(map_err)?,
                &v2.grad().expect("v2").to_vec_f32().map_err(map_err)?
            ) < 1e-5
        );
        Ok(())
    }

    #[test]
    fn chunked_copy_loss_matches_naive_with_duplicates_and_padding() -> TrainResult<()> {
        let dev = cpu_dev();
        let (b, s_len, t_len, v_size, r_dim) = (2, 4, 3, 19, 6);
        let n_rows = b * t_len;
        let eps = 0.05f32;

        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 23 + seed * 19) % 83) as f32 / 41.5) - 1.0)
                .collect()
        };
        let u_d = mk(n_rows * r_dim, 1);
        let el_d = mk(v_size * r_dim, 2);
        let ob_d = mk(v_size, 3);
        // Sample 0 has glosses with duplicate token ID 7; sample 1 has no glosses.
        let src_ids = vec![3, 7, 7, 11, 2, 4, 5, 0];
        let gloss_mask = vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let tgt_ids = vec![7, 11, 2, 4, 5, 0]; // last position is PAD
        let tok_weights = vec![0.2, 0.2, 0.2, 0.2, 0.2, 0.0];
        let g_d = vec![0.4, 0.6, 0.25, 0.0, 0.0, 0.0];
        let nc_d = vec![
            0.0, 0.3, 0.7, 0.0, // b=0, t=0
            0.0, 0.8, 0.2, 0.0, // b=0, t=1
            0.0, 0.5, 0.5, 0.0, // b=0, t=2
            0.0, 0.0, 0.0, 0.0, // b=1, t=0
            0.0, 0.0, 0.0, 0.0, // b=1, t=1
            0.0, 0.0, 0.0, 0.0, // b=1, t=2
        ];

        // Naive unchunked autograd reference.
        let u1 = Variable::new(
            Tensor::from_slice_f32(&dev, &u_d, [n_rows, r_dim]).map_err(map_err)?,
            true,
        );
        let el1 = Variable::new(
            Tensor::from_slice_f32(&dev, &el_d, [v_size, r_dim]).map_err(map_err)?,
            true,
        );
        let ob1 = Variable::new(
            Tensor::from_slice_f32(&dev, &ob_d, [v_size]).map_err(map_err)?,
            true,
        );
        let g1 = Variable::new(
            Tensor::from_slice_f32(&dev, &g_d, [n_rows, 1]).map_err(map_err)?,
            true,
        );
        let nc1 = Variable::new(
            Tensor::from_slice_f32(&dev, &nc_d, [n_rows, s_len]).map_err(map_err)?,
            true,
        );

        let logits1 = u1.linear(&el1, Some(&ob1)).map_err(map_err)?;
        let p_gen1 = logits1.softmax(-1).map_err(map_err)?;
        let mut p_copy_rows = Vec::with_capacity(n_rows);
        for row in 0..n_rows {
            let b_idx = row / t_len;
            let mut scatter = vec![0.0f32; s_len * v_size];
            for si in 0..s_len {
                if gloss_mask[b_idx * s_len + si] > 0.5 {
                    scatter[si * v_size + src_ids[b_idx * s_len + si] as usize] = 1.0;
                }
            }
            let sc_v = Variable::constant(
                Tensor::from_slice_f32(&dev, &scatter, [s_len, v_size]).map_err(map_err)?,
            );
            let nc_row = nc1.narrow(0, row, 1).map_err(map_err)?;
            p_copy_rows.push(nc_row.matmul(&sc_v).map_err(map_err)?);
        }
        let pc_refs: Vec<&Variable<CpuContext>> = p_copy_rows.iter().collect();
        let p_copy1 = Variable::cat(&pc_refs, 0).map_err(map_err)?;
        let om_g1 = g1.affine(-1.0, 1.0).map_err(map_err)?;
        let probs1 = p_gen1
            .mul(&om_g1)
            .map_err(map_err)?
            .add(&p_copy1.mul(&g1).map_err(map_err)?)
            .map_err(map_err)?;

        let smooth = eps / (v_size as f32);
        let mut tgt_dist = vec![0.0f32; n_rows * v_size];
        for row in 0..n_rows {
            let w = tok_weights[row];
            for v in 0..v_size {
                tgt_dist[row * v_size + v] = w * smooth;
            }
            tgt_dist[row * v_size + tgt_ids[row] as usize] += w * (1.0 - eps);
        }
        let td_v = Variable::constant(
            Tensor::from_slice_f32(&dev, &tgt_dist, [n_rows, v_size]).map_err(map_err)?,
        );
        let loss1 = probs1
            .add_scalar(1e-7)
            .map_err(map_err)?
            .log()
            .map_err(map_err)?
            .mul(&td_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?
            .mul_scalar(-1.0)
            .map_err(map_err)?;
        loss1.backward().map_err(map_err)?;

        // Chunked op with tiny chunk_size = 2 (forces 3 chunks: mixed copy + pure gen!).
        let u2 = Variable::new(
            Tensor::from_slice_f32(&dev, &u_d, [n_rows, r_dim]).map_err(map_err)?,
            true,
        );
        let el2 = Variable::new(
            Tensor::from_slice_f32(&dev, &el_d, [v_size, r_dim]).map_err(map_err)?,
            true,
        );
        let ob2 = Variable::new(
            Tensor::from_slice_f32(&dev, &ob_d, [v_size]).map_err(map_err)?,
            true,
        );
        let g2 = Variable::new(
            Tensor::from_slice_f32(&dev, &g_d, [n_rows, 1]).map_err(map_err)?,
            true,
        );
        let nc2 = Variable::new(
            Tensor::from_slice_f32(&dev, &nc_d, [n_rows, s_len]).map_err(map_err)?,
            true,
        );
        let spec = ChunkedLossSpec {
            tgt_ids,
            tok_weights,
            src_ids,
            gloss_mask,
            src_len: s_len,
            tgt_len: t_len,
            label_smoothing: eps,
            chunk_size: 2,
        };
        let loss2 = chunked_factorized_copy_loss(&u2, &el2, &ob2, Some((&g2, &nc2)), spec)?;
        loss2.backward().map_err(map_err)?;

        let l1 = loss1.data().item_f32().map_err(map_err)?;
        let l2 = loss2.data().item_f32().map_err(map_err)?;
        assert!((l1 - l2).abs() < 1e-5, "loss mismatch {l1} vs {l2}");
        assert!(
            max_abs_diff(
                &u1.grad().expect("u1").to_vec_f32().map_err(map_err)?,
                &u2.grad().expect("u2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &el1.grad().expect("el1").to_vec_f32().map_err(map_err)?,
                &el2.grad().expect("el2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &ob1.grad().expect("ob1").to_vec_f32().map_err(map_err)?,
                &ob2.grad().expect("ob2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &nc1.grad().expect("nc1").to_vec_f32().map_err(map_err)?,
                &nc2.grad().expect("nc2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        // Check g grad on rows with glosses (rows 0..3); rows 3..6 are masked out by has_gloss=0.
        let g1_v = g1.grad().expect("g1").to_vec_f32().map_err(map_err)?;
        let g2_v = g2.grad().expect("g2").to_vec_f32().map_err(map_err)?;
        assert!(max_abs_diff(&g1_v[0..3], &g2_v[0..3]) < 1e-4);
        Ok(())
    }

    #[test]
    fn fused_encoder_self_attn_matches_naive_forward_and_backward() -> TrainResult<()> {
        let dev = cpu_dev();
        let (b, s, h, hd) = (2, 6, 3, 4);
        let d = h * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 37 + seed * 17) % 97) as f32 / 48.5) - 1.0)
                .collect()
        };
        let xd = mk(b * s * d, 1);
        let qkvd = mk(3 * d * d, 2);
        let outd = mk(d * d, 3);
        let gd = mk(b * s * d, 4);

        let half = hd / 2;
        let mut cos_v = Vec::with_capacity(s * half);
        let mut sin_v = Vec::with_capacity(s * half);
        for pos in 0..s {
            for i in 0..half {
                let angle = (pos as f32) * 10_000.0f32.powf(-((2 * i) as f32) / (hd as f32));
                cos_v.push(angle.cos());
                sin_v.push(angle.sin());
            }
        }
        let cos = Tensor::from_slice_f32(&dev, &cos_v, [s, half]).map_err(map_err)?;
        let sin = Tensor::from_slice_f32(&dev, &sin_v, [s, half]).map_err(map_err)?;
        let bias_d = vec![
            0.0, 0.0, 0.0, 0.0, -1e9, -1e9, 0.0, 0.0, 0.0, 0.0, 0.0, -1e9,
        ];
        let bias = Tensor::from_slice_f32(&dev, &bias_d, [b, 1, 1, s]).map_err(map_err)?;
        let g_v =
            Variable::constant(Tensor::from_slice_f32(&dev, &gd, [b, s, d]).map_err(map_err)?);

        // Naive reference.
        let x1 = Variable::new(
            Tensor::from_slice_f32(&dev, &xd, [b, s, d]).map_err(map_err)?,
            true,
        );
        let qkv_w1 = Variable::new(
            Tensor::from_slice_f32(&dev, &qkvd, [3 * d, d]).map_err(map_err)?,
            true,
        );
        let out_w1 = Variable::new(
            Tensor::from_slice_f32(&dev, &outd, [d, d]).map_err(map_err)?,
            true,
        );
        let qkv1 = x1.linear(&qkv_w1, None).map_err(map_err)?;
        let q1 = tensa_autograd::rope_1d(
            &qkv1
                .narrow(-1, 0, d)
                .map_err(map_err)?
                .reshape([b, s, h, hd])
                .map_err(map_err)?
                .transpose(1, 2)
                .map_err(map_err)?,
            &cos,
            &sin,
        )
        .map_err(map_err)?;
        let k1 = tensa_autograd::rope_1d(
            &qkv1
                .narrow(-1, d, d)
                .map_err(map_err)?
                .reshape([b, s, h, hd])
                .map_err(map_err)?
                .transpose(1, 2)
                .map_err(map_err)?,
            &cos,
            &sin,
        )
        .map_err(map_err)?;
        let v1 = qkv1
            .narrow(-1, 2 * d, d)
            .map_err(map_err)?
            .reshape([b, s, h, hd])
            .map_err(map_err)?
            .transpose(1, 2)
            .map_err(map_err)?;
        let ctx1 = masked_sdpa(&q1, &k1, &v1, Some(&bias), scale)?
            .transpose(1, 2)
            .map_err(map_err)?
            .reshape([b, s, d])
            .map_err(map_err)?;
        let y1 = ctx1.linear(&out_w1, None).map_err(map_err)?;
        y1.mul(&g_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?
            .backward()
            .map_err(map_err)?;

        // Fused op.
        let x2 = Variable::new(
            Tensor::from_slice_f32(&dev, &xd, [b, s, d]).map_err(map_err)?,
            true,
        );
        let qkv_w2 = Variable::new(
            Tensor::from_slice_f32(&dev, &qkvd, [3 * d, d]).map_err(map_err)?,
            true,
        );
        let out_w2 = Variable::new(
            Tensor::from_slice_f32(&dev, &outd, [d, d]).map_err(map_err)?,
            true,
        );
        let y2 = fused_encoder_self_attn(&x2, &qkv_w2, &out_w2, &cos, &sin, Some(&bias), h, scale)?;
        y2.mul(&g_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?
            .backward()
            .map_err(map_err)?;

        assert!(
            max_abs_diff(
                &y1.data().to_vec_f32().map_err(map_err)?,
                &y2.data().to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &x1.grad().expect("x1").to_vec_f32().map_err(map_err)?,
                &x2.grad().expect("x2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &qkv_w1.grad().expect("qkv1").to_vec_f32().map_err(map_err)?,
                &qkv_w2.grad().expect("qkv2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &out_w1.grad().expect("out1").to_vec_f32().map_err(map_err)?,
                &out_w2.grad().expect("out2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        Ok(())
    }

    #[test]
    fn analytical_cpo_gradient_matches_naive_autograd_with_copy_gate() -> TrainResult<()> {
        let dev = cpu_dev();
        let (b, s_len, tw_len, tl_len, v_size, r_dim) = (2, 4, 3, 2, 17, 5);
        let nw = b * tw_len;
        let nl = b * tl_len;
        let beta = 0.25f32;
        let nll_weight = 0.5f32;

        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 19 + seed * 29) % 79) as f32 / 39.5) - 1.0)
                .collect()
        };
        let uw_d = mk(nw * r_dim, 1);
        let ul_d = mk(nl * r_dim, 2);
        let el_d = mk(v_size * r_dim, 3);
        let ob_d = mk(v_size, 4);
        let src_ids = vec![3, 7, 7, 11, 2, 4, 5, 0];
        let gloss_mask = vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let tgt_w = vec![7, 11, 2, 4, 5, 0]; // seq0 len=3, seq1 len=2 (last is PAD=0)
        let tgt_l = vec![11, 7, 5, 0]; // seq0 len=2, seq1 len=1 (last is PAD=0)
        let gw_d = vec![0.4, 0.5, 0.3, 0.0, 0.0, 0.0];
        let gl_d = vec![0.35, 0.55, 0.0, 0.0];
        let ncw_d = vec![
            0.0, 0.3, 0.7, 0.0, 0.0, 0.6, 0.4, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let ncl_d = vec![
            0.0, 0.4, 0.6, 0.0, 0.0, 0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];

        // 1. Naive full-autograd reference CPO loss:
        //    L = mean_i [ -log(sigmoid(beta * (avg_w[i] - avg_l[i]))) - nll_weight * avg_w[i] ]
        let uw1 = Variable::new(
            Tensor::from_slice_f32(&dev, &uw_d, [nw, r_dim]).map_err(map_err)?,
            true,
        );
        let ul1 = Variable::new(
            Tensor::from_slice_f32(&dev, &ul_d, [nl, r_dim]).map_err(map_err)?,
            true,
        );
        let el1 = Variable::new(
            Tensor::from_slice_f32(&dev, &el_d, [v_size, r_dim]).map_err(map_err)?,
            true,
        );
        let ob1 = Variable::new(
            Tensor::from_slice_f32(&dev, &ob_d, [v_size]).map_err(map_err)?,
            true,
        );
        let gw1 = Variable::new(
            Tensor::from_slice_f32(&dev, &gw_d, [nw, 1]).map_err(map_err)?,
            true,
        );
        let gl1 = Variable::new(
            Tensor::from_slice_f32(&dev, &gl_d, [nl, 1]).map_err(map_err)?,
            true,
        );
        let ncw1 = Variable::new(
            Tensor::from_slice_f32(&dev, &ncw_d, [nw, s_len]).map_err(map_err)?,
            true,
        );
        let ncl1 = Variable::new(
            Tensor::from_slice_f32(&dev, &ncl_d, [nl, s_len]).map_err(map_err)?,
            true,
        );

        let naive_seq_lp = |u: &Variable<CpuContext>,
                            g: &Variable<CpuContext>,
                            nc: &Variable<CpuContext>,
                            tgt: &[i32],
                            t_len: usize|
         -> TrainResult<Vec<Variable<CpuContext>>> {
            let n_r = b * t_len;
            let p_gen = u
                .linear(&el1, Some(&ob1))
                .map_err(map_err)?
                .softmax(-1)
                .map_err(map_err)?;
            let mut p_copy_rows = Vec::with_capacity(n_r);
            for row in 0..n_r {
                let bi = row / t_len;
                let mut sc = vec![0.0f32; s_len * v_size];
                for si in 0..s_len {
                    if gloss_mask[bi * s_len + si] > 0.5 {
                        sc[si * v_size + src_ids[bi * s_len + si] as usize] = 1.0;
                    }
                }
                let sc_v = Variable::constant(
                    Tensor::from_slice_f32(&dev, &sc, [s_len, v_size]).map_err(map_err)?,
                );
                p_copy_rows.push(
                    nc.narrow(0, row, 1)
                        .map_err(map_err)?
                        .matmul(&sc_v)
                        .map_err(map_err)?,
                );
            }
            let refs: Vec<&Variable<CpuContext>> = p_copy_rows.iter().collect();
            let p_copy = Variable::cat(&refs, 0).map_err(map_err)?;
            let om_g = g.affine(-1.0, 1.0).map_err(map_err)?;
            let log_p = p_gen
                .mul(&om_g)
                .map_err(map_err)?
                .add(&p_copy.mul(g).map_err(map_err)?)
                .map_err(map_err)?
                .add_scalar(1e-7)
                .map_err(map_err)?
                .log()
                .map_err(map_err)?;

            let mut seq_avgs = Vec::with_capacity(b);
            for bi in 0..b {
                let mut one_hots = vec![0.0f32; n_r * v_size];
                let mut cnt = 0usize;
                for ti in 0..t_len {
                    let row = bi * t_len + ti;
                    if tgt[row] != 0 {
                        one_hots[row * v_size + tgt[row] as usize] = 1.0;
                        cnt += 1;
                    }
                }
                let mask_v = Variable::constant(
                    Tensor::from_slice_f32(&dev, &one_hots, [n_r, v_size]).map_err(map_err)?,
                );
                let avg = log_p
                    .mul(&mask_v)
                    .map_err(map_err)?
                    .sum_all()
                    .map_err(map_err)?
                    .mul_scalar(1.0 / (cnt as f32))
                    .map_err(map_err)?;
                seq_avgs.push(avg);
            }
            Ok(seq_avgs)
        };

        let avg_w1 = naive_seq_lp(&uw1, &gw1, &ncw1, &tgt_w, tw_len)?;
        let avg_l1 = naive_seq_lp(&ul1, &gl1, &ncl1, &tgt_l, tl_len)?;
        let mut loss_terms = Vec::with_capacity(b);
        for bi in 0..b {
            let margin = avg_w1[bi]
                .sub(&avg_l1[bi])
                .map_err(map_err)?
                .mul_scalar(beta)
                .map_err(map_err)?;
            let pref = margin
                .sigmoid()
                .map_err(map_err)?
                .log()
                .map_err(map_err)?
                .mul_scalar(-1.0)
                .map_err(map_err)?;
            let nll = avg_w1[bi].mul_scalar(-nll_weight).map_err(map_err)?;
            loss_terms.push(
                pref.add(&nll)
                    .map_err(map_err)?
                    .mul_scalar(1.0 / (b as f32))
                    .map_err(map_err)?,
            );
        }
        let loss1 = loss_terms[0].add(&loss_terms[1]).map_err(map_err)?;
        loss1.backward().map_err(map_err)?;

        // 2. Two-pass chunked analytical CPO gradient (chunk_size = 2).
        let uw2 = Variable::new(
            Tensor::from_slice_f32(&dev, &uw_d, [nw, r_dim]).map_err(map_err)?,
            true,
        );
        let ul2 = Variable::new(
            Tensor::from_slice_f32(&dev, &ul_d, [nl, r_dim]).map_err(map_err)?,
            true,
        );
        let el2 = Variable::new(
            Tensor::from_slice_f32(&dev, &el_d, [v_size, r_dim]).map_err(map_err)?,
            true,
        );
        let ob2 = Variable::new(
            Tensor::from_slice_f32(&dev, &ob_d, [v_size]).map_err(map_err)?,
            true,
        );
        let gw2 = Variable::new(
            Tensor::from_slice_f32(&dev, &gw_d, [nw, 1]).map_err(map_err)?,
            true,
        );
        let gl2 = Variable::new(
            Tensor::from_slice_f32(&dev, &gl_d, [nl, 1]).map_err(map_err)?,
            true,
        );
        let ncw2 = Variable::new(
            Tensor::from_slice_f32(&dev, &ncw_d, [nw, s_len]).map_err(map_err)?,
            true,
        );
        let ncl2 = Variable::new(
            Tensor::from_slice_f32(&dev, &ncl_d, [nl, s_len]).map_err(map_err)?,
            true,
        );

        let base_w_spec = ChunkedLossSpec {
            tgt_ids: tgt_w.clone(),
            tok_weights: vec![0.0; nw],
            src_ids: src_ids.clone(),
            gloss_mask: gloss_mask.clone(),
            src_len: s_len,
            tgt_len: tw_len,
            label_smoothing: 0.0,
            chunk_size: 2,
        };
        let base_l_spec = ChunkedLossSpec {
            tgt_ids: tgt_l.clone(),
            tok_weights: vec![0.0; nl],
            src_ids,
            gloss_mask,
            src_len: s_len,
            tgt_len: tl_len,
            label_smoothing: 0.0,
            chunk_size: 2,
        };
        let avg_w2 = chunked_seq_avg_logprobs(
            uw2.data(),
            el2.data(),
            ob2.data(),
            Some((gw2.data(), ncw2.data())),
            &base_w_spec,
            b,
        )?;
        let avg_l2 = chunked_seq_avg_logprobs(
            ul2.data(),
            el2.data(),
            ob2.data(),
            Some((gl2.data(), ncl2.data())),
            &base_l_spec,
            b,
        )?;

        let mut w_weights = vec![0.0f32; nw];
        let mut l_weights = vec![0.0f32; nl];
        for bi in 0..b {
            let m = beta * (avg_w2[bi] - avg_l2[bi]);
            let s_i = 1.0 / (1.0 + m.exp());
            let lw = (0..tw_len)
                .filter(|&ti| tgt_w[bi * tw_len + ti] != 0)
                .count() as f32;
            let ll = (0..tl_len)
                .filter(|&ti| tgt_l[bi * tl_len + ti] != 0)
                .count() as f32;
            let ww = (beta * s_i + nll_weight) / ((b as f32) * lw);
            let wl = -(beta * s_i) / ((b as f32) * ll);
            for ti in 0..tw_len {
                if tgt_w[bi * tw_len + ti] != 0 {
                    w_weights[bi * tw_len + ti] = ww;
                }
            }
            for ti in 0..tl_len {
                if tgt_l[bi * tl_len + ti] != 0 {
                    l_weights[bi * tl_len + ti] = wl;
                }
            }
        }
        let mut w_spec = base_w_spec;
        w_spec.tok_weights = w_weights;
        let mut l_spec = base_l_spec;
        l_spec.tok_weights = l_weights;

        let surr_w = chunked_factorized_copy_loss(&uw2, &el2, &ob2, Some((&gw2, &ncw2)), w_spec)?;
        surr_w.backward().map_err(map_err)?;
        let surr_l = chunked_factorized_copy_loss(&ul2, &el2, &ob2, Some((&gl2, &ncl2)), l_spec)?;
        surr_l.backward().map_err(map_err)?;

        assert!(
            max_abs_diff(
                &uw1.grad().expect("uw1").to_vec_f32().map_err(map_err)?,
                &uw2.grad().expect("uw2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &ul1.grad().expect("ul1").to_vec_f32().map_err(map_err)?,
                &ul2.grad().expect("ul2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &el1.grad().expect("el1").to_vec_f32().map_err(map_err)?,
                &el2.grad().expect("el2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &ob1.grad().expect("ob1").to_vec_f32().map_err(map_err)?,
                &ob2.grad().expect("ob2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &ncw1.grad().expect("ncw1").to_vec_f32().map_err(map_err)?,
                &ncw2.grad().expect("ncw2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &ncl1.grad().expect("ncl1").to_vec_f32().map_err(map_err)?,
                &ncl2.grad().expect("ncl2").to_vec_f32().map_err(map_err)?
            ) < 1e-4
        );
        Ok(())
    }

    #[test]
    fn guided_alignment_prefers_monotonic_and_gloss_aligned_attention() -> TrainResult<()> {
        let dev = cpu_dev();
        let ex = crate::data::TokenizedExample {
            src_ids: vec![4, 8, 90, 91, 92, 2],
            dec_in_ids: vec![1, 90, 91, 92],
            tgt_ids: vec![90, 91, 92, 2],
            gloss_mask: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        };
        let batch = TokenizedBatch::collate(&[ex])?;
        // 1. Diagonal-peaked attention [1, 4, 6] (aligned with gloss token 90 at s=2 + monotonic)
        let good_logits = vec![
            0.0, 0.0, 4.0, 0.0, 0.0, 0.0, // t=0 (gloss 90 -> s=2)
            0.0, 0.0, 2.0, 3.0, 0.0, 0.0, // t=1
            0.0, 0.0, 0.0, 2.0, 3.0, 0.0, // t=2
            0.0, 0.0, 0.0, 0.0, 2.0, 3.0, // t=3
        ];
        // 2. Reversed/collapsed attention [1, 4, 6]
        let bad_logits = vec![
            4.0, 0.0, 0.0, 0.0, 0.0, 0.0, // t=0 (wrong)
            0.0, 0.0, 0.0, 0.0, 0.0, 4.0, // t=1 (reversed)
            4.0, 0.0, 0.0, 0.0, 0.0, 0.0, // t=2 (reversed)
            4.0, 0.0, 0.0, 0.0, 0.0, 0.0, // t=3 (reversed)
        ];
        let a_good = Variable::new(
            Tensor::from_slice_f32(&dev, &good_logits, [1, 4, 6]).map_err(map_err)?,
            true,
        )
        .softmax(-1)
        .map_err(map_err)?;
        let a_bad = Variable::new(
            Tensor::from_slice_f32(&dev, &bad_logits, [1, 4, 6]).map_err(map_err)?,
            true,
        )
        .softmax(-1)
        .map_err(map_err)?;
        let l_good = guided_alignment_loss(&a_good, &batch, &dev)?;
        let l_bad = guided_alignment_loss(&a_bad, &batch, &dev)?;
        let vg = l_good.data().item_f32().map_err(map_err)?;
        let vb = l_bad.data().item_f32().map_err(map_err)?;
        assert!(
            vg.is_finite() && vb.is_finite() && vg < vb,
            "good={vg} vs bad={vb}"
        );
        l_good.backward().map_err(map_err)?;
        Ok(())
    }

    /// Original CPU dense `[B * T * S]` Guided Alignment reference used solely to verify exact
    /// numerical parity (`< 1e-5`) of the on-device implementation.
    fn guided_alignment_loss_cpu_ref(
        attn_bts: &Variable<CpuContext>,
        batch: &TokenizedBatch,
        dev: &Device<CpuContext>,
    ) -> TrainResult<Variable<CpuContext>> {
        let b = batch.batch_size;
        let t_len = batch.tgt_len;
        let s_len = batch.src_len;
        let pad_id = i32::from(glossa_core::special::PAD);
        let mut target_dist = vec![0.0f32; b * t_len * s_len];
        let mut active_rows = 0usize;

        for bi in 0..b {
            let s_base = bi * s_len;
            let t_base = bi * t_len;
            let valid_s = (0..s_len)
                .filter(|&si| batch.src_attn_bias[s_base + si] >= -1.0)
                .count()
                .max(1);
            let valid_t = (0..t_len)
                .filter(|&ti| batch.tgt_ids[t_base + ti] != pad_id)
                .count()
                .max(1);
            let sigma = (0.25 * (valid_s as f32)).max(1.5);
            let inv_2sig2 = 0.5 / (sigma * sigma);

            for ti in 0..t_len {
                let tid = batch.tgt_ids[t_base + ti];
                if tid == pad_id {
                    continue;
                }
                active_rows += 1;
                let row_off = (bi * t_len + ti) * s_len;
                let mut exact_hits = 0usize;
                if batch.has_gloss[bi] > 0.5 {
                    for si in 0..valid_s {
                        if batch.gloss_mask[s_base + si] > 0.5 && batch.src_ids[s_base + si] == tid
                        {
                            target_dist[row_off + si] = 1.0;
                            exact_hits += 1;
                        }
                    }
                }
                if exact_hits > 0 {
                    let inv = 1.0 / (exact_hits as f32);
                    for si in 0..valid_s {
                        target_dist[row_off + si] *= inv;
                    }
                } else {
                    let center = ((ti as f32 + 0.5) / (valid_t as f32)) * (valid_s as f32) - 0.5;
                    let mut sum = 0.0f32;
                    for si in 0..valid_s {
                        let diff = (si as f32) - center;
                        let w = (-diff * diff * inv_2sig2).exp();
                        target_dist[row_off + si] = w;
                        sum += w;
                    }
                    let inv = 1.0 / sum.max(1e-8);
                    for si in 0..valid_s {
                        target_dist[row_off + si] *= inv;
                    }
                }
            }
        }
        let q_t = Tensor::from_slice_f32(dev, &target_dist, [b, t_len, s_len]).map_err(map_err)?;
        let log_a = attn_bts
            .add_scalar(1e-7)
            .map_err(map_err)?
            .log()
            .map_err(map_err)?;
        log_a
            .mul(&Variable::constant(q_t))
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?
            .mul_scalar(-1.0 / (active_rows.max(1) as f32))
            .map_err(map_err)
    }

    #[test]
    fn on_device_guided_alignment_matches_cpu_reference_bare_and_glossed() -> TrainResult<()> {
        let dev = cpu_dev();
        let mk_logits = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 29 + seed * 17) % 83) as f32 / 25.0) - 1.5)
                .collect()
        };

        // Case 1: Mixed gloss (with duplicate gloss token ID 90!) + bare + variable lengths +
        //         an all-PAD dummy sequence, aligned to seq_align=8.
        let ex_gloss = crate::data::TokenizedExample {
            src_ids: vec![4, 8, 90, 91, 90, 92, 2],
            dec_in_ids: vec![1, 90, 91, 92],
            tgt_ids: vec![90, 91, 92, 2],
            gloss_mask: vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        };
        let ex_bare = crate::data::TokenizedExample {
            src_ids: vec![4, 8, 50, 51, 2],
            dec_in_ids: vec![1, 60, 61],
            tgt_ids: vec![60, 61, 2],
            gloss_mask: vec![0.0; 5],
        };
        let ex_all_pad_tgt = crate::data::TokenizedExample {
            src_ids: vec![4, 8, 70, 71, 72, 2],
            dec_in_ids: vec![1, 70, 71, 72, 73],
            tgt_ids: vec![0, 0, 0, 0, 0],
            gloss_mask: vec![0.0; 6],
        };
        let batch_mixed =
            TokenizedBatch::collate_aligned(&[ex_bare.clone(), ex_gloss, ex_all_pad_tgt], 8, 32)?;
        assert_eq!(batch_mixed.bare_suffix_start, 1);

        // Case 2: Pure bare batch with padding.
        let batch_bare = TokenizedBatch::collate_aligned(
            &[
                ex_bare,
                crate::data::TokenizedExample {
                    src_ids: vec![4, 8, 12, 13, 14, 15, 16, 17, 18, 2],
                    dec_in_ids: vec![1, 20, 21, 22, 23, 24],
                    tgt_ids: vec![20, 21, 22, 23, 24, 2],
                    gloss_mask: vec![0.0; 10],
                },
            ],
            8,
            32,
        )?;

        // Case 3: Non-contiguous interior PAD edge case.
        let mut batch_non_prefix = TokenizedBatch::collate(&[crate::data::TokenizedExample {
            src_ids: vec![4, 8, 90, 91, 2],
            dec_in_ids: vec![1, 90, 0, 91],
            tgt_ids: vec![90, 0, 91, 2],
            gloss_mask: vec![0.0, 0.0, 1.0, 0.0, 0.0],
        }])?;
        assert!(!batch_non_prefix.tgt_is_prefix_padded);
        batch_non_prefix.has_gloss[0] = 1.0;

        for (label, batch, seed) in [
            ("mixed_gloss_bare_pad", &batch_mixed, 1usize),
            ("pure_bare_pad", &batch_bare, 2usize),
            ("non_prefix_pad", &batch_non_prefix, 3usize),
        ] {
            let shape = [batch.batch_size, batch.tgt_len, batch.src_len];
            let raw = mk_logits(batch.batch_size * batch.tgt_len * batch.src_len, seed);

            let a_ref_in = Variable::new(
                Tensor::from_slice_f32(&dev, &raw, shape).map_err(map_err)?,
                true,
            );
            let a_ref = a_ref_in.softmax(-1).map_err(map_err)?;
            let l_ref = guided_alignment_loss_cpu_ref(&a_ref, batch, &dev)?;
            let v_ref = l_ref.data().item_f32().map_err(map_err)?;
            l_ref.backward().map_err(map_err)?;

            let a_dev_in = Variable::new(
                Tensor::from_slice_f32(&dev, &raw, shape).map_err(map_err)?,
                true,
            );
            let a_dev = a_dev_in.softmax(-1).map_err(map_err)?;
            let l_dev = guided_alignment_loss(&a_dev, batch, &dev)?;
            let v_dev = l_dev.data().item_f32().map_err(map_err)?;
            l_dev.backward().map_err(map_err)?;

            assert!(
                (v_ref - v_dev).abs() < 1e-5,
                "{label}: guided_alignment loss mismatch: ref={v_ref:.7} vs dev={v_dev:.7}"
            );
            let g_diff = max_abs_diff(
                &a_ref_in
                    .grad()
                    .expect("ref grad")
                    .to_vec_f32()
                    .map_err(map_err)?,
                &a_dev_in
                    .grad()
                    .expect("dev grad")
                    .to_vec_f32()
                    .map_err(map_err)?,
            );
            assert!(
                g_diff < 1e-5,
                "{label}: guided_alignment grad mismatch: max_diff={g_diff:.7}"
            );
        }
        Ok(())
    }

    #[test]
    fn masked_sdpa_bshd_and_split_cross_attn_match_bhsd_forward_and_backward() -> TrainResult<()> {
        let dev = cpu_dev();
        let (b, t, s, h, hd) = (2, 5, 7, 3, 4);
        let scale = 1.0 / (hd as f32).sqrt();
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 23 + seed * 19) % 89) as f32 / 44.5) - 1.0)
                .collect()
        };
        let qd = mk(b * t * h * hd, 1);
        let kd = mk(b * s * h * hd, 2);
        let vd = mk(b * s * h * hd, 3);
        let gd = mk(b * t * h * hd, 4);
        let bias_d = vec![
            0.0, 0.0, 0.0, 0.0, -1e9, -1e9, -1e9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1e9,
        ];
        let bias_t = Tensor::from_slice_f32(&dev, &bias_d, [b, 1, 1, s]).map_err(map_err)?;
        let g_v =
            Variable::constant(Tensor::from_slice_f32(&dev, &gd, [b, t, h, hd]).map_err(map_err)?);

        // Reference via [B, H, T, hd] masked_sdpa.
        let q1 = Variable::new(
            Tensor::from_slice_f32(&dev, &qd, [b, t, h, hd]).map_err(map_err)?,
            true,
        );
        let k1 = Variable::new(
            Tensor::from_slice_f32(&dev, &kd, [b, s, h, hd]).map_err(map_err)?,
            true,
        );
        let v1 = Variable::new(
            Tensor::from_slice_f32(&dev, &vd, [b, s, h, hd]).map_err(map_err)?,
            true,
        );
        let out1 = masked_sdpa(
            &q1.transpose(1, 2).map_err(map_err)?,
            &k1.transpose(1, 2).map_err(map_err)?,
            &v1.transpose(1, 2).map_err(map_err)?,
            Some(&bias_t),
            scale,
        )?
        .transpose(1, 2)
        .map_err(map_err)?;
        out1.mul(&g_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?
            .backward()
            .map_err(map_err)?;

        // Zero-transpose fused masked_sdpa_bshd.
        let q2 = Variable::new(
            Tensor::from_slice_f32(&dev, &qd, [b, t, h, hd]).map_err(map_err)?,
            true,
        );
        let k2 = Variable::new(
            Tensor::from_slice_f32(&dev, &kd, [b, s, h, hd]).map_err(map_err)?,
            true,
        );
        let v2 = Variable::new(
            Tensor::from_slice_f32(&dev, &vd, [b, s, h, hd]).map_err(map_err)?,
            true,
        );
        let out2 = masked_sdpa_bshd(&q2, &k2, &v2, Some(&bias_t), scale)?;
        out2.mul(&g_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?
            .backward()
            .map_err(map_err)?;

        // Zero-transpose split bshd_cross_qk_scores + softmax + bshd_cross_pv_apply.
        let q3 = Variable::new(
            Tensor::from_slice_f32(&dev, &qd, [b, t, h, hd]).map_err(map_err)?,
            true,
        );
        let k3 = Variable::new(
            Tensor::from_slice_f32(&dev, &kd, [b, s, h, hd]).map_err(map_err)?,
            true,
        );
        let v3 = Variable::new(
            Tensor::from_slice_f32(&dev, &vd, [b, s, h, hd]).map_err(map_err)?,
            true,
        );
        let probs3 = bshd_cross_qk_scores(&q3, &k3, scale)?
            .add(&Variable::constant(bias_t))
            .map_err(map_err)?
            .softmax(-1)
            .map_err(map_err)?;
        let out3 = bshd_cross_pv_apply(&probs3, &v3)?;
        out3.mul(&g_v)
            .map_err(map_err)?
            .sum_all()
            .map_err(map_err)?
            .backward()
            .map_err(map_err)?;

        for (label, o, qg, kg, vg) in [
            ("bshd_fused", &out2, &q2, &k2, &v2),
            ("bshd_split", &out3, &q3, &k3, &v3),
        ] {
            assert!(
                max_abs_diff(
                    &out1.data().to_vec_f32().map_err(map_err)?,
                    &o.data().to_vec_f32().map_err(map_err)?
                ) < 1e-5,
                "{label} out mismatch"
            );
            assert!(
                max_abs_diff(
                    &q1.grad().expect("q1").to_vec_f32().map_err(map_err)?,
                    &qg.grad().expect("qg").to_vec_f32().map_err(map_err)?
                ) < 1e-5,
                "{label} dq mismatch"
            );
            assert!(
                max_abs_diff(
                    &k1.grad().expect("k1").to_vec_f32().map_err(map_err)?,
                    &kg.grad().expect("kg").to_vec_f32().map_err(map_err)?
                ) < 1e-5,
                "{label} dk mismatch"
            );
            assert!(
                max_abs_diff(
                    &v1.grad().expect("v1").to_vec_f32().map_err(map_err)?,
                    &vg.grad().expect("vg").to_vec_f32().map_err(map_err)?
                ) < 1e-5,
                "{label} dv mismatch"
            );
        }
        Ok(())
    }

    #[test]
    fn fake_quant_q4_g64_ste_matches_exact_values_and_passes_exact_ste_grads() -> TrainResult<()> {
        let dev = cpu_dev();
        let (m, k) = (3usize, 128usize);
        let mut raw = vec![0.0f32; m * k];
        for r in 0..m {
            for c in 0..k {
                // Leave group (row=1, group=1) all zeros to test zero-group clamping safety.
                if r == 1 && c >= 64 {
                    raw[r * k + c] = 0.0;
                } else {
                    let v = (((r * 131 + c * 37) % 199) as f32 / 99.5) - 1.0;
                    raw[r * k + c] = v * (0.25 + 0.5 * (r as f32));
                }
            }
        }
        // Scalar reference symmetric Q4_G64.
        let mut expected_q = vec![0.0f32; m * k];
        for r in 0..m {
            for g in 0..(k / 64) {
                let off = r * k + g * 64;
                let max_abs = raw[off..off + 64]
                    .iter()
                    .map(|x| x.abs())
                    .fold(0.0f32, f32::max);
                let scale = (max_abs / 7.0).max(1e-8);
                for j in 0..64 {
                    let q_int = (raw[off + j] / scale).round().clamp(-7.0, 7.0);
                    expected_q[off + j] = q_int * scale;
                }
            }
        }

        let w = Variable::new(
            Tensor::from_slice_f32(&dev, &raw, [m, k]).map_err(map_err)?,
            true,
        );
        let q = fake_quant_q4_g64_ste(&w)?;
        let q_vec = q.data().to_vec_f32().map_err(map_err)?;
        let fwd_diff = max_abs_diff(&q_vec, &expected_q);
        assert!(
            fwd_diff < 1e-6,
            "Q4_G64 forward mismatch vs exact scalar reference: {fwd_diff:.2e}"
        );
        // Ensure quantization actually changed non-zero weights (not a no-op).
        let quant_delta = max_abs_diff(&q_vec, &raw);
        assert!(
            quant_delta > 1e-3,
            "expected non-trivial Q4 quantization error, got {quant_delta:.2e}"
        );

        let grad_in: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 7) % 53) as f32 / 26.5) - 1.0)
            .collect();
        let g_var =
            Variable::constant(Tensor::from_slice_f32(&dev, &grad_in, [m, k]).map_err(map_err)?);
        let loss = q.mul(&g_var).map_err(map_err)?.sum_all().map_err(map_err)?;
        loss.backward().map_err(map_err)?;
        let dw = w
            .grad()
            .expect("STE grad on w")
            .to_vec_f32()
            .map_err(map_err)?;
        let ste_diff = max_abs_diff(&dw, &grad_in);
        assert!(
            ste_diff < 1e-6,
            "STE backward must equal upstream grad identically, max_diff={ste_diff:.2e}"
        );

        // Graceful fallback when K % 64 != 0 or rank != 2.
        let small_raw: Vec<f32> = (0..4 * 32).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let w_small = Variable::new(
            Tensor::from_slice_f32(&dev, &small_raw, [4, 32]).map_err(map_err)?,
            true,
        );
        let q_small = fake_quant_q4_g64_ste(&w_small)?;
        assert_eq!(
            max_abs_diff(&q_small.data().to_vec_f32().map_err(map_err)?, &small_raw),
            0.0
        );
        q_small
            .sum_all()
            .map_err(map_err)?
            .backward()
            .map_err(map_err)?;
        let dw_small = w_small
            .grad()
            .expect("fallback grad")
            .to_vec_f32()
            .map_err(map_err)?;
        assert!(dw_small.iter().all(|&x| (x - 1.0).abs() < 1e-6));
        Ok(())
    }

    #[test]
    fn fake_quant_act_i8_ste_matches_scalar_and_passes_exact_ste_grads() -> TrainResult<()> {
        let dev = cpu_dev();
        let (b, s, d) = (2usize, 3usize, 64usize);
        let n = b * s * d;
        let mut raw = vec![0.0f32; n];
        for bi in 0..b {
            for si in 0..s {
                let row_off = (bi * s + si) * d;
                // Keep row (b=1, s=1) all zeros to verify zero-row safety.
                if bi == 1 && si == 1 {
                    continue;
                }
                for ci in 0..d {
                    let v = (((bi * 173 + si * 97 + ci * 41) % 251) as f32 / 125.5) - 1.0;
                    raw[row_off + ci] = v * (0.4 + 0.75 * (si as f32) + 0.3 * (bi as f32));
                }
            }
        }

        // Scalar reference matching `glossa-core::simd::quantize_vec_i8`.
        let mut expected_q = vec![0.0f32; n];
        for row in 0..(b * s) {
            let off = row * d;
            let max_abs = raw[off..off + d]
                .iter()
                .map(|x| x.abs())
                .fold(0.0f32, f32::max);
            let scale = (max_abs / 127.0).clamp(1e-8, 1e30);
            for j in 0..d {
                let q_int = (raw[off + j] / scale).round().clamp(-127.0, 127.0);
                expected_q[off + j] = q_int * scale;
            }
        }

        let x = Variable::new(
            Tensor::from_slice_f32(&dev, &raw, [b, s, d]).map_err(map_err)?,
            true,
        );
        let q = fake_quant_act_i8_ste(&x)?;
        let q_vec = q.data().to_vec_f32().map_err(map_err)?;
        let fwd_diff = max_abs_diff(&q_vec, &expected_q);
        assert!(
            fwd_diff < 1e-5,
            "act_i8 forward mismatch vs scalar reference: {fwd_diff:.2e}"
        );
        let quant_delta = max_abs_diff(&q_vec, &raw);
        assert!(
            quant_delta > 1e-4,
            "expected non-trivial INT8 activation quantization delta, got {quant_delta:.2e}"
        );
        // Zero row (b=1, s=1) must remain finite exact 0.0.
        let zero_off = (s + 1) * d;
        assert!(
            q_vec[zero_off..zero_off + d]
                .iter()
                .all(|&v| v.is_finite() && v == 0.0),
            "zero row must quantize safely to exact 0.0"
        );

        // Exact STE gradient = 1.0 under sum_all().
        q.sum_all().map_err(map_err)?.backward().map_err(map_err)?;
        let dx = x
            .grad()
            .expect("STE grad on x")
            .to_vec_f32()
            .map_err(map_err)?;
        assert!(
            dx.iter().all(|&g| (g - 1.0).abs() < 1e-6),
            "STE backward under sum_all must equal exact 1.0 everywhere"
        );
        Ok(())
    }
}
