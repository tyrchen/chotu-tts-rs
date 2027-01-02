//! Shared structurally re-parameterized PP-LCNetV3 backbone used by both PP-OCRv5 Mobile Det
//! (`scale = 0.75`) and PP-OCRv5 Mobile Rec (`scale = 0.95`).

use tensa_zoo_rt::BinaryReader;
use tensa_zoo_rt::conv::{Conv2dParams, conv2d_f32_fused};
use tensa_zoo_rt::simd::{EpilogueAct, hard_sigmoid_inplace, linear_vec, relu_inplace};
use tensa_zoo_rt::vision::{global_avg_pool_2d_f32, se_channel_scale_2d_f32};

use crate::engine::{OcrPrecision, read_matrix};

/// Specification of a single depthwise-separable block in PP-LCNetV3.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockSpec {
    pub k: usize,
    pub in_c: usize,
    pub out_c: usize,
    pub sh: usize,
    pub sw: usize,
    pub dw_has_act: bool,
    pub has_se: bool,
}

/// Squeeze-and-Excitation (`GAP -> 1×1 ReLU -> 1×1 HardSigmoid -> channel scale`).
#[derive(Debug, Clone)]
pub(crate) struct SeModule {
    pub channels: usize,
    pub mid: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl SeModule {
    pub(crate) fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: OcrPrecision,
        channels: usize,
        reduction: usize,
    ) -> Result<Self, &'static str> {
        let mid = channels / reduction;
        let w1 = read_matrix(r, prec, mid, channels)?;
        let b1 = r.vec_f32(mid)?;
        let w2 = read_matrix(r, prec, channels, mid)?;
        let b2 = r.vec_f32(channels)?;
        Ok(Self {
            channels,
            mid,
            w1,
            b1,
            w2,
            b2,
        })
    }

    /// Computes per-channel SE weights in `[0, 1]` into `scales_out[..channels]`.
    pub(crate) fn compute_scales(
        &self,
        x: &[f32],
        spatial: usize,
        pool_buf: &mut Vec<f32>,
        mid_buf: &mut Vec<f32>,
        scales_out: &mut Vec<f32>,
    ) {
        pool_buf.resize(self.channels, 0.0);
        mid_buf.resize(self.mid, 0.0);
        scales_out.resize(self.channels, 0.0);

        global_avg_pool_2d_f32(x, self.channels, spatial, &mut pool_buf[..self.channels]);
        linear_vec(
            &pool_buf[..self.channels],
            self.channels,
            &self.w1,
            self.mid,
            &self.b1,
            &mut mid_buf[..self.mid],
        );
        relu_inplace(&mut mid_buf[..self.mid]);
        linear_vec(
            &mid_buf[..self.mid],
            self.mid,
            &self.w2,
            self.channels,
            &self.b2,
            &mut scales_out[..self.channels],
        );
        hard_sigmoid_inplace(&mut scales_out[..self.channels]);
    }

    /// Applies multiplicative SE recalibration (`x *= scales`) in place.
    pub(crate) fn forward_inplace(
        &self,
        x: &mut [f32],
        spatial: usize,
        pool_buf: &mut Vec<f32>,
        mid_buf: &mut Vec<f32>,
        scales_buf: &mut Vec<f32>,
    ) {
        self.compute_scales(x, spatial, pool_buf, mid_buf, scales_buf);
        se_channel_scale_2d_f32(x, &scales_buf[..self.channels], self.channels, spatial);
    }
}

/// Structurally re-parameterized depthwise-separable block (`DW -> [SE] -> PW`).
#[derive(Debug, Clone)]
pub(crate) struct DsRepBlock {
    spec: BlockSpec,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    dw_act_scale: f32,
    dw_act_bias: f32,
    se: Option<SeModule>,
    pw_w: Vec<f32>,
    pw_b: Vec<f32>,
    pw_act_scale: f32,
    pw_act_bias: f32,
}

impl DsRepBlock {
    fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: OcrPrecision,
        spec: BlockSpec,
    ) -> Result<Self, &'static str> {
        let dw_w = r.vec_f32(spec.in_c * spec.k * spec.k)?;
        let dw_b = r.vec_f32(spec.in_c)?;
        let (dw_act_scale, dw_act_bias) = if spec.dw_has_act {
            (r.f32()?, r.f32()?)
        } else {
            (1.0, 0.0)
        };
        let se = if spec.has_se {
            Some(SeModule::from_reader(r, prec, spec.in_c, 4)?)
        } else {
            None
        };
        let pw_w = read_matrix(r, prec, spec.out_c, spec.in_c)?;
        let pw_b = r.vec_f32(spec.out_c)?;
        let pw_act_scale = r.f32()?;
        let pw_act_bias = r.f32()?;
        Ok(Self {
            spec,
            dw_w,
            dw_b,
            dw_act_scale,
            dw_act_bias,
            se,
            pw_w,
            pw_b,
            pw_act_scale,
            pw_act_bias,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        dw_buf: &mut Vec<f32>,
        out_buf: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
        se_pool: &mut Vec<f32>,
        se_mid: &mut Vec<f32>,
        se_scales: &mut Vec<f32>,
    ) -> (usize, usize) {
        let pad = self.spec.k / 2;
        let dw_p = Conv2dParams {
            in_channels: self.spec.in_c,
            out_channels: self.spec.in_c,
            in_h,
            in_w,
            kernel_h: self.spec.k,
            kernel_w: self.spec.k,
            stride_h: self.spec.sh,
            stride_w: self.spec.sw,
            pad_h: pad,
            pad_w: pad,
            dilation_h: 1,
            dilation_w: 1,
            groups: self.spec.in_c,
        };
        let (oh, ow) = dw_p.out_hw();
        let dw_need = self.spec.in_c * oh * ow;
        dw_buf.resize(dw_need, 0.0);
        let dw_act = if self.spec.dw_has_act {
            EpilogueAct::HardSwish
        } else {
            EpilogueAct::None
        };
        conv2d_f32_fused(
            input,
            &self.dw_w,
            Some(&self.dw_b),
            dw_p,
            dw_act,
            &mut dw_buf[..dw_need],
            scratch,
        );
        if self.spec.dw_has_act {
            apply_affine_inplace(&mut dw_buf[..dw_need], self.dw_act_scale, self.dw_act_bias);
        }

        if let Some(se) = &self.se {
            se.forward_inplace(&mut dw_buf[..dw_need], oh * ow, se_pool, se_mid, se_scales);
        }

        let pw_p = Conv2dParams {
            in_channels: self.spec.in_c,
            out_channels: self.spec.out_c,
            in_h: oh,
            in_w: ow,
            kernel_h: 1,
            kernel_w: 1,
            stride_h: 1,
            stride_w: 1,
            pad_h: 0,
            pad_w: 0,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let pw_need = self.spec.out_c * oh * ow;
        out_buf.resize(pw_need, 0.0);
        conv2d_f32_fused(
            &dw_buf[..dw_need],
            &self.pw_w,
            Some(&self.pw_b),
            pw_p,
            EpilogueAct::HardSwish,
            &mut out_buf[..pw_need],
            scratch,
        );
        apply_affine_inplace(&mut out_buf[..pw_need], self.pw_act_scale, self.pw_act_bias);
        (oh, ow)
    }
}

#[inline]
fn apply_affine_inplace(x: &mut [f32], scale: f32, bias: f32) {
    for v in x.iter_mut() {
        *v = v.mul_add(scale, bias);
    }
}

/// 5-stage structurally re-parameterized PP-LCNetV3 backbone.
#[derive(Debug, Clone)]
pub(crate) struct PplcNetV3 {
    stem_w: Vec<f32>,
    stem_b: Vec<f32>,
    stages: [Vec<DsRepBlock>; 5],
}

impl PplcNetV3 {
    pub(crate) fn from_reader(
        r: &mut BinaryReader<'_>,
        prec: OcrPrecision,
        stage_specs: [&[BlockSpec]; 5],
    ) -> Result<Self, &'static str> {
        let stem_w = r.vec_f32(16 * 3 * 3 * 3)?;
        let stem_b = r.vec_f32(16)?;
        let s0 = read_stage(r, prec, stage_specs[0])?;
        let s1 = read_stage(r, prec, stage_specs[1])?;
        let s2 = read_stage(r, prec, stage_specs[2])?;
        let s3 = read_stage(r, prec, stage_specs[3])?;
        let s4 = read_stage(r, prec, stage_specs[4])?;
        Ok(Self {
            stem_w,
            stem_b,
            stages: [s0, s1, s2, s3, s4],
        })
    }

    /// Runs the backbone and returns `[stage2, stage3, stage4, stage5]` feature maps `(data, h, w)`.
    pub(crate) fn forward_stages(
        &self,
        input: &[f32],
        in_h: usize,
        in_w: usize,
        capture_all_four: bool,
        scratch: &mut Vec<f32>,
    ) -> [(Vec<f32>, usize, usize); 4] {
        let stem_p = Conv2dParams {
            in_channels: 3,
            out_channels: 16,
            in_h,
            in_w,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 2,
            stride_w: 2,
            pad_h: 1,
            pad_w: 1,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let (mut cur_h, mut cur_w) = stem_p.out_hw();
        let mut cur = vec![0.0f32; 16 * cur_h * cur_w];
        conv2d_f32_fused(
            input,
            &self.stem_w,
            Some(&self.stem_b),
            stem_p,
            EpilogueAct::None,
            &mut cur,
            scratch,
        );

        let mut dw_buf = Vec::new();
        let mut next = Vec::new();
        let mut se_pool = Vec::new();
        let mut se_mid = Vec::new();
        let mut se_scales = Vec::new();

        let mut out_maps: [(Vec<f32>, usize, usize); 4] = Default::default();

        for (s_idx, stage) in self.stages.iter().enumerate() {
            for blk in stage {
                let (nh, nw) = blk.forward(
                    &cur,
                    cur_h,
                    cur_w,
                    &mut dw_buf,
                    &mut next,
                    scratch,
                    &mut se_pool,
                    &mut se_mid,
                    &mut se_scales,
                );
                core::mem::swap(&mut cur, &mut next);
                cur_h = nh;
                cur_w = nw;
            }
            if s_idx >= 1 && (capture_all_four || s_idx == 4) {
                if s_idx == 4 {
                    out_maps[3] = (core::mem::take(&mut cur), cur_h, cur_w);
                } else {
                    out_maps[s_idx - 1] = (cur.clone(), cur_h, cur_w);
                }
            }
        }
        out_maps
    }
}

fn read_stage(
    r: &mut BinaryReader<'_>,
    prec: OcrPrecision,
    specs: &[BlockSpec],
) -> Result<Vec<DsRepBlock>, &'static str> {
    let mut out = Vec::with_capacity(specs.len());
    for &spec in specs {
        out.push(DsRepBlock::from_reader(r, prec, spec)?);
    }
    Ok(out)
}

/// Det backbone (`PP-LCNetV3 scale = 0.75, divisor = 16`).
pub(crate) const DET_STAGE_SPECS: [&[BlockSpec]; 5] = [
    &[BlockSpec {
        k: 3,
        in_c: 16,
        out_c: 32,
        sh: 1,
        sw: 1,
        dw_has_act: true,
        has_se: false,
    }],
    &[
        BlockSpec {
            k: 3,
            in_c: 32,
            out_c: 48,
            sh: 2,
            sw: 2,
            dw_has_act: false,
            has_se: false,
        },
        BlockSpec {
            k: 3,
            in_c: 48,
            out_c: 48,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
    ],
    &[
        BlockSpec {
            k: 3,
            in_c: 48,
            out_c: 96,
            sh: 2,
            sw: 2,
            dw_has_act: false,
            has_se: false,
        },
        BlockSpec {
            k: 3,
            in_c: 96,
            out_c: 96,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
    ],
    &[
        BlockSpec {
            k: 3,
            in_c: 96,
            out_c: 192,
            sh: 2,
            sw: 2,
            dw_has_act: false,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 192,
            out_c: 192,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 192,
            out_c: 192,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 192,
            out_c: 192,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 192,
            out_c: 192,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
    ],
    &[
        BlockSpec {
            k: 5,
            in_c: 192,
            out_c: 384,
            sh: 2,
            sw: 2,
            dw_has_act: false,
            has_se: true,
        },
        BlockSpec {
            k: 5,
            in_c: 384,
            out_c: 384,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: true,
        },
        BlockSpec {
            k: 5,
            in_c: 384,
            out_c: 384,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 384,
            out_c: 384,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
    ],
];

/// Rec backbone (`PP-LCNetV3 scale = 0.95, divisor = 16`, asymmetric vertical/horizontal strides).
pub(crate) const REC_STAGE_SPECS: [&[BlockSpec]; 5] = [
    &[BlockSpec {
        k: 3,
        in_c: 16,
        out_c: 32,
        sh: 1,
        sw: 1,
        dw_has_act: true,
        has_se: false,
    }],
    &[
        BlockSpec {
            k: 3,
            in_c: 32,
            out_c: 64,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 3,
            in_c: 64,
            out_c: 64,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
    ],
    &[
        BlockSpec {
            k: 3,
            in_c: 64,
            out_c: 128,
            sh: 2,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 3,
            in_c: 128,
            out_c: 128,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
    ],
    &[
        BlockSpec {
            k: 3,
            in_c: 128,
            out_c: 240,
            sh: 1,
            sw: 2,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 240,
            out_c: 240,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 240,
            out_c: 240,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 240,
            out_c: 240,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 240,
            out_c: 240,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
    ],
    &[
        BlockSpec {
            k: 5,
            in_c: 240,
            out_c: 480,
            sh: 2,
            sw: 1,
            dw_has_act: true,
            has_se: true,
        },
        BlockSpec {
            k: 5,
            in_c: 480,
            out_c: 480,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: true,
        },
        BlockSpec {
            k: 5,
            in_c: 480,
            out_c: 480,
            sh: 2,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
        BlockSpec {
            k: 5,
            in_c: 480,
            out_c: 480,
            sh: 1,
            sw: 1,
            dw_has_act: true,
            has_se: false,
        },
    ],
];
