//! Pure-Rust batched GPU trainer CLI for Glossa (`tensa 0.21+`, Metal & CUDA) with:
//! - Mandatory Gate-3 `--smoke-test` (data hygiene, batched forward/backward full-param gradient
//!   audit, loss drop, `.glm` FP32 & INT8 export + exact reload parity in `glossa-core`)
//! - Length-bucketed batched training (`--batch-size 64/128`, `--grad-accum`, padding masks)
//! - Stage-2 counterfactual glossary augmentation (`50%` true / `20%` counterfactual / `10%`
//!   distractor / `20%` bare)
//! - Cosine LR schedule with warmup, decoupled AdamW weight-decay groups, single-sync global
//!   gradient clipping, periodic held-out Eval NLL, best-checkpoint `.glm` FP32 + INT8 export,
//!   real-time CTTP v1 `@@colt-metric` telemetry, and `--bench-steps` throughput benchmarking.
#![forbid(unsafe_code)]

mod data;
mod merge_v5;
mod model;
mod ops;

use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use clap::{Parser, ValueEnum};
use glossa_core::{
    AblationPreset, Direction, GlossaEngine, GlossaLexicon, GlossaTokenizer, GlossaWeights,
    ModelConfig, Q4QuantMode, special,
};
use rand::{SeedableRng, rngs::StdRng};
use serde_json::json;
use tensa_autograd::no_grad;
use tensa_core::amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch};
use tensa_cpu::CpuContext;
use tensa_nn::{Module, Parameter};
use tensa_ops::TrainBackend;
use tensa_optim::{
    AdamW, CosineAnnealingLr, LrScheduler, Optimizer, ParamGroup, compute_grad_clip_guard,
};
use tensa_tensor::{Device, PrimBackend};

use crate::{
    data::{
        CpoPair, ParallelSample, PrevContextConfig, TokenizedBatch, TokenizedExample,
        assert_corpus_hygiene, build_bucketed_batches, build_exact_origin_dynamic_batches,
        build_origin_bucketed_batches, chrf_sentence, collate_cpo_pairs, collate_sample_indices,
        collate_sample_indices_with_options, inject_glosses_prob, load_and_validate_corpus,
    },
    model::{GlossaTrainModel, QatMode, TrainResult, adapt_init_weights},
    ops::clip_grad_norm_fast,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPreset {
    BaselinePure,
    AblVocab,
    AblLoopSsru,
    GlossaFull,
    GlossaV2,
    GlossaV3,
    GlossaV4,
    GlossaV5Deep,
    TinySmoke,
}

impl From<CliPreset> for AblationPreset {
    fn from(v: CliPreset) -> Self {
        match v {
            CliPreset::BaselinePure => Self::BaselinePure,
            CliPreset::AblVocab => Self::AblVocab,
            CliPreset::AblLoopSsru => Self::AblLoopSsru,
            CliPreset::GlossaFull => Self::GlossaFull,
            CliPreset::GlossaV2 => Self::GlossaV2,
            CliPreset::GlossaV3 => Self::GlossaV3,
            CliPreset::GlossaV4 => Self::GlossaV4,
            CliPreset::GlossaV5Deep => Self::GlossaV5Deep,
            CliPreset::TinySmoke => Self::TinySmoke,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDirection {
    En2zh,
    Zh2en,
}

impl From<CliDirection> for Direction {
    fn from(v: CliDirection) -> Self {
        match v {
            CliDirection::En2zh => Self::En2Zh,
            CliDirection::Zh2en => Self::Zh2En,
        }
    }
}

impl CliDirection {
    const fn tag(self) -> &'static str {
        match self {
            Self::En2zh => "en2zh",
            Self::Zh2en => "zh2en",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDevice {
    Auto,
    Metal,
    Cuda,
    Cpu,
}

#[derive(Debug, Parser)]
#[command(
    name = "glossa-train",
    about = "Pure-Rust batched GPU trainer for Glossa NMT powered by tensa 0.21+"
)]
struct Cli {
    /// Run mandatory local Gate-3 `--smoke-test` (<10s) and exit.
    #[arg(long)]
    smoke_test: bool,
    /// Compute device (`auto`, `metal`, `cuda`, `cpu`).
    #[arg(long, value_enum, default_value_t = CliDevice::Auto)]
    device: CliDevice,
    /// Ablation preset (`baseline-pure`, `abl-vocab`, `abl-loop-ssru`, `glossa-full`, `tiny-smoke`).
    #[arg(long, value_enum, default_value_t = CliPreset::GlossaFull)]
    preset: CliPreset,
    /// Translation direction (`en2zh` or `zh2en`).
    #[arg(long, value_enum, default_value_t = CliDirection::En2zh)]
    direction: CliDirection,
    /// Path to synthesized parallel JSONL dataset.
    #[arg(long)]
    data: Option<PathBuf>,
    /// Optional path to `vocab_16k.json` (auto-discovered next to `--data` if omitted).
    #[arg(long)]
    vocab: Option<PathBuf>,
    /// Optional path to an existing `.glm` v1 checkpoint to initialize model weights (transfer /
    /// fine-tuning / Stage-3 CPO-only).
    #[arg(long)]
    init_from: Option<PathBuf>,
    /// Optional path to a `.glx` lexicon file (accelerates Stage-3 CPO pair mining via shortlist).
    #[arg(long)]
    lexicon: Option<PathBuf>,
    /// Optional maximum JSONL rows to load (useful for fast local benchmarks).
    #[arg(long)]
    max_rows: Option<usize>,
    /// Training stage (`1` = SeqKD, `2` = Gloss + Counterfactual, `3` = Sliding-window/QAT).
    #[arg(long, default_value_t = 2)]
    stage: u8,
    /// Micro-batch size (sequences per GPU forward/backward when `--max-tokens-per-batch 0`).
    #[arg(long, default_value_t = 64)]
    batch_size: usize,
    /// Dynamic token-budget batching (`B * (S + T) <= max_tokens_per_batch`, Marian/Bergamot
    /// style; `0` disables dynamic batching and uses fixed `--batch-size`).
    #[arg(long, default_value_t = 0)]
    max_tokens_per_batch: usize,
    /// Gradient accumulation micro-steps per optimizer step.
    #[arg(long, default_value_t = 1)]
    grad_accum: usize,
    /// Length-bucketing megabatch multiplier (`megabatch = batch_size * bucket_factor`).
    #[arg(long, default_value_t = 16)]
    bucket_factor: usize,
    /// Pad batch `src_len`/`tgt_len` up to multiples of `seq_align` (`1` disables rounding).
    #[arg(long, default_value_t = 32)]
    seq_align: usize,
    /// Maximum decoder token rows projected to `[chunk, vocab_size]` at once.
    #[arg(long, default_value_t = 512)]
    head_chunk_size: usize,
    /// Total SFT optimization steps (`0` allowed when `--cpo-steps > 0`).
    #[arg(long, default_value_t = 100)]
    steps: usize,
    /// Stage-3 Contrastive Preference Optimization (CPO) steps (`0` disables Stage-3).
    #[arg(long, default_value_t = 0)]
    cpo_steps: usize,
    /// Number of on-policy `(y_w, y_l)` pairs to mine before Stage-3 CPO.
    #[arg(long, default_value_t = 8000)]
    cpo_pairs: usize,
    /// Micro-batch size for Stage-3 CPO.
    #[arg(long, default_value_t = 32)]
    cpo_batch_size: usize,
    /// Peak AdamW learning rate for Stage-3 CPO.
    #[arg(long, default_value_t = 1.5e-4)]
    cpo_lr: f32,
    /// CPO preference temperature `beta`.
    #[arg(long, default_value_t = 0.1)]
    cpo_beta: f32,
    /// CPO winner NLL regularization weight.
    #[arg(long, default_value_t = 0.5)]
    cpo_nll_weight: f32,
    /// Maximum greedy tokens decoded per candidate while mining Stage-3 CPO pairs.
    #[arg(long, default_value_t = 96)]
    cpo_max_new: usize,
    /// Mine Stage-3 CPO pairs using unpacked `Q4_Mixed` weights instead of INT8 (auto-enabled
    /// when `--export-q4-g64` is passed so CPO targets actual quantized browser errors).
    #[arg(long)]
    cpo_mine_q4: bool,
    /// Minimum sentence chrF floor when accepting mined CPO pairs (filters noisy mismatches).
    #[arg(long, default_value_t = 15.0)]
    cpo_min_chrf: f32,
    /// Maximum sentence chrF ceiling when accepting mined CPO pairs (skips near-exact matches).
    #[arg(long, default_value_t = 85.0)]
    cpo_max_chrf: f32,
    /// Optional pre-mined CPO preference pairs JSONL (or `.jsonl.zst`) file; skips CPU mining on GPU!
    #[arg(long)]
    cpo_pairs_file: Option<PathBuf>,
    /// Offline CPU-only mode: mine CPO pairs from `--init-from` (.glm Q4/I8/FP32) + `--data` and
    /// write them to this JSONL path, then exit with 0 GPU usage.
    #[arg(long)]
    mine_cpo_only: Option<PathBuf>,
    /// Optional benchmark mode: runs 1 warmup + N timed steps and reports exact throughput/memory.
    #[arg(long)]
    bench_steps: Option<usize>,
    /// Peak AdamW learning rate.
    #[arg(long, default_value_t = 5e-4)]
    lr: f32,
    /// Minimum cosine-annealed learning rate.
    #[arg(long, default_value_t = 1e-5)]
    min_lr: f32,
    /// Linear warmup steps (defaults to `min(200, steps / 10)` when omitted).
    #[arg(long)]
    warmup_steps: Option<u64>,
    /// Decoupled weight decay for 2D+ matrices (1D norms/biases use 0.0).
    #[arg(long, default_value_t = 0.01)]
    weight_decay: f32,
    /// Global L2 gradient clipping norm.
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f32,
    /// Label smoothing factor.
    #[arg(long, default_value_t = 0.05)]
    label_smoothing: f32,
    /// Residual dropout probability during SFT training (`0.0` disables dropout).
    #[arg(long, default_value_t = 0.1)]
    dropout: f32,
    /// Mozilla-style Guided Alignment cross-attention loss weight (`0.0` disables).
    #[arg(long, default_value_t = 0.05)]
    guided_align_weight: f32,
    /// Upweight factor applied to decoder target tokens that appear inside `<G>...</T>` gloss
    /// spans during Stage-2+ training (`1.0` disables; `3.0` recommended for strong Copy Gate
    /// adherence; never applied to held-out eval batches).
    #[arg(long, default_value_t = 1.0)]
    gloss_loss_weight: f32,
    /// Probability of applying V4.1 structured placeholder (`XCodeN`/`XPathN`/`XUrlN`/`XVerN` &
    /// Markdown bold) training augmentation on Stage-2+ training batches (`0.0` disables; `0.25`
    /// recommended for V4.1; never applied to held-out eval batches).
    #[arg(long, default_value_t = 0.0)]
    struct_aug_prob: f32,
    /// Optional override for `ModelConfig::max_seq_len` (up to `320` for V5 `<PREV>` context
    /// windows even on `GlossaV4` preset).
    #[arg(long)]
    max_seq_len: Option<usize>,
    /// Optional override for `ModelConfig::dec_layers` (enables `2L -> 4L` zero-residual warm
    /// expansion when combined with `--init-from`).
    #[arg(long)]
    dec_layers: Option<usize>,
    /// Enable symmetric `Q4_G64` STE Quantization-Aware Training on `embed_low` and SwiGLU FFN
    /// weights (`ffn_gate_w`, `ffn_up_w`, `ffn_down_w`).
    #[arg(long)]
    qat_q4_g64: bool,
    /// Enable symmetric `Q4_G64` STE QAT on all 2D encoder/decoder weights + `embed_low`
    /// (keeping `embed_proj`, norms, biases, and `copy_gate_w` unquantized).
    #[arg(long)]
    qat_q4_all_2d: bool,
    /// Enable symmetric per-token INT8 activation STE fake quantization (`W4A8` QAT when combined
    /// with `--qat-q4-all-2d` or `--qat-q4-g64`).
    #[arg(long)]
    qat_act_i8: bool,
    /// Enable BF16 Automatic Mixed-Precision Tensor Core training (`AutocastPolicy::Bf16`,
    /// keeping FP32 master weights, norms, softmax, SSRU scan, QAT STE, and AdamW).
    #[arg(long)]
    amp_bf16: bool,
    /// Also export `GLM2` `Q4_G64` checkpoints (`{stem}_q4_all2d.glm` AND `{stem}_q4_mixed.glm`).
    #[arg(long)]
    export_q4_g64: bool,
    /// Optional filename prefix prepended to exported `.glm` checkpoints (e.g., `stageA` ->
    /// `stageA_best_en2zh_{fp32,i8}.glm`; empty string keeps default names).
    #[arg(long, default_value = "")]
    export_prefix: String,
    /// Probability of applying Title-Case headline augmentation to short (`<= 14` words) Stage-2+
    /// En2Zh training sentences (`0.0` disables; never applied to held-out eval batches).
    #[arg(long, default_value_t = 0.0)]
    titlecase_aug_prob: f32,
    /// Probability of prepending `<PREV> ... <SEP>` sliding-window context during training
    /// (`0.0` disables).
    #[arg(long, default_value_t = 0.0)]
    prev_ctx_prob: f32,
    /// Probability of sampling a random other sample's `src` as a negative `<PREV>` distractor
    /// when a sample has no `prev_src` (anti-copy dropout).
    #[arg(long, default_value_t = 0.15)]
    prev_distractor_prob: f32,
    /// Maximum tail tokens kept from the previous sentence inside `<PREV> ... <SEP>`.
    #[arg(long, default_value_t = 48)]
    prev_max_tokens: usize,
    /// Run pure-Rust multi-threaded V5 corpus merger and exit.
    #[arg(long)]
    merge_v5: bool,
    /// Already-formatted BT JSONL file(s) for `--merge-v5` (repeatable).
    #[arg(long)]
    merge_existing_bt: Vec<PathBuf>,
    /// Raw Hunyuan-MT-7B `tensa batch-infer` JSONL output file(s) for `--merge-v5` (repeatable).
    #[arg(long)]
    merge_raw_bt_out: Vec<PathBuf>,
    /// Raw BT metadata JSONL file(s) (`{id, prev_id, zh, domain}`) for `--merge-v5` (repeatable).
    #[arg(long)]
    merge_raw_bt_meta: Vec<PathBuf>,
    /// Forward corpus JSONL spec(s) (`path` or `path:max_rows`) for `--merge-v5` (repeatable).
    #[arg(long)]
    merge_forward: Vec<String>,
    /// High-craft extra tech/Markdown/heading JSONL spec(s) (`path` or `path:upsample`) for `--merge-v5`.
    #[arg(long)]
    merge_extra: Vec<String>,
    /// Optional decontamination TSV (`en \t zh`, e.g. `wmt24pp_en_zh_clean.tsv`) for `--merge-v5`.
    #[arg(long)]
    merge_decontam_tsv: Option<PathBuf>,
    /// Output JSONL path for `--merge-v5`.
    #[arg(long)]
    merge_out: Option<PathBuf>,
    /// Number of held-out evaluation rows reserved by `--merge-v5`.
    #[arg(long, default_value_t = 5000)]
    merge_eval_rows: usize,
    /// Logging & `@@colt-metric` interval and moving-average loss window (in optimizer steps).
    #[arg(long, default_value_t = 100)]
    log_every: usize,
    /// Held-out evaluation interval (`0` disables periodic eval).
    #[arg(long, default_value_t = 100)]
    eval_every: usize,
    /// Maximum held-out eval batches per evaluation pass.
    #[arg(long, default_value_t = 16)]
    eval_batches: usize,
    /// Output directory for exported `.glm` checkpoints.
    #[arg(long, default_value = "work/glossa_run")]
    out_dir: PathBuf,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Q4ExportPlan {
    None,
    Single(Q4QuantMode),
    Both,
}

impl Cli {
    fn q4_export_plan(&self) -> Q4ExportPlan {
        if self.export_q4_g64 {
            Q4ExportPlan::Both
        } else if self.qat_q4_all_2d {
            Q4ExportPlan::Single(Q4QuantMode::All2D)
        } else if self.qat_q4_g64 {
            Q4ExportPlan::Single(Q4QuantMode::MixedFfnEmbed)
        } else {
            Q4ExportPlan::None
        }
    }

    fn export_stem(&self, base: &str) -> String {
        format_export_stem(&self.export_prefix, base, self.direction.tag())
    }
}

fn format_export_stem(export_prefix: &str, base: &str, dir_tag: &str) -> String {
    let p = export_prefix.trim();
    if p.is_empty() {
        format!("{base}_{dir_tag}")
    } else if p.ends_with('_') || p.ends_with('-') {
        format!("{p}{base}_{dir_tag}")
    } else {
        format!("{p}_{base}_{dir_tag}")
    }
}

/// Sliding-window moving average accumulator for smooth loss reporting across variable-length
/// dynamic buckets.
#[derive(Debug, Clone)]
struct LossWindow {
    cap: usize,
    values: VecDeque<f32>,
    sum: f64,
    last: f32,
}

impl LossWindow {
    fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            cap,
            values: VecDeque::with_capacity(cap),
            sum: 0.0,
            last: 0.0,
        }
    }

    fn push(&mut self, val: f32) {
        if self.values.len() == self.cap
            && let Some(old) = self.values.pop_front()
        {
            self.sum -= f64::from(old);
        }
        self.values.push_back(val);
        self.sum += f64::from(val);
        self.last = val;
    }

    fn mean(&self) -> f32 {
        if self.values.is_empty() {
            0.0
        } else {
            (self.sum / self.values.len() as f64) as f32
        }
    }

    fn last(&self) -> f32 {
        self.last
    }
}

#[allow(clippy::too_many_arguments)]
fn format_colt_metric_json(
    stage: &str,
    step: usize,
    total: usize,
    loss: f32,
    inst_loss: Option<f32>,
    eval_loss: Option<f32>,
    lr: f32,
    steps_per_s: f32,
    tok_s: f32,
    ms_per_step: f32,
) -> serde_json::Value {
    let progress = if total == 0 {
        1.0
    } else {
        (step as f64 / total as f64).min(1.0)
    };
    let eta_secs = if steps_per_s > 1e-6 && total > step {
        ((total - step) as f32 / steps_per_s).round()
    } else {
        0.0
    };
    let mut payload = json!({
        "v": 1,
        "stage": stage,
        "step": step,
        "total": total,
        "progress": (progress * 10000.0).round() / 10000.0,
        "loss": loss,
        "lr": lr,
        "steps_per_s": (steps_per_s * 100.0).round() / 100.0,
        "tok_s": tok_s.round(),
        "ms_per_step": (ms_per_step * 100.0).round() / 100.0,
        "eta_secs": eta_secs,
        "eta_s": eta_secs,
    });
    if let Some(inst) = inst_loss
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("inst_loss".to_owned(), json!(inst));
    }
    if let Some(ev) = eval_loss
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("eval_loss".to_owned(), json!(ev));
    }
    payload
}

#[allow(clippy::too_many_arguments)]
fn emit_colt_metric(
    stage: &str,
    step: usize,
    total: usize,
    loss: f32,
    inst_loss: Option<f32>,
    eval_loss: Option<f32>,
    lr: f32,
    steps_per_s: f32,
    tok_s: f32,
    ms_per_step: f32,
) {
    let payload = format_colt_metric_json(
        stage,
        step,
        total,
        loss,
        inst_loss,
        eval_loss,
        lr,
        steps_per_s,
        tok_s,
        ms_per_step,
    );
    let _ = writeln!(io::stdout(), "@@colt-metric {payload}");
    let _ = io::stdout().flush();
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len()) as f32;
    if n == 0.0 {
        return 0.0;
    }
    let ma = a.iter().sum::<f32>() / n;
    let mb = b.iter().sum::<f32>() / n;
    let mut num = 0.0f32;
    let mut da = 0.0f32;
    let mut db = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = x - ma;
        let dy = y - mb;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    num / (da * db).sqrt().max(1e-12)
}

fn load_tokenizer(
    vocab_arg: Option<&Path>,
    data_path: &Path,
    vocab_size: usize,
) -> TrainResult<(GlossaTokenizer, String)> {
    let candidate = vocab_arg.map(PathBuf::from).or_else(|| {
        if vocab_size == 16_000 {
            let sibling = data_path.parent()?.join("vocab_16k.json");
            sibling.exists().then_some(sibling)
        } else {
            None
        }
    });
    if let Some(path) = candidate {
        let raw =
            fs::read_to_string(&path).map_err(|e| format!("read vocab {}: {e}", path.display()))?;
        let tok = GlossaTokenizer::from_vocab_json(&raw, vocab_size)
            .map_err(|e| format!("parse vocab {}: {e}", path.display()))?;
        Ok((tok, path.display().to_string()))
    } else {
        Ok((
            GlossaTokenizer::minimal(vocab_size),
            "minimal-byte-fallback".to_owned(),
        ))
    }
}

fn export_glm_pair<B: PrimBackend + TrainBackend>(
    model: &GlossaTrainModel<B>,
    out_dir: &Path,
    stem: &str,
    q4_plan: Q4ExportPlan,
) -> TrainResult<()> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let exported = model.export_weights()?;
    fs::write(
        out_dir.join(format!("{stem}_fp32.glm")),
        exported.to_glm_bytes(false),
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        out_dir.join(format!("{stem}_i8.glm")),
        exported.to_glm_bytes(true),
    )
    .map_err(|e| e.to_string())?;
    match q4_plan {
        Q4ExportPlan::None => {}
        Q4ExportPlan::Single(mode) => {
            fs::write(
                out_dir.join(format!("{stem}_q4_g64.glm")),
                exported.to_glm2_q4_bytes(mode),
            )
            .map_err(|e| e.to_string())?;
        }
        Q4ExportPlan::Both => {
            fs::write(
                out_dir.join(format!("{stem}_q4_all2d.glm")),
                exported.to_glm2_q4_bytes(Q4QuantMode::All2D),
            )
            .map_err(|e| e.to_string())?;
            fs::write(
                out_dir.join(format!("{stem}_q4_mixed.glm")),
                exported.to_glm2_q4_bytes(Q4QuantMode::MixedFfnEmbed),
            )
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn load_init_weights(cli: &Cli, expected_cfg: ModelConfig) -> TrainResult<(GlossaWeights, String)> {
    if let Some(path) = &cli.init_from {
        let bytes =
            fs::read(path).map_err(|e| format!("read --init-from {}: {e}", path.display()))?;
        let w = GlossaWeights::from_glm_bytes(&bytes)
            .map_err(|e| format!("parse --init-from {}: {e}", path.display()))?;
        let src_dec = w.config.dec_layers;
        let src_seq = w.config.max_seq_len;
        let (adapted, expanded) = adapt_init_weights(w, expected_cfg, cli.seed)
            .map_err(|e| format!("--init-from {}: {e}", path.display()))?;
        let mut notes = Vec::new();
        if expanded {
            notes.push(format!(
                "warm-expand dec {}L->{}L",
                src_dec, expected_cfg.dec_layers
            ));
        }
        if src_seq != expected_cfg.max_seq_len {
            notes.push(format!("max_seq {src_seq}->{}", expected_cfg.max_seq_len));
        }
        let desc = if notes.is_empty() {
            format!("init-from:{}", path.display())
        } else {
            format!("init-from:{} ({})", path.display(), notes.join(", "))
        };
        Ok((adapted, desc))
    } else {
        Ok((
            GlossaWeights::deterministic_init(expected_cfg, cli.seed),
            format!("det-init(seed={})", cli.seed),
        ))
    }
}

fn load_optional_lexicon(path: Option<&Path>) -> TrainResult<GlossaLexicon> {
    if let Some(p) = path {
        let bytes = fs::read(p).map_err(|e| format!("read --lexicon {}: {e}", p.display()))?;
        GlossaLexicon::from_bytes(&bytes)
            .map_err(|e| format!("parse --lexicon {}: {e}", p.display()))
    } else {
        Ok(GlossaLexicon::default())
    }
}

fn extract_ordered_placeholders(s: &str) -> Vec<&str> {
    s.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|tok| {
            tok.strip_prefix("XCode")
                .or_else(|| tok.strip_prefix("XPath"))
                .or_else(|| tok.strip_prefix("XUrl"))
                .or_else(|| tok.strip_prefix("XVer"))
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect()
}

fn has_placeholder_defect(src: &str, hyp: &str) -> bool {
    let mut src_ph = extract_ordered_placeholders(src);
    if src_ph.is_empty() {
        return false;
    }
    let mut hyp_ph = extract_ordered_placeholders(hyp);
    src_ph.sort_unstable();
    hyp_ph.sort_unstable();
    src_ph != hyp_ph
}

fn has_paren_english_hallucination(ref_tgt: &str, hyp: &str) -> bool {
    if ref_tgt.contains('(') || ref_tgt.contains('（') {
        return false;
    }
    for (open, close) in [('（', '）'), ('(', ')')] {
        let mut rest = hyp;
        while let Some(s) = rest.find(open) {
            let after = &rest[s + open.len_utf8()..];
            if let Some(e) = after.find(close) {
                let inner = &after[..e];
                let ascii_alpha = inner.bytes().filter(u8::is_ascii_alphabetic).count();
                if ascii_alpha >= 5 {
                    return true;
                }
                rest = &after[e + close.len_utf8()..];
            } else {
                break;
            }
        }
    }
    false
}

/// Loads pre-mined [`CpoPair`] rows from a plain `.jsonl` or `.jsonl.zst` file.
fn load_cpo_pairs_file(path: &Path) -> TrainResult<Vec<CpoPair>> {
    use std::io::BufRead;
    let file = fs::File::open(path)
        .map_err(|e| format!("open --cpo-pairs-file {}: {e}", path.display()))?;
    let reader: Box<dyn BufRead> = if path.extension().and_then(|e| e.to_str()) == Some("zst") {
        let dec = zstd::stream::read::Decoder::new(file)
            .map_err(|e| format!("zstd decode {}: {e}", path.display()))?;
        Box::new(io::BufReader::new(dec))
    } else {
        Box::new(io::BufReader::new(file))
    };
    let mut pairs = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read cpo pair line {}: {e}", idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let pair: CpoPair = serde_json::from_str(trimmed)
            .map_err(|e| format!("parse cpo pair line {}: {e}", idx + 1))?;
        if !pair.src_anchored.is_empty() && !pair.y_w.is_empty() && !pair.y_l.is_empty() {
            pairs.push(pair);
        }
    }
    Ok(pairs)
}

/// Mines on-policy `(y_w = teacher, y_l = student greedy)` CPO preference pairs in parallel across
/// host CPU threads from already-packed `PackedGlossaWeights` (0 GPU needed).
#[allow(clippy::too_many_arguments)]
fn mine_cpo_pairs_packed(
    packed: glossa_core::PackedGlossaWeights,
    train_pool: &[ParallelSample],
    tokenizer: &GlossaTokenizer,
    lexicon: &GlossaLexicon,
    direction: Direction,
    target_pairs: usize,
    max_new: usize,
    min_chrf: f32,
    max_chrf: f32,
    rng: &mut StdRng,
) -> TrainResult<Vec<CpoPair>> {
    use rand::seq::SliceRandom;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let engine = GlossaEngine::from_packed(packed, tokenizer.clone(), lexicon.clone());
    let cfg = engine.weights().config;
    let dir_tok = match direction {
        Direction::En2Zh => special::TO_ZH,
        Direction::Zh2En => special::TO_EN,
    };

    // Balanced multi-origin candidate pool: up to 55% high-craft tech/Markdown/Qwen4 rows +
    // 45% native ZH BT & general prose so CPO sharpens technical fluency without forgetting general prose.
    let is_tech_origin =
        |o: &str| matches!(o, "v55_tech" | "v4_1_tech" | "v4-dev-hunyuan" | "qwen4");
    let mut tech_idxs: Vec<usize> = Vec::new();
    let mut gen_idxs: Vec<usize> = Vec::new();
    for (i, s) in train_pool.iter().enumerate() {
        if is_tech_origin(&s.origin) {
            tech_idxs.push(i);
        } else {
            gen_idxs.push(i);
        }
    }
    tech_idxs.shuffle(rng);
    gen_idxs.shuffle(rng);

    let max_scan = target_pairs.saturating_mul(2).max(200);
    let mut candidate_idxs: Vec<usize> = Vec::with_capacity(max_scan);
    if !tech_idxs.is_empty() && !gen_idxs.is_empty() {
        let tech_take = (max_scan * 55 / 100).min(tech_idxs.len());
        let gen_take = max_scan.saturating_sub(tech_take).min(gen_idxs.len());
        candidate_idxs.extend_from_slice(&tech_idxs[..tech_take]);
        candidate_idxs.extend_from_slice(&gen_idxs[..gen_take]);
        if candidate_idxs.len() < max_scan && tech_take < tech_idxs.len() {
            let extra = (max_scan - candidate_idxs.len()).min(tech_idxs.len() - tech_take);
            candidate_idxs.extend_from_slice(&tech_idxs[tech_take..tech_take + extra]);
        }
    } else {
        candidate_idxs.extend_from_slice(&tech_idxs);
        candidate_idxs.extend_from_slice(&gen_idxs);
        candidate_idxs.truncate(max_scan);
    }
    candidate_idxs.shuffle(rng);

    let tasks: Vec<(String, String)> = candidate_idxs
        .iter()
        .map(|&idx| {
            let s = &train_pool[idx];
            (inject_glosses_prob(s, 0.65, rng), s.tgt.clone())
        })
        .collect();
    let total_tasks = tasks.len();
    let scanned = AtomicUsize::new(0);
    let kept_cnt = AtomicUsize::new(0);
    let t_start = Instant::now();

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(tasks.len().max(1));
    let chunk_sz = tasks.len().div_ceil(n_threads);

    let per_thread: Vec<Vec<CpoPair>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for chunk in tasks.chunks(chunk_sz) {
            let eng = &engine;
            let tok = tokenizer;
            let scanned_ref = &scanned;
            let kept_ref = &kept_cnt;
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                for (src_anchored, ref_tgt) in chunk {
                    let mut src_ids = Vec::with_capacity(cfg.max_seq_len);
                    src_ids.push(dir_tok);
                    src_ids.push(special::CUR);
                    let body = tok.encode(src_anchored);
                    let take = body.len().min(cfg.max_seq_len.saturating_sub(3));
                    src_ids.extend_from_slice(&body[..take]);
                    src_ids.push(special::EOS);

                    let gloss_mask = GlossaTokenizer::gloss_span_mask(&src_ids);
                    let mut gloss_ids: Vec<u16> = src_ids
                        .iter()
                        .zip(gloss_mask.iter())
                        .filter_map(|(&id, &is_g)| is_g.then_some(id))
                        .collect();
                    gloss_ids.sort_unstable();
                    gloss_ids.dedup();

                    let enc = eng.encode_clause(&src_ids);
                    let gen_ids = eng.greedy_decode(&enc, &gloss_ids, max_new, 3200);
                    let hyp = tok.decode(&gen_ids);
                    let done = scanned_ref.fetch_add(1, Ordering::Relaxed) + 1;
                    if !hyp.trim().is_empty() && hyp.trim() != ref_tgt.trim() {
                        let chrf = chrf_sentence(&hyp, ref_tgt);
                        let defect = has_placeholder_defect(src_anchored, &hyp)
                            || has_paren_english_hallucination(ref_tgt, &hyp);
                        if defect || (chrf >= min_chrf && chrf < max_chrf) {
                            kept_ref.fetch_add(1, Ordering::Relaxed);
                            local.push(CpoPair {
                                src_anchored: src_anchored.clone(),
                                y_w: ref_tgt.clone(),
                                y_l: hyp,
                            });
                        }
                    }
                    if done.is_multiple_of(2000) || done == total_tasks {
                        let el = t_start.elapsed().as_secs_f32().max(1e-3);
                        let rate = (done as f32) / el;
                        let eta = ((total_tasks.saturating_sub(done)) as f32) / rate.max(1e-3);
                        eprintln!(
                            "[mine-cpo] {done}/{total_tasks} scanned | kept={} | {rate:.1} sent/s | eta={eta:.0}s",
                            kept_ref.load(Ordering::Relaxed)
                        );
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let mut mined = Vec::with_capacity(target_pairs);
    for mut part in per_thread {
        mined.append(&mut part);
    }
    mined.truncate(target_pairs);
    Ok(mined)
}

/// Offline CPU-only CPO pair mining entrypoint (`--mine-cpo-only <OUT_JSONL>`).
fn run_mine_cpo_only(cli: &Cli, out_path: &Path) -> TrainResult<()> {
    let glm_path = cli
        .init_from
        .as_ref()
        .ok_or("--init-from <PATH.glm> is required for --mine-cpo-only")?;
    let data_path = cli
        .data
        .as_ref()
        .ok_or("--data <PATH.jsonl> is required for --mine-cpo-only")?;

    let glm_bytes = fs::read(glm_path).map_err(|e| format!("read {}: {e}", glm_path.display()))?;
    let mut packed = glossa_core::PackedGlossaWeights::from_glm_bytes(&glm_bytes)
        .map_err(|e| format!("parse {}: {e}", glm_path.display()))?;
    packed.unpack_q4_to_i8();
    let cfg = packed.config;

    let (tokenizer, tok_src) = load_tokenizer(cli.vocab.as_deref(), data_path, cfg.vocab_size)?;
    let lexicon = if let Some(glx_path) = &cli.lexicon {
        let raw = fs::read(glx_path).map_err(|e| format!("read {}: {e}", glx_path.display()))?;
        GlossaLexicon::from_bytes(&raw).map_err(|e| format!("parse {}: {e}", glx_path.display()))?
    } else {
        GlossaLexicon::default()
    };

    // Load candidate rows (plain or .zst) directly into train_pool without requiring eval rows.
    let samples = load_parallel_samples_any(data_path, cli.max_rows)?;
    println!(
        "glossa-train --mine-cpo-only | model={} (vocab={}, tok={tok_src}) | candidates={} | target_pairs={}",
        glm_path.display(),
        cfg.vocab_size,
        samples.len(),
        cli.cpo_pairs,
    );
    let mut rng = StdRng::seed_from_u64(cli.seed);
    let t0 = Instant::now();
    let pairs = mine_cpo_pairs_packed(
        packed,
        &samples,
        &tokenizer,
        &lexicon,
        cli.direction.into(),
        cli.cpo_pairs,
        cli.cpo_max_new,
        cli.cpo_min_chrf,
        cli.cpo_max_chrf,
        &mut rng,
    )?;

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let out_file =
        fs::File::create(out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let mut writer = io::BufWriter::with_capacity(4 << 20, out_file);
    for pair in &pairs {
        serde_json::to_writer(&mut writer, pair).map_err(|e| e.to_string())?;
        writer.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    println!(
        "glossa-train --mine-cpo-only DONE | wrote {} pairs -> {} in {:.1}s",
        pairs.len(),
        out_path.display(),
        t0.elapsed().as_secs_f32(),
    );
    Ok(())
}

fn load_parallel_samples_any(
    path: &Path,
    max_rows: Option<usize>,
) -> TrainResult<Vec<ParallelSample>> {
    use std::io::BufRead;
    let file = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader: Box<dyn BufRead> = if path.extension().and_then(|e| e.to_str()) == Some("zst") {
        let dec = zstd::stream::read::Decoder::new(file)
            .map_err(|e| format!("zstd decode {}: {e}", path.display()))?;
        Box::new(io::BufReader::new(dec))
    } else {
        Box::new(io::BufReader::new(file))
    };
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(s) = serde_json::from_str::<ParallelSample>(t)
            && !s.src.trim().is_empty()
            && !s.tgt.trim().is_empty()
        {
            out.push(s);
            if max_rows.is_some_and(|lim| out.len() >= lim) {
                break;
            }
        }
    }
    Ok(out)
}

/// Mines on-policy `(y_w = teacher, y_l = Stage-2 student greedy)` CPO preference pairs in
/// parallel across host CPU threads using `glossa-core::GlossaEngine`.
#[allow(clippy::too_many_arguments)]
fn mine_cpo_pairs<B: PrimBackend + TrainBackend>(
    model: &GlossaTrainModel<B>,
    train_pool: &[ParallelSample],
    tokenizer: &GlossaTokenizer,
    lexicon: &GlossaLexicon,
    direction: Direction,
    target_pairs: usize,
    max_new: usize,
    mine_q4: bool,
    min_chrf: f32,
    max_chrf: f32,
    rng: &mut StdRng,
) -> TrainResult<Vec<CpoPair>> {
    let weights = model.export_weights()?;
    let mut packed = if mine_q4 {
        glossa_core::PackedGlossaWeights::from_glm_bytes(
            &weights.to_glm2_q4_bytes(Q4QuantMode::MixedFfnEmbed),
        )
        .map_err(|e| format!("pack Q4_Mixed weights for CPO mining: {e}"))?
    } else {
        glossa_core::PackedGlossaWeights::from_glm_bytes(&weights.to_glm_bytes(true))
            .map_err(|e| format!("pack INT8 weights for CPO mining: {e}"))?
    };
    if mine_q4 {
        packed.unpack_q4_to_i8();
    }
    mine_cpo_pairs_packed(
        packed,
        train_pool,
        tokenizer,
        lexicon,
        direction,
        target_pairs,
        max_new,
        min_chrf,
        max_chrf,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_cpo_stage<B: PrimBackend + TrainBackend>(
    cli: &Cli,
    dev: &Device<B>,
    model: &GlossaTrainModel<B>,
    train_pool: &[ParallelSample],
    eval_pool: &[ParallelSample],
    tokenizer: &GlossaTokenizer,
    lexicon: &GlossaLexicon,
    prev_ctx: crate::data::PrevContextConfig,
    stage2_eval: Option<f32>,
    rng: &mut StdRng,
) -> TrainResult<bool> {
    use rand::Rng;

    let direction: Direction = cli.direction.into();
    let cfg = model.config;
    let s2_weights = model.export_weights()?;
    let mine_q4 = cli.cpo_mine_q4 || cli.export_q4_g64;

    let t_mine = Instant::now();
    let pairs = if let Some(ref pairs_path) = cli.cpo_pairs_file {
        let loaded = load_cpo_pairs_file(pairs_path)?;
        println!(
            "glossa-train Stage-3 CPO | loaded {} pre-mined pairs from {} in {:.2}s (0s GPU idle!)",
            loaded.len(),
            pairs_path.display(),
            t_mine.elapsed().as_secs_f32()
        );
        loaded
    } else {
        let mined = mine_cpo_pairs(
            model,
            train_pool,
            tokenizer,
            lexicon,
            direction,
            cli.cpo_pairs,
            cli.cpo_max_new,
            mine_q4,
            cli.cpo_min_chrf,
            cli.cpo_max_chrf,
            rng,
        )?;
        println!(
            "glossa-train Stage-3 CPO | mined {} pairs (mine_q4={mine_q4}) in {:.1}s",
            mined.len(),
            t_mine.elapsed().as_secs_f32()
        );
        mined
    };
    if pairs.len() < 4 {
        println!("glossa-train Stage-3 CPO skipped: fewer than 4 preference pairs mined");
        return Ok(false);
    }

    let mut named = BTreeMap::new();
    model.named_parameters("", &mut named);
    let params: Vec<Parameter<B>> = named.values().cloned().collect();
    let mut opt = AdamW::new(ParamGroup::split_decay_groups(
        params.clone(),
        cli.cpo_lr,
        cli.weight_decay,
    ));
    let sched = CosineAnnealingLr {
        base_lr: cli.cpo_lr,
        min_lr: cli.cpo_lr * 0.15,
        warmup_steps: (cli.cpo_steps as u64 / 20).min(50),
        total_steps: cli.cpo_steps.max(1) as u64,
    };

    let mut anc_batches = build_origin_bucketed_batches(
        train_pool,
        2,
        cli.cpo_batch_size,
        cli.bucket_factor,
        (cli.cpo_steps / 3 + 16).max(16),
        rng,
    );
    let mut anc_cursor = 0usize;

    let mut best_cpo_eval = f32::INFINITY;
    let mut best_cpo_weights: Option<GlossaWeights> = None;
    let eval_interval = (cli.cpo_steps / 6).max(1);
    let mut window_start = Instant::now();
    let mut window_steps = 0usize;
    let mut cpo_loss_win = LossWindow::new(cli.log_every.max(1));

    for cstep in 1..=cli.cpo_steps {
        let lr = sched.lr_at((cstep - 1) as u64);
        opt.set_lr(lr);

        let (loss_val, win_acc) = {
            let _amp_guard = cli
                .amp_bf16
                .then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
            if cstep % 3 == 0 {
                if anc_cursor >= anc_batches.len() {
                    anc_batches = build_origin_bucketed_batches(
                        train_pool,
                        2,
                        cli.cpo_batch_size,
                        cli.bucket_factor,
                        64,
                        rng,
                    );
                    anc_cursor = 0;
                }
                let idxs = &anc_batches[anc_cursor];
                anc_cursor += 1;
                let mut batch = collate_sample_indices_with_options(
                    train_pool,
                    idxs,
                    tokenizer,
                    direction,
                    2,
                    cfg.max_seq_len,
                    cli.seq_align,
                    cli.struct_aug_prob,
                    prev_ctx,
                    rng,
                )?;
                if cli.gloss_loss_weight > 1.0 {
                    batch.apply_gloss_loss_weight(cli.gloss_loss_weight);
                }
                let loss = model.forward_batch_loss(dev, &batch, 0.03, cli.head_chunk_size)?;
                let lv = loss.data().item_f32().map_err(|e| e.to_string())?;
                loss.backward().map_err(|e| e.to_string())?;
                (lv, 1.0)
            } else {
                let mut chosen = Vec::with_capacity(cli.cpo_batch_size);
                for _ in 0..cli.cpo_batch_size {
                    chosen.push(pairs[rng.random_range(0..pairs.len())].clone());
                }
                let (wb, lb) = collate_cpo_pairs(
                    &chosen,
                    tokenizer,
                    direction,
                    cfg.max_seq_len,
                    cli.seq_align,
                )?;
                model.forward_cpo_step(
                    dev,
                    &wb,
                    &lb,
                    cli.cpo_beta,
                    cli.cpo_nll_weight,
                    cli.head_chunk_size,
                    true,
                )?
            }
        };

        if !loss_val.is_finite() {
            return Err(format!("non-finite CPO loss at step {cstep}: {loss_val}"));
        }
        let _ = clip_grad_norm_fast(&params, cli.max_grad_norm)?;
        opt.step().map_err(|e| e.to_string())?;
        bump_autocast_epoch();
        opt.zero_grad();
        cpo_loss_win.push(loss_val);
        window_steps += 1;

        let mut eval_opt = None;
        if (cstep % eval_interval == 0 || cstep == cli.cpo_steps) && !eval_pool.is_empty() {
            eval_opt = evaluate_pool(dev, model, eval_pool, tokenizer, cli)?;
            if let Some(ev) = eval_opt
                && ev < best_cpo_eval
            {
                best_cpo_eval = ev;
                best_cpo_weights = Some(model.export_weights()?);
            }
        }

        if cstep % cli.log_every.max(1) == 0 || cstep == cli.cpo_steps || eval_opt.is_some() {
            dev.flush().map_err(|e| e.to_string())?;
            let w_dt = window_start.elapsed().as_secs_f32().max(1e-6);
            let sps = window_steps as f32 / w_dt;
            let ms = (w_dt * 1000.0) / window_steps.max(1) as f32;
            emit_colt_metric(
                "cpo",
                cstep,
                cli.cpo_steps,
                cpo_loss_win.mean(),
                Some(cpo_loss_win.last()),
                eval_opt,
                lr,
                sps,
                win_acc * 100.0,
                ms,
            );
            window_start = Instant::now();
            window_steps = 0;
        }
    }

    // Automatic Eval-NLL rollback guard: promote CPO only when it does not regress eval NLL.
    let promote = match (stage2_eval, best_cpo_eval.is_finite()) {
        (Some(s2), true) => best_cpo_eval <= s2 * 1.03,
        _ => true,
    };

    if promote {
        if let Some(best_w) = best_cpo_weights {
            let reloaded = GlossaTrainModel::from_weights(dev, &best_w)?;
            copy_model_params(model, &reloaded)?;
        }
        println!(
            "glossa-train Stage-3 CPO PROMOTED | best_cpo_eval={best_cpo_eval:.4} (stage2_eval={stage2_eval:?})"
        );
    } else {
        let restored = GlossaTrainModel::from_weights(dev, &s2_weights)?;
        copy_model_params(model, &restored)?;
        println!(
            "glossa-train Stage-3 CPO ROLLED BACK to Stage-2 | best_cpo_eval={best_cpo_eval:.4} vs stage2_eval={stage2_eval:?}"
        );
    }
    Ok(promote)
}

fn copy_model_params<B: PrimBackend>(
    dst: &GlossaTrainModel<B>,
    src: &GlossaTrainModel<B>,
) -> TrainResult<()> {
    let mut dst_named = BTreeMap::new();
    let mut src_named = BTreeMap::new();
    dst.named_parameters("", &mut dst_named);
    src.named_parameters("", &mut src_named);
    for (name, d_param) in &dst_named {
        let s_param = src_named
            .get(name)
            .ok_or_else(|| format!("missing param {name} during restore"))?;
        d_param.set_data(s_param.data());
    }
    Ok(())
}

/// Gate-3 mandatory local smoke test (<10s):
/// 1. Data hygiene pass + train/eval leakage rejection
/// 2. Train <-> `glossa-core::GlossaEngine` FP32 (`corr >= 0.9999`, `max_diff < 1e-4`) and INT8
///    (`corr >= 0.999`) reload parity
/// 3. Batched (`B=4`) forward + padding mask + Pointer-Copy Gate + chunked loss + backward
/// 4. Verify EVERY trainable parameter receives a finite non-zero gradient
/// 5. AdamW step -> verify strictly lower loss on the same batch.
fn run_gate3_smoke_test() -> TrainResult<()> {
    // 1. Data hygiene & leakage rejection check.
    let mut gloss = BTreeMap::new();
    gloss.insert("kernel".into(), "内核".into());
    let train_samples = vec![
        ParallelSample {
            src: "The kernel runs fast.".into(),
            tgt: "内核运行很快。".into(),
            split: "train".into(),
            domain: "systems".into(),
            origin: "qwen4".into(),
            glossary: gloss.clone(),
            verbatim_entities: vec!["Rust".into()],
            prev_src: None,
        },
        ParallelSample {
            src: "Memory safety prevents crashes.".into(),
            tgt: "内存安全防止崩溃。".into(),
            split: "train".into(),
            domain: "systems".into(),
            origin: "news".into(),
            glossary: BTreeMap::new(),
            verbatim_entities: Vec::new(),
            prev_src: None,
        },
        ParallelSample {
            src: "The kernel manages threads efficiently.".into(),
            tgt: "内核高效地管理线程。".into(),
            split: "train".into(),
            domain: "systems".into(),
            origin: "qwen4".into(),
            glossary: gloss,
            verbatim_entities: Vec::new(),
            prev_src: None,
        },
        ParallelSample {
            src: "Zero copy IO reduces latency.".into(),
            tgt: "零拷贝降低了延迟。".into(),
            split: "train".into(),
            domain: "systems".into(),
            origin: "opus100".into(),
            glossary: BTreeMap::new(),
            verbatim_entities: Vec::new(),
            prev_src: None,
        },
    ];
    let eval_clean = vec![ParallelSample {
        src: "Rust ensures memory safety.".into(),
        tgt: "Rust 保证内存安全。".into(),
        split: "eval".into(),
        domain: "systems".into(),
        origin: "qwen4".into(),
        glossary: BTreeMap::new(),
        verbatim_entities: vec!["Rust".into()],
        prev_src: None,
    }];
    assert_corpus_hygiene(&train_samples, &eval_clean)?;
    if assert_corpus_hygiene(&train_samples, &train_samples).is_ok() {
        return Err("Gate-3 FAIL: hygiene did not reject train/eval leakage".into());
    }

    // 2. Build TinySmoke model on CPU backend and verify train <-> glossa-core FP32 & INT8 parity
    //    (using V3 Unigram tokenizer so both Unigram Viterbi and Pointer-Copy Gate are exercised).
    let dev = Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())?;
    let cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
    let init_w = GlossaWeights::deterministic_init(cfg, 1234);
    let model = GlossaTrainModel::from_weights(&dev, &init_w)?;
    let tokenizer = GlossaTokenizer::from_unigram(
        vec![
            "The".into(),
            "kernel".into(),
            "runs".into(),
            "fast".into(),
            "内核".into(),
            "Rust".into(),
            "Gemini".into(),
        ],
        vec![-1.0, -2.0, -2.1, -2.2, -1.5, -1.8, -1.9],
        cfg.vocab_size,
    );

    let gloss_src = tokenizer.encode("<2zh> <CUR> The <T>kernel<G>内核</T> runs fast. <EOS>");
    let gloss_mask: Vec<f32> = GlossaTokenizer::gloss_span_mask(&gloss_src)
        .into_iter()
        .map(|b| if b { 1.0 } else { 0.0 })
        .collect();
    let ex_parity = TokenizedExample {
        src_ids: gloss_src.clone(),
        dec_in_ids: vec![special::BOS, 95, 96, 97],
        tgt_ids: vec![95, 96, 97, special::EOS],
        gloss_mask,
    };
    let batch_parity = TokenizedBatch::collate(std::slice::from_ref(&ex_parity))?;
    let probs_train = model
        .forward_batch_probs(&dev, &batch_parity)?
        .data()
        .to_vec_f32()
        .map_err(|e| e.to_string())?;
    let step0_train = &probs_train[0..cfg.vocab_size];

    let exported = model.export_weights()?;
    let tmp_dir = std::env::temp_dir().join("glossa_gate3_smoke");
    fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
    let fp32_path = tmp_dir.join("smoke_fp32.glm");
    let i8_path = tmp_dir.join("smoke_i8.glm");
    fs::write(&fp32_path, exported.to_glm_bytes(false)).map_err(|e| e.to_string())?;
    fs::write(&i8_path, exported.to_glm_bytes(true)).map_err(|e| e.to_string())?;

    let reloaded_f32 =
        GlossaWeights::from_glm_bytes(&fs::read(&fp32_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let reloaded_i8 =
        GlossaWeights::from_glm_bytes(&fs::read(&i8_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

    let core_f32 = GlossaEngine::new(reloaded_f32, tokenizer.clone(), GlossaLexicon::default());
    let core_i8 = GlossaEngine::new(reloaded_i8, tokenizer.clone(), GlossaLexicon::default());
    let enc_f32 = core_f32.encode_clause(&gloss_src);
    let enc_i8 = core_i8.encode_clause(&gloss_src);

    let full_active: Vec<u16> = (0..cfg.vocab_size as u16).collect();
    let mut s_f32: Vec<Vec<f32>> = (0..cfg.dec_layers)
        .map(|_| vec![0.0; cfg.d_model])
        .collect();
    let mut s_i8 = s_f32.clone();
    let step0_core_f32 =
        core_f32.decode_step_probs(&enc_f32, special::BOS, &mut s_f32, &full_active);
    let step0_core_i8 = core_i8.decode_step_probs(&enc_i8, special::BOS, &mut s_i8, &full_active);

    let corr_f32 = pearson_corr(step0_train, &step0_core_f32);
    let max_diff = step0_train
        .iter()
        .zip(step0_core_f32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let corr_i8 = pearson_corr(step0_train, &step0_core_i8);
    if corr_f32 < 0.9999 || max_diff > 1e-4 {
        return Err(format!(
            "Gate-3 parity FAIL: train vs glossa-core FP32 corr={corr_f32:.6}, max_diff={max_diff:.6}"
        ));
    }
    if corr_i8 < 0.999 {
        return Err(format!(
            "Gate-3 INT8 parity FAIL: train vs glossa-core INT8 corr={corr_i8:.6}"
        ));
    }

    // 3. Batched (B=4, mixed gloss + bare + padding) forward + chunked loss + backward + audit.
    let mut rng = StdRng::seed_from_u64(7);
    let mut examples = vec![ex_parity];
    for s in &train_samples[1..] {
        examples.push(crate::data::encode_augmented_sample(
            s,
            &tokenizer,
            Direction::En2Zh,
            2,
            cfg.max_seq_len,
            &mut rng,
        ));
    }
    let batch = TokenizedBatch::collate(&examples)?;
    if !batch.src_has_pad || !batch.batch_has_gloss {
        return Err("Gate-3 FAIL: smoke batch must exercise both padding and gloss spans".into());
    }

    let mut named = BTreeMap::new();
    model.named_parameters("", &mut named);
    let params: Vec<Parameter<CpuContext>> = named.values().cloned().collect();
    let mut opt = AdamW::new(ParamGroup::split_decay_groups(params.clone(), 2e-3, 0.01));

    let loss = model.forward_batch_loss_with_options(&dev, &batch, 0.05, 8, 0.1, true, 0.05)?;
    let loss_val = loss.data().item_f32().map_err(|e| e.to_string())?;
    if !loss_val.is_finite() {
        return Err(format!("Gate-3 FAIL: non-finite loss {loss_val}"));
    }
    loss.backward().map_err(|e| e.to_string())?;

    for (name, p) in &named {
        let g = p
            .grad()
            .ok_or_else(|| format!("Gate-3 FAIL: missing gradient on {name}"))?;
        let gv = g.to_vec_f32().map_err(|e| e.to_string())?;
        if gv.iter().any(|x| !x.is_finite()) {
            return Err(format!("Gate-3 FAIL: non-finite gradient on {name}"));
        }
        let max_g = gv.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        if max_g <= 0.0 {
            return Err(format!("Gate-3 FAIL: zero gradient on {name}"));
        }
    }

    let loss_eval_before = model
        .forward_batch_loss_with_options(&dev, &batch, 0.05, 8, 0.0, false, 0.05)?
        .data()
        .item_f32()
        .map_err(|e| e.to_string())?;
    let _ = clip_grad_norm_fast(&params, 1.0)?;
    opt.step().map_err(|e| e.to_string())?;
    opt.zero_grad();

    // Verify eval-mode loss strictly decreases after 1 AdamW step on the exact same batch.
    let loss_after = model
        .forward_batch_loss_with_options(&dev, &batch, 0.05, 8, 0.0, false, 0.05)?
        .data()
        .item_f32()
        .map_err(|e| e.to_string())?;
    if !(loss_after.is_finite() && loss_after < loss_eval_before) {
        return Err(format!(
            "Gate-3 FAIL: loss did not decrease ({loss_eval_before:.5} -> {loss_after:.5})"
        ));
    }

    // 4. Verify Stage-3 CPO forward/backward + loss drop on a glossed preference pair batch.
    let cpo_pairs = vec![
        CpoPair {
            src_anchored: "The <T>kernel<G>内核</T> runs fast.".into(),
            y_w: "内核运行很快。".into(),
            y_l: "运行很快。".into(),
        },
        CpoPair {
            src_anchored: "The <T>kernel<G>内核</T> manages threads.".into(),
            y_w: "内核管理线程。".into(),
            y_l: "线程。".into(),
        },
    ];
    let (wb, lb) = collate_cpo_pairs(&cpo_pairs, &tokenizer, Direction::En2Zh, cfg.max_seq_len, 8)?;
    let (cpo_before, _) = model.forward_cpo_step(&dev, &wb, &lb, 0.1, 0.5, 8, true)?;
    let _ = clip_grad_norm_fast(&params, 1.0)?;
    opt.step().map_err(|e| e.to_string())?;
    opt.zero_grad();
    let (cpo_after, _) = model.forward_cpo_step(&dev, &wb, &lb, 0.1, 0.5, 8, false)?;
    if !(cpo_before.is_finite() && cpo_after.is_finite() && cpo_after < cpo_before) {
        return Err(format!(
            "Gate-3 CPO FAIL: CPO loss did not decrease ({cpo_before:.5} -> {cpo_after:.5})"
        ));
    }

    // 5. Verify `.glm` checkpoint roundtrip (`--init-from` path) matches in-memory loss.
    let roundtrip_glm = tmp_dir.join("init_from_roundtrip.glm");
    fs::write(&roundtrip_glm, model.export_weights()?.to_glm_bytes(false))
        .map_err(|e| e.to_string())?;
    let reloaded_w =
        GlossaWeights::from_glm_bytes(&fs::read(&roundtrip_glm).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let reloaded_model = GlossaTrainModel::from_weights(&dev, &reloaded_w)?;
    let (cpo_reloaded, _) = reloaded_model.forward_cpo_step(&dev, &wb, &lb, 0.1, 0.5, 8, false)?;
    if (cpo_reloaded - cpo_after).abs() > 1e-5 {
        return Err(format!(
            "Gate-3 --init-from FAIL: reloaded loss {cpo_reloaded:.6} != {cpo_after:.6}"
        ));
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    emit_colt_metric(
        "smoke_test",
        1,
        1,
        loss_after,
        Some(loss_after),
        None,
        2e-3,
        1.0,
        batch.valid_tgt_tokens as f32,
        0.0,
    );
    println!(
        "glossa-train --smoke-test PASSED | B={} | params={} (tensors={}) | SFT {:.4}->{:.4} | CPO {:.4}->{:.4} | fp32_corr={:.6} (max_diff={:.2e}) | i8_corr={:.6}",
        batch.batch_size,
        cfg.exact_param_count(),
        named.len(),
        loss_val,
        loss_after,
        cpo_before,
        cpo_after,
        corr_f32,
        max_diff,
        corr_i8
    );
    Ok(())
}

fn evaluate_pool<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    model: &GlossaTrainModel<B>,
    eval_pool: &[ParallelSample],
    tokenizer: &GlossaTokenizer,
    cli: &Cli,
) -> TrainResult<Option<f32>> {
    if eval_pool.is_empty() || cli.eval_batches == 0 {
        return Ok(None);
    }
    let direction: Direction = cli.direction.into();
    let mut eval_rng = StdRng::seed_from_u64(cli.seed ^ 0xE7A1_0001);
    let batches = build_bucketed_batches(
        eval_pool,
        cli.batch_size,
        cli.bucket_factor,
        false,
        &mut eval_rng,
    );
    let n_eval = batches.len().min(cli.eval_batches);
    if n_eval == 0 {
        return Ok(None);
    }

    let mut weighted_loss = 0.0f64;
    let mut total_toks = 0usize;
    no_grad(|| -> TrainResult<()> {
        let _amp_guard = cli
            .amp_bf16
            .then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
        for batch_indices in batches.iter().take(n_eval) {
            let batch = collate_sample_indices(
                eval_pool,
                batch_indices,
                tokenizer,
                direction,
                cli.stage,
                model.config.max_seq_len,
                cli.seq_align,
                &mut eval_rng,
            )?;
            let loss_val = model
                .forward_batch_loss(dev, &batch, 0.0, cli.head_chunk_size)?
                .data()
                .item_f32()
                .map_err(|e| e.to_string())?;
            if !loss_val.is_finite() {
                return Err(format!("non-finite eval loss: {loss_val}"));
            }
            weighted_loss += f64::from(loss_val) * (batch.valid_tgt_tokens as f64);
            total_toks += batch.valid_tgt_tokens;
        }
        Ok(())
    })?;

    Ok(Some((weighted_loss / total_toks.max(1) as f64) as f32))
}

fn run_training<B: PrimBackend + TrainBackend>(
    cli: &Cli,
    dev: &Device<B>,
    device_label: &str,
) -> TrainResult<()> {
    let data_path = cli
        .data
        .as_ref()
        .ok_or_else(|| "--data <PATH> is required for training".to_string())?;
    let direction: Direction = cli.direction.into();
    let mut cfg = ModelConfig::from_preset(cli.preset.into(), direction);
    if let Some(msl) = cli.max_seq_len {
        if !(16..=320).contains(&msl) {
            return Err(format!("--max-seq-len must be in 16..=320, got {msl}"));
        }
        cfg.max_seq_len = msl;
    }
    if let Some(dl) = cli.dec_layers {
        if !(1..=12).contains(&dl) {
            return Err(format!("--dec-layers must be in 1..=12, got {dl}"));
        }
        cfg.dec_layers = dl;
    }
    let qat_mode = if cli.qat_q4_all_2d {
        QatMode::Q4G64All2D
    } else if cli.qat_q4_g64 {
        QatMode::Q4G64FfnEmbed
    } else {
        QatMode::Off
    };
    let prev_ctx = PrevContextConfig {
        prev_ctx_prob: cli.prev_ctx_prob,
        prev_distractor_prob: cli.prev_distractor_prob,
        prev_max_tokens: cli.prev_max_tokens,
        titlecase_aug_prob: cli.titlecase_aug_prob,
    };
    let (tokenizer, vocab_desc) = load_tokenizer(cli.vocab.as_deref(), data_path, cfg.vocab_size)?;

    let (init_w, init_desc) = load_init_weights(cli, cfg)?;
    let lexicon = load_optional_lexicon(cli.lexicon.as_deref())?;
    let t_load = Instant::now();
    let (train_pool, eval_pool) = load_and_validate_corpus(data_path, cli.max_rows)?;
    println!(
        "glossa-train init | device={device_label} | amp_bf16={} | preset={:?} ({:.2}M params, dec={}L, max_seq={}) | qat={} qat_act_i8={} | {} | vocab={} | train={} eval={} ({:.2}s) | B={} max_toks={} accum={} align={} chunk={} gloss_w={:.2} struct_p={:.2} titlecase_p={:.2} prev_p={:.2} (dist={:.2}, max_tok={}) | steps={} cpo_steps={}",
        cli.amp_bf16,
        cli.preset,
        cfg.exact_param_count() as f64 / 1e6,
        cfg.dec_layers,
        cfg.max_seq_len,
        qat_mode.label(),
        cli.qat_act_i8,
        init_desc,
        vocab_desc,
        train_pool.len(),
        eval_pool.len(),
        t_load.elapsed().as_secs_f32(),
        cli.batch_size,
        cli.max_tokens_per_batch,
        cli.grad_accum,
        cli.seq_align,
        cli.head_chunk_size,
        cli.gloss_loss_weight,
        cli.struct_aug_prob,
        prev_ctx.titlecase_aug_prob,
        prev_ctx.prev_ctx_prob,
        prev_ctx.prev_distractor_prob,
        prev_ctx.prev_max_tokens,
        cli.steps,
        cli.cpo_steps,
    );

    let model = GlossaTrainModel::from_weights(dev, &init_w)?
        .with_qat_mode(qat_mode)
        .with_qat_act_i8(cli.qat_act_i8);
    let fused_optim_ops = dev.optim_fused_ops().ok();

    let mut named = BTreeMap::new();
    model.named_parameters("", &mut named);
    let params: Vec<Parameter<B>> = named.values().cloned().collect();
    let groups = ParamGroup::split_decay_groups(params.clone(), cli.lr, cli.weight_decay);
    let mut opt = AdamW::new(groups);

    let bench_mode = cli.bench_steps.is_some();
    let total_steps = cli.bench_steps.unwrap_or(cli.steps);
    if total_steps == 0 && cli.cpo_steps == 0 {
        return Err("both --steps and --cpo-steps are 0; nothing to run".into());
    }
    let warmup_steps = cli
        .warmup_steps
        .unwrap_or_else(|| (total_steps as u64 / 10).min(200));
    let sched = CosineAnnealingLr {
        base_lr: cli.lr,
        min_lr: cli.min_lr,
        warmup_steps,
        total_steps: total_steps.max(1) as u64,
    };

    let mut rng = StdRng::seed_from_u64(cli.seed);
    let grad_accum = cli.grad_accum.max(1);
    let refill_batches = (cli.bucket_factor.max(1) * 16).max(128);

    // Background double-buffered DataLoader thread: overlaps origin sampling, dynamic token
    // bucketing, glossary augmentation, tokenization, and stable gloss/bare collation with GPU
    // forward/backward compute (zero CPU bubbles on the GPU critical path).
    let total_micro_batches = total_steps.saturating_mul(grad_accum) + usize::from(bench_mode);
    let train_pool_arc = Arc::new(train_pool);
    let tokenizer_arc = Arc::new(tokenizer);
    let (batch_tx, batch_rx) = std::sync::mpsc::sync_channel::<TrainResult<TokenizedBatch>>(32);
    let loader_handle = if total_micro_batches > 0 {
        let pool_bg = Arc::clone(&train_pool_arc);
        let tok_bg = Arc::clone(&tokenizer_arc);
        let stage_bg = cli.stage;
        let bs_bg = cli.batch_size;
        let max_toks_bg = cli.max_tokens_per_batch;
        let bf_bg = cli.bucket_factor;
        let max_seq_bg = cfg.max_seq_len;
        let align_bg = cli.seq_align;
        let gloss_w_bg = cli.gloss_loss_weight;
        let struct_p_bg = cli.struct_aug_prob;
        let prev_ctx_bg = prev_ctx;
        let seed_bg = cli.seed;
        Some(std::thread::spawn(move || {
            let mut bg_rng = StdRng::seed_from_u64(seed_bg);
            if max_toks_bg > 0 {
                // Exact post-tokenization dynamic token-budget batching (Marian/Bergamot style):
                // tokenizes + augments each megabatch first, then sorts & packs by exact (S, T).
                let mut ready_batches: Vec<TokenizedBatch> = Vec::new();
                for _ in 0..total_micro_batches {
                    if ready_batches.is_empty() {
                        match build_exact_origin_dynamic_batches(
                            &pool_bg,
                            &tok_bg,
                            direction,
                            stage_bg,
                            max_toks_bg,
                            bf_bg,
                            align_bg,
                            max_seq_bg,
                            refill_batches.min(total_micro_batches.max(32)),
                            struct_p_bg,
                            prev_ctx_bg,
                            &mut bg_rng,
                        ) {
                            Ok(mut v) => {
                                if v.is_empty() {
                                    let _ = batch_tx
                                        .send(Err("dynamic batcher produced 0 batches".into()));
                                    break;
                                }
                                ready_batches.append(&mut v);
                            }
                            Err(e) => {
                                let _ = batch_tx.send(Err(e));
                                break;
                            }
                        }
                    }
                    let mut batch = ready_batches.pop().expect("non-empty ready_batches");
                    if stage_bg >= 2 && gloss_w_bg > 1.0 {
                        batch.apply_gloss_loss_weight(gloss_w_bg);
                    }
                    if batch_tx.send(Ok(batch)).is_err() {
                        break;
                    }
                }
            } else {
                let mut epoch_batches = build_origin_bucketed_batches(
                    &pool_bg,
                    stage_bg,
                    bs_bg,
                    bf_bg,
                    refill_batches,
                    &mut bg_rng,
                );
                let mut cursor = 0usize;
                for _ in 0..total_micro_batches {
                    if cursor >= epoch_batches.len() {
                        epoch_batches = build_origin_bucketed_batches(
                            &pool_bg,
                            stage_bg,
                            bs_bg,
                            bf_bg,
                            refill_batches,
                            &mut bg_rng,
                        );
                        cursor = 0;
                    }
                    let idxs = &epoch_batches[cursor];
                    cursor += 1;
                    let res = collate_sample_indices_with_options(
                        &pool_bg,
                        idxs,
                        &tok_bg,
                        direction,
                        stage_bg,
                        max_seq_bg,
                        align_bg,
                        struct_p_bg,
                        prev_ctx_bg,
                        &mut bg_rng,
                    )
                    .map(|mut batch| {
                        if stage_bg >= 2 && gloss_w_bg > 1.0 {
                            batch.apply_gloss_loss_weight(gloss_w_bg);
                        }
                        batch
                    });
                    if batch_tx.send(res).is_err() {
                        break;
                    }
                }
            }
        }))
    } else {
        drop(batch_tx);
        None
    };

    let next_batch = || -> TrainResult<TokenizedBatch> {
        batch_rx
            .recv()
            .map_err(|_| "background DataLoader channel closed unexpectedly".to_string())?
    };

    // Benchmark mode: 1 unmeasured warmup step to compile Metal/CUDA shaders & populate allocator.
    if bench_mode {
        let warm = next_batch()?;
        {
            let _amp_guard = cli
                .amp_bf16
                .then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
            let loss = model.forward_batch_loss_with_options(
                dev,
                &warm,
                cli.label_smoothing,
                cli.head_chunk_size,
                cli.dropout,
                true,
                cli.guided_align_weight,
            )?;
            loss.backward().map_err(|e| e.to_string())?;
        }
        if let Some(ref ops) = fused_optim_ops {
            let ctrl = compute_grad_clip_guard(ops, &params, cli.max_grad_norm, 1.0)
                .map_err(|e| e.to_string())?;
            opt.step_with_guard(&ctrl).map_err(|e| e.to_string())?;
        } else {
            let _ = clip_grad_norm_fast(&params, cli.max_grad_norm)?;
            opt.step().map_err(|e| e.to_string())?;
        }
        bump_autocast_epoch();
        opt.zero_grad();
        dev.flush().map_err(|e| e.to_string())?;
    }

    let t0 = Instant::now();
    let mut window_start = Instant::now();
    let mut window_steps = 0usize;
    let mut window_valid_toks = 0usize;
    // On-device scalar loss accumulator over the current logging window (zero mid-window D2H sync).
    let mut window_loss_sum_t: Option<tensa_tensor::Tensor<B>> = None;
    let mut window_loss_count = 0usize;
    let mut total_valid_src = 0usize;
    let mut total_valid_tgt = 0usize;
    let mut total_padded_src = 0usize;
    let mut total_padded_tgt = 0usize;
    let mut total_bare_cce_rows = 0usize;
    let mut total_dec_rows = 0usize;
    let mut total_micro_seqs = 0usize;
    let mut micro_batch_count = 0usize;
    let mut data_dur = Duration::ZERO;
    let mut fwd_bwd_dur = Duration::ZERO;
    let mut opt_dur = Duration::ZERO;
    let mut best_eval = f32::INFINITY;
    let mut best_s2_weights: Option<GlossaWeights> = None;

    for step in 1..=total_steps {
        let lr = sched.lr_at((step - 1) as u64);
        opt.set_lr(lr);

        let should_log = if bench_mode {
            step == total_steps
        } else {
            step % cli.log_every.max(1) == 0 || step == total_steps
        };
        let mut step_loss_t: Option<tensa_tensor::Tensor<B>> = None;
        let mut step_valid_toks = 0usize;
        let accum_scale = 1.0 / (grad_accum as f32);

        {
            let _amp_guard = cli
                .amp_bf16
                .then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
            for _ in 0..grad_accum {
                let t_data = Instant::now();
                let batch = next_batch()?;
                if bench_mode {
                    data_dur += t_data.elapsed();
                }
                total_valid_src += batch.valid_src_tokens;
                total_valid_tgt += batch.valid_tgt_tokens;
                total_padded_src += batch.batch_size * batch.src_len;
                total_padded_tgt += batch.batch_size * batch.tgt_len;
                total_micro_seqs += batch.batch_size;
                micro_batch_count += 1;
                step_valid_toks += batch.valid_src_tokens + batch.valid_tgt_tokens;

                let t_fb = Instant::now();
                let out = model.forward_batch_loss_with_stats(
                    dev,
                    &batch,
                    cli.label_smoothing,
                    cli.head_chunk_size,
                    cli.dropout,
                    true,
                    cli.guided_align_weight,
                )?;
                total_bare_cce_rows += out.bare_cce_rows;
                total_dec_rows += out.total_rows;
                let scaled = if grad_accum > 1 {
                    out.loss
                        .mul_scalar(accum_scale)
                        .map_err(|e| e.to_string())?
                } else {
                    out.loss
                };
                // Accumulate step loss strictly on-device (4-byte scalar add, zero D2H sync).
                let d = scaled.data().clone();
                step_loss_t = Some(match step_loss_t {
                    Some(acc) => acc.add(&d).map_err(|e| e.to_string())?,
                    None => d,
                });
                // Start backward immediately with zero mid-step GPU->CPU sync bubble!
                scaled.backward().map_err(|e| e.to_string())?;
                if bench_mode {
                    dev.flush().map_err(|e| e.to_string())?;
                    fwd_bwd_dur += t_fb.elapsed();
                }
            }
        }

        let t_opt = Instant::now();
        if let Some(ref ops) = fused_optim_ops {
            // Fused zero-D2H gradient norm + NaN/Inf guard + single-pass clipped AdamW update
            // (eliminates a full 27M-param gradient scaling sweep and per-step host sync).
            let ctrl = compute_grad_clip_guard(ops, &params, cli.max_grad_norm, 1.0)
                .map_err(|e| e.to_string())?;
            opt.step_with_guard(&ctrl).map_err(|e| e.to_string())?;
        } else {
            let grad_norm = clip_grad_norm_fast(&params, cli.max_grad_norm)?;
            if !grad_norm.is_finite() {
                return Err(format!("non-finite grad_norm at step {step}: {grad_norm}"));
            }
            opt.step().map_err(|e| e.to_string())?;
        }
        bump_autocast_epoch();
        opt.zero_grad();
        if bench_mode {
            dev.flush().map_err(|e| e.to_string())?;
            opt_dur += t_opt.elapsed();
        }

        if let Some(ref cur_loss_t) = step_loss_t {
            window_loss_sum_t = Some(match window_loss_sum_t {
                Some(acc) => acc.add(cur_loss_t).map_err(|e| e.to_string())?,
                None => cur_loss_t.clone(),
            });
            window_loss_count += 1;
        }
        window_steps += 1;
        window_valid_toks += step_valid_toks;

        let mut eval_loss_opt = None;
        if !bench_mode
            && cli.eval_every > 0
            && (step % cli.eval_every == 0 || step == total_steps)
            && !eval_pool.is_empty()
        {
            eval_loss_opt = evaluate_pool(dev, &model, &eval_pool, &tokenizer_arc, cli)?;
            if let Some(ev) = eval_loss_opt
                && ev < best_eval
            {
                best_eval = ev;
                best_s2_weights = Some(model.export_weights()?);
                export_glm_pair(
                    &model,
                    &cli.out_dir,
                    &cli.export_stem("best"),
                    cli.q4_export_plan(),
                )?;
            }
        }

        if should_log || eval_loss_opt.is_some() {
            let inst_loss = match step_loss_t {
                Some(t) => {
                    let lv = t.item_f32().map_err(|e| e.to_string())?;
                    if !lv.is_finite() {
                        return Err(format!("non-finite loss at step {step}: {lv}"));
                    }
                    lv
                }
                None => {
                    dev.flush().map_err(|e| e.to_string())?;
                    eval_loss_opt.unwrap_or(0.0)
                }
            };
            let smooth_loss = match &window_loss_sum_t {
                Some(sum_t) if window_loss_count > 0 => {
                    let sv = sum_t.item_f32().map_err(|e| e.to_string())?;
                    if !sv.is_finite() {
                        return Err(format!("non-finite window loss sum at step {step}: {sv}"));
                    }
                    sv / (window_loss_count as f32)
                }
                _ => inst_loss,
            };
            let w_dt = window_start.elapsed().as_secs_f32().max(1e-6);
            let steps_per_s = window_steps as f32 / w_dt;
            let ms_per_step = (w_dt * 1000.0) / window_steps.max(1) as f32;
            let tok_s = window_valid_toks as f32 / w_dt;
            emit_colt_metric(
                if bench_mode { "bench" } else { "train" },
                step,
                total_steps,
                smooth_loss,
                Some(inst_loss),
                eval_loss_opt,
                lr,
                steps_per_s,
                tok_s,
                ms_per_step,
            );
            if should_log {
                window_loss_sum_t = None;
                window_loss_count = 0;
            }
            window_start = Instant::now();
            window_steps = 0;
            window_valid_toks = 0;
        }
    }

    drop(batch_rx);
    if let Some(h) = loader_handle {
        let _ = h.join();
    }

    dev.flush().map_err(|e| e.to_string())?;
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
    let stats = dev.allocator_stats();

    if bench_mode {
        let steps_f = total_steps.max(1) as f64;
        let ms_per_step = (elapsed_s * 1000.0) / steps_f;
        let data_ms = (data_dur.as_secs_f64() * 1000.0) / steps_f;
        let fwd_bwd_ms = (fwd_bwd_dur.as_secs_f64() * 1000.0) / steps_f;
        let opt_ms = (opt_dur.as_secs_f64() * 1000.0) / steps_f;
        let bare_cce_pct = 100.0 * (total_bare_cce_rows as f64) / (total_dec_rows.max(1) as f64);
        let avg_b = (total_micro_seqs as f64) / (micro_batch_count.max(1) as f64);
        let valid_total = total_valid_src + total_valid_tgt;
        let padded_total = total_padded_src + total_padded_tgt;
        let valid_tok_s = valid_total as f64 / elapsed_s;
        let tgt_tok_s = total_valid_tgt as f64 / elapsed_s;
        let padded_tok_s = padded_total as f64 / elapsed_s;
        let pad_eff = 100.0 * (valid_total as f64) / (padded_total.max(1) as f64);
        println!(
            "BENCH SUMMARY | device={device_label} | amp_bf16={} | preset={:?} ({:.2}M) | B={} (avg_B={:.1}, max_toks={}) accum={} align={} steps={} | ms/step={:.2} (data_ms={:.2}, fwd_bwd_ms={:.2}, opt_ms={:.2}) | bare_cce_pct={:.1}% | valid_tok/s={:.0} (tgt_tok/s={:.0}, padded_tok/s={:.0}, pack_eff={:.1}%) | vram_peak={:.1} MiB vram_live={:.1} MiB cache_hits={}/{}",
            cli.amp_bf16,
            cli.preset,
            cfg.exact_param_count() as f64 / 1e6,
            cli.batch_size,
            avg_b,
            cli.max_tokens_per_batch,
            grad_accum,
            cli.seq_align,
            total_steps,
            ms_per_step,
            data_ms,
            fwd_bwd_ms,
            opt_ms,
            bare_cce_pct,
            valid_tok_s,
            tgt_tok_s,
            padded_tok_s,
            pad_eff,
            stats.peak_live_bytes as f64 / (1024.0 * 1024.0),
            stats.live_bytes as f64 / (1024.0 * 1024.0),
            stats.cache_hits,
            stats.cache_hits + stats.cache_misses,
        );
        return Ok(());
    }

    if !bench_mode && cli.cpo_steps > 0 {
        if let Some(best_w) = best_s2_weights.take() {
            let reloaded = GlossaTrainModel::from_weights(dev, &best_w)?;
            copy_model_params(&model, &reloaded)?;
        }
        export_glm_pair(
            &model,
            &cli.out_dir,
            &cli.export_stem("stage2"),
            cli.q4_export_plan(),
        )?;
        let s2_eval = if best_eval.is_finite() {
            Some(best_eval)
        } else {
            evaluate_pool(dev, &model, &eval_pool, &tokenizer_arc, cli)?
        };
        let _promoted = run_cpo_stage(
            cli,
            dev,
            &model,
            &train_pool_arc,
            &eval_pool,
            &tokenizer_arc,
            &lexicon,
            prev_ctx,
            s2_eval,
            &mut rng,
        )?;
    }

    export_glm_pair(
        &model,
        &cli.out_dir,
        &cli.export_stem("glossa"),
        cli.q4_export_plan(),
    )?;
    println!(
        "glossa-train complete | steps={total_steps} | elapsed={elapsed_s:.1}s | vram_peak={:.1} MiB | out={}",
        stats.peak_live_bytes as f64 / (1024.0 * 1024.0),
        cli.out_dir.display(),
    );
    Ok(())
}

fn dispatch_device(cli: &Cli) -> TrainResult<()> {
    match cli.device {
        CliDevice::Cpu => {
            let dev = Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())?;
            run_training(cli, &dev, "cpu")
        }
        CliDevice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let ctx = tensa_cuda::CudaContext::with_ordinal(0).map_err(|e| e.to_string())?;
                let dev = Device::new(Arc::new(ctx)).map_err(|e| e.to_string())?;
                run_training(cli, &dev, "cuda:0")
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err("CUDA requested but binary was built without `--features cuda`".into())
            }
        }
        CliDevice::Metal => {
            #[cfg(target_os = "macos")]
            {
                let ctx = tensa_metal::MetalContext::new().map_err(|e| e.to_string())?;
                let dev = Device::new(Arc::new(ctx)).map_err(|e| e.to_string())?;
                run_training(cli, &dev, "metal")
            }
            #[cfg(not(target_os = "macos"))]
            {
                Err("Metal is only available on macOS".into())
            }
        }
        CliDevice::Auto => {
            #[cfg(feature = "cuda")]
            {
                if let Ok(ctx) = tensa_cuda::CudaContext::with_ordinal(0)
                    && let Ok(dev) = Device::new(Arc::new(ctx))
                {
                    return run_training(cli, &dev, "cuda:0");
                }
            }
            #[cfg(target_os = "macos")]
            {
                if let Ok(ctx) = tensa_metal::MetalContext::new()
                    && let Ok(dev) = Device::new(Arc::new(ctx))
                {
                    return run_training(cli, &dev, "metal");
                }
            }
            let dev = Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())?;
            run_training(cli, &dev, "cpu")
        }
    }
}

fn main() {
    let cli = Cli::parse();
    let res = if cli.smoke_test {
        run_gate3_smoke_test()
    } else if let Some(ref out_path) = cli.mine_cpo_only {
        run_mine_cpo_only(&cli, out_path)
    } else if cli.merge_v5 {
        match cli.merge_out.clone() {
            Some(out_path) => merge_v5::run_merge_v5(&merge_v5::MergeV5Args {
                existing_bt: cli.merge_existing_bt,
                raw_bt_out: cli.merge_raw_bt_out,
                raw_bt_meta: cli.merge_raw_bt_meta,
                forward_specs: cli.merge_forward,
                extra_tech_specs: cli.merge_extra,
                decontam_tsv: cli.merge_decontam_tsv,
                out_path,
                eval_rows: cli.merge_eval_rows,
                seed: cli.seed,
            }),
            None => Err("--merge-out <PATH> is required when --merge-v5 is enabled".into()),
        }
    } else {
        dispatch_device(&cli)
    };
    if let Err(err) = res {
        eprintln!("glossa-train error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate3_smoke_test_passes() -> TrainResult<()> {
        run_gate3_smoke_test()
    }

    #[test]
    fn moving_average_loss_window_100_steps_and_cttp_v1_payload() {
        let mut win = LossWindow::new(100);
        // Feed 150 steps with alternating high/low bucket sawtooth (2.0 / 4.0) for steps 0..50,
        // then steady (1.0 / 3.0) for steps 50..150 so the last 100 steps average exactly 2.0.
        for i in 0..150usize {
            let v = if i < 50 {
                if i % 2 == 0 { 2.0 } else { 4.0 }
            } else if i % 2 == 0 {
                1.0
            } else {
                3.0
            };
            win.push(v);
        }
        assert!(
            (win.mean() - 2.0).abs() < 1e-5,
            "expected 100-step moving avg 2.0, got {}",
            win.mean()
        );
        assert!(
            (win.last() - 3.0).abs() < 1e-6,
            "expected inst_loss 3.0, got {}",
            win.last()
        );

        let payload = format_colt_metric_json(
            "train",
            100,
            1000,
            win.mean(),
            Some(win.last()),
            Some(1.85),
            5e-4,
            10.0,
            25_000.0,
            100.0,
        );
        let obj = payload.as_object().expect("json object");
        assert!((obj["loss"].as_f64().expect("loss") - 2.0).abs() < 1e-5);
        assert!((obj["inst_loss"].as_f64().expect("inst_loss") - 3.0).abs() < 1e-5);
        assert_eq!(obj["eta_secs"].as_f64().expect("eta_secs"), 90.0);
        assert_eq!(obj["eta_s"].as_f64().expect("eta_s"), 90.0);
        assert!((obj["eval_loss"].as_f64().expect("eval_loss") - 1.85).abs() < 1e-5);
    }

    #[test]
    fn export_prefix_and_dual_q4_export_write_distinct_artifacts() -> TrainResult<()> {
        assert_eq!(format_export_stem("", "best", "en2zh"), "best_en2zh");
        assert_eq!(
            format_export_stem("stageA", "best", "en2zh"),
            "stageA_best_en2zh"
        );
        assert_eq!(
            format_export_stem("stageB_", "best", "en2zh"),
            "stageB_best_en2zh"
        );

        let dev = Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())?;
        let mut cfg = ModelConfig::from_preset(AblationPreset::TinySmoke, Direction::En2Zh);
        cfg.embed_rank = 64;
        cfg.d_model = 64;
        cfg.d_ff = 128;
        let init_w = GlossaWeights::deterministic_init(cfg, 909);
        let model = GlossaTrainModel::from_weights(&dev, &init_w)?;

        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        export_glm_pair(
            &model,
            dir.path(),
            &format_export_stem("stageB", "best", "en2zh"),
            Q4ExportPlan::Both,
        )?;
        for name in [
            "stageB_best_en2zh_fp32.glm",
            "stageB_best_en2zh_i8.glm",
            "stageB_best_en2zh_q4_all2d.glm",
            "stageB_best_en2zh_q4_mixed.glm",
        ] {
            let p = dir.path().join(name);
            assert!(p.exists(), "missing expected export artifact: {name}");
            let bytes = fs::read(&p).map_err(|e| e.to_string())?;
            assert!(!bytes.is_empty(), "empty export artifact: {name}");
        }
        Ok(())
    }
}
