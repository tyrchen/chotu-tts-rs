//! Corpus loading, Gate-0 startup hygiene assertions, Stage-2 counterfactual glossary
//! augmentation, length-bucketed batching, and padded batch collation (reusing
//! `glossa-core::tokenizer` as the single source of truth).

use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

use glossa_core::{Direction, GlossaTokenizer, special};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};

/// One synthesized parallel training/evaluation sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelSample {
    /// Source sentence (English for `en2zh`).
    pub src: String,
    /// Teacher target translation (Simplified Chinese for `en2zh`).
    pub tgt: String,
    /// Deterministic split (`"train"` or `"eval"`).
    #[serde(default = "default_split")]
    pub split: String,
    /// Optional domain label.
    #[serde(default)]
    pub domain: String,
    /// Optional corpus origin label (`"qwen4"`, `"news"`, `"opus100"`, `"wmt19"`, etc.).
    #[serde(default)]
    pub origin: String,
    /// Optional aligned glossary pairs (`source_term -> target_term`).
    #[serde(default)]
    pub glossary: BTreeMap<String, String>,
    /// Optional English proper nouns / brand names / acronyms appearing verbatim in both `src`
    /// and `tgt` (used in V2 Stage-2 to train `<T>Gemini<G>Gemini</T>` verbatim entity copy).
    #[serde(default)]
    pub verbatim_entities: Vec<String>,
    /// Optional previous-sentence source context for V5 `<PREV> ... <SEP> <CUR> ...`
    /// sliding-window document-context training (100% backward compatible when omitted).
    #[serde(default)]
    pub prev_src: Option<String>,
}

/// Configuration for V5 `<PREV>` sliding-window context mixing, anti-copy negative distractor
/// dropout, and Title-Case headline augmentation during training batch collation.
#[derive(Debug, Clone, Copy)]
pub struct PrevContextConfig {
    /// Probability of attaching `<PREV> ... <SEP>` before `<CUR>` (`0.0` disables).
    pub prev_ctx_prob: f32,
    /// Probability of sampling a random other sample's `src` as a negative distractor when the
    /// current sample has no `prev_src` (anti-copy dropout; default `0.15`).
    pub prev_distractor_prob: f32,
    /// Maximum tail tokens retained from the previous sentence inside `<PREV> ... <SEP>`.
    pub prev_max_tokens: usize,
    /// Probability of Title-Case headline augmentation on short (`<= 14` words) Stage-2+ En2Zh
    /// source sentences (`0.0` disables).
    pub titlecase_aug_prob: f32,
}

impl Default for PrevContextConfig {
    fn default() -> Self {
        Self {
            prev_ctx_prob: 0.0,
            prev_distractor_prob: 0.15,
            prev_max_tokens: 48,
            titlecase_aug_prob: 0.0,
        }
    }
}

/// One mined on-policy preference pair for Stage-3 Contrastive Preference Optimization (CPO).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CpoPair {
    /// Source sentence (with optional inline `<T>...<G>...</T>` glossary anchors).
    pub src_anchored: String,
    /// Preferred teacher translation (`y_w`).
    pub y_w: String,
    /// Dispreferred Stage-2 student greedy translation (`y_l`).
    pub y_l: String,
}

fn default_split() -> String {
    "train".into()
}

/// Tokenized single training example prior to batch collation.
#[derive(Debug, Clone)]
pub struct TokenizedExample {
    /// Encoder input IDs (`<2zh>/<2en> <CUR> ... <EOS>`).
    pub src_ids: Vec<u16>,
    /// Decoder input IDs (`<BOS> y_0 y_1 ... y_{T-1}`).
    pub dec_in_ids: Vec<u16>,
    /// Decoder target IDs (`y_0 y_1 ... y_{T-1} <EOS>`).
    pub tgt_ids: Vec<u16>,
    /// Binary mask over `src_ids` marking `<G> ... </T>` target gloss tokens (`1.0` / `0.0`).
    pub gloss_mask: Vec<f32>,
}

/// Padded batch of tokenized examples ready for batched GPU forward/backward.
#[derive(Debug, Clone)]
pub struct TokenizedBatch {
    /// Number of sequences `B`.
    pub batch_size: usize,
    /// Padded source length `S`.
    pub src_len: usize,
    /// Padded decoder length `T`.
    pub tgt_len: usize,
    /// Flattened encoder input IDs `[B * S]` (`PAD = 0`).
    pub src_ids: Vec<i32>,
    /// Additive attention bias `[B * S]` (`0.0` valid, `-1e9` pad).
    pub src_attn_bias: Vec<f32>,
    /// Whether any sequence in the batch has source padding.
    pub src_has_pad: bool,
    /// Flattened gloss mask `[B * S]` (`1.0` inside `<G>...</T>`, `0.0` elsewhere).
    pub gloss_mask: Vec<f32>,
    /// Per-sequence gloss indicator `[B]` (`1.0` if sequence has >= 1 gloss token).
    pub has_gloss: Vec<f32>,
    /// Whether any sequence in the batch has at least one gloss token.
    pub batch_has_gloss: bool,
    /// First sequence index `bi` from which ALL remaining sequences `bi..batch_size` have zero
    /// gloss tokens (allowing zero-HBM `FusedAppleCceFn` routing on the contiguous bare suffix).
    pub bare_suffix_start: usize,
    /// Flattened decoder input IDs `[B * T]` (`PAD = 0`).
    pub dec_in_ids: Vec<i32>,
    /// Flattened decoder target IDs `[B * T]` (`PAD = 0`).
    pub tgt_ids: Vec<i32>,
    /// Per-position loss weights `[B * T]` (`1 / valid_tgt_tokens` for valid, `0.0` for pad).
    pub tok_weights: Vec<f32>,
    /// Total valid (non-pad) source tokens in this batch.
    pub valid_src_tokens: usize,
    /// Total valid (non-pad) target tokens in this batch.
    pub valid_tgt_tokens: usize,
    /// Per-sequence valid (non-pad) source lengths `[B]` (each `>= 1`), used by on-device
    /// Guided Alignment without scanning or uploading `[B * T * S]` tensors.
    pub valid_src_lens: Vec<usize>,
    /// Per-sequence valid (non-pad) target lengths `[B]` (`0` allowed for all-PAD sequences).
    pub valid_tgt_lens: Vec<usize>,
    /// `true` when every sequence's non-PAD `tgt_ids` form a contiguous prefix `0..valid_tgt_lens[bi]`.
    pub tgt_is_prefix_padded: bool,
    /// CSR offsets `[B + 1]` into [`Self::seq_gloss_entries`] listing sparse gloss token positions.
    pub seq_gloss_offsets: Vec<usize>,
    /// Sparse `(src_pos, token_id)` pairs for every position where `gloss_mask > 0.5`.
    pub seq_gloss_entries: Vec<(u16, i32)>,
}

impl TokenizedBatch {
    /// Collates a non-empty slice of [`TokenizedExample`]s with `special::PAD = 0` right-padding.
    pub fn collate(examples: &[TokenizedExample]) -> Result<Self, String> {
        Self::collate_aligned(examples, 1, usize::MAX)
    }

    /// Collates a non-empty slice of [`TokenizedExample`]s, stably partitioning gloss-bearing
    /// examples to the prefix (`0..bare_suffix_start`) and bare examples to a maximal contiguous
    /// suffix (`bare_suffix_start..B`) so `FusedAppleCceFn` hits 100% of bare decoder rows.
    ///
    /// Optionally rounds `src_len` and `tgt_len` up to multiples of `seq_align` (capped at
    /// `max_seq_len`) to reduce GPU allocator fragmentation across variable-length batches.
    pub fn collate_aligned(
        examples: &[TokenizedExample],
        seq_align: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        if examples.is_empty() {
            return Err("TokenizedBatch::collate called with empty batch".into());
        }
        let b = examples.len();
        let mut raw_src = 1usize;
        let mut raw_tgt = 1usize;
        let mut gloss_indices = Vec::with_capacity(b);
        let mut bare_indices = Vec::with_capacity(b);
        for (i, ex) in examples.iter().enumerate() {
            raw_src = raw_src.max(ex.src_ids.len());
            raw_tgt = raw_tgt.max(ex.dec_in_ids.len());
            if ex.gloss_mask.iter().any(|&m| m > 0.5) {
                gloss_indices.push(i);
            } else {
                bare_indices.push(i);
            }
        }
        let num_gloss = gloss_indices.len();
        let mut order = Vec::with_capacity(b);
        order.extend_from_slice(&gloss_indices);
        order.extend_from_slice(&bare_indices);

        let src_len = align_len(raw_src, seq_align, max_seq_len);
        let tgt_len = align_len(raw_tgt, seq_align, max_seq_len);

        let mut src_ids = vec![i32::from(special::PAD); b * src_len];
        let mut src_attn_bias = vec![-1e9f32; b * src_len];
        let mut gloss_mask = vec![0.0f32; b * src_len];
        let mut has_gloss = vec![0.0f32; b];
        let mut dec_in_ids = vec![i32::from(special::PAD); b * tgt_len];
        let mut tgt_ids = vec![i32::from(special::PAD); b * tgt_len];
        let mut tgt_valid = vec![0.0f32; b * tgt_len];
        let mut valid_src_lens = Vec::with_capacity(b);
        let mut valid_tgt_lens = Vec::with_capacity(b);
        let mut seq_gloss_offsets = Vec::with_capacity(b + 1);
        seq_gloss_offsets.push(0);
        let mut seq_gloss_entries = Vec::new();

        let mut src_has_pad = false;
        let batch_has_gloss = num_gloss > 0;
        let mut valid_src_tokens = 0usize;
        let mut valid_tgt_tokens = 0usize;
        let mut tgt_is_prefix_padded = true;

        for (bi, &orig_idx) in order.iter().enumerate() {
            let ex = &examples[orig_idx];
            let s_base = bi * src_len;
            let sl = ex.src_ids.len();
            if sl < src_len {
                src_has_pad = true;
            }
            valid_src_tokens += sl;
            valid_src_lens.push(sl.max(1));
            let is_gloss_seq = bi < num_gloss;
            for (si, &tid) in ex.src_ids.iter().enumerate() {
                let tid_i32 = i32::from(tid);
                src_ids[s_base + si] = tid_i32;
                src_attn_bias[s_base + si] = 0.0;
                if is_gloss_seq && ex.gloss_mask.get(si).copied().unwrap_or(0.0) > 0.5 {
                    gloss_mask[s_base + si] = 1.0;
                    seq_gloss_entries.push((si as u16, tid_i32));
                }
            }
            if is_gloss_seq {
                has_gloss[bi] = 1.0;
            }
            seq_gloss_offsets.push(seq_gloss_entries.len());

            let t_base = bi * tgt_len;
            let tl = ex.dec_in_ids.len().min(ex.tgt_ids.len());
            let mut seq_valid_t = 0usize;
            let mut seen_pad = false;
            for ti in 0..tl {
                dec_in_ids[t_base + ti] = i32::from(ex.dec_in_ids[ti]);
                tgt_ids[t_base + ti] = i32::from(ex.tgt_ids[ti]);
                if ex.tgt_ids[ti] != special::PAD {
                    if seen_pad {
                        tgt_is_prefix_padded = false;
                    }
                    tgt_valid[t_base + ti] = 1.0;
                    valid_tgt_tokens += 1;
                    seq_valid_t += 1;
                } else {
                    seen_pad = true;
                }
            }
            valid_tgt_lens.push(seq_valid_t);
        }

        let inv_valid = 1.0 / (valid_tgt_tokens.max(1) as f32);
        let tok_weights: Vec<f32> = tgt_valid.into_iter().map(|m| m * inv_valid).collect();

        Ok(Self {
            batch_size: b,
            src_len,
            tgt_len,
            src_ids,
            src_attn_bias,
            src_has_pad,
            gloss_mask,
            has_gloss,
            batch_has_gloss,
            bare_suffix_start: num_gloss,
            dec_in_ids,
            tgt_ids,
            tok_weights,
            valid_src_tokens,
            valid_tgt_tokens,
            valid_src_lens,
            valid_tgt_lens,
            tgt_is_prefix_padded,
            seq_gloss_offsets,
            seq_gloss_entries,
        })
    }

    /// Upweights decoder target positions whose token ID appears inside that sequence's
    /// `<G> ... </T>` gloss span by `weight` (`> 1.0`), then renormalizes `tok_weights` across
    /// the batch so total weight stays `1.0`.
    ///
    /// Apply ONLY to Stage-2+ training batches (never to held-out evaluation batches) so eval NLL
    /// stays strictly unweighted and directly comparable across runs.
    pub fn apply_gloss_loss_weight(&mut self, weight: f32) {
        if !(weight > 1.0 && weight.is_finite()) || !self.batch_has_gloss {
            return;
        }
        let mut boosted = false;
        for bi in 0..self.bare_suffix_start.min(self.batch_size) {
            let start = self.seq_gloss_offsets[bi];
            let end = self.seq_gloss_offsets[bi + 1];
            if start >= end {
                continue;
            }
            let entries = &self.seq_gloss_entries[start..end];
            let t_base = bi * self.tgt_len;
            for ti in 0..self.tgt_len {
                let idx = t_base + ti;
                if self.tok_weights[idx] > 0.0 {
                    let tid = self.tgt_ids[idx];
                    if entries.iter().any(|&(_, g_tid)| g_tid == tid) {
                        self.tok_weights[idx] *= weight;
                        boosted = true;
                    }
                }
            }
        }
        if boosted {
            let sum: f32 = self.tok_weights.iter().sum();
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                for w in &mut self.tok_weights {
                    *w *= inv;
                }
            }
        }
    }
}

/// Loads a JSONL parallel corpus in parallel chunks (optionally capped at `max_rows` for fast
/// dev/benchmarks), preserving exact file order and enforcing Gate-0 hygiene invariants at startup.
pub fn load_and_validate_corpus(
    path: &Path,
    max_rows: Option<usize>,
) -> Result<(Vec<ParallelSample>, Vec<ParallelSample>), String> {
    const CHUNK_LINES: usize = 65_536;

    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::with_capacity(4 << 20, file);
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 12);

    let mut train = Vec::new();
    let mut eval = Vec::new();
    let mut loaded = 0usize;
    let mut chunk: Vec<(usize, String)> = Vec::with_capacity(CHUNK_LINES);

    let parse_and_append = |chunk: &[(usize, String)],
                            train: &mut Vec<ParallelSample>,
                            eval: &mut Vec<ParallelSample>|
     -> Result<(), String> {
        if chunk.is_empty() {
            return Ok(());
        }
        if num_threads <= 1 || chunk.len() < 1024 {
            for (line_no, line) in chunk {
                let sample: ParallelSample =
                    serde_json::from_str(line).map_err(|e| format!("json line {line_no}: {e}"))?;
                if sample.split == "eval" {
                    eval.push(sample);
                } else {
                    train.push(sample);
                }
            }
            return Ok(());
        }
        let sub_len = chunk.len().div_ceil(num_threads);
        let parsed_parts: Vec<Result<Vec<ParallelSample>, String>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(num_threads);
            for sub in chunk.chunks(sub_len) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(sub.len());
                    for (line_no, line) in sub {
                        let sample: ParallelSample = serde_json::from_str(line)
                            .map_err(|e| format!("json line {line_no}: {e}"))?;
                        local.push(sample);
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("corpus parser worker thread panicked".into()))
                })
                .collect()
        });
        for part in parsed_parts {
            for sample in part? {
                if sample.split == "eval" {
                    eval.push(sample);
                } else {
                    train.push(sample);
                }
            }
        }
        Ok(())
    };

    for (idx, line) in reader.lines().enumerate() {
        if let Some(limit) = max_rows
            && loaded >= limit
        {
            break;
        }
        let line_no = idx + 1;
        let line = line.map_err(|e| format!("read line {line_no}: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        chunk.push((line_no, line));
        loaded += 1;
        if chunk.len() >= CHUNK_LINES {
            parse_and_append(&chunk, &mut train, &mut eval)?;
            chunk.clear();
        }
    }
    parse_and_append(&chunk, &mut train, &mut eval)?;

    assert_corpus_hygiene(&train, &eval)?;
    Ok((train, eval))
}

/// Enforces ML Training Gate-0 data invariants:
/// - non-empty train pool,
/// - zero empty/whitespace-only sources or targets,
/// - zero normalized source overlap between `train` and `eval` (`train ∩ eval = ∅`).
pub fn assert_corpus_hygiene(
    train: &[ParallelSample],
    eval: &[ParallelSample],
) -> Result<(), String> {
    if train.is_empty() {
        return Err("Gate-0 hygiene FAIL: empty train split".into());
    }
    let mut train_keys = HashSet::with_capacity(train.len());
    for (i, s) in train.iter().enumerate() {
        if s.src.trim().is_empty() || s.tgt.trim().is_empty() {
            return Err(format!("Gate-0 hygiene FAIL: empty train row at {i}"));
        }
        train_keys.insert(normalize_src(&s.src));
    }
    for (i, s) in eval.iter().enumerate() {
        if s.src.trim().is_empty() || s.tgt.trim().is_empty() {
            return Err(format!("Gate-0 hygiene FAIL: empty eval row at {i}"));
        }
        let k = normalize_src(&s.src);
        if train_keys.contains(&k) {
            return Err(format!(
                "Gate-0 hygiene FAIL: train/eval leakage detected on eval row {i}: {k}"
            ));
        }
    }
    Ok(())
}

/// Builds deterministic length-bucketed index batches for one epoch:
/// shuffles indices -> groups into megabatches (`batch_size * bucket_factor`) -> sorts each
/// megabatch by byte length proxy -> slices into fixed-size batches -> shuffles batch order.
pub fn build_bucketed_batches(
    samples: &[ParallelSample],
    batch_size: usize,
    bucket_factor: usize,
    drop_last: bool,
    rng: &mut StdRng,
) -> Vec<Vec<usize>> {
    let bs = batch_size.max(1);
    let mut indices: Vec<usize> = (0..samples.len()).collect();
    indices.shuffle(rng);

    let mega_size = bs.saturating_mul(bucket_factor.max(1));
    let mut batches: Vec<Vec<usize>> = Vec::with_capacity(samples.len().div_ceil(bs));

    for mega in indices.chunks_mut(mega_size) {
        // Bucket primarily by approximate source token length (English ~4B/tok), breaking ties
        // by approximate target token length (CJK ~3B/tok) to minimize padding waste.
        mega.sort_unstable_by_key(|&idx| {
            let s_tok = samples[idx].src.len() / 4;
            let t_tok = samples[idx].tgt.len() / 3;
            (s_tok.max(t_tok), s_tok + t_tok)
        });
        for chunk in mega.chunks(bs) {
            if drop_last && chunk.len() < bs && samples.len() >= bs {
                continue;
            }
            batches.push(chunk.to_vec());
        }
    }
    batches.shuffle(rng);
    batches
}

/// Builds origin-weighted, length-bucketed index batches matching the Glossa Phase-1 curriculum:
/// - Stage 1: `25% qwen4 / 20% news / 55% broad`
/// - Stage 2+: `45% qwen4 / 20% news / 35% broad`
///
/// When the corpus has only a single origin partition (e.g., uniform or untagged JSONL), falls
/// back cleanly to [`build_bucketed_batches`].
pub fn build_origin_bucketed_batches(
    samples: &[ParallelSample],
    stage: u8,
    batch_size: usize,
    bucket_factor: usize,
    num_batches: usize,
    rng: &mut StdRng,
) -> Vec<Vec<usize>> {
    let has_v3_balanced = samples
        .iter()
        .any(|s| s.origin.starts_with("v3-") || s.origin.starts_with("v4-"));
    let has_v2_teacher = !has_v3_balanced
        && samples
            .iter()
            .any(|s| matches!(s.origin.as_str(), "seed-x" | "hunyuan-mt"));

    // V3 balanced multi-domain corpus (>= 500K pre-balanced rows across web/dialogue/news/tech/macro):
    // sample uniformly without oversampling smaller legacy origins.
    if has_v3_balanced {
        let mut batches = build_bucketed_batches(samples, batch_size, bucket_factor, true, rng);
        if num_batches > 0 && batches.len() > num_batches {
            batches.truncate(num_batches);
        }
        return batches;
    }

    let mut bucket_a = Vec::new();
    let mut bucket_b = Vec::new();
    let mut bucket_c = Vec::new();
    let weights: (f64, f64, f64) = if has_v2_teacher {
        // V2 100% pure-teacher curriculum: 60% Seed-X / 15% Hunyuan-MT tech / 25% Qwen4.
        for (idx, s) in samples.iter().enumerate() {
            match s.origin.as_str() {
                "seed-x" => bucket_a.push(idx),
                "hunyuan-mt" => bucket_b.push(idx),
                _ => bucket_c.push(idx),
            }
        }
        (0.60, 0.15, 0.25)
    } else {
        for (idx, s) in samples.iter().enumerate() {
            match s.origin.as_str() {
                "qwen4" => bucket_a.push(idx),
                "news" => bucket_b.push(idx),
                _ => bucket_c.push(idx),
            }
        }
        if stage >= 2 {
            (0.45, 0.20, 0.35)
        } else {
            (0.25, 0.20, 0.55)
        }
    };

    let active_buckets = usize::from(!bucket_a.is_empty())
        + usize::from(!bucket_b.is_empty())
        + usize::from(!bucket_c.is_empty());
    if active_buckets <= 1 {
        let mut batches = build_bucketed_batches(samples, batch_size, bucket_factor, true, rng);
        if num_batches > 0 && batches.len() > num_batches {
            batches.truncate(num_batches);
        }
        return batches;
    }

    let bs = batch_size.max(1);
    let n_batches = num_batches.max(1);
    let total_rows = n_batches.saturating_mul(bs);
    let raw_weights: [(&[usize], f64); 3] = [
        (&bucket_a, weights.0),
        (&bucket_b, weights.1),
        (&bucket_c, weights.2),
    ];
    let avail: Vec<(&[usize], f64)> = raw_weights
        .into_iter()
        .filter(|(pool, _)| !pool.is_empty())
        .collect();
    let w_sum: f64 = avail.iter().map(|(_, w)| *w).sum();

    let mut indices = Vec::with_capacity(total_rows);
    for (bi, &(pool, w)) in avail.iter().enumerate() {
        let count = if bi + 1 == avail.len() {
            total_rows.saturating_sub(indices.len())
        } else {
            ((total_rows as f64) * w / w_sum).round() as usize
        };
        for _ in 0..count {
            let pick = pool[rng.random_range(0..pool.len())];
            indices.push(pick);
        }
    }
    indices.shuffle(rng);

    let mega_size = bs.saturating_mul(bucket_factor.max(1));
    let mut batches = Vec::with_capacity(n_batches);
    for mega in indices.chunks_mut(mega_size) {
        mega.sort_unstable_by_key(|&idx| {
            let s_tok = samples[idx].src.len() / 4;
            let t_tok = samples[idx].tgt.len() / 3;
            (s_tok.max(t_tok), s_tok + t_tok)
        });
        for chunk in mega.chunks(bs) {
            if chunk.len() == bs {
                batches.push(chunk.to_vec());
            }
        }
    }
    batches.shuffle(rng);
    batches
}

fn align_len(raw: usize, seq_align: usize, max_cap: usize) -> usize {
    let min_len = raw.max(1);
    if seq_align <= 1 {
        return min_len;
    }
    let rounded = min_len.div_ceil(seq_align).saturating_mul(seq_align);
    rounded.min(max_cap.max(min_len))
}

/// Estimates `(src_tokens, tgt_tokens)` for length-bucketed dynamic token-budget packing without
/// running full tokenization over the entire corpus up front.
fn estimate_sample_tokens(
    sample: &ParallelSample,
    stage: u8,
    max_seq_len: usize,
) -> (usize, usize) {
    let gloss_bonus =
        if stage >= 2 && (!sample.glossary.is_empty() || !sample.verbatim_entities.is_empty()) {
            (sample.glossary.len() + sample.verbatim_entities.len()).min(4) * 5
        } else {
            0
        };
    let s_est = (sample.src.len().div_ceil(4) + 3 + gloss_bonus).clamp(1, max_seq_len.max(1));
    let t_est = (sample.tgt.len().div_ceil(4) + 2).clamp(1, max_seq_len.max(1));
    (s_est, t_est)
}

#[allow(clippy::too_many_arguments)]
fn pack_mega_into_token_batches(
    samples: &[ParallelSample],
    mega: &mut [usize],
    stage: u8,
    max_tokens: usize,
    max_batch_size: usize,
    seq_align: usize,
    max_seq_len: usize,
    drop_last: bool,
    out: &mut Vec<Vec<usize>>,
) {
    // Cluster simultaneously by coarse source length band (8 tokens) and target length so each
    // packed batch has tight (S, T) bounds and <5-10% padding waste even at large token budgets.
    mega.sort_unstable_by_key(|&idx| {
        let (s_e, t_e) = estimate_sample_tokens(&samples[idx], stage, max_seq_len);
        (s_e / 8, t_e, s_e + t_e)
    });

    let cap_bs = max_batch_size.max(1);
    let budget = max_tokens.max(1);
    let mut cur: Vec<usize> = Vec::new();
    let mut cur_max_s = 0usize;
    let mut cur_max_t = 0usize;

    for &idx in mega.iter() {
        let (s_e, t_e) = estimate_sample_tokens(&samples[idx], stage, max_seq_len);
        let next_max_s = cur_max_s.max(s_e);
        let next_max_t = cur_max_t.max(t_e);
        let next_len = cur.len() + 1;
        let padded_s = align_len(next_max_s, seq_align, max_seq_len);
        let padded_t = align_len(next_max_t, seq_align, max_seq_len);
        let next_padded = next_len.saturating_mul(padded_s + padded_t);

        if !cur.is_empty() && (next_padded > budget || next_len > cap_bs) {
            out.push(std::mem::take(&mut cur));
            cur_max_s = s_e;
            cur_max_t = t_e;
            cur.push(idx);
        } else {
            cur_max_s = next_max_s;
            cur_max_t = next_max_t;
            cur.push(idx);
        }
    }
    if !cur.is_empty() {
        let padded_s = align_len(cur_max_s, seq_align, max_seq_len);
        let padded_t = align_len(cur_max_t, seq_align, max_seq_len);
        let tail_tokens = cur.len().saturating_mul(padded_s + padded_t);
        if !drop_last || out.is_empty() || tail_tokens >= budget / 2 {
            out.push(cur);
        }
    }
}

/// Builds Marian/Bergamot-style dynamic token-budget batches (`B * (S + T) <= max_tokens_per_batch`)
/// after length-sorting inside megabatches. Packs short clauses up to `max_batch_size` (e.g. 384)
/// and long clauses down to smaller batches (e.g. 96) for uniform GPU token throughput.
#[allow(clippy::too_many_arguments)]
pub fn build_dynamic_bucketed_batches(
    samples: &[ParallelSample],
    stage: u8,
    max_tokens_per_batch: usize,
    max_batch_size: usize,
    bucket_factor: usize,
    seq_align: usize,
    max_seq_len: usize,
    drop_last: bool,
    rng: &mut StdRng,
) -> Vec<Vec<usize>> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mut indices: Vec<usize> = (0..samples.len()).collect();
    indices.shuffle(rng);

    let est_avg_bs = (max_tokens_per_batch / 64).clamp(16, max_batch_size.max(1));
    let mega_size = est_avg_bs.saturating_mul(bucket_factor.max(1)).max(64);
    let mut batches: Vec<Vec<usize>> = Vec::with_capacity(samples.len().div_ceil(est_avg_bs));

    for mega in indices.chunks_mut(mega_size) {
        pack_mega_into_token_batches(
            samples,
            mega,
            stage,
            max_tokens_per_batch,
            max_batch_size,
            seq_align,
            max_seq_len,
            drop_last,
            &mut batches,
        );
    }
    batches.shuffle(rng);
    batches
}

/// Builds origin-weighted batches using either fixed `--batch-size` (`max_tokens_per_batch == 0`)
/// or dynamic token-budget batching (`max_tokens_per_batch > 0`, Marian/Bergamot style).
#[allow(clippy::too_many_arguments)]
pub fn build_origin_dynamic_bucketed_batches(
    samples: &[ParallelSample],
    stage: u8,
    batch_size: usize,
    max_tokens_per_batch: usize,
    bucket_factor: usize,
    seq_align: usize,
    max_seq_len: usize,
    num_batches: usize,
    rng: &mut StdRng,
) -> Vec<Vec<usize>> {
    if max_tokens_per_batch == 0 {
        return build_origin_bucketed_batches(
            samples,
            stage,
            batch_size,
            bucket_factor,
            num_batches,
            rng,
        );
    }
    const DYNAMIC_MAX_BATCH_SIZE: usize = 512;
    let has_v3_balanced = samples
        .iter()
        .any(|s| s.origin.starts_with("v3-") || s.origin.starts_with("v4-"));
    let has_v2_teacher = !has_v3_balanced
        && samples
            .iter()
            .any(|s| matches!(s.origin.as_str(), "seed-x" | "hunyuan-mt"));

    if has_v3_balanced {
        let mut batches = build_dynamic_bucketed_batches(
            samples,
            stage,
            max_tokens_per_batch,
            DYNAMIC_MAX_BATCH_SIZE,
            bucket_factor,
            seq_align,
            max_seq_len,
            true,
            rng,
        );
        if num_batches > 0 && batches.len() > num_batches {
            batches.truncate(num_batches);
        }
        return batches;
    }

    let mut bucket_a = Vec::new();
    let mut bucket_b = Vec::new();
    let mut bucket_c = Vec::new();
    let weights: (f64, f64, f64) = if has_v2_teacher {
        for (idx, s) in samples.iter().enumerate() {
            match s.origin.as_str() {
                "seed-x" => bucket_a.push(idx),
                "hunyuan-mt" => bucket_b.push(idx),
                _ => bucket_c.push(idx),
            }
        }
        (0.60, 0.15, 0.25)
    } else {
        for (idx, s) in samples.iter().enumerate() {
            match s.origin.as_str() {
                "qwen4" => bucket_a.push(idx),
                "news" => bucket_b.push(idx),
                _ => bucket_c.push(idx),
            }
        }
        if stage >= 2 {
            (0.45, 0.20, 0.35)
        } else {
            (0.25, 0.20, 0.55)
        }
    };

    let active_buckets = usize::from(!bucket_a.is_empty())
        + usize::from(!bucket_b.is_empty())
        + usize::from(!bucket_c.is_empty());
    if active_buckets <= 1 {
        let mut batches = build_dynamic_bucketed_batches(
            samples,
            stage,
            max_tokens_per_batch,
            DYNAMIC_MAX_BATCH_SIZE,
            bucket_factor,
            seq_align,
            max_seq_len,
            true,
            rng,
        );
        if num_batches > 0 && batches.len() > num_batches {
            batches.truncate(num_batches);
        }
        return batches;
    }

    let est_avg_bs = (max_tokens_per_batch / 64).clamp(16, DYNAMIC_MAX_BATCH_SIZE);
    let n_batches = num_batches.max(1);
    let total_rows = n_batches.saturating_mul(est_avg_bs);
    let raw_weights: [(&[usize], f64); 3] = [
        (&bucket_a, weights.0),
        (&bucket_b, weights.1),
        (&bucket_c, weights.2),
    ];
    let avail: Vec<(&[usize], f64)> = raw_weights
        .into_iter()
        .filter(|(pool, _)| !pool.is_empty())
        .collect();
    let w_sum: f64 = avail.iter().map(|(_, w)| *w).sum();

    let mut indices = Vec::with_capacity(total_rows);
    for (bi, &(pool, w)) in avail.iter().enumerate() {
        let count = if bi + 1 == avail.len() {
            total_rows.saturating_sub(indices.len())
        } else {
            ((total_rows as f64) * w / w_sum).round() as usize
        };
        for _ in 0..count {
            let pick = pool[rng.random_range(0..pool.len())];
            indices.push(pick);
        }
    }
    indices.shuffle(rng);

    let mega_size = est_avg_bs.saturating_mul(bucket_factor.max(1)).max(64);
    let mut batches = Vec::with_capacity(n_batches);
    for mega in indices.chunks_mut(mega_size) {
        pack_mega_into_token_batches(
            samples,
            mega,
            stage,
            max_tokens_per_batch,
            DYNAMIC_MAX_BATCH_SIZE,
            seq_align,
            max_seq_len,
            true,
            &mut batches,
        );
    }
    batches.shuffle(rng);
    batches
}

/// Packs a slice of already-tokenized & augmented [`TokenizedExample`]s into Marian/Bergamot-style
/// dynamic token-budget [`TokenizedBatch`]es using **exact** post-augmentation `(src_len, tgt_len)`
/// dimensions.
///
/// Sorting by exact `(align(src_len), align(tgt_len), src_len + tgt_len)` after glossary injection
/// and Unigram/BPE tokenization eliminates the length-estimate mismatch caused by inline
/// `<T>...<G>...</T>` expansion, boosting packing efficiency from ~58% to >85%!
#[allow(clippy::too_many_arguments)]
pub fn pack_tokenized_examples_dynamic(
    mut examples: Vec<TokenizedExample>,
    max_tokens_per_batch: usize,
    max_batch_size: usize,
    seq_align: usize,
    max_seq_len: usize,
    drop_last: bool,
    rng: &mut StdRng,
) -> Result<Vec<TokenizedBatch>, String> {
    if examples.is_empty() {
        return Ok(Vec::new());
    }
    examples.sort_unstable_by_key(|ex| {
        let s = ex.src_ids.len();
        let t = ex.dec_in_ids.len();
        (
            align_len(s, seq_align, max_seq_len),
            align_len(t, seq_align, max_seq_len),
            s + t,
        )
    });

    let budget = max_tokens_per_batch.max(1);
    let cap_bs = max_batch_size.max(1);
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut g_start = 0usize;
    let mut cur_max_s = 0usize;
    let mut cur_max_t = 0usize;

    for (i, ex) in examples.iter().enumerate() {
        let s = ex.src_ids.len();
        let t = ex.dec_in_ids.len();
        let next_max_s = cur_max_s.max(s);
        let next_max_t = cur_max_t.max(t);
        let next_len = (i - g_start) + 1;
        let padded_s = align_len(next_max_s, seq_align, max_seq_len);
        let padded_t = align_len(next_max_t, seq_align, max_seq_len);
        let next_padded = next_len.saturating_mul(padded_s + padded_t);

        if i > g_start && (next_padded > budget || next_len > cap_bs) {
            groups.push((g_start, i));
            g_start = i;
            cur_max_s = s;
            cur_max_t = t;
        } else {
            cur_max_s = next_max_s;
            cur_max_t = next_max_t;
        }
    }
    if g_start < examples.len() {
        let padded_s = align_len(cur_max_s, seq_align, max_seq_len);
        let padded_t = align_len(cur_max_t, seq_align, max_seq_len);
        let tail_tokens = (examples.len() - g_start).saturating_mul(padded_s + padded_t);
        if !drop_last || groups.is_empty() || tail_tokens >= budget / 2 {
            groups.push((g_start, examples.len()));
        }
    }

    groups.shuffle(rng);
    let mut out = Vec::with_capacity(groups.len());
    for (lo, hi) in groups {
        out.push(TokenizedBatch::collate_aligned(
            &examples[lo..hi],
            seq_align,
            max_seq_len,
        )?);
    }
    Ok(out)
}

/// Samples an origin-weighted megabatch of raw corpus indices, applies Stage-2 glossary +
/// optional V4.1 structured placeholder + V5 `<PREV>` sliding-window context augmentation +
/// tokenization, and packs into exact-length dynamic token-budget [`TokenizedBatch`]es
/// (Marian/Bergamot style).
#[allow(clippy::too_many_arguments)]
pub fn build_exact_origin_dynamic_batches(
    samples: &[ParallelSample],
    tokenizer: &GlossaTokenizer,
    direction: Direction,
    stage: u8,
    max_tokens_per_batch: usize,
    bucket_factor: usize,
    seq_align: usize,
    max_seq_len: usize,
    target_batches: usize,
    struct_aug_prob: f32,
    prev_ctx: PrevContextConfig,
    rng: &mut StdRng,
) -> Result<Vec<TokenizedBatch>, String> {
    const DYNAMIC_MAX_BATCH_SIZE: usize = 512;
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    // Reuse `build_origin_dynamic_bucketed_batches` to draw the exact origin-weighted sample pool,
    // flatten the megabatch, tokenize+augment, and re-pack by exact post-tokenization lengths.
    let index_groups = build_origin_dynamic_bucketed_batches(
        samples,
        stage,
        64,
        max_tokens_per_batch,
        bucket_factor,
        seq_align,
        max_seq_len,
        target_batches,
        rng,
    );
    let flat_indices: Vec<usize> = index_groups.into_iter().flatten().collect();
    let est_avg_bs = (max_tokens_per_batch / 64).clamp(16, DYNAMIC_MAX_BATCH_SIZE);
    let mega_size = est_avg_bs.saturating_mul(bucket_factor.max(1)).max(512);

    let n_workers = (std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        / 2)
    .clamp(2, 8);

    let mut all_batches = Vec::with_capacity(target_batches.max(16));
    for mega_idxs in flat_indices.chunks(mega_size) {
        let examples = if mega_idxs.len() >= n_workers * 16 {
            let sub_len = mega_idxs.len().div_ceil(n_workers);
            let sub_chunks: Vec<&[usize]> = mega_idxs.chunks(sub_len).collect();
            let worker_seeds: Vec<u64> =
                (0..sub_chunks.len()).map(|_| rng.random::<u64>()).collect();
            let parts: Vec<Vec<TokenizedExample>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(sub_chunks.len());
                for (&sub, &seed) in sub_chunks.iter().zip(worker_seeds.iter()) {
                    handles.push(scope.spawn(move || {
                        let mut local_rng = StdRng::seed_from_u64(seed);
                        let mut local = Vec::with_capacity(sub.len());
                        for &idx in sub {
                            let prev_text =
                                select_prev_context(samples, idx, prev_ctx, &mut local_rng);
                            local.push(encode_augmented_sample_full(
                                &samples[idx],
                                prev_text,
                                prev_ctx.prev_max_tokens,
                                tokenizer,
                                direction,
                                stage,
                                max_seq_len,
                                struct_aug_prob,
                                prev_ctx.titlecase_aug_prob,
                                &mut local_rng,
                            ));
                        }
                        local
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_default())
                    .collect()
            });
            let mut merged = Vec::with_capacity(mega_idxs.len());
            for mut part in parts {
                merged.append(&mut part);
            }
            merged
        } else {
            let mut local = Vec::with_capacity(mega_idxs.len());
            for &idx in mega_idxs {
                let prev_text = select_prev_context(samples, idx, prev_ctx, rng);
                local.push(encode_augmented_sample_full(
                    &samples[idx],
                    prev_text,
                    prev_ctx.prev_max_tokens,
                    tokenizer,
                    direction,
                    stage,
                    max_seq_len,
                    struct_aug_prob,
                    prev_ctx.titlecase_aug_prob,
                    rng,
                ));
            }
            local
        };
        let mut packed = pack_tokenized_examples_dynamic(
            examples,
            max_tokens_per_batch,
            DYNAMIC_MAX_BATCH_SIZE,
            seq_align,
            max_seq_len,
            true,
            rng,
        )?;
        all_batches.append(&mut packed);
    }
    all_batches.shuffle(rng);
    Ok(all_batches)
}

/// Selects an optional `<PREV>` context string for `samples[idx]`:
/// - With probability `prev_ctx.prev_ctx_prob`: uses `samples[idx].prev_src` when present and
///   non-empty; otherwise with probability `prev_ctx.prev_distractor_prob` picks a random other
///   sample's `src` as a negative distractor (anti-copy dropout).
pub fn select_prev_context<'a>(
    samples: &'a [ParallelSample],
    idx: usize,
    prev_ctx: PrevContextConfig,
    rng: &mut StdRng,
) -> Option<&'a str> {
    if prev_ctx.prev_ctx_prob <= 0.0 || prev_ctx.prev_max_tokens == 0 {
        return None;
    }
    if rng.random::<f32>() >= prev_ctx.prev_ctx_prob {
        return None;
    }
    if let Some(prev) = samples[idx]
        .prev_src
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(prev);
    }
    if prev_ctx.prev_distractor_prob > 0.0
        && samples.len() > 1
        && rng.random::<f32>() < prev_ctx.prev_distractor_prob
    {
        let mut pick = rng.random_range(0..samples.len() - 1);
        if pick >= idx {
            pick += 1;
        }
        let distractor = samples[pick].src.trim();
        if !distractor.is_empty() {
            return Some(distractor);
        }
    }
    None
}

/// Applies Stage-2+ glossary augmentation (with `struct_aug_prob = 0.0`, `titlecase_aug_prob = 0.0`)
/// and encodes the sample.
pub fn encode_augmented_sample(
    sample: &ParallelSample,
    tokenizer: &GlossaTokenizer,
    direction: Direction,
    stage: u8,
    max_seq_len: usize,
    rng: &mut StdRng,
) -> TokenizedExample {
    encode_augmented_sample_full(
        sample,
        None,
        0,
        tokenizer,
        direction,
        stage,
        max_seq_len,
        0.0,
        0.0,
        rng,
    )
}

/// Converts plain ASCII alphabetic words outside `<T>...</T>` tags to Title-Case (uppercasing the
/// first letter while keeping existing uppercase letters such as acronyms intact), skipping
/// structured placeholders (`XCodeN`/`XPathN`/`XUrlN`/`XVerN`) and short English stop words
/// (`a/an/the/of/in/to/for/and/or/on/at/by`).
#[must_use]
pub fn titlecase_english_headline(src: &str) -> String {
    const STOP_WORDS: [&str; 12] = [
        "a", "an", "the", "of", "in", "to", "for", "and", "or", "on", "at", "by",
    ];

    fn is_placeholder(token: &str) -> bool {
        for pref in ["XCode", "XPath", "XUrl", "XVer"] {
            if let Some(rest) = token.strip_prefix(pref)
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                return true;
            }
        }
        false
    }

    fn transform_segment(seg: &str, out: &mut String) {
        let mut idx = 0usize;
        while idx < seg.len() {
            let rest = &seg[idx..];
            if let Some(ch) = rest.chars().next()
                && ch.is_whitespace()
            {
                out.push(ch);
                idx += ch.len_utf8();
                continue;
            }
            let tok_len = rest.find(char::is_whitespace).unwrap_or(rest.len());
            let tok = &rest[..tok_len];
            idx += tok_len;

            // Trim outer non-alphanumeric ASCII punctuation so `(kernel)` or `runs.` transforms cleanly.
            let mut core_start = 0usize;
            for (i, c) in tok.char_indices() {
                if c.is_ascii_alphanumeric() || !c.is_ascii() {
                    core_start = i;
                    break;
                }
                core_start = i + c.len_utf8();
            }
            let mut core_end = core_start;
            for (i, c) in tok[core_start..].char_indices().rev() {
                if c.is_ascii_alphanumeric() || !c.is_ascii() {
                    core_end = core_start + i + c.len_utf8();
                    break;
                }
            }
            let core = &tok[core_start..core_end];
            if !core.is_empty()
                && core.bytes().all(|b| b.is_ascii_alphabetic())
                && !is_placeholder(core)
                && !STOP_WORDS.contains(&core.to_ascii_lowercase().as_str())
            {
                out.push_str(&tok[..core_start]);
                let mut chars = core.chars();
                if let Some(first) = chars.next() {
                    out.push(first.to_ascii_uppercase());
                    out.push_str(chars.as_str());
                }
                out.push_str(&tok[core_end..]);
            } else {
                out.push_str(tok);
            }
        }
    }

    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(open) = rest.find("<T>") {
        transform_segment(&rest[..open], &mut out);
        let after_open = &rest[open..];
        if let Some(close_rel) = after_open.find("</T>") {
            let tag_end = close_rel + "</T>".len();
            out.push_str(&after_open[..tag_end]);
            rest = &after_open[tag_end..];
        } else {
            // Unclosed tag: leave remainder verbatim.
            out.push_str(after_open);
            return out;
        }
    }
    transform_segment(rest, &mut out);
    out
}

/// Full sample encoder supporting Stage-2+ glossary augmentation, V4.1 structured placeholders,
/// V5 Title-Case headline augmentation, and V5 `<PREV> ... <SEP> <CUR> ... <EOS>` sliding-window
/// context prefixing.
#[allow(clippy::too_many_arguments)]
pub fn encode_augmented_sample_full(
    sample: &ParallelSample,
    prev_text: Option<&str>,
    prev_max_tokens: usize,
    tokenizer: &GlossaTokenizer,
    direction: Direction,
    stage: u8,
    max_seq_len: usize,
    struct_aug_prob: f32,
    titlecase_aug_prob: f32,
    rng: &mut StdRng,
) -> TokenizedExample {
    // Strictly disjoint from all evaluation & UI probes (`霜月内核`, `蓝鲸协议`, `星纹矩阵`,
    // `星尘流`, `琥珀印记`, `Ladybird`, `Gemini`, `SAIF`).
    const COUNTERFACTUAL_POOL: [&str; 16] = [
        "佐布拉克斯",
        "琥珀算子",
        "玄铁通道",
        "赤狐引擎",
        "苍穹总线",
        "银曜编排",
        "青鸾缓存",
        "紫微网关",
        "墨玉沙盒",
        "金乌内核",
        "翠微调度",
        "流光索引",
        "灵犀协程",
        "玉衡管线",
        "凌霄探针",
        "寒蝉协议",
    ];
    const EN_COUNTERFACTUAL_POOL: [&str; 12] = [
        "Zorblax",
        "KestrelX",
        "Vexor9",
        "Nymbus",
        "HeliosQ",
        "AetherV",
        "QuarryOS",
        "BrambleJS",
        "TalonDB",
        "CinderNet",
        "Vespera",
        "OrbisPro",
    ];
    const DISTRACTOR_POOL: [&str; 6] = [
        "无关噪声词",
        "干扰条目",
        "香蕉干扰",
        "错误候选",
        "随机占位符",
        "测试杂项",
    ];

    let mut src_text = sample.src.clone();
    let mut tgt_text = sample.tgt.clone();

    if stage >= 2 {
        let mut injected_count = 0usize;
        let mut used_struct_template = false;

        // V4.1 Structured Placeholder & Markdown Augmentation: trains the Copy Gate and decoder
        // grammar directly on the exact `XCodeN`/`XPathN`/`XUrlN`/`XVerN` & `**bold**` protocol
        // emitted by `glossa-core::markdown` at inference time.
        if struct_aug_prob > 0.0 && rng.random::<f32>() < struct_aug_prob {
            let mode_roll: f32 = rng.random();
            if mode_roll < 0.30 {
                let (s_tpl, t_tpl) = synthesize_structured_dev_pair(rng);
                src_text = s_tpl;
                tgt_text = t_tpl;
                used_struct_template = true;
            } else if mode_roll < 0.85 {
                const PREFIXES: [&str; 4] = ["XCode", "XPath", "XUrl", "XVer"];
                let mut replaced_any = false;
                if !sample.verbatim_entities.is_empty() {
                    let matching: Vec<&String> = sample
                        .verbatim_entities
                        .iter()
                        .filter(|ent| tgt_text.contains(ent.as_str()))
                        .collect();
                    if !matching.is_empty() {
                        let ent = matching[rng.random_range(0..matching.len())];
                        let pref = PREFIXES[rng.random_range(0..PREFIXES.len())];
                        let idx = rng.random_range(0..8usize);
                        let sentinel = format!("{pref}{idx}");
                        let anchored = format!("<T>{sentinel}<G>{sentinel}</T>");
                        let next = replace_first_case_insensitive(&src_text, ent, &anchored);
                        if next != src_text {
                            src_text = next;
                            tgt_text = tgt_text.replace(ent.as_str(), &sentinel);
                            injected_count += 1;
                            replaced_any = true;
                        }
                    }
                }
                if !replaced_any && !sample.glossary.is_empty() {
                    let matching: Vec<(&String, &String)> = sample
                        .glossary
                        .iter()
                        .filter(|(_, orig_v)| tgt_text.contains(orig_v.as_str()))
                        .collect();
                    if !matching.is_empty() {
                        let (k, orig_v) = matching[rng.random_range(0..matching.len())];
                        let pref = PREFIXES[rng.random_range(0..PREFIXES.len())];
                        let idx = rng.random_range(0..8usize);
                        let sentinel = format!("{pref}{idx}");
                        let anchored = format!("<T>{sentinel}<G>{sentinel}</T>");
                        let next = replace_first_case_insensitive(&src_text, k, &anchored);
                        if next != src_text {
                            src_text = next;
                            tgt_text = tgt_text.replace(orig_v.as_str(), &sentinel);
                            injected_count += 1;
                            replaced_any = true;
                        }
                    }
                }
                if !replaced_any {
                    let (s_tpl, t_tpl) = synthesize_structured_dev_pair(rng);
                    src_text = s_tpl;
                    tgt_text = t_tpl;
                    used_struct_template = true;
                }
            } else {
                // Markdown bold emphasis preservation (`**term**` -> `**译词**`).
                let matching: Vec<(&String, &String)> = sample
                    .glossary
                    .iter()
                    .filter(|(_, orig_v)| tgt_text.contains(orig_v.as_str()))
                    .collect();
                if !matching.is_empty() {
                    let (k, orig_v) = matching[rng.random_range(0..matching.len())];
                    let bold_src = format!("**<T>{k}<G>{orig_v}</T>**");
                    let next = replace_first_case_insensitive(&src_text, k, &bold_src);
                    if next != src_text {
                        src_text = next;
                        tgt_text = tgt_text.replacen(orig_v.as_str(), &format!("**{orig_v}**"), 1);
                        injected_count += 1;
                    }
                }
            }
        }

        // English verbatim entity copy supervision (`<T>X<G>X</T>`) + counterfactual English brand
        // swap (`<T>X<G>Zorblax</T>`) so Pass-1 proper-noun locking generalizes to any unseen
        // product/model name or acronym.
        if !used_struct_template && !sample.verbatim_entities.is_empty() {
            let eroll: f32 = rng.random();
            if eroll < 0.45 {
                // Verbatim English entity anchoring (1..=2 entities, random starting offset).
                let n_ent = sample.verbatim_entities.len();
                let start = rng.random_range(0..n_ent);
                for offset in 0..n_ent.min(2) {
                    let ent = &sample.verbatim_entities[(start + offset) % n_ent];
                    if tgt_text.contains(ent.as_str()) {
                        let next = inject_first_case_insensitive(&src_text, ent, ent);
                        if next != src_text {
                            src_text = next;
                            injected_count += 1;
                        }
                    }
                }
            } else if eroll < 0.70 {
                // Counterfactual English brand swap (forces Copy Gate on arbitrary ASCII tokens).
                let matching: Vec<&String> = sample
                    .verbatim_entities
                    .iter()
                    .filter(|ent| tgt_text.contains(ent.as_str()))
                    .collect();
                if !matching.is_empty() {
                    let ent = matching[rng.random_range(0..matching.len())];
                    let fake_en =
                        EN_COUNTERFACTUAL_POOL[rng.random_range(0..EN_COUNTERFACTUAL_POOL.len())];
                    let next = inject_first_case_insensitive(&src_text, ent, fake_en);
                    if next != src_text {
                        src_text = next;
                        tgt_text = tgt_text.replace(ent.as_str(), fake_en);
                        injected_count += 1;
                    }
                }
            }
        }

        // Standard Chinese glossary anchoring (up to 4 total anchors per sentence).
        if !used_struct_template && !sample.glossary.is_empty() && injected_count < 4 {
            let roll: f32 = rng.random();
            if roll < 0.40 {
                // 40% correct inline gloss injection (up to remaining anchor budget <= 4).
                for (k, v) in &sample.glossary {
                    if injected_count >= 4 {
                        break;
                    }
                    let next = inject_first_case_insensitive(&src_text, k, v);
                    if next != src_text {
                        src_text = next;
                        injected_count += 1;
                    }
                }
            } else if roll < 0.75 {
                // 35% counterfactual term override on a randomly chosen matching glossary entry
                // (strongly activates Copy Gate across diverse source/target positions).
                let matching: Vec<(&String, &String)> = sample
                    .glossary
                    .iter()
                    .filter(|(_, orig_v)| tgt_text.contains(orig_v.as_str()))
                    .collect();
                if !matching.is_empty() {
                    let (k, orig_v) = matching[rng.random_range(0..matching.len())];
                    let fake_v =
                        COUNTERFACTUAL_POOL[rng.random_range(0..COUNTERFACTUAL_POOL.len())];
                    let next = inject_first_case_insensitive(&src_text, k, fake_v);
                    if next != src_text {
                        src_text = next;
                        tgt_text = tgt_text.replace(orig_v.as_str(), fake_v);
                    }
                }
            } else if roll < 0.80 {
                // 5% noisy distractor gloss on a random glossary entry (target unchanged).
                let pick = rng.random_range(0..sample.glossary.len());
                if let Some((k, _)) = sample.glossary.iter().nth(pick) {
                    let noise = DISTRACTOR_POOL[rng.random_range(0..DISTRACTOR_POOL.len())];
                    src_text = inject_first_case_insensitive(&src_text, k, noise);
                }
            }
        }

        // V5 Title-Case headline augmentation for short En2Zh source clauses (target unchanged).
        if direction == Direction::En2Zh
            && titlecase_aug_prob > 0.0
            && src_text.split_whitespace().count() <= 14
            && rng.random::<f32>() < titlecase_aug_prob
        {
            src_text = titlecase_english_headline(&src_text);
        }
    }

    let dir_tok = match direction {
        Direction::En2Zh => special::TO_ZH,
        Direction::Zh2En => special::TO_EN,
    };

    let mut src_ids = Vec::with_capacity(max_seq_len);
    src_ids.push(dir_tok);
    let mut cur_marker_idx = 1usize;
    if let Some(prev) = prev_text.map(str::trim).filter(|s| !s.is_empty())
        && prev_max_tokens > 0
    {
        // Reserve room for [dir_tok, PREV, ...prev_tail, SEP, CUR, >=1 cur tok, EOS].
        let prev_cap = prev_max_tokens.min(max_seq_len.saturating_sub(6));
        if prev_cap > 0 {
            let prev_toks = tokenizer.encode(prev);
            let prev_tail = if prev_toks.len() > prev_cap {
                &prev_toks[prev_toks.len() - prev_cap..]
            } else {
                &prev_toks[..]
            };
            if !prev_tail.is_empty() {
                src_ids.push(special::PREV);
                src_ids.extend_from_slice(prev_tail);
                src_ids.push(special::SEP);
                cur_marker_idx = src_ids.len();
            }
        }
    }
    src_ids.push(special::CUR);
    let body = tokenizer.encode(&src_text);
    let take_src = body
        .len()
        .min(max_seq_len.saturating_sub(src_ids.len() + 1));
    src_ids.extend_from_slice(&body[..take_src]);
    src_ids.push(special::EOS);

    let mut gloss_mask: Vec<f32> = GlossaTokenizer::gloss_span_mask(&src_ids)
        .into_iter()
        .map(|b| if b { 1.0 } else { 0.0 })
        .collect();
    // Never mark `<PREV> ... <SEP>` context tokens as copy-gate gloss spans.
    for m in gloss_mask.iter_mut().take(cur_marker_idx + 1) {
        *m = 0.0;
    }

    let raw_tgt = tokenizer.encode(&tgt_text);
    let take_tgt = raw_tgt.len().min(max_seq_len.saturating_sub(2)).max(1);
    let mut dec_in_ids = Vec::with_capacity(take_tgt + 1);
    let mut tgt_ids = Vec::with_capacity(take_tgt + 1);
    dec_in_ids.push(special::BOS);
    for &id in raw_tgt.iter().take(take_tgt) {
        dec_in_ids.push(id);
        tgt_ids.push(id);
    }
    tgt_ids.push(special::EOS);

    TokenizedExample {
        src_ids,
        dec_in_ids,
        tgt_ids,
        gloss_mask,
    }
}

/// Tokenizes and collates a batch of sample indices into a [`TokenizedBatch`].
#[allow(clippy::too_many_arguments)]
pub fn collate_sample_indices(
    samples: &[ParallelSample],
    indices: &[usize],
    tokenizer: &GlossaTokenizer,
    direction: Direction,
    stage: u8,
    max_seq_len: usize,
    seq_align: usize,
    rng: &mut StdRng,
) -> Result<TokenizedBatch, String> {
    collate_sample_indices_with_struct(
        samples,
        indices,
        tokenizer,
        direction,
        stage,
        max_seq_len,
        seq_align,
        0.0,
        rng,
    )
}

/// Tokenizes and collates a batch of sample indices with optional V4.1 structured placeholder aug.
#[allow(clippy::too_many_arguments)]
pub fn collate_sample_indices_with_struct(
    samples: &[ParallelSample],
    indices: &[usize],
    tokenizer: &GlossaTokenizer,
    direction: Direction,
    stage: u8,
    max_seq_len: usize,
    seq_align: usize,
    struct_aug_prob: f32,
    rng: &mut StdRng,
) -> Result<TokenizedBatch, String> {
    collate_sample_indices_with_options(
        samples,
        indices,
        tokenizer,
        direction,
        stage,
        max_seq_len,
        seq_align,
        struct_aug_prob,
        PrevContextConfig::default(),
        rng,
    )
}

/// Tokenizes and collates a batch of sample indices with optional V4.1 structured placeholder and
/// V5 `<PREV>` sliding-window context augmentation.
#[allow(clippy::too_many_arguments)]
pub fn collate_sample_indices_with_options(
    samples: &[ParallelSample],
    indices: &[usize],
    tokenizer: &GlossaTokenizer,
    direction: Direction,
    stage: u8,
    max_seq_len: usize,
    seq_align: usize,
    struct_aug_prob: f32,
    prev_ctx: PrevContextConfig,
    rng: &mut StdRng,
) -> Result<TokenizedBatch, String> {
    let mut examples = Vec::with_capacity(indices.len());
    for &idx in indices {
        let prev_text = select_prev_context(samples, idx, prev_ctx, rng);
        examples.push(encode_augmented_sample_full(
            &samples[idx],
            prev_text,
            prev_ctx.prev_max_tokens,
            tokenizer,
            direction,
            stage,
            max_seq_len,
            struct_aug_prob,
            prev_ctx.titlecase_aug_prob,
            rng,
        ));
    }
    // `TokenizedBatch::collate_aligned` stably partitions gloss-bearing examples first so bare
    // sequences always form a maximal contiguous suffix for `FusedAppleCceFn`.
    TokenizedBatch::collate_aligned(&examples, seq_align, max_seq_len)
}

/// Injects all aligned glossary entries into `sample.src` with probability `prob` (used when
/// mining on-policy CPO preference pairs).
pub fn inject_glosses_prob(sample: &ParallelSample, prob: f32, rng: &mut StdRng) -> String {
    let mut src_text = sample.src.clone();
    if !sample.glossary.is_empty() && rng.random::<f32>() < prob {
        for (k, v) in &sample.glossary {
            src_text = inject_first_case_insensitive(&src_text, k, v);
        }
    }
    src_text
}

/// Encodes one [`CpoPair`] into paired `(winner, loser)` [`TokenizedExample`]s sharing the exact
/// same anchored source sequence and gloss span mask.
pub fn encode_cpo_pair(
    pair: &CpoPair,
    tokenizer: &GlossaTokenizer,
    direction: Direction,
    max_seq_len: usize,
) -> (TokenizedExample, TokenizedExample) {
    let dir_tok = match direction {
        Direction::En2Zh => special::TO_ZH,
        Direction::Zh2En => special::TO_EN,
    };
    let mut src_ids = Vec::with_capacity(max_seq_len);
    src_ids.push(dir_tok);
    src_ids.push(special::CUR);
    let body = tokenizer.encode(&pair.src_anchored);
    let take_src = body.len().min(max_seq_len.saturating_sub(3));
    src_ids.extend_from_slice(&body[..take_src]);
    src_ids.push(special::EOS);

    let gloss_mask: Vec<f32> = GlossaTokenizer::gloss_span_mask(&src_ids)
        .into_iter()
        .map(|b| if b { 1.0 } else { 0.0 })
        .collect();

    let encode_target = |text: &str| -> (Vec<u16>, Vec<u16>) {
        let raw = tokenizer.encode(text);
        let take = raw.len().min(max_seq_len.saturating_sub(2)).max(1);
        let mut dec_in = Vec::with_capacity(take + 1);
        let mut tgt = Vec::with_capacity(take + 1);
        dec_in.push(special::BOS);
        if raw.is_empty() {
            dec_in.push(special::EOS);
            tgt.push(special::EOS);
            tgt.push(special::EOS);
            return (dec_in, tgt);
        }
        for &id in raw.iter().take(take) {
            dec_in.push(id);
            tgt.push(id);
        }
        tgt.push(special::EOS);
        (dec_in, tgt)
    };

    let (w_dec, w_tgt) = encode_target(&pair.y_w);
    let (l_dec, l_tgt) = encode_target(&pair.y_l);
    let w_ex = TokenizedExample {
        src_ids: src_ids.clone(),
        dec_in_ids: w_dec,
        tgt_ids: w_tgt,
        gloss_mask: gloss_mask.clone(),
    };
    let l_ex = TokenizedExample {
        src_ids,
        dec_in_ids: l_dec,
        tgt_ids: l_tgt,
        gloss_mask,
    };
    (w_ex, l_ex)
}

/// Collates a slice of [`CpoPair`]s into aligned `(winner_batch, loser_batch)` tensors.
pub fn collate_cpo_pairs(
    pairs: &[CpoPair],
    tokenizer: &GlossaTokenizer,
    direction: Direction,
    max_seq_len: usize,
    seq_align: usize,
) -> Result<(TokenizedBatch, TokenizedBatch), String> {
    let mut winners = Vec::with_capacity(pairs.len());
    let mut losers = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let (w, l) = encode_cpo_pair(pair, tokenizer, direction, max_seq_len);
        winners.push(w);
        losers.push(l);
    }
    let wb = TokenizedBatch::collate_aligned(&winners, seq_align, max_seq_len)?;
    let lb = TokenizedBatch::collate_aligned(&losers, seq_align, max_seq_len)?;
    Ok((wb, lb))
}

/// Sentence-level chrF (`n = 1..=6`, `beta = 2.0`, 0..=100 scale) used to filter mined CPO pairs
/// where the Stage-2 student still has room to improve.
pub fn chrf_sentence(hyp: &str, ref_text: &str) -> f32 {
    let h_chars: Vec<char> = hyp.chars().filter(|c| !c.is_whitespace()).collect();
    let r_chars: Vec<char> = ref_text.chars().filter(|c| !c.is_whitespace()).collect();
    if h_chars.is_empty() || r_chars.is_empty() {
        return 0.0;
    }
    let mut prec_sum = 0.0f64;
    let mut rec_sum = 0.0f64;
    let mut used = 0usize;
    for n in 1..=6usize {
        if h_chars.len() < n || r_chars.len() < n {
            continue;
        }
        let mut h_cnt: BTreeMap<&[char], usize> = BTreeMap::new();
        for w in h_chars.windows(n) {
            *h_cnt.entry(w).or_insert(0) += 1;
        }
        let mut r_cnt: BTreeMap<&[char], usize> = BTreeMap::new();
        for w in r_chars.windows(n) {
            *r_cnt.entry(w).or_insert(0) += 1;
        }
        let mut matched = 0usize;
        for (ng, &hc) in &h_cnt {
            if let Some(&rc) = r_cnt.get(ng) {
                matched += hc.min(rc);
            }
        }
        let h_tot = h_chars.len() + 1 - n;
        let r_tot = r_chars.len() + 1 - n;
        prec_sum += matched as f64 / h_tot as f64;
        rec_sum += matched as f64 / r_tot as f64;
        used += 1;
    }
    if used == 0 {
        return 0.0;
    }
    let p = prec_sum / used as f64;
    let r = rec_sum / used as f64;
    if p + r <= 0.0 {
        return 0.0;
    }
    let beta2 = 4.0f64;
    (100.0 * (1.0 + beta2) * p * r / (beta2 * p + r)) as f32
}

pub(crate) fn normalize_src(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        for ch in word.chars() {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

fn replace_first_case_insensitive(text: &str, needle: &str, replacement: &str) -> String {
    let lower_text = text.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    if let Some(idx) = lower_text.find(&lower_needle) {
        let end = idx + lower_needle.len();
        if text.is_char_boundary(idx) && text.is_char_boundary(end) {
            let mut out = String::with_capacity(text.len() + replacement.len());
            out.push_str(&text[..idx]);
            out.push_str(replacement);
            out.push_str(&text[end..]);
            return out;
        }
    }
    text.to_string()
}

fn synthesize_structured_dev_pair(rng: &mut StdRng) -> (String, String) {
    let c0 = format!("XCode{}", rng.random_range(0..8usize));
    let c1 = format!("XCode{}", rng.random_range(0..8usize));
    let p0 = format!("XPath{}", rng.random_range(0..8usize));
    let p1 = format!("XPath{}", rng.random_range(0..8usize));
    let p2 = format!("XPath{}", rng.random_range(0..8usize));
    let u0 = format!("XUrl{}", rng.random_range(0..8usize));
    let v0 = format!("XVer{}", rng.random_range(0..8usize));
    let a = |s: &str| format!("<T>{s}<G>{s}</T>");

    match rng.random_range(0..14usize) {
        0 => (
            format!(
                "You write {} in {} to disable local telemetry.",
                a(&c0),
                a(&p0)
            ),
            format!("你在 {p0} 中写入 {c0} 以禁用本地遥测。"),
        ),
        1 => (
            format!(
                "Set {} in {} before opening the desktop app.",
                a(&c0),
                a(&p0)
            ),
            format!("在打开桌面应用之前，在 {p0} 中设置 {c0}。"),
        ),
        2 => (
            format!(
                "Run {} to inspect uncommitted changes in {}.",
                a(&c0),
                a(&p0)
            ),
            format!("运行 {c0} 以检查 {p0} 中未提交的更改。"),
        ),
        3 => (
            format!(
                "The client uploads plaintext workspace diffs to POST {}.",
                a(&u0)
            ),
            format!("客户端将明文工作区差异上传至 POST {u0}。"),
        ),
        4 => (
            format!("For details, visit {} or install {}.", a(&u0), a(&c0)),
            format!("详情请访问 {u0}，或安装 {c0}。"),
        ),
        5 => (
            format!(
                "Starting with version {}, you can run {} directly.",
                a(&v0),
                a(&c0)
            ),
            format!("从 {v0} 版本开始，你可以直接运行 {c0}。"),
        ),
        6 => (
            format!(
                "The terminal lists three files in {} ({}, {}, and {}).",
                a(&c0),
                a(&p0),
                a(&p1),
                a(&p2)
            ),
            format!("终端在 {c0} 中列出了三个文件（{p0}、{p1} 和 {p2}）。"),
        ),
        7 => (
            format!(
                "The desktop app ({}) sends an event named {} on every turn.",
                a(&v0),
                a(&c0)
            ),
            format!("该桌面应用（{v0}）会在每轮发送一个名为 {c0} 的事件。"),
        ),
        8 => (
            format!(
                "Any local files outside {} are packaged and sent to {}.",
                a(&p0),
                a(&u0)
            ),
            format!("{p0} 之外的任何本地文件都会被打包并发送至 {u0}。"),
        ),
        9 => (
            format!(
                "The proxy intercepts {} traffic sent to {} and returns HTTP 200.",
                a(&c0),
                a(&u0)
            ),
            format!("代理拦截发送至 {u0} 的 {c0} 流量，并返回 HTTP 200。"),
        ),
        10 => (
            format!(
                "Check {} and update {} to version {}.",
                a(&p0),
                a(&c0),
                a(&v0)
            ),
            format!("检查 {p0} 并将 {c0} 更新至 {v0} 版本。"),
        ),
        11 => (
            format!(
                "We used {} and {} to convert global styles into inline rules.",
                a(&c0),
                a(&c1)
            ),
            format!("我们使用 {c0} 和 {c1} 将全局样式转换为内嵌规则。"),
        ),
        12 => (
            format!(
                "You can download the release from {} and verify {}.",
                a(&u0),
                a(&p0)
            ),
            format!("你可以从 {u0} 下载发布版本并校验 {p0}。"),
        ),
        _ => (
            format!(
                "Refer to {} for **documentation** and run {} to test locally.",
                a(&u0),
                a(&c0)
            ),
            format!("请参阅 {u0} 查看**文档**，并运行 {c0} 进行本地测试。"),
        ),
    }
}

fn inject_first_case_insensitive(text: &str, needle: &str, gloss: &str) -> String {
    let lower_text = text.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    if let Some(idx) = lower_text.find(&lower_needle) {
        let end = idx + lower_needle.len();
        if text.is_char_boundary(idx) && text.is_char_boundary(end) {
            let matched = &text[idx..end];
            let mut out = String::with_capacity(text.len() + gloss.len() + 12);
            out.push_str(&text[..idx]);
            out.push_str("<T>");
            out.push_str(matched);
            out.push_str("<G>");
            out.push_str(gloss);
            out.push_str("</T>");
            out.push_str(&text[end..]);
            return out;
        }
    }
    text.to_string()
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    #[test]
    fn length_bucketed_batching_groups_similar_lengths() {
        let mut samples = Vec::new();
        for i in 0..64 {
            let reps = (i % 16) + 1;
            samples.push(ParallelSample {
                src: "word ".repeat(reps),
                tgt: "词".repeat(reps),
                split: "train".into(),
                domain: "general".into(),
                origin: String::new(),
                glossary: BTreeMap::new(),
                verbatim_entities: Vec::new(),
                prev_src: None,
            });
        }
        let mut rng = StdRng::seed_from_u64(42);
        let batches = build_bucketed_batches(&samples, 8, 8, true, &mut rng);
        assert_eq!(batches.len(), 8);
        for batch in &batches {
            assert_eq!(batch.len(), 8);
            let lens: Vec<usize> = batch
                .iter()
                .map(|&i| samples[i].src.len() + samples[i].tgt.len())
                .collect();
            let span = lens.iter().max().expect("max") - lens.iter().min().expect("min");
            assert!(span <= 16, "bucketed batch length span too wide: {span}");
        }
    }

    #[test]
    fn stage2_augmentation_exercises_all_four_regimes() {
        let mut gloss = BTreeMap::new();
        gloss.insert("kernel".into(), "内核".into());
        let sample = ParallelSample {
            src: "The kernel schedules tasks.".into(),
            tgt: "内核调度任务。".into(),
            split: "train".into(),
            domain: "systems".into(),
            origin: "qwen4".into(),
            glossary: gloss,
            verbatim_entities: Vec::new(),
            prev_src: None,
        };
        let tok = GlossaTokenizer::minimal(512);
        let mut rng = StdRng::seed_from_u64(99);
        let mut has_gloss = 0usize;
        let mut bare = 0usize;
        let mut counterfactual = 0usize;
        for _ in 0..200 {
            let ex = encode_augmented_sample(&sample, &tok, Direction::En2Zh, 2, 128, &mut rng);
            let any_g = ex.gloss_mask.iter().any(|&m| m > 0.5);
            if any_g {
                has_gloss += 1;
                let decoded_tgt = tok.decode(&ex.tgt_ids);
                if !decoded_tgt.contains("内核") {
                    counterfactual += 1;
                }
            } else {
                bare += 1;
            }
        }
        assert!(has_gloss > 120, "expected ~80% glossed, got {has_gloss}");
        assert!(bare > 20, "expected ~20% bare, got {bare}");
        assert!(
            counterfactual > 15,
            "expected ~20% counterfactual, got {counterfactual}"
        );
    }

    #[test]
    fn batch_collation_masks_pad_positions() -> Result<(), String> {
        let tok = GlossaTokenizer::minimal(512);
        let e1 = TokenizedExample {
            src_ids: tok.encode("<2zh> <CUR> Hi <EOS>"),
            dec_in_ids: vec![special::BOS, 90, 91],
            tgt_ids: vec![90, 91, special::EOS],
            gloss_mask: vec![0.0; 7],
        };
        let e2 = TokenizedExample {
            src_ids: tok.encode("<2zh> <CUR> Hello world <EOS>"),
            dec_in_ids: vec![special::BOS, 90, 91, 92, 93],
            tgt_ids: vec![90, 91, 92, 93, special::EOS],
            gloss_mask: vec![0.0; 16],
        };
        let batch = TokenizedBatch::collate(&[e1, e2])?;
        assert_eq!(batch.batch_size, 2);
        assert!(batch.src_has_pad);
        assert_eq!(batch.valid_tgt_tokens, 8);
        let w_sum: f32 = batch.tok_weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-5, "weights sum={w_sum}");
        // Padded positions of sample 0 (indices 3 and 4) must have 0 weight.
        assert_eq!(batch.tok_weights[3], 0.0);
        assert_eq!(batch.tok_weights[4], 0.0);
        Ok(())
    }

    #[test]
    fn collate_aligned_rounds_to_multiple_of_32_and_preserves_weights() -> Result<(), String> {
        let e1 = TokenizedExample {
            src_ids: vec![4, 8, 90, 91, 2],
            dec_in_ids: vec![special::BOS, 90, 91],
            tgt_ids: vec![90, 91, special::EOS],
            gloss_mask: vec![0.0; 5],
        };
        let batch = TokenizedBatch::collate_aligned(&[e1], 32, 160)?;
        assert_eq!(batch.src_len, 32);
        assert_eq!(batch.tgt_len, 32);
        assert!(batch.src_has_pad);
        assert_eq!(batch.valid_src_tokens, 5);
        assert_eq!(batch.valid_tgt_tokens, 3);
        let w_sum: f32 = batch.tok_weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-5);
        assert_eq!(batch.tok_weights[3], 0.0);
        assert_eq!(batch.src_attn_bias[4], 0.0);
        assert!(batch.src_attn_bias[5] < -1e8);
        Ok(())
    }

    #[test]
    fn origin_weighted_batches_follow_stage1_and_stage2_ratios() {
        let mut samples = Vec::new();
        for i in 0..300 {
            let origin = if i < 50 {
                "qwen4"
            } else if i < 100 {
                "news"
            } else {
                "opus100"
            };
            samples.push(ParallelSample {
                src: format!("Sample sentence number {i}."),
                tgt: format!("示例句子编号{i}。"),
                split: "train".into(),
                domain: "general".into(),
                origin: origin.into(),
                glossary: BTreeMap::new(),
                verbatim_entities: Vec::new(),
                prev_src: None,
            });
        }
        let mut rng = StdRng::seed_from_u64(123);
        let s1_batches = build_origin_bucketed_batches(&samples, 1, 20, 4, 50, &mut rng);
        let s2_batches = build_origin_bucketed_batches(&samples, 2, 20, 4, 50, &mut rng);

        let ratio_qwen4 = |batches: &[Vec<usize>]| -> f64 {
            let mut tot = 0usize;
            let mut q = 0usize;
            for b in batches {
                for &idx in b {
                    tot += 1;
                    if samples[idx].origin == "qwen4" {
                        q += 1;
                    }
                }
            }
            q as f64 / tot.max(1) as f64
        };
        let r1 = ratio_qwen4(&s1_batches);
        let r2 = ratio_qwen4(&s2_batches);
        assert!((r1 - 0.25).abs() < 0.05, "stage-1 qwen4 ratio={r1:.3}");
        assert!((r2 - 0.45).abs() < 0.05, "stage-2 qwen4 ratio={r2:.3}");
    }

    #[test]
    fn chrf_sentence_scores_exact_and_partial_matches() {
        let exact = chrf_sentence("内核调度任务。", "内核调度任务。");
        let partial = chrf_sentence("内核任务。", "内核调度任务。");
        let empty = chrf_sentence("", "内核调度任务。");
        assert!((exact - 100.0).abs() < 1e-3, "exact={exact}");
        assert!(partial > 20.0 && partial < 85.0, "partial={partial}");
        assert_eq!(empty, 0.0);
    }

    #[test]
    fn v2_verbatim_english_entity_copy_and_counterfactual_regimes() {
        let sample = ParallelSample {
            src: "Google deployed Gemini 4 under SAIF.".into(),
            tgt: "谷歌在 SAIF 下部署了 Gemini 4。".into(),
            split: "train".into(),
            domain: "tech".into(),
            origin: "seed-x".into(),
            glossary: BTreeMap::new(),
            verbatim_entities: vec!["Gemini".into(), "SAIF".into()],
            prev_src: None,
        };
        let tok = GlossaTokenizer::minimal(512);
        let mut rng = StdRng::seed_from_u64(314);
        let mut verbatim_hits = 0usize;
        let mut en_cf_hits = 0usize;
        for _ in 0..200 {
            let ex = encode_augmented_sample(&sample, &tok, Direction::En2Zh, 2, 128, &mut rng);
            let dec_src = tok.decode(&ex.src_ids);
            let dec_tgt = tok.decode(&ex.tgt_ids);
            if dec_src.contains("<T>Gemini<G>Gemini</T>") {
                verbatim_hits += 1;
            }
            if ex.gloss_mask.iter().any(|&m| m > 0.5)
                && (!dec_tgt.contains("Gemini") || !dec_tgt.contains("SAIF"))
            {
                en_cf_hits += 1;
            }
        }
        assert!(
            verbatim_hits > 40,
            "expected ~40% verbatim English copy, got {verbatim_hits}"
        );
        assert!(
            en_cf_hits > 15,
            "expected ~20% counterfactual English brand swap, got {en_cf_hits}"
        );
    }

    #[test]
    fn collate_aligned_stably_partitions_gloss_before_bare() -> Result<(), String> {
        let bare0 = TokenizedExample {
            src_ids: vec![4, 8, 10, 11, 2],
            dec_in_ids: vec![special::BOS, 20, 21],
            tgt_ids: vec![20, 21, special::EOS],
            gloss_mask: vec![0.0; 5],
        };
        let gloss0 = TokenizedExample {
            src_ids: vec![4, 8, 30, 31, 32, 2],
            dec_in_ids: vec![special::BOS, 31, 32],
            tgt_ids: vec![31, 32, special::EOS],
            gloss_mask: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        };
        let bare1 = TokenizedExample {
            src_ids: vec![4, 8, 40, 2],
            dec_in_ids: vec![special::BOS, 41],
            tgt_ids: vec![41, special::EOS],
            gloss_mask: vec![0.0; 4],
        };
        let gloss1 = TokenizedExample {
            src_ids: vec![4, 8, 50, 51, 2],
            dec_in_ids: vec![special::BOS, 50, 51, 52],
            tgt_ids: vec![50, 51, 52, special::EOS],
            gloss_mask: vec![0.0, 0.0, 1.0, 1.0, 0.0],
        };
        let bare2 = TokenizedExample {
            src_ids: vec![4, 8, 60, 61, 62, 63, 2],
            dec_in_ids: vec![special::BOS, 60],
            tgt_ids: vec![60, special::EOS],
            gloss_mask: vec![0.0; 7],
        };

        let batch = TokenizedBatch::collate_aligned(&[bare0, gloss0, bare1, gloss1, bare2], 8, 64)?;
        assert_eq!(batch.batch_size, 5);
        assert_eq!(batch.bare_suffix_start, 2);
        assert_eq!(batch.has_gloss, vec![1.0, 1.0, 0.0, 0.0, 0.0]);
        assert!(batch.batch_has_gloss);
        assert!(batch.tgt_is_prefix_padded);
        // Relative order preserved: gloss0 -> bi=0, gloss1 -> bi=1, bare0..2 -> bi=2..4.
        let s = batch.src_len;
        assert_eq!(batch.src_ids[2], 30);
        assert_eq!(batch.src_ids[s + 2], 50);
        assert_eq!(batch.src_ids[2 * s + 2], 10);
        assert_eq!(batch.src_ids[3 * s + 2], 40);
        assert_eq!(batch.src_ids[4 * s + 2], 60);
        assert_eq!(batch.valid_src_lens, vec![6, 5, 5, 4, 7]);
        assert_eq!(batch.valid_tgt_lens, vec![3, 4, 3, 2, 2]);
        assert_eq!(batch.seq_gloss_offsets, vec![0, 1, 3, 3, 3, 3]);
        assert_eq!(batch.seq_gloss_entries, vec![(3, 31), (2, 50), (3, 51)]);
        Ok(())
    }

    #[test]
    fn dynamic_token_budget_batching_scales_batch_size_and_respects_budget() {
        let mut samples = Vec::new();
        for i in 0..320 {
            let short = i < 200;
            let reps = if short { 2 } else { 22 };
            samples.push(ParallelSample {
                src: "word ".repeat(reps),
                tgt: "测试".repeat(reps),
                split: "train".into(),
                domain: "general".into(),
                origin: "v3-web".into(),
                glossary: BTreeMap::new(),
                verbatim_entities: Vec::new(),
                prev_src: None,
            });
        }
        let mut rng = StdRng::seed_from_u64(77);
        let max_toks = 2048;
        let batches =
            build_dynamic_bucketed_batches(&samples, 2, max_toks, 256, 16, 16, 256, true, &mut rng);
        assert!(!batches.is_empty());
        let min_bs = batches.iter().map(Vec::len).min().expect("min bs");
        let max_bs = batches.iter().map(Vec::len).max().expect("max bs");
        assert!(
            max_bs >= min_bs * 2,
            "expected dynamic batch size to pack short clauses much larger than long ones (min={min_bs}, max={max_bs})"
        );
        for batch in &batches {
            let max_s = batch
                .iter()
                .map(|&i| estimate_sample_tokens(&samples[i], 2, 256).0)
                .max()
                .unwrap_or(1);
            let max_t = batch
                .iter()
                .map(|&i| estimate_sample_tokens(&samples[i], 2, 256).1)
                .max()
                .unwrap_or(1);
            let est_padded = batch.len() * (align_len(max_s, 16, 256) + align_len(max_t, 16, 256));
            assert!(
                est_padded <= max_toks,
                "dynamic batch exceeded budget: {est_padded} > {max_toks} (B={})",
                batch.len()
            );
        }

        // Backward compatibility: max_tokens_per_batch == 0 uses fixed batch_size.
        let mut rng2 = StdRng::seed_from_u64(77);
        let fixed =
            build_origin_dynamic_bucketed_batches(&samples, 2, 32, 0, 8, 16, 256, 10, &mut rng2);
        assert!(!fixed.is_empty());
        assert!(fixed.iter().all(|b| b.len() == 32));

        // Exact post-tokenization dynamic packing must achieve high packing efficiency and
        // strictly enforce `B * (S + T) <= max_tokens` on actual collated tensors.
        let tok = GlossaTokenizer::minimal(512);
        let mut rng3 = StdRng::seed_from_u64(91);
        let exact_batches = build_exact_origin_dynamic_batches(
            &samples,
            &tok,
            Direction::En2Zh,
            2,
            2048,
            16,
            16,
            256,
            8,
            0.0,
            PrevContextConfig::default(),
            &mut rng3,
        )
        .expect("exact dynamic batches");
        assert!(!exact_batches.is_empty());
        let mut valid_sum = 0usize;
        let mut padded_sum = 0usize;
        for b in &exact_batches {
            let padded = b.batch_size * (b.src_len + b.tgt_len);
            assert!(
                padded <= 2048,
                "exact dynamic batch exceeded budget: {padded} > 2048 (B={}, S={}, T={})",
                b.batch_size,
                b.src_len,
                b.tgt_len
            );
            valid_sum += b.valid_src_tokens + b.valid_tgt_tokens;
            padded_sum += padded;
        }
        let eff = 100.0 * (valid_sum as f64) / (padded_sum.max(1) as f64);
        assert!(
            eff > 70.0,
            "expected high exact dynamic packing efficiency, got {eff:.1}%"
        );
    }

    #[test]
    fn gloss_loss_weight_boosts_matching_targets_and_renormalizes() -> Result<(), String> {
        let gloss_ex = TokenizedExample {
            src_ids: vec![4, 8, 30, 31, 32, 2],
            dec_in_ids: vec![special::BOS, 31, 99],
            tgt_ids: vec![31, 99, special::EOS],
            gloss_mask: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        };
        let bare_ex = TokenizedExample {
            src_ids: vec![4, 8, 10, 11, 2],
            dec_in_ids: vec![special::BOS, 31, 21],
            tgt_ids: vec![31, 21, special::EOS],
            gloss_mask: vec![0.0; 5],
        };
        let mut batch = TokenizedBatch::collate(&[bare_ex, gloss_ex])?;
        assert_eq!(batch.bare_suffix_start, 1);
        batch.apply_gloss_loss_weight(3.0);

        // Total batch weight must remain 1.0.
        let sum: f32 = batch.tok_weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");

        // Sequence 0 (gloss_ex): tgt_ids[0] == 31 matches gloss token 31 -> 3.0x weight;
        // tgt_ids[1] == 99 and EOS -> 1.0x weight.
        let t = batch.tgt_len;
        let w_gloss_hit = batch.tok_weights[0];
        let w_non_gloss = batch.tok_weights[1];
        assert!(
            ((w_gloss_hit / w_non_gloss) - 3.0).abs() < 1e-5,
            "expected 3.0x ratio, got {:.4}",
            w_gloss_hit / w_non_gloss
        );
        // Sequence 1 (bare_ex): even though tgt_ids[0] == 31, it has no gloss span -> 1.0x weight!
        let w_bare_same_id = batch.tok_weights[t];
        assert!(
            (w_bare_same_id - w_non_gloss).abs() < 1e-6,
            "bare sequence must not be boosted: {w_bare_same_id} vs {w_non_gloss}"
        );
        Ok(())
    }

    #[test]
    fn structured_placeholder_augmentation_preserves_sentinels_and_gloss_mask() {
        let mut gloss = BTreeMap::new();
        gloss.insert("compiler".into(), "编译器".into());
        let sample = ParallelSample {
            src: "The Rust compiler optimizes memory safety.".into(),
            tgt: "Rust 编译器优化内存安全。".into(),
            split: "train".into(),
            domain: "tech".into(),
            origin: "v4-teacher-hunyuan".into(),
            glossary: gloss,
            verbatim_entities: vec!["Rust".into()],
            prev_src: None,
        };
        let tok = GlossaTokenizer::minimal(512);
        let mut rng = StdRng::seed_from_u64(404);
        let mut sentinel_hits = 0usize;
        let mut bold_hits = 0usize;
        for _ in 0..200 {
            let ex = encode_augmented_sample_full(
                &sample,
                None,
                0,
                &tok,
                Direction::En2Zh,
                2,
                160,
                1.0,
                0.0,
                &mut rng,
            );
            let src_dec = tok.decode(&ex.src_ids);
            let tgt_dec = tok.decode(&ex.tgt_ids);
            if src_dec.contains("XCode")
                || src_dec.contains("XPath")
                || src_dec.contains("XUrl")
                || src_dec.contains("XVer")
            {
                assert!(
                    ex.gloss_mask.iter().any(|&m| m > 0.5),
                    "structured sentinel must activate gloss_mask: {src_dec}"
                );
                assert!(
                    tgt_dec.contains("XCode")
                        || tgt_dec.contains("XPath")
                        || tgt_dec.contains("XUrl")
                        || tgt_dec.contains("XVer"),
                    "target must preserve exact structured sentinel: {tgt_dec}"
                );
                sentinel_hits += 1;
            }
            if src_dec.contains("**") && tgt_dec.contains("**") {
                bold_hits += 1;
            }
        }
        assert!(
            sentinel_hits > 140,
            "expected >=70% sentinel hits, got {sentinel_hits}"
        );
        assert!(
            bold_hits > 10,
            "expected bold emphasis hits, got {bold_hits}"
        );
    }

    #[test]
    fn prev_context_jsonl_backward_compat_and_encoding_regimes() {
        // 1. Backward compatibility: legacy JSONL without `prev_src` and V5 JSONL with `prev_src`.
        let legacy: ParallelSample =
            serde_json::from_str(r#"{"src":"Hello world.","tgt":"你好世界。"}"#)
                .expect("legacy jsonl");
        assert!(legacy.prev_src.is_none());
        let with_prev: ParallelSample = serde_json::from_str(
            r#"{"src":"It scales well.","tgt":"它扩展性很好。","prev_src":"The scheduler uses work stealing."}"#,
        )
        .expect("v5 jsonl");
        assert_eq!(
            with_prev.prev_src.as_deref(),
            Some("The scheduler uses work stealing.")
        );

        let tok = GlossaTokenizer::minimal(512);
        let samples = vec![
            with_prev.clone(),
            ParallelSample {
                src: "Memory safety prevents data races.".into(),
                tgt: "内存安全防止数据竞争。".into(),
                split: "train".into(),
                domain: "systems".into(),
                origin: "v4-teacher".into(),
                glossary: BTreeMap::new(),
                verbatim_entities: Vec::new(),
                prev_src: None,
            },
            ParallelSample {
                src: "Another unrelated paragraph about weather forecasting.".into(),
                tgt: "另一段关于天气预报的无关段落。".into(),
                split: "train".into(),
                domain: "news".into(),
                origin: "v4-teacher".into(),
                glossary: BTreeMap::new(),
                verbatim_entities: Vec::new(),
                prev_src: None,
            },
        ];

        // 2. Paired `prev_src` + tail truncation to `prev_max_tokens`.
        let long_prev = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        let mut long_sample = with_prev;
        long_sample.prev_src = Some(long_prev.into());
        let mut rng = StdRng::seed_from_u64(505);
        let ex = encode_augmented_sample_full(
            &long_sample,
            long_sample.prev_src.as_deref(),
            16,
            &tok,
            Direction::En2Zh,
            2,
            320,
            0.0,
            0.0,
            &mut rng,
        );
        assert_eq!(ex.src_ids[0], special::TO_ZH);
        assert_eq!(ex.src_ids[1], special::PREV);
        let sep_pos = ex
            .src_ids
            .iter()
            .position(|&id| id == special::SEP)
            .expect("SEP token");
        assert_eq!(ex.src_ids[sep_pos + 1], special::CUR);
        assert_eq!(*ex.src_ids.last().expect("EOS"), special::EOS);
        let prev_slice = &ex.src_ids[2..sep_pos];
        assert_eq!(
            prev_slice.len(),
            16,
            "prev_tail must truncate to prev_max_tokens=16"
        );
        let full_prev_toks = tok.encode(long_prev);
        assert_eq!(
            prev_slice,
            &full_prev_toks[full_prev_toks.len() - 16..],
            "must keep the tail of prev_src"
        );
        assert!(ex.src_ids.len() <= 320);
        // Gloss mask must be 0.0 across `<PREV> ... <SEP> <CUR>`.
        assert!(ex.gloss_mask[..=sep_pos + 1].iter().all(|&m| m == 0.0));

        // 3. Negative distractor dropout on samples without `prev_src` (never self-copies).
        let prev_cfg = PrevContextConfig {
            prev_ctx_prob: 1.0,
            prev_distractor_prob: 0.15,
            prev_max_tokens: 48,
            titlecase_aug_prob: 0.0,
        };
        let mut distractor_hits = 0usize;
        let mut bare_hits = 0usize;
        for _ in 0..400 {
            if let Some(chosen) = select_prev_context(&samples, 1, prev_cfg, &mut rng) {
                assert_ne!(
                    chosen, samples[1].src,
                    "distractor must never be the sample's own src"
                );
                distractor_hits += 1;
            } else {
                bare_hits += 1;
            }
        }
        assert!(
            (30..=110).contains(&distractor_hits),
            "expected ~15% distractor hits out of 400, got {distractor_hits}"
        );
        assert!(bare_hits > 290, "expected ~85% bare hits, got {bare_hits}");

        // 4. Collated batch with `<PREV>` honors `max_seq_len = 320`.
        let batch = collate_sample_indices_with_options(
            &samples,
            &[0, 1, 2],
            &tok,
            Direction::En2Zh,
            2,
            320,
            1,
            0.0,
            PrevContextConfig {
                prev_ctx_prob: 1.0,
                prev_distractor_prob: 1.0,
                prev_max_tokens: 48,
                titlecase_aug_prob: 0.0,
            },
            &mut rng,
        )
        .expect("collate with prev");
        assert_eq!(batch.batch_size, 3);
        assert!(batch.src_len <= 320);
        // Every row in this batch must start with [TO_ZH, PREV].
        for bi in 0..3 {
            let base = bi * batch.src_len;
            assert_eq!(batch.src_ids[base], i32::from(special::TO_ZH));
            assert_eq!(batch.src_ids[base + 1], i32::from(special::PREV));
        }
    }

    #[test]
    fn titlecase_augmentation_transforms_short_en2zh_and_preserves_tags_placeholders_and_stopwords()
    {
        // 1. Direct helper checks: preserves `<T>...</T>`, placeholders, stop words, acronyms.
        let s = "the fast <T>kernel<G>内核</T> in XCode0 and XPath3 for WebGPU on macOS.";
        let tc = titlecase_english_headline(s);
        assert_eq!(
            tc,
            "the Fast <T>kernel<G>内核</T> in XCode0 and XPath3 for WebGPU on MacOS."
        );
        let s2 = "run XUrl2 by XVer1 to inspect memory of a process.";
        assert_eq!(
            titlecase_english_headline(s2),
            "Run XUrl2 by XVer1 to Inspect Memory of a Process."
        );

        // 2. End-to-end `encode_augmented_sample_full`: transforms short En2Zh (<= 14 words),
        //    leaves target unchanged, skips long (> 14 words) and Zh2En.
        let tok = GlossaTokenizer::minimal(512);
        let short_sample = ParallelSample {
            src: "building a fast compiler in rust for webassembly.".into(),
            tgt: "用 Rust 构建快速的 WebAssembly 编译器。".into(),
            split: "train".into(),
            domain: "tech".into(),
            origin: "v4-tech".into(),
            glossary: BTreeMap::new(),
            verbatim_entities: Vec::new(),
            prev_src: None,
        };
        let mut rng_plain = StdRng::seed_from_u64(808);
        let ex_plain = encode_augmented_sample_full(
            &short_sample,
            None,
            0,
            &tok,
            Direction::En2Zh,
            2,
            160,
            0.0,
            0.0,
            &mut rng_plain,
        );
        let mut rng = StdRng::seed_from_u64(808);
        let ex = encode_augmented_sample_full(
            &short_sample,
            None,
            0,
            &tok,
            Direction::En2Zh,
            2,
            160,
            0.0,
            1.0,
            &mut rng,
        );
        let dec_src = tok.decode(&ex.src_ids);
        assert!(
            dec_src.contains("Building a Fast Compiler in Rust for Webassembly."),
            "unexpected title-cased src: {dec_src}"
        );
        assert_eq!(
            ex.tgt_ids, ex_plain.tgt_ids,
            "target token IDs must remain bit-for-bit unchanged under Title-Case augmentation"
        );

        // Long sentence (> 14 words) must NOT be title-cased.
        let long_sample = ParallelSample {
            src: "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen.".into(),
            tgt: "一二三四五六七八九十。".into(),
            ..short_sample.clone()
        };
        let ex_long = encode_augmented_sample_full(
            &long_sample,
            None,
            0,
            &tok,
            Direction::En2Zh,
            2,
            160,
            0.0,
            1.0,
            &mut rng,
        );
        let dec_long = tok.decode(&ex_long.src_ids);
        assert!(
            dec_long.contains("one two three four five"),
            "long sentence > 14 words must not be title-cased: {dec_long}"
        );

        // Stage 1 must NOT apply Title-Case augmentation.
        let ex_s1 = encode_augmented_sample_full(
            &short_sample,
            None,
            0,
            &tok,
            Direction::En2Zh,
            1,
            160,
            0.0,
            1.0,
            &mut rng,
        );
        assert!(
            tok.decode(&ex_s1.src_ids)
                .contains("building a fast compiler")
        );
    }

    #[test]
    fn parallel_corpus_loader_preserves_exact_order_and_hygiene() -> Result<(), String> {
        use std::io::Write;
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let p = dir.path().join("corpus.jsonl");
        let mut f = File::create(&p).map_err(|e| e.to_string())?;
        // Write > 1024 rows to exercise the multi-threaded parser path deterministically.
        for i in 0..1500usize {
            let split = if i % 100 == 0 { "eval" } else { "train" };
            writeln!(
                f,
                "{{\"src\":\"Sentence number {i}.\",\"tgt\":\"句子编号{i}。\",\"split\":\"{split}\"}}"
            )
            .map_err(|e| e.to_string())?;
        }
        drop(f);
        let (train, eval) = load_and_validate_corpus(&p, None)?;
        assert_eq!(eval.len(), 15);
        assert_eq!(train.len(), 1485);
        assert_eq!(eval[0].src, "Sentence number 0.");
        assert_eq!(eval[1].src, "Sentence number 100.");
        assert_eq!(train[0].src, "Sentence number 1.");
        assert_eq!(train[train.len() - 1].src, "Sentence number 1499.");
        Ok(())
    }
}
