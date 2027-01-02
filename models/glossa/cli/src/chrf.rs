//! Pure-Rust chrF evaluator (character 1..=6-gram F-score, `beta = 2.0`, 0..=100 scale,
//! whitespace stripped to match `sacrebleu` / WMT24++ evaluation).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use glossa_core::{DecodeMode, GlossaEngine, UserGlossary};

use crate::translate::translate_whole_document;

const MAX_ORDER: usize = 6;
const BETA_SQ: f64 = 4.0;

/// One `en\tzh` evaluation sample parsed from a TSV dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalSample {
    /// English source sentence.
    pub source: String,
    /// Reference Chinese translation.
    pub reference: String,
}

/// Aggregated evaluation metrics returned by [`evaluate_corpus`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChrfReport {
    /// Number of evaluated sentence pairs.
    pub samples: usize,
    /// Corpus-level chrF (`sacrebleu` macro-averaged precision & recall across `n=1..=6`, `beta=2`).
    pub corpus_chrf: f64,
    /// Mean sentence-level chrF across all evaluated pairs.
    pub mean_sentence_chrf: f64,
    /// Total non-whitespace hypothesis characters generated.
    pub total_hyp_chars: usize,
    /// Per-order corpus precision (`n=1..=6`).
    pub order_precision: [f64; MAX_ORDER],
    /// Per-order corpus recall (`n=1..=6`).
    pub order_recall: [f64; MAX_ORDER],
}

/// Parses an `en\tzh` TSV dataset (skipping blank lines and optional `en\tzh` / `source\ttarget` header).
pub fn parse_eval_tsv(tsv: &str, max_samples: Option<usize>) -> Result<Vec<EvalSample>, String> {
    let mut samples = Vec::new();
    let limit = max_samples.unwrap_or(usize::MAX);
    for (idx, raw_line) in tsv.lines().enumerate() {
        if samples.len() >= limit {
            break;
        }
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let Some((src, tgt)) = line.split_once('\t') else {
            return Err(format!(
                "eval TSV line {}: expected tab-separated `source\\treference`",
                idx + 1
            ));
        };
        let src = src.trim();
        let tgt = tgt.split('\t').next().map(str::trim).unwrap_or("");
        // Skip common header rows on line 1.
        if idx == 0
            && matches!(src.to_ascii_lowercase().as_str(), "en" | "source" | "src")
            && matches!(
                tgt.to_ascii_lowercase().as_str(),
                "zh" | "target" | "ref" | "reference" | "tgt"
            )
        {
            continue;
        }
        if src.is_empty() || tgt.is_empty() {
            continue;
        }
        samples.push(EvalSample {
            source: src.to_owned(),
            reference: tgt.to_owned(),
        });
    }
    Ok(samples)
}

/// Computes sentence-level chrF (`n=1..=6`, `beta=2.0`, 0..=100 scale, whitespace stripped).
#[cfg(test)]
#[must_use]
pub fn sentence_chrf(hyp: &str, reference: &str) -> f64 {
    sentence_ngram_stats(hyp, reference).sentence_score()
}

/// Computes corpus-level and mean sentence-level chrF over pre-generated `(hyp, ref)` pairs.
#[must_use]
pub fn compute_chrf_report(hypotheses: &[String], references: &[String]) -> ChrfReport {
    let n_samples = hypotheses.len().min(references.len());
    let mut matched = [0usize; MAX_ORDER];
    let mut hyp_total = [0usize; MAX_ORDER];
    let mut ref_total = [0usize; MAX_ORDER];
    let mut sent_sum = 0.0f64;
    let mut total_hyp_chars = 0usize;

    for idx in 0..n_samples {
        let stats = sentence_ngram_stats(&hypotheses[idx], &references[idx]);
        total_hyp_chars += stats.hyp_len;
        sent_sum += stats.sentence_score();
        for k in 0..MAX_ORDER {
            matched[k] += stats.matched[k];
            hyp_total[k] += stats.hyp_total[k];
            ref_total[k] += stats.ref_total[k];
        }
    }

    let mut order_precision = [0.0f64; MAX_ORDER];
    let mut order_recall = [0.0f64; MAX_ORDER];
    let mut prec_sum = 0.0f64;
    let mut rec_sum = 0.0f64;
    let mut active_orders = 0usize;

    for k in 0..MAX_ORDER {
        if hyp_total[k] > 0 || ref_total[k] > 0 {
            let p = if hyp_total[k] > 0 {
                matched[k] as f64 / hyp_total[k] as f64
            } else {
                0.0
            };
            let r = if ref_total[k] > 0 {
                matched[k] as f64 / ref_total[k] as f64
            } else {
                0.0
            };
            order_precision[k] = p;
            order_recall[k] = r;
            prec_sum += p;
            rec_sum += r;
            active_orders += 1;
        }
    }

    let corpus_chrf = if active_orders == 0 {
        0.0
    } else {
        f_beta_score(
            prec_sum / active_orders as f64,
            rec_sum / active_orders as f64,
        )
    };
    let mean_sentence_chrf = if n_samples == 0 {
        0.0
    } else {
        sent_sum / n_samples as f64
    };

    ChrfReport {
        samples: n_samples,
        corpus_chrf,
        mean_sentence_chrf,
        total_hyp_chars,
        order_precision,
        order_recall,
    }
}

/// Runs multi-threaded `GlossaEngine` translation across `samples` and computes chrF metrics.
#[must_use]
pub fn evaluate_corpus(
    engine: &GlossaEngine,
    samples: &[EvalSample],
    glossary: Option<&UserGlossary>,
    mode: DecodeMode,
    prev_context: bool,
    jobs: usize,
) -> (ChrfReport, Vec<String>) {
    let n = samples.len();
    let workers = jobs.max(1).min(n.max(1));
    let mut hyps = vec![String::new(); n];

    if workers <= 1 {
        for (idx, s) in samples.iter().enumerate() {
            hyps[idx] = translate_whole_document(engine, &s.source, glossary, mode, prev_context);
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let mut results: Vec<Vec<(usize, String)>> = vec![Vec::new(); workers];
        std::thread::scope(|scope| {
            for slot in &mut results {
                let next_ref = &next_idx;
                scope.spawn(move || {
                    loop {
                        let i = next_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let hyp = translate_whole_document(
                            engine,
                            &samples[i].source,
                            glossary,
                            mode,
                            prev_context,
                        );
                        slot.push((i, hyp));
                    }
                });
            }
        });
        for bucket in results {
            for (i, hyp) in bucket {
                hyps[i] = hyp;
            }
        }
    }

    let refs: Vec<String> = samples.iter().map(|s| s.reference.clone()).collect();
    let report = compute_chrf_report(&hyps, &refs);
    (report, hyps)
}

struct SentenceNgramStats {
    hyp_len: usize,
    ref_len: usize,
    matched: [usize; MAX_ORDER],
    hyp_total: [usize; MAX_ORDER],
    ref_total: [usize; MAX_ORDER],
}

impl SentenceNgramStats {
    fn sentence_score(&self) -> f64 {
        if self.hyp_len == 0 || self.ref_len == 0 {
            return 0.0;
        }
        let mut prec_sum = 0.0;
        let mut rec_sum = 0.0;
        let mut used = 0usize;
        for k in 0..MAX_ORDER {
            if self.hyp_total[k] == 0 || self.ref_total[k] == 0 {
                continue;
            }
            prec_sum += self.matched[k] as f64 / self.hyp_total[k] as f64;
            rec_sum += self.matched[k] as f64 / self.ref_total[k] as f64;
            used += 1;
        }
        if used == 0 {
            return 0.0;
        }
        f_beta_score(prec_sum / used as f64, rec_sum / used as f64)
    }
}

fn sentence_ngram_stats(hyp: &str, reference: &str) -> SentenceNgramStats {
    let h_chars: Vec<char> = hyp.chars().filter(|c| !c.is_whitespace()).collect();
    let r_chars: Vec<char> = reference.chars().filter(|c| !c.is_whitespace()).collect();

    let mut matched = [0usize; MAX_ORDER];
    let mut hyp_total = [0usize; MAX_ORDER];
    let mut ref_total = [0usize; MAX_ORDER];

    for order in 1..=MAX_ORDER {
        let idx = order - 1;
        if h_chars.len() >= order {
            hyp_total[idx] = h_chars.len() + 1 - order;
        }
        if r_chars.len() >= order {
            ref_total[idx] = r_chars.len() + 1 - order;
        }
        if hyp_total[idx] == 0 || ref_total[idx] == 0 {
            continue;
        }

        let mut h_cnt: BTreeMap<&[char], usize> = BTreeMap::new();
        for w in h_chars.windows(order) {
            *h_cnt.entry(w).or_insert(0) += 1;
        }
        let mut r_cnt: BTreeMap<&[char], usize> = BTreeMap::new();
        for w in r_chars.windows(order) {
            *r_cnt.entry(w).or_insert(0) += 1;
        }
        let mut hits = 0usize;
        for (ng, &hc) in &h_cnt {
            if let Some(&rc) = r_cnt.get(ng) {
                hits += hc.min(rc);
            }
        }
        matched[idx] = hits;
    }

    SentenceNgramStats {
        hyp_len: h_chars.len(),
        ref_len: r_chars.len(),
        matched,
        hyp_total,
        ref_total,
    }
}

fn f_beta_score(precision: f64, recall: f64) -> f64 {
    let denom = BETA_SQ * precision + recall;
    if denom <= 0.0 {
        0.0
    } else {
        100.0 * (1.0 + BETA_SQ) * precision * recall / denom
    }
}
