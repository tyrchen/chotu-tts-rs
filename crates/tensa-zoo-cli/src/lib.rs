//! Unified pure-Rust, zero-third-party-dependency edge AI CLI library (`tz`) built directly on
//! `tensa-zoo-rt`, `tensa-zoo-pack`, and the `tensa-zoo` core inference engines.
//!
//! Supported tasks:
//! - `models` — inspect supported CLI models and local cache status
//! - `fetch` — download and SHA-256 verify model checkpoints from Hugging Face Hub
//! - `asr` — local English (`moonshine-tiny-core`) and Chinese (`tinyasr-core`) speech-to-text
//! - `pii` — 54-class PII entity detection and redaction (`openmed-pii-core`)
//! - `translate` — EN->ZH neural machine translation (`glossa-core` / `opus-mt-core`)
//! - `ocr` — bilingual text detection and recognition (`pp-ocrv5-core`)
//! - `embed` — 512-dim semantic embeddings and cosine similarity (`bge-zh-core`)
//! - `chat` — streaming local LLM chat and interactive REPL (`smollm2-core`)
#![forbid(unsafe_code)]

pub mod args;
pub mod commands;
pub mod image;
pub mod wav;
pub mod weights;

use std::io::{BufRead, Write};

use args::{Command, help_text, parse_args};

/// Runs the `tz` CLI with the given argument iterator and I/O streams.
pub fn run<I, S, R, WOut, WErr>(
    iter: I,
    stdin: &mut R,
    stdout: &mut WOut,
    stderr: &mut WErr,
) -> Result<(), String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
    R: BufRead,
    WOut: Write,
    WErr: Write,
{
    match parse_args(iter)? {
        Command::Help(topic) => {
            writeln!(stdout, "{}", help_text(topic))
                .map_err(|e| format!("failed to write help output: {e}"))?;
            Ok(())
        }
        Command::Version => {
            writeln!(stdout, "tz {}", env!("CARGO_PKG_VERSION"))
                .map_err(|e| format!("failed to write version output: {e}"))?;
            Ok(())
        }
        Command::Models(a) => commands::cmd_models(&a, stdout),
        Command::Fetch(a) => commands::cmd_fetch(&a, stdout),
        Command::Asr(a) => commands::cmd_asr(&a, stdout, stderr),
        Command::Pii(a) => commands::cmd_pii(&a, stdin, stdout, stderr),
        Command::Translate(a) => commands::cmd_translate(&a, stdin, stdout, stderr),
        Command::Ocr(a) => commands::cmd_ocr(&a, stdout, stderr),
        Command::Embed(a) => commands::cmd_embed(&a, stdin, stdout, stderr),
        Command::Chat(a) => commands::cmd_chat(&a, stdin, stdout, stderr),
    }
}
