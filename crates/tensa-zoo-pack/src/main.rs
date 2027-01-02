//! CLI entry point for `tensa-zoo-pack`: inspect binary checkpoints, verify `manifest.json`
//! integrity, inspect Safetensors files, and pack Safetensors weights into Tensa-Zoo binaries.
#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

use tensa_zoo_pack::error::PackError;
use tensa_zoo_pack::inspect::{ManifestFileStatus, inspect_bytes, verify_manifest};
use tensa_zoo_pack::pack::{
    BgePackPrecision, EsrganPackPrecision, pack_bge_zh, pack_minilm_reranker, pack_realesrgan_esr,
};
use tensa_zoo_pack::safetensors::SafetensorsFile;
use tensa_zoo_pack::sha256::sha256_hex;

const USAGE: &str = "\
tensa-zoo-pack — Pure-Rust checkpoint inspector, manifest verifier & Safetensors packer

USAGE:
  tensa-zoo-pack inspect <file>
  tensa-zoo-pack verify-manifest <manifest.json> <dir>
  tensa-zoo-pack safetensors-info <file.safetensors>
  tensa-zoo-pack pack realesrgan <model.safetensors> <out.esr> [--precision f16|i8|i8-group] [--group-size <n>]
  tensa-zoo-pack pack bge-zh <model.safetensors> <vocab.txt> <out.bge> [--precision q4|i8] [--num-heads <n>]
  tensa-zoo-pack pack minilm-reranker <model.safetensors> <vocab.txt> <out.rerank> [--num-heads <n>]
";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();

    match run(&args, &mut stdout) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            let _ = writeln!(stderr, "error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run<W: Write>(args: &[String], out: &mut W) -> Result<bool, PackError> {
    let Some(cmd) = args.first().map(String::as_str) else {
        write!(out, "{USAGE}")?;
        return Ok(false);
    };

    match cmd {
        "-h" | "--help" | "help" => {
            write!(out, "{USAGE}")?;
            Ok(true)
        }
        "inspect" => cmd_inspect(&args[1..], out),
        "verify-manifest" => cmd_verify_manifest(&args[1..], out),
        "safetensors-info" => cmd_safetensors_info(&args[1..], out),
        "pack" => cmd_pack(&args[1..], out),
        other => Err(PackError::Cli(format!(
            "unknown subcommand '{other}' (run with --help for usage)"
        ))),
    }
}

fn cmd_inspect<W: Write>(args: &[String], out: &mut W) -> Result<bool, PackError> {
    if args.len() != 1 {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack inspect <file>".into(),
        ));
    }
    let path = Path::new(&args[0]);
    let bytes = fs::read(path)?;
    let info = inspect_bytes(&bytes)?;
    writeln!(out, "File:      {}", path.display())?;
    writeln!(out, "Format:    {} (v{})", info.format, info.version)?;
    writeln!(out, "Model:     {}", info.model)?;
    writeln!(out, "Precision: {}", info.precision)?;
    writeln!(
        out,
        "Size:      {} bytes ({:.2} MiB)",
        info.byte_len,
        info.byte_len as f64 / 1_048_576.0
    )?;
    writeln!(out, "SHA-256:   {}", info.sha256)?;
    if !info.fields.is_empty() {
        writeln!(out, "Header:")?;
        for (k, v) in &info.fields {
            writeln!(out, "  {k}: {v}")?;
        }
    }
    Ok(true)
}

fn cmd_verify_manifest<W: Write>(args: &[String], out: &mut W) -> Result<bool, PackError> {
    if args.len() != 2 {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack verify-manifest <manifest.json> <dir>".into(),
        ));
    }
    let manifest_bytes = fs::read(&args[0])?;
    let report = verify_manifest(&manifest_bytes, Path::new(&args[1]))?;
    writeln!(
        out,
        "Manifest:  v{} ({})",
        report.version,
        report.repo.as_deref().unwrap_or("unknown-repo")
    )?;
    for entry in &report.entries {
        match &entry.status {
            ManifestFileStatus::Ok => {
                writeln!(
                    out,
                    "  [OK]       {} ({} bytes)",
                    entry.filename, entry.expected_bytes
                )?;
            }
            ManifestFileStatus::Missing => {
                writeln!(out, "  [MISSING]  {}", entry.filename)?;
            }
            ManifestFileStatus::SizeMismatch { expected, actual } => {
                writeln!(
                    out,
                    "  [SIZE]     {} (expected {expected} bytes, got {actual})",
                    entry.filename
                )?;
            }
            ManifestFileStatus::HashMismatch { expected, actual } => {
                writeln!(
                    out,
                    "  [SHA256]   {} (expected {expected}, got {actual})",
                    entry.filename
                )?;
            }
        }
    }
    writeln!(
        out,
        "Summary:   {} ok, {} missing, {} mismatch (total {})",
        report.ok_count,
        report.missing_count,
        report.mismatch_count,
        report.entries.len()
    )?;
    Ok(report.is_all_ok())
}

fn cmd_safetensors_info<W: Write>(args: &[String], out: &mut W) -> Result<bool, PackError> {
    if args.len() != 1 {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack safetensors-info <file.safetensors>".into(),
        ));
    }
    let path = Path::new(&args[0]);
    let bytes = fs::read(path)?;
    let st = SafetensorsFile::parse(&bytes)?;
    let total_params: usize = st.tensors().values().map(|t| t.numel()).sum();
    writeln!(out, "File:      {}", path.display())?;
    writeln!(
        out,
        "Size:      {} bytes ({:.2} MiB)",
        bytes.len(),
        bytes.len() as f64 / 1_048_576.0
    )?;
    writeln!(out, "Tensors:   {}", st.tensors().len())?;
    writeln!(out, "Params:    {total_params}")?;
    if !st.metadata().is_empty() {
        writeln!(out, "Metadata:")?;
        for (k, v) in st.metadata() {
            writeln!(out, "  {k}: {v}")?;
        }
    }
    writeln!(out, "Entries:")?;
    for info in st.tensors().values() {
        writeln!(
            out,
            "  {}  {:?}  {}  ({} bytes)",
            info.name,
            info.shape,
            info.dtype.as_str(),
            info.byte_len()
        )?;
    }
    Ok(true)
}

fn cmd_pack<W: Write>(args: &[String], out: &mut W) -> Result<bool, PackError> {
    let Some(target) = args.first().map(String::as_str) else {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack pack <realesrgan|bge-zh|minilm-reranker> ...".into(),
        ));
    };
    let rest = &args[1..];
    match target {
        "realesrgan" => {
            if rest.len() < 2 {
                return Err(PackError::Cli(
                    "usage: tensa-zoo-pack pack realesrgan <model.safetensors> <out.esr> [--precision f16|i8|i8-group] [--group-size <n>]".into(),
                ));
            }
            let st_path = &rest[0];
            let out_path = &rest[1];
            let mut prec_mode = "i8-group";
            let mut group_size = 36usize;
            let mut i = 2usize;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--precision" => {
                        let val = rest
                            .get(i + 1)
                            .ok_or_else(|| PackError::Cli("--precision requires a value".into()))?;
                        prec_mode = val.as_str();
                        i += 2;
                    }
                    "--group-size" => {
                        let val = rest.get(i + 1).ok_or_else(|| {
                            PackError::Cli("--group-size requires an integer".into())
                        })?;
                        group_size = val
                            .parse::<usize>()
                            .map_err(|_| PackError::Cli(format!("invalid --group-size '{val}'")))?;
                        i += 2;
                    }
                    other => {
                        return Err(PackError::Cli(format!(
                            "unknown option '{other}' for pack realesrgan"
                        )));
                    }
                }
            }
            let precision = match prec_mode {
                "f16" | "fp16" => EsrganPackPrecision::Fp16,
                "i8" | "int8" => EsrganPackPrecision::Int8PerChannel,
                "i8-group" | "group-i8" => EsrganPackPrecision::Int8Group { group_size },
                other => {
                    return Err(PackError::Cli(format!(
                        "unsupported realesrgan precision '{other}' (expected f16|i8|i8-group)"
                    )));
                }
            };
            let st_bytes = fs::read(st_path)?;
            let packed = pack_realesrgan_esr(&st_bytes, precision)?;
            fs::write(out_path, &packed)?;
            writeln!(
                out,
                "Wrote {out_path} ({} bytes, {:.2} MiB, sha256={})",
                packed.len(),
                packed.len() as f64 / 1_048_576.0,
                sha256_hex(&packed)
            )?;
            Ok(true)
        }
        "bge-zh" => {
            if rest.len() < 3 {
                return Err(PackError::Cli(
                    "usage: tensa-zoo-pack pack bge-zh <model.safetensors> <vocab.txt> <out.bge> [--precision q4|i8] [--num-heads <n>]".into(),
                ));
            }
            let st_path = &rest[0];
            let vocab_path = &rest[1];
            let out_path = &rest[2];
            let mut precision = BgePackPrecision::Q4Group64;
            let mut num_heads = None;
            let mut i = 3usize;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--precision" => {
                        let val = rest.get(i + 1).ok_or_else(|| {
                            PackError::Cli("--precision requires a value (q4|i8)".into())
                        })?;
                        precision = match val.as_str() {
                            "q4" => BgePackPrecision::Q4Group64,
                            "i8" => BgePackPrecision::Int8,
                            other => {
                                return Err(PackError::Cli(format!(
                                    "unsupported bge-zh precision '{other}' (expected q4|i8)"
                                )));
                            }
                        };
                        i += 2;
                    }
                    "--num-heads" => {
                        let val = rest.get(i + 1).ok_or_else(|| {
                            PackError::Cli("--num-heads requires an integer".into())
                        })?;
                        num_heads =
                            Some(val.parse::<usize>().map_err(|_| {
                                PackError::Cli(format!("invalid --num-heads '{val}'"))
                            })?);
                        i += 2;
                    }
                    other => {
                        return Err(PackError::Cli(format!(
                            "unknown option '{other}' for pack bge-zh"
                        )));
                    }
                }
            }
            let st_bytes = fs::read(st_path)?;
            let vocab_bytes = fs::read(vocab_path)?;
            let packed = pack_bge_zh(&st_bytes, &vocab_bytes, precision, num_heads)?;
            fs::write(out_path, &packed)?;
            writeln!(
                out,
                "Wrote {out_path} ({} bytes, {:.2} MiB, sha256={})",
                packed.len(),
                packed.len() as f64 / 1_048_576.0,
                sha256_hex(&packed)
            )?;
            Ok(true)
        }
        "minilm-reranker" => {
            if rest.len() < 3 {
                return Err(PackError::Cli(
                    "usage: tensa-zoo-pack pack minilm-reranker <model.safetensors> <vocab.txt> <out.rerank> [--num-heads <n>]".into(),
                ));
            }
            let st_path = &rest[0];
            let vocab_path = &rest[1];
            let out_path = &rest[2];
            let mut num_heads = None;
            let mut i = 3usize;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--num-heads" => {
                        let val = rest.get(i + 1).ok_or_else(|| {
                            PackError::Cli("--num-heads requires an integer".into())
                        })?;
                        num_heads =
                            Some(val.parse::<usize>().map_err(|_| {
                                PackError::Cli(format!("invalid --num-heads '{val}'"))
                            })?);
                        i += 2;
                    }
                    other => {
                        return Err(PackError::Cli(format!(
                            "unknown option '{other}' for pack minilm-reranker"
                        )));
                    }
                }
            }
            let st_bytes = fs::read(st_path)?;
            let vocab_bytes = fs::read(vocab_path)?;
            let packed = pack_minilm_reranker(&st_bytes, &vocab_bytes, num_heads)?;
            fs::write(out_path, &packed)?;
            writeln!(
                out,
                "Wrote {out_path} ({} bytes, {:.2} MiB, sha256={})",
                packed.len(),
                packed.len() as f64 / 1_048_576.0,
                sha256_hex(&packed)
            )?;
            Ok(true)
        }
        other => Err(PackError::Cli(format!(
            "unknown pack target '{other}' (expected realesrgan|bge-zh|minilm-reranker)"
        ))),
    }
}
