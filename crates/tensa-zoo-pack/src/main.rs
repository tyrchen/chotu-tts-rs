//! CLI entry point for `tensa-zoo-pack`: inspect binary checkpoints, verify `manifest.json`
//! integrity, fetch checkpoints from a manifest, inspect Safetensors files, and pack Safetensors
//! weights into Tensa-Zoo binaries.
#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

use tensa_zoo_pack::error::PackError;
use tensa_zoo_pack::fetch::{FetchOptions, fetch_manifest};
use tensa_zoo_pack::inspect::{ManifestFileStatus, inspect_bytes, verify_manifest};
use tensa_zoo_pack::pack::{
    BgePackPrecision, DepthConvPackPrecision, DepthPackPrecision, EsrganPackPrecision,
    EttinPackPrecision, TinyClipActivation, TinyClipPackPrecision, pack_bge_zh,
    pack_depth_anything, pack_ettin, pack_minilm_reranker, pack_opus_mt, pack_realesrgan_esr,
    pack_smollm2, pack_tinyclip,
};
use tensa_zoo_pack::safetensors::SafetensorsFile;
use tensa_zoo_pack::sha256::sha256_hex;

const USAGE: &str = "\
tensa-zoo-pack — Pure-Rust checkpoint inspector, manifest verifier, fetcher & Safetensors packer

USAGE:
  tensa-zoo-pack inspect <file>
  tensa-zoo-pack verify-manifest <manifest.json> <dir>
  tensa-zoo-pack fetch <manifest.json> <out-dir> [--model <substring>] [--base-url <url>] [--dry-run]
  tensa-zoo-pack safetensors-info <file.safetensors>
  tensa-zoo-pack pack realesrgan <model.safetensors> <out.esr> [--precision f16|i8|i8-group] [--group-size <n>]
  tensa-zoo-pack pack bge-zh <model.safetensors> <vocab.txt> <out.bge> [--precision q4|i8] [--num-heads <n>]
  tensa-zoo-pack pack minilm-reranker <model.safetensors> <vocab.txt> <out.rerank> [--num-heads <n>]
  tensa-zoo-pack pack smollm2 <model.safetensors> <tokenizer.json> <config.json> <out.sllm>
  tensa-zoo-pack pack ettin <model.safetensors> <tokenizer.json> <config.json> <out.ettin> [--precision q4|i8|q4-hybrid]
  tensa-zoo-pack pack tinyclip <model.safetensors> <tokenizer.json> <out.tclip> [--precision q4|i8|q4-hybrid] [--activation gelu|quick-gelu]
  tensa-zoo-pack pack opus-mt <model.safetensors> <vocab.json> <source.spm> <config.json> <out.omt>
  tensa-zoo-pack pack depth-anything <model.safetensors> <out.dpt> [--precision q4|i8] [--conv-precision i8|fp16]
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
        "fetch" => cmd_fetch(&args[1..], out),
        "safetensors-info" => cmd_safetensors_info(&args[1..], out),
        "pack" => cmd_pack(&args[1..], out),
        other => Err(PackError::Cli(format!(
            "unknown subcommand '{other}' (run with --help for usage)"
        ))),
    }
}

fn write_packed_output<W: Write>(
    out_path: &str,
    packed: &[u8],
    out: &mut W,
) -> Result<bool, PackError> {
    fs::write(out_path, packed)?;
    writeln!(
        out,
        "Wrote {out_path} ({} bytes, {:.2} MiB, sha256={})",
        packed.len(),
        packed.len() as f64 / 1_048_576.0,
        sha256_hex(packed)
    )?;
    Ok(true)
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

fn cmd_fetch<W: Write>(args: &[String], out: &mut W) -> Result<bool, PackError> {
    if args.len() < 2 {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack fetch <manifest.json> <out-dir> [--model <substring>] [--base-url <url>] [--dry-run]".into(),
        ));
    }
    let manifest_path = &args[0];
    let out_dir = Path::new(&args[1]);
    let mut opts = FetchOptions::default();
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| PackError::Cli("--model requires a substring".into()))?;
                opts.model_filter = Some(val.clone());
                i += 2;
            }
            "--base-url" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| PackError::Cli("--base-url requires a URL".into()))?;
                opts.base_url = Some(val.clone());
                i += 2;
            }
            "--dry-run" => {
                opts.dry_run = true;
                i += 1;
            }
            other => {
                return Err(PackError::Cli(format!(
                    "unknown option '{other}' for fetch"
                )));
            }
        }
    }
    let manifest_bytes = fs::read(manifest_path)?;
    let _summary = fetch_manifest(&manifest_bytes, out_dir, &opts, out)?;
    Ok(true)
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
            "usage: tensa-zoo-pack pack <realesrgan|bge-zh|minilm-reranker|smollm2|ettin|tinyclip|opus-mt|depth-anything> ...".into(),
        ));
    };
    let rest = &args[1..];
    match target {
        "realesrgan" => cmd_pack_realesrgan(rest, out),
        "bge-zh" => cmd_pack_bge_zh(rest, out),
        "minilm-reranker" => cmd_pack_minilm_reranker(rest, out),
        "smollm2" => cmd_pack_smollm2(rest, out),
        "ettin" => cmd_pack_ettin(rest, out),
        "tinyclip" => cmd_pack_tinyclip(rest, out),
        "opus-mt" => cmd_pack_opus_mt(rest, out),
        "depth-anything" => cmd_pack_depth_anything(rest, out),
        other => Err(PackError::Cli(format!(
            "unknown pack target '{other}' (expected realesrgan|bge-zh|minilm-reranker|smollm2|ettin|tinyclip|opus-mt|depth-anything)"
        ))),
    }
}

fn cmd_pack_realesrgan<W: Write>(rest: &[String], out: &mut W) -> Result<bool, PackError> {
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
                let val = rest
                    .get(i + 1)
                    .ok_or_else(|| PackError::Cli("--group-size requires an integer".into()))?;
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
    write_packed_output(out_path, &packed, out)
}

fn cmd_pack_bge_zh<W: Write>(rest: &[String], out: &mut W) -> Result<bool, PackError> {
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
                let val = rest
                    .get(i + 1)
                    .ok_or_else(|| PackError::Cli("--precision requires a value (q4|i8)".into()))?;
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
                let val = rest
                    .get(i + 1)
                    .ok_or_else(|| PackError::Cli("--num-heads requires an integer".into()))?;
                num_heads = Some(
                    val.parse::<usize>()
                        .map_err(|_| PackError::Cli(format!("invalid --num-heads '{val}'")))?,
                );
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
    write_packed_output(out_path, &packed, out)
}

fn cmd_pack_minilm_reranker<W: Write>(rest: &[String], out: &mut W) -> Result<bool, PackError> {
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
                let val = rest
                    .get(i + 1)
                    .ok_or_else(|| PackError::Cli("--num-heads requires an integer".into()))?;
                num_heads = Some(
                    val.parse::<usize>()
                        .map_err(|_| PackError::Cli(format!("invalid --num-heads '{val}'")))?,
                );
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
    write_packed_output(out_path, &packed, out)
}

fn cmd_pack_smollm2<W: Write>(rest: &[String], out: &mut W) -> Result<bool, PackError> {
    if rest.len() != 4 {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack pack smollm2 <model.safetensors> <tokenizer.json> <config.json> <out.sllm>".into(),
        ));
    }
    let st_bytes = fs::read(&rest[0])?;
    let tok_bytes = fs::read(&rest[1])?;
    let cfg_bytes = fs::read(&rest[2])?;
    let packed = pack_smollm2(&st_bytes, &tok_bytes, &cfg_bytes)?;
    write_packed_output(&rest[3], &packed, out)
}

fn cmd_pack_ettin<W: Write>(rest: &[String], out: &mut W) -> Result<bool, PackError> {
    if rest.len() < 4 {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack pack ettin <model.safetensors> <tokenizer.json> <config.json> <out.ettin> [--precision q4|i8|q4-hybrid]".into(),
        ));
    }
    let mut precision = EttinPackPrecision::Q4Group64;
    let mut i = 4usize;
    while i < rest.len() {
        match rest[i].as_str() {
            "--precision" => {
                let val = rest.get(i + 1).ok_or_else(|| {
                    PackError::Cli("--precision requires a value (q4|i8|q4-hybrid)".into())
                })?;
                precision = match val.as_str() {
                    "q4" => EttinPackPrecision::Q4Group64,
                    "i8" | "int8" => EttinPackPrecision::Int8,
                    "q4-hybrid" | "hybrid" => EttinPackPrecision::Q4Hybrid,
                    other => {
                        return Err(PackError::Cli(format!(
                            "unsupported ettin precision '{other}' (expected q4|i8|q4-hybrid)"
                        )));
                    }
                };
                i += 2;
            }
            other => {
                return Err(PackError::Cli(format!(
                    "unknown option '{other}' for pack ettin"
                )));
            }
        }
    }
    let st_bytes = fs::read(&rest[0])?;
    let tok_bytes = fs::read(&rest[1])?;
    let cfg_bytes = fs::read(&rest[2])?;
    let packed = pack_ettin(&st_bytes, &tok_bytes, &cfg_bytes, precision)?;
    write_packed_output(&rest[3], &packed, out)
}

fn cmd_pack_tinyclip<W: Write>(rest: &[String], out: &mut W) -> Result<bool, PackError> {
    if rest.len() < 3 {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack pack tinyclip <model.safetensors> <tokenizer.json> <out.tclip> [--precision q4|i8|q4-hybrid] [--activation gelu|quick-gelu]".into(),
        ));
    }
    let mut precision = TinyClipPackPrecision::Q4Group64;
    let mut activation = TinyClipActivation::Gelu;
    let mut i = 3usize;
    while i < rest.len() {
        match rest[i].as_str() {
            "--precision" => {
                let val = rest.get(i + 1).ok_or_else(|| {
                    PackError::Cli("--precision requires a value (q4|i8|q4-hybrid)".into())
                })?;
                precision = match val.as_str() {
                    "q4" => TinyClipPackPrecision::Q4Group64,
                    "i8" | "int8" | "q4-hybrid" | "hybrid" => TinyClipPackPrecision::Q4Hybrid,
                    other => {
                        return Err(PackError::Cli(format!(
                            "unsupported tinyclip precision '{other}' (expected q4|i8|q4-hybrid)"
                        )));
                    }
                };
                i += 2;
            }
            "--activation" => {
                let val = rest.get(i + 1).ok_or_else(|| {
                    PackError::Cli("--activation requires a value (gelu|quick-gelu)".into())
                })?;
                activation = match val.as_str() {
                    "gelu" => TinyClipActivation::Gelu,
                    "quick-gelu" | "quick_gelu" => TinyClipActivation::QuickGelu,
                    other => {
                        return Err(PackError::Cli(format!(
                            "unsupported tinyclip activation '{other}' (expected gelu|quick-gelu)"
                        )));
                    }
                };
                i += 2;
            }
            other => {
                return Err(PackError::Cli(format!(
                    "unknown option '{other}' for pack tinyclip"
                )));
            }
        }
    }
    let st_bytes = fs::read(&rest[0])?;
    let tok_bytes = fs::read(&rest[1])?;
    let packed = pack_tinyclip(&st_bytes, &tok_bytes, precision, activation)?;
    write_packed_output(&rest[2], &packed, out)
}

fn cmd_pack_opus_mt<W: Write>(rest: &[String], out: &mut W) -> Result<bool, PackError> {
    if rest.len() != 5 {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack pack opus-mt <model.safetensors> <vocab.json> <source.spm> <config.json> <out.omt>".into(),
        ));
    }
    let st_bytes = fs::read(&rest[0])?;
    let vocab_bytes = fs::read(&rest[1])?;
    let spm_bytes = fs::read(&rest[2])?;
    let cfg_bytes = fs::read(&rest[3])?;
    let packed = pack_opus_mt(&st_bytes, &vocab_bytes, &spm_bytes, &cfg_bytes)?;
    write_packed_output(&rest[4], &packed, out)
}

fn cmd_pack_depth_anything<W: Write>(rest: &[String], out: &mut W) -> Result<bool, PackError> {
    if rest.len() < 2 {
        return Err(PackError::Cli(
            "usage: tensa-zoo-pack pack depth-anything <model.safetensors> <out.dpt> [--precision q4|i8] [--conv-precision i8|fp16]".into(),
        ));
    }
    let mut vit_precision = DepthPackPrecision::Q4Group64;
    let mut conv_precision = DepthConvPackPrecision::Int8;
    let mut i = 2usize;
    while i < rest.len() {
        match rest[i].as_str() {
            "--precision" => {
                let val = rest
                    .get(i + 1)
                    .ok_or_else(|| PackError::Cli("--precision requires a value (q4|i8)".into()))?;
                vit_precision = match val.as_str() {
                    "q4" => DepthPackPrecision::Q4Group64,
                    "i8" | "int8" => DepthPackPrecision::Int8,
                    other => {
                        return Err(PackError::Cli(format!(
                            "unsupported depth-anything precision '{other}' (expected q4|i8)"
                        )));
                    }
                };
                i += 2;
            }
            "--conv-precision" => {
                let val = rest.get(i + 1).ok_or_else(|| {
                    PackError::Cli("--conv-precision requires a value (i8|fp16)".into())
                })?;
                conv_precision = match val.as_str() {
                    "i8" | "int8" => DepthConvPackPrecision::Int8,
                    "f16" | "fp16" => DepthConvPackPrecision::Fp16,
                    other => {
                        return Err(PackError::Cli(format!(
                            "unsupported depth-anything conv precision '{other}' (expected i8|fp16)"
                        )));
                    }
                };
                i += 2;
            }
            other => {
                return Err(PackError::Cli(format!(
                    "unknown option '{other}' for pack depth-anything"
                )));
            }
        }
    }
    let st_bytes = fs::read(&rest[0])?;
    let packed = pack_depth_anything(&st_bytes, vit_precision, conv_precision)?;
    write_packed_output(&rest[1], &packed, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_help_and_fetch_dry_run_work() -> Result<(), Box<dyn std::error::Error>> {
        let mut help_out = Vec::new();
        let ok = run(&["--help".into()], &mut help_out)?;
        assert!(ok);
        let help = String::from_utf8(help_out)?;
        for sub in [
            "fetch",
            "pack smollm2",
            "pack ettin",
            "pack tinyclip",
            "pack opus-mt",
            "pack depth-anything",
        ] {
            assert!(help.contains(sub), "USAGE missing '{sub}'");
        }

        let dir =
            std::env::temp_dir().join(format!("tensa_zoo_pack_cli_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let manifest_path = dir.join("manifest.json");
        let cached = b"cli-cached-blob";
        let hash = sha256_hex(cached);
        fs::write(dir.join("smollm2.sllm"), cached)?;
        fs::write(
            &manifest_path,
            format!(
                r#"{{ "version": 1, "files": {{ "smollm2.sllm": {{ "modelId": "smollm2", "bytes": {}, "sha256": "{}" }}, "ettin.ettin": {{ "modelId": "ettin", "bytes": 10, "sha256": "{}" }} }} }}"#,
                cached.len(),
                hash,
                hash
            ),
        )?;

        let mut out = Vec::new();
        let ok = run(
            &[
                "fetch".into(),
                manifest_path.to_string_lossy().into_owned(),
                dir.to_string_lossy().into_owned(),
                "--model".into(),
                "ettin".into(),
                "--base-url".into(),
                "https://example.test/models".into(),
                "--dry-run".into(),
            ],
            &mut out,
        )?;
        assert!(ok);
        let text = String::from_utf8(out)?;
        assert!(text.contains("[download] ettin.ettin"));
        assert!(text.contains("https://example.test/models/ettin.ettin"));
        assert!(!text.contains("smollm2.sllm"));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
