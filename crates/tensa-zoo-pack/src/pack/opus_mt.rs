//! Pure-Rust Safetensors + `vocab.json` + SentencePiece `source.spm` + `config.json` -> `.omt`
//! (`OMT1` v1 Q4Group64) packer matching `models/opus-mt/core/src/engine.rs` and
//! `models/opus-mt/web/scripts/convert-safetensors.ts`.

use std::collections::BTreeMap;

use crate::error::PackError;
use crate::json::JsonValue;
use crate::pack::{
    get_ln_pair, json_opt_bool, json_opt_u32, json_req_usize, parse_json_object, push_f16_slice,
    push_f32, push_f32_slice, push_q4_group64, push_string_u16, push_u16, push_u32, push_u32_raw,
    tensor_f32_checked,
};
use crate::safetensors::SafetensorsFile;

/// Minimal zero-dependency Protocol Buffers binary wire-format reader matching
/// `crates/tensa-zoo-rt/web/pack-utils.ts`'s `ProtoReader`.
#[derive(Debug)]
struct ProtoReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn has_more(&self) -> bool {
        self.pos < self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64, PackError> {
        let mut res = 0u64;
        let mut shift = 0u32;
        while self.pos < self.buf.len() {
            let byte = self.buf[self.pos];
            self.pos += 1;
            if shift >= 64 {
                return Err(PackError::Format("protobuf varint overflow".into()));
            }
            res |= u64::from(byte & 0x7f) << shift;
            if (byte & 0x80) == 0 {
                return Ok(res);
            }
            shift += 7;
        }
        Err(PackError::Format(
            "unexpected EOF reading protobuf varint".into(),
        ))
    }

    fn read_tag(&mut self) -> Result<(u32, u8), PackError> {
        let tag = self.read_varint()?;
        let field_number = u32::try_from(tag >> 3)
            .map_err(|_| PackError::Format("protobuf field number overflow".into()))?;
        let wire_type = (tag & 0x07) as u8;
        Ok((field_number, wire_type))
    }

    fn read_fixed32(&mut self) -> Result<[u8; 4], PackError> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| PackError::Format("protobuf fixed32 offset overflow".into()))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| PackError::Format("unexpected EOF reading protobuf fixed32".into()))?;
        self.pos = end;
        Ok([slice[0], slice[1], slice[2], slice[3]])
    }

    fn read_f32(&mut self) -> Result<f32, PackError> {
        Ok(f32::from_le_bytes(self.read_fixed32()?))
    }

    fn read_length_delimited(&mut self) -> Result<&'a [u8], PackError> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| PackError::Format("protobuf length-delimited size overflow".into()))?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| PackError::Format("protobuf length-delimited offset overflow".into()))?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| {
            PackError::Format(format!(
                "truncated protobuf length-delimited field ({len} bytes)"
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_string(&mut self) -> Result<&'a str, PackError> {
        let raw = self.read_length_delimited()?;
        core::str::from_utf8(raw)
            .map_err(|_| PackError::Format("protobuf string field is not valid UTF-8".into()))
    }

    fn skip_field(&mut self, wire_type: u8) -> Result<(), PackError> {
        match wire_type {
            0 => {
                let _ = self.read_varint()?;
                Ok(())
            }
            1 => {
                let end = self
                    .pos
                    .checked_add(8)
                    .ok_or_else(|| PackError::Format("protobuf fixed64 offset overflow".into()))?;
                if end > self.buf.len() {
                    return Err(PackError::Format(
                        "unexpected EOF skipping protobuf fixed64".into(),
                    ));
                }
                self.pos = end;
                Ok(())
            }
            2 => {
                let _ = self.read_length_delimited()?;
                Ok(())
            }
            5 => {
                let _ = self.read_fixed32()?;
                Ok(())
            }
            other => Err(PackError::Format(format!(
                "unsupported protobuf wire type {other}"
            ))),
        }
    }
}

struct SpmPiece {
    piece: String,
    score: f32,
    piece_type: u64,
}

/// Parses SentencePiece `ModelProto` wire format:
/// repeated field 1: `SentencePiece { 1: string piece, 2: float score, 3: enum Type type }`.
fn parse_sentencepiece_proto(buf: &[u8]) -> Result<Vec<SpmPiece>, PackError> {
    let mut pieces = Vec::new();
    let mut reader = ProtoReader::new(buf);
    while reader.has_more() {
        let (field, wire) = reader.read_tag()?;
        if field == 1 && wire == 2 {
            let sub_bytes = reader.read_length_delimited()?;
            let mut sub = ProtoReader::new(sub_bytes);
            let mut piece = String::new();
            let mut score = 0.0f32;
            let mut piece_type = 1u64;
            while sub.has_more() {
                let (sf, sw) = sub.read_tag()?;
                match (sf, sw) {
                    (1, 2) => piece = sub.read_string()?.to_owned(),
                    (2, 5) => score = sub.read_f32()?,
                    (3, 0) => piece_type = sub.read_varint()?,
                    _ => sub.skip_field(sw)?,
                }
            }
            pieces.push(SpmPiece {
                piece,
                score,
                piece_type,
            });
        } else {
            reader.skip_field(wire)?;
        }
    }
    Ok(pieces)
}

fn push_marian_linear(
    out: &mut Vec<u8>,
    st: &SafetensorsFile<'_>,
    base: &str,
    rows: usize,
    cols: usize,
) -> Result<(), PackError> {
    let w = st.tensor_f32(&format!("{base}.weight"))?;
    let b = tensor_f32_checked(st, &format!("{base}.bias"), rows, "opus-mt")?;
    push_q4_group64(out, &w, rows, cols, "opus-mt")?;
    push_f32_slice(out, &b);
    Ok(())
}

/// Packs a Hugging Face MarianMT (`Helsinki-NLP/opus-mt-en-zh`) Safetensors archive,
/// `vocab.json`, SentencePiece `source.spm`, and `config.json` into an `OMT1` v1 Q4Group64
/// binary checkpoint matching `models/opus-mt/core/src/engine.rs`.
pub fn pack_opus_mt(
    safetensors_bytes: &[u8],
    vocab_json_bytes: &[u8],
    source_spm_bytes: &[u8],
    config_json_bytes: &[u8],
) -> Result<Vec<u8>, PackError> {
    let cfg = parse_json_object(config_json_bytes, "opus-mt: config.json")?;
    let vocab_obj = parse_json_object(vocab_json_bytes, "opus-mt: vocab.json")?;

    let vocab_size = json_req_usize(&cfg, "vocab_size", "opus-mt")?;
    let max_pos = json_req_usize(&cfg, "max_position_embeddings", "opus-mt")?;
    let d_model = json_req_usize(&cfg, "d_model", "opus-mt")?;
    let enc_layers = json_req_usize(&cfg, "encoder_layers", "opus-mt")?;
    let dec_layers = json_req_usize(&cfg, "decoder_layers", "opus-mt")?;
    let num_heads = json_req_usize(&cfg, "encoder_attention_heads", "opus-mt")?;
    let ffn_dim = json_req_usize(&cfg, "encoder_ffn_dim", "opus-mt")?;

    if vocab_size == 0
        || max_pos == 0
        || d_model == 0
        || enc_layers == 0
        || dec_layers == 0
        || num_heads == 0
        || ffn_dim == 0
        || !d_model.is_multiple_of(num_heads)
    {
        return Err(PackError::Quant(
            "opus-mt: invalid model hyperparameters in config.json".into(),
        ));
    }

    let mut vocab: BTreeMap<String, u32> = BTreeMap::new();
    let mut id_to_piece = vec![String::new(); vocab_size];
    for (piece, val) in vocab_obj {
        if let Some(id) = val.as_usize()
            && id < vocab_size
        {
            id_to_piece[id] = piece.clone();
            vocab.insert(piece, id as u32);
        }
    }

    let eos_id = json_opt_u32(&cfg, "eos_token_id", 0);
    let unk_id = vocab.get("<unk>").copied().unwrap_or(1);
    let default_pad = u32::try_from(vocab_size.saturating_sub(1)).unwrap_or(0);
    let pad_id = json_opt_u32(&cfg, "pad_token_id", default_pad);
    let dec_start_id = json_opt_u32(&cfg, "decoder_start_token_id", pad_id);

    let scale_emb = json_opt_bool(&cfg, "scale_embedding", true);
    let is_swish = cfg
        .get("activation_function")
        .and_then(JsonValue::as_str)
        .unwrap_or("swish")
        .eq_ignore_ascii_case("swish");
    let flags = usize::from(scale_emb) | (usize::from(is_swish) << 1);

    // Parse source SentencePiece Unigram pieces and map to vocab.json IDs
    let raw_src_pieces = parse_sentencepiece_proto(source_spm_bytes)?;
    let mut src_entries: Vec<(String, f32, u32)> = Vec::new();
    for sp in raw_src_pieces {
        if sp.piece_type != 1 || sp.piece.is_empty() {
            continue;
        }
        if let Some(&id) = vocab.get(&sp.piece) {
            src_entries.push((sp.piece, sp.score, id));
        }
    }

    let st = SafetensorsFile::parse(safetensors_bytes)?;

    let mut out = Vec::new();
    // Header (44 bytes)
    out.extend_from_slice(b"OMT1");
    push_u16(&mut out, 1, "version")?;
    push_u16(&mut out, 3, "precision")?; // Q4Group64
    push_u32(&mut out, vocab_size, "vocab_size")?;
    push_u16(&mut out, max_pos, "max_pos")?;
    push_u16(&mut out, d_model, "d_model")?;
    push_u16(&mut out, enc_layers, "enc_layers")?;
    push_u16(&mut out, dec_layers, "dec_layers")?;
    push_u16(&mut out, num_heads, "num_heads")?;
    push_u16(&mut out, ffn_dim, "ffn_dim")?;
    push_u32_raw(&mut out, eos_id);
    push_u32_raw(&mut out, unk_id);
    push_u32_raw(&mut out, pad_id);
    push_u32_raw(&mut out, dec_start_id);
    push_u16(&mut out, flags, "flags")?;
    push_u16(&mut out, 0, "reserved")?;
    push_f32(&mut out, 1e-5);

    // Tokenizer section: source Unigram pieces + target vocab pieces
    push_u32(&mut out, src_entries.len(), "src_piece_count")?;
    for (piece, score, id) in &src_entries {
        push_string_u16(&mut out, piece, "src_piece")?;
        push_f32(&mut out, *score);
        push_u32_raw(&mut out, *id);
    }
    push_u32(&mut out, vocab_size, "vocab_len")?;
    for piece in &id_to_piece {
        push_string_u16(&mut out, piece, "vocab_piece")?;
    }

    // Shared embeddings + sinusoidal position table + final_logits_bias
    let shared_w = st.tensor_f32("model.shared.weight")?;
    push_q4_group64(&mut out, &shared_w, vocab_size, d_model, "opus-mt")?;
    let pos_w = tensor_f32_checked(
        &st,
        "model.encoder.embed_positions.weight",
        max_pos * d_model,
        "opus-mt",
    )?;
    push_f16_slice(&mut out, &pos_w);
    let final_bias = tensor_f32_checked(&st, "final_logits_bias", vocab_size, "opus-mt")?;
    push_f16_slice(&mut out, &final_bias);

    // Encoder layers
    for l in 0..enc_layers {
        let p = format!("model.encoder.layers.{l}");
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            push_marian_linear(
                &mut out,
                &st,
                &format!("{p}.self_attn.{proj}"),
                d_model,
                d_model,
            )?;
        }
        let (sln_w, sln_b) = get_ln_pair(&st, &format!("{p}.self_attn_layer_norm"), d_model)?;
        push_f32_slice(&mut out, &sln_w);
        push_f32_slice(&mut out, &sln_b);
        push_marian_linear(&mut out, &st, &format!("{p}.fc1"), ffn_dim, d_model)?;
        push_marian_linear(&mut out, &st, &format!("{p}.fc2"), d_model, ffn_dim)?;
        let (fln_w, fln_b) = get_ln_pair(&st, &format!("{p}.final_layer_norm"), d_model)?;
        push_f32_slice(&mut out, &fln_w);
        push_f32_slice(&mut out, &fln_b);
    }

    // Decoder layers
    for l in 0..dec_layers {
        let p = format!("model.decoder.layers.{l}");
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            push_marian_linear(
                &mut out,
                &st,
                &format!("{p}.self_attn.{proj}"),
                d_model,
                d_model,
            )?;
        }
        let (sln_w, sln_b) = get_ln_pair(&st, &format!("{p}.self_attn_layer_norm"), d_model)?;
        push_f32_slice(&mut out, &sln_w);
        push_f32_slice(&mut out, &sln_b);
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            push_marian_linear(
                &mut out,
                &st,
                &format!("{p}.encoder_attn.{proj}"),
                d_model,
                d_model,
            )?;
        }
        let (cln_w, cln_b) = get_ln_pair(&st, &format!("{p}.encoder_attn_layer_norm"), d_model)?;
        push_f32_slice(&mut out, &cln_w);
        push_f32_slice(&mut out, &cln_b);
        push_marian_linear(&mut out, &st, &format!("{p}.fc1"), ffn_dim, d_model)?;
        push_marian_linear(&mut out, &st, &format!("{p}.fc2"), d_model, ffn_dim)?;
        let (fln_w, fln_b) = get_ln_pair(&st, &format!("{p}.final_layer_norm"), d_model)?;
        push_f32_slice(&mut out, &fln_w);
        push_f32_slice(&mut out, &fln_b);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::inspect_bytes;
    use crate::pack::det_vec;
    use crate::safetensors::write_safetensors_f32;
    use opus_mt_core::OpusMtEngine;

    fn encode_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn encode_synthetic_spm(pieces: &[(&str, f32, u64)]) -> Vec<u8> {
        let mut model = Vec::new();
        for &(piece, score, ptype) in pieces {
            let mut sub = Vec::new();
            // field 1, wire 2 (string piece)
            encode_varint(&mut sub, (1 << 3) | 2);
            encode_varint(&mut sub, piece.len() as u64);
            sub.extend_from_slice(piece.as_bytes());
            // field 2, wire 5 (float32 score)
            encode_varint(&mut sub, (2 << 3) | 5);
            sub.extend_from_slice(&score.to_le_bytes());
            // field 3, wire 0 (enum type)
            encode_varint(&mut sub, 3 << 3);
            encode_varint(&mut sub, ptype);

            // outer field 1, wire 2 (SentencePiece submessage)
            encode_varint(&mut model, (1 << 3) | 2);
            encode_varint(&mut model, sub.len() as u64);
            model.extend_from_slice(&sub);
        }
        model
    }

    #[test]
    fn end_to_end_opus_mt_safetensors_to_engine_translate() -> Result<(), Box<dyn std::error::Error>>
    {
        let vocab_size = 12usize;
        let max_pos = 16usize;
        let d_model = 64usize;
        let enc_layers = 1usize;
        let dec_layers = 1usize;
        let num_heads = 2usize;
        let ffn_dim = 128usize;

        let config_json = format!(
            r#"{{
              "vocab_size": {vocab_size},
              "max_position_embeddings": {max_pos},
              "d_model": {d_model},
              "encoder_layers": {enc_layers},
              "decoder_layers": {dec_layers},
              "encoder_attention_heads": {num_heads},
              "encoder_ffn_dim": {ffn_dim},
              "eos_token_id": 0,
              "pad_token_id": 11,
              "decoder_start_token_id": 11,
              "scale_embedding": true,
              "activation_function": "swish"
            }}"#
        );

        let vocab_json = r#"{
          "</s>": 0,
          "<unk>": 1,
          "\u2581hello": 2,
          "\u2581world": 3,
          "\u2581": 4,
          "h": 5,
          "e": 6,
          "l": 7,
          "o": 8,
          "\u2581你好": 9,
          "世界": 10,
          "<pad>": 11
        }"#;

        let spm_bytes = encode_synthetic_spm(&[
            ("</s>", 0.0, 3), // CONTROL -> skipped in src_entries
            ("<unk>", 0.0, 2),
            ("\u{2581}hello", -1.5, 1),
            ("\u{2581}world", -2.0, 1),
            ("\u{2581}", -4.0, 1),
        ]);

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "model.shared.weight".into(),
                vec![vocab_size, d_model],
                det_vec(vocab_size * d_model, 1, 0.15),
            ),
            (
                "model.encoder.embed_positions.weight".into(),
                vec![max_pos, d_model],
                det_vec(max_pos * d_model, 2, 0.05),
            ),
            (
                "final_logits_bias".into(),
                vec![1, vocab_size],
                vec![0.0; vocab_size],
            ),
        ];

        for l in 0..enc_layers {
            let p = format!("model.encoder.layers.{l}");
            for (idx, proj) in ["q_proj", "k_proj", "v_proj", "out_proj"]
                .iter()
                .enumerate()
            {
                owned.push((
                    format!("{p}.self_attn.{proj}.weight"),
                    vec![d_model, d_model],
                    det_vec(d_model * d_model, 10 + idx, 0.1),
                ));
                owned.push((
                    format!("{p}.self_attn.{proj}.bias"),
                    vec![d_model],
                    vec![0.0; d_model],
                ));
            }
            owned.push((
                format!("{p}.self_attn_layer_norm.weight"),
                vec![d_model],
                vec![1.0; d_model],
            ));
            owned.push((
                format!("{p}.self_attn_layer_norm.bias"),
                vec![d_model],
                vec![0.0; d_model],
            ));
            owned.push((
                format!("{p}.fc1.weight"),
                vec![ffn_dim, d_model],
                det_vec(ffn_dim * d_model, 20, 0.1),
            ));
            owned.push((format!("{p}.fc1.bias"), vec![ffn_dim], vec![0.0; ffn_dim]));
            owned.push((
                format!("{p}.fc2.weight"),
                vec![d_model, ffn_dim],
                det_vec(d_model * ffn_dim, 21, 0.1),
            ));
            owned.push((format!("{p}.fc2.bias"), vec![d_model], vec![0.0; d_model]));
            owned.push((
                format!("{p}.final_layer_norm.weight"),
                vec![d_model],
                vec![1.0; d_model],
            ));
            owned.push((
                format!("{p}.final_layer_norm.bias"),
                vec![d_model],
                vec![0.0; d_model],
            ));
        }

        for l in 0..dec_layers {
            let p = format!("model.decoder.layers.{l}");
            for (attn, seed_base) in [("self_attn", 30usize), ("encoder_attn", 40usize)] {
                for (idx, proj) in ["q_proj", "k_proj", "v_proj", "out_proj"]
                    .iter()
                    .enumerate()
                {
                    owned.push((
                        format!("{p}.{attn}.{proj}.weight"),
                        vec![d_model, d_model],
                        det_vec(d_model * d_model, seed_base + idx, 0.1),
                    ));
                    owned.push((
                        format!("{p}.{attn}.{proj}.bias"),
                        vec![d_model],
                        vec![0.0; d_model],
                    ));
                }
                owned.push((
                    format!("{p}.{attn}_layer_norm.weight"),
                    vec![d_model],
                    vec![1.0; d_model],
                ));
                owned.push((
                    format!("{p}.{attn}_layer_norm.bias"),
                    vec![d_model],
                    vec![0.0; d_model],
                ));
            }
            owned.push((
                format!("{p}.fc1.weight"),
                vec![ffn_dim, d_model],
                det_vec(ffn_dim * d_model, 50, 0.1),
            ));
            owned.push((format!("{p}.fc1.bias"), vec![ffn_dim], vec![0.0; ffn_dim]));
            owned.push((
                format!("{p}.fc2.weight"),
                vec![d_model, ffn_dim],
                det_vec(d_model * ffn_dim, 51, 0.1),
            ));
            owned.push((format!("{p}.fc2.bias"), vec![d_model], vec![0.0; d_model]));
            owned.push((
                format!("{p}.final_layer_norm.weight"),
                vec![d_model],
                vec![1.0; d_model],
            ));
            owned.push((
                format!("{p}.final_layer_norm.bias"),
                vec![d_model],
                vec![0.0; d_model],
            ));
        }

        let refs: Vec<(&str, &[usize], &[f32])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
            .collect();
        let st_bytes = write_safetensors_f32(&refs, None)?;

        let omt_bytes = pack_opus_mt(
            &st_bytes,
            vocab_json.as_bytes(),
            &spm_bytes,
            config_json.as_bytes(),
        )?;
        let info = inspect_bytes(&omt_bytes)?;
        assert_eq!(info.format, "OMT1");
        assert_eq!(info.model, "opus-mt");
        assert_eq!(info.precision, "Q4Group64");

        let eng = OpusMtEngine::from_bytes(&omt_bytes)?;
        assert_eq!(eng.vocab_size(), vocab_size);
        assert_eq!(eng.max_position_embeddings(), max_pos);

        let src_ids = eng.encode_source("hello world");
        assert_eq!(src_ids, vec![2, 3, 0]);

        let out = eng.translate_with_options("hello world", 4, 1);
        assert_eq!(out.source_token_ids, vec![2, 3, 0]);
        assert!(out.target_token_ids.len() <= 4);
        Ok(())
    }
}
