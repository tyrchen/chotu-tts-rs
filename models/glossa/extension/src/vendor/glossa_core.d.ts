export default function init(input?: {
  module_or_path?: WebAssembly.Module | string | URL | ArrayBuffer | Uint8Array;
}): Promise<unknown>;

export class WasmGlossa {
  constructor(glmBytes: Uint8Array, glxBytes: Uint8Array, vocabJson: string);
  static is_simd_enabled(): boolean;
  vocab_size(): number;
  lexicon_entries(): number;
  weight_memory_bytes(): number;
  set_term(source: string, target: string): void;
  clear_terms(): void;
  inspect_terms(text: string): string;
  token_count(text: string): number;
  translate(text: string): string;
  translate_with_mode(text: string, mode: string, usePrevContext: boolean): string;
  free(): void;
}
