.PHONY: check check-chotu check-tinyasr check-vad check-glossa check-train check-native-ffi check-release pack-inspect test clippy fmt \
	build-wasm build-asr-wasm build-vad-wasm build-bge-wasm build-modnet-wasm \
	build-gtcrn-wasm build-smart-turn-wasm build-yolox-wasm build-depth-wasm \
	build-tinyclip-wasm build-chronos-wasm build-mobilesam-wasm build-ppocr-wasm \
	build-tinystories-wasm build-realesrgan-wasm build-campplus-wasm build-yunet-wasm \
	build-rtmpose-wasm build-ced-wasm build-snac-wasm build-minilm-wasm build-ettin-wasm \
	build-openwakeword-wasm build-smollm2-wasm build-opus-mt-wasm build-glossa-wasm \
	build-all-wasm build-rt-web build-all-web build-studio studio studio-dev demo demo-tinyasr \
	pack-lexicon fetch-weights fetch-all-weights publish-crate pack-npm-dry-run

WASM_BINDGEN ?= wasm-bindgen
STUDIO_VENDOR := studio/public/vendor
STUDIO_MODELS := studio/public/models
TARGET_DIR := $(shell cargo metadata --format-version 1 --no-deps | bun -e 'const m = JSON.parse(await Bun.stdin.text()); console.log(m.target_directory);')

ALL_MODEL_DIRS := \
	chotu-tts tinyasr silero-vad bge-zh modnet gtcrn smart-turn yolox-nano depth-anything \
	tinyclip chronos-bolt mobilesam pp-ocrv5 tinystories realesrgan campplus yunet \
	rtmpose ced-tiny snac minilm-reranker ettin openwakeword smollm2 opus-mt glossa

ALL_WASM_CRATES := \
	tensa-zoo-rt chotu-tts-core tinyasr-core silero-vad-core bge-zh-core modnet-core \
	gtcrn-core smart-turn-core yolox-nano-core depth-anything-core \
	tinyclip-core chronos-bolt-core mobilesam-core pp-ocrv5-core \
	tinystories-core realesrgan-core campplus-core yunet-core \
	rtmpose-core ced-tiny-core snac-core minilm-reranker-core ettin-core \
	openwakeword-core smollm2-core opus-mt-core glossa-core

define build_wasm_single
	RUSTFLAGS="-C target-feature=+simd128 -C panic=abort -C opt-level=$(4)" \
		cargo build --release --target wasm32-unknown-unknown -p $(1) --features wasm
	mkdir -p models/$(2)/web/wasm $(STUDIO_VENDOR)
	$(WASM_BINDGEN) $(TARGET_DIR)/wasm32-unknown-unknown/release/$(3).wasm \
		--out-dir models/$(2)/web/wasm --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O$(4) --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			models/$(2)/web/wasm/$(3)_bg.wasm -o models/$(2)/web/wasm/$(3)_bg.opt.wasm && \
		mv models/$(2)/web/wasm/$(3)_bg.opt.wasm models/$(2)/web/wasm/$(3)_bg.wasm; \
	fi
	cp models/$(2)/web/wasm/$(3).js models/$(2)/web/wasm/$(3)_bg.wasm $(STUDIO_VENDOR)/
	ls -lh models/$(2)/web/wasm/$(3)_bg.wasm models/$(2)/web/wasm/$(3).js
endef

define build_wasm_dual
	$(call build_wasm_single,$(1),$(2),$(3),3)
	RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd -C panic=abort -C opt-level=3" \
		cargo build --release --target wasm32-unknown-unknown -p $(1) --features wasm
	$(WASM_BINDGEN) $(TARGET_DIR)/wasm32-unknown-unknown/release/$(3).wasm \
		--out-dir models/$(2)/web/wasm/relaxed --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O3 --enable-simd --enable-relaxed-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			models/$(2)/web/wasm/relaxed/$(3)_bg.wasm -o models/$(2)/web/wasm/$(3)_relaxed_bg.wasm; \
	else \
		cp models/$(2)/web/wasm/relaxed/$(3)_bg.wasm models/$(2)/web/wasm/$(3)_relaxed_bg.wasm; \
	fi
	rm -rf models/$(2)/web/wasm/relaxed
	cp models/$(2)/web/wasm/$(3)_relaxed_bg.wasm $(STUDIO_VENDOR)/
	ls -lh models/$(2)/web/wasm/$(3)_relaxed_bg.wasm
endef

fmt:
	cargo fmt --all -- --check
	cargo fmt --manifest-path models/chotu-tts/train/Cargo.toml -- --check
	cargo fmt --manifest-path models/tinyasr/train/Cargo.toml -- --check
	cargo fmt --manifest-path models/glossa/train/Cargo.toml -- --check
	cargo fmt --manifest-path sdk/native/Cargo.toml -- --check

clippy:
	cargo clippy --workspace --all-targets -- -D warnings
	@set -e; for crate in $(ALL_WASM_CRATES); do \
		echo "clippy wasm32: $$crate"; \
		cargo clippy --target wasm32-unknown-unknown -p $$crate --features wasm -- -D warnings; \
	done

test:
	cargo test --workspace --release
	cd crates/tensa-zoo-rt/web && bun test
	@set -e; for m in $(ALL_MODEL_DIRS); do \
		echo "bun test: models/$$m/web"; \
		(cd models/$$m/web && bun test); \
	done

build-wasm:
	$(call build_wasm_single,chotu-tts-core,chotu-tts,chotu_tts_core,s)

build-asr-wasm:
	$(call build_wasm_dual,tinyasr-core,tinyasr,tinyasr_core)

build-vad-wasm:
	$(call build_wasm_single,silero-vad-core,silero-vad,silero_vad_core,s)

build-bge-wasm:
	$(call build_wasm_dual,bge-zh-core,bge-zh,bge_zh_core)

build-modnet-wasm:
	$(call build_wasm_dual,modnet-core,modnet,modnet_core)

build-gtcrn-wasm:
	$(call build_wasm_single,gtcrn-core,gtcrn,gtcrn_core,s)

build-smart-turn-wasm:
	$(call build_wasm_dual,smart-turn-core,smart-turn,smart_turn_core)

build-yolox-wasm:
	$(call build_wasm_dual,yolox-nano-core,yolox-nano,yolox_nano_core)

build-depth-wasm:
	$(call build_wasm_dual,depth-anything-core,depth-anything,depth_anything_core)

build-tinyclip-wasm:
	$(call build_wasm_dual,tinyclip-core,tinyclip,tinyclip_core)

build-chronos-wasm:
	$(call build_wasm_dual,chronos-bolt-core,chronos-bolt,chronos_bolt_core)

build-mobilesam-wasm:
	$(call build_wasm_dual,mobilesam-core,mobilesam,mobilesam_core)

build-ppocr-wasm:
	$(call build_wasm_dual,pp-ocrv5-core,pp-ocrv5,pp_ocrv5_core)

build-tinystories-wasm:
	$(call build_wasm_dual,tinystories-core,tinystories,tinystories_core)

build-realesrgan-wasm:
	$(call build_wasm_dual,realesrgan-core,realesrgan,realesrgan_core)

build-campplus-wasm:
	$(call build_wasm_dual,campplus-core,campplus,campplus_core)

build-yunet-wasm:
	$(call build_wasm_single,yunet-core,yunet,yunet_core,s)

build-rtmpose-wasm:
	$(call build_wasm_dual,rtmpose-core,rtmpose,rtmpose_core)

build-ced-wasm:
	$(call build_wasm_dual,ced-tiny-core,ced-tiny,ced_tiny_core)

build-snac-wasm:
	$(call build_wasm_dual,snac-core,snac,snac_core)

build-minilm-wasm:
	$(call build_wasm_dual,minilm-reranker-core,minilm-reranker,minilm_reranker_core)

build-ettin-wasm:
	$(call build_wasm_dual,ettin-core,ettin,ettin_core)

build-openwakeword-wasm:
	$(call build_wasm_dual,openwakeword-core,openwakeword,openwakeword_core)

build-smollm2-wasm:
	$(call build_wasm_dual,smollm2-core,smollm2,smollm2_core)

build-opus-mt-wasm:
	$(call build_wasm_dual,opus-mt-core,opus-mt,opus_mt_core)

build-glossa-wasm:
	$(call build_wasm_dual,glossa-core,glossa,glossa_core)

build-all-wasm: \
	build-wasm build-asr-wasm build-vad-wasm build-bge-wasm build-modnet-wasm \
	build-gtcrn-wasm build-smart-turn-wasm build-yolox-wasm build-depth-wasm \
	build-tinyclip-wasm build-chronos-wasm build-mobilesam-wasm build-ppocr-wasm \
	build-tinystories-wasm build-realesrgan-wasm build-campplus-wasm build-yunet-wasm \
	build-rtmpose-wasm build-ced-wasm build-snac-wasm build-minilm-wasm build-ettin-wasm \
	build-openwakeword-wasm build-smollm2-wasm build-opus-mt-wasm build-glossa-wasm

build-rt-web:
	cd crates/tensa-zoo-rt/web && bun install
	cd crates/tensa-zoo-rt/web && bun run typecheck && bun run build

build-all-web: build-rt-web
	@set -e; for m in $(ALL_MODEL_DIRS); do \
		echo "web build: models/$$m/web"; \
		(cd models/$$m/web && (bun install --frozen-lockfile || bun install) && bun run typecheck && bun run build); \
	done

build-studio:
	cd studio && bun install --frozen-lockfile || bun install
	cd studio && bun run build

check-chotu:
	cargo clippy -p chotu-tts-core --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p chotu-tts-core --features wasm -- -D warnings
	cargo test -p chotu-tts-core
	cd models/chotu-tts/web && bun run typecheck && bun test && bun run build

check-tinyasr:
	cargo clippy -p tinyasr-core --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p tinyasr-core --features wasm -- -D warnings
	cargo test -p tinyasr-core
	cd models/tinyasr/web && bun run typecheck && bun test && bun run build

check-vad:
	cargo clippy -p silero-vad-core --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p silero-vad-core --features wasm -- -D warnings
	cargo test -p silero-vad-core
	cd models/silero-vad/web && bun run typecheck && bun test && bun run build

check-glossa:
	cargo clippy -p glossa-core --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p glossa-core --features wasm -- -D warnings
	cargo test -p glossa-core --release
	cd models/glossa/web && (bun install --frozen-lockfile || bun install) && bun run typecheck && bun test && bun run build

check-train:
	cargo clippy --manifest-path models/chotu-tts/train/Cargo.toml --all-targets -- -D warnings
	cargo test --release --manifest-path models/chotu-tts/train/Cargo.toml
	cargo clippy --manifest-path models/tinyasr/train/Cargo.toml --all-targets -- -D warnings
	cargo test --release --manifest-path models/tinyasr/train/Cargo.toml
	cargo clippy --manifest-path models/glossa/train/Cargo.toml --all-targets -- -D warnings
	cargo test --release --manifest-path models/glossa/train/Cargo.toml

check-native-ffi:
	cargo clippy --manifest-path sdk/native/Cargo.toml --all-targets -- -D warnings
	cargo test --release --manifest-path sdk/native/Cargo.toml
	cargo build --release --manifest-path sdk/native/Cargo.toml
	@set -e; \
		FFI_TARGET=$$(cargo metadata --manifest-path sdk/native/Cargo.toml --format-version 1 --no-deps | bun -e 'const m = JSON.parse(await Bun.stdin.text()); console.log(m.target_directory);'); \
		SMOKE_BIN="$$FFI_TARGET/release/c_api_smoke"; \
		cc -std=c99 -Wall -Wextra -Werror -I sdk/native/include \
			sdk/native/tests/c_api_smoke.c \
			"$$FFI_TARGET/release/libtensa_zoo_ffi.a" \
			-lpthread -ldl -lm -o "$$SMOKE_BIN"; \
		"$$SMOKE_BIN" "$(STUDIO_MODELS)"; \
		if command -v swiftc >/dev/null 2>&1; then \
			swiftc -typecheck sdk/native/swift/Sources/TensaZoo/TensaZoo.swift \
				-I sdk/native/swift/Sources/CTensaZoo -warnings-as-errors; \
			echo "[Swift] swiftc -typecheck: PASS"; \
		fi

pack-lexicon:
	bun models/chotu-tts/web/scripts/pack-lexicon.ts

HF_MODELS_BASE ?= https://huggingface.co/mlpupil/tensa-zoo-models/resolve/main
ALL_HF_MODEL_FILES := \
	bge_small_zh_v15_q4.bge \
	campplus_voxceleb_i8.camp \
	ced_tiny_q4.ced \
	chronos_bolt_tiny_q4.cbolt \
	depth_anything_v2_small_q4.dpt \
	ettin_encoder_17m_q4.ettin \
	glossa_en2zh_v5_5.glx \
	glossa_en2zh_v5_q4_mixed.glm \
	glossa_vocab_32k.json \
	gtcrn_fp16.gtcrn \
	minilm_l6_reranker_q4.rerank \
	mobilesam_q4.msam \
	modnet_i8.mnet \
	openwakeword_v01_i8.oww \
	opus_mt_en_zh_q4.omt \
	pp_ocrv5_mobile_i8.pocr \
	realesrgan_general_x4v3_i8.esr \
	rtmpose_t_i8.rpose \
	silero_vad_v5_fp16.svad \
	silero_vad_v5_i8.svad \
	smart_turn_v3_q4.sturn \
	smollm2_135m_instruct_q4.sllm \
	snac_24khz_i8.snac \
	tinyasr_zh_rvq3b.tzf.gz \
	tinyasr_zh_mixed23b.tzf.gz \
	tinyclip_vit8m_q4.tclip \
	tinystories_33m_q4.tllm \
	yolox_nano_i8.yolox \
	yunet_2023mar_fp16.ynet

fetch-weights:
	mkdir -p $(STUDIO_MODELS)
	curl -fsSL https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_i8.ctts \
		-o $(STUDIO_MODELS)/chotu_v0_3_stream_i8.ctts
	curl -fsSL https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_fp32.ctts \
		-o $(STUDIO_MODELS)/chotu_v0_3_stream_fp32.ctts

fetch-all-weights: fetch-weights
	mkdir -p $(STUDIO_MODELS)
	@set -e; for f in $(ALL_HF_MODEL_FILES); do \
		echo "Fetching $$f..."; \
		curl -fsSL "$(HF_MODELS_BASE)/$$f" -o "$(STUDIO_MODELS)/$$f"; \
	done

studio: build-all-wasm build-studio
	bun studio/serve.ts

studio-dev:
	cd studio && bun run dev

demo: studio

demo-tinyasr: studio

check: fmt clippy build-all-web build-studio test

publish-crate:
	cargo publish -p tensa-zoo-rt
	cargo publish -p tensa-zoo-pack
	cargo publish -p chotu-tts-core

check-release:
	cargo package --allow-dirty -p tensa-zoo-rt -p tensa-zoo-pack
	cargo test -p tensa-zoo-pack

TOP_NPM_MODEL_DIRS := silero-vad gtcrn openwakeword yunet bge-zh pp-ocrv5

pack-npm-dry-run: build-rt-web build-vad-wasm build-gtcrn-wasm build-openwakeword-wasm build-yunet-wasm build-bge-wasm build-ppocr-wasm
	@set -e; for m in $(TOP_NPM_MODEL_DIRS); do \
		echo "=== npm pack --dry-run: models/$$m/web ==="; \
		cp LICENSE NOTICE "models/$$m/web/"; \
		(cd "models/$$m/web" && (bun install --frozen-lockfile || bun install) && bun run typecheck && bun test && bun run build && npm pack --dry-run); \
	done

pack-inspect:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make pack-inspect FILE=path/to/model.tzf"; \
		exit 1; \
	fi
	cargo run --release -p tensa-zoo-pack -- inspect "$(FILE)"
