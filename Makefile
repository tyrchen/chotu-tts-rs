WASM_BINDGEN ?= wasm-bindgen
STUDIO_VENDOR := studio/public/vendor
STUDIO_MODELS := studio/public/models
TARGET_DIR := $(shell cargo metadata --format-version 1 --no-deps | bun -e 'const m = JSON.parse(await Bun.stdin.text()); console.log(m.target_directory);')

ALL_MODEL_DIRS := \
	chotu-tts tinyasr moonshine-tiny silero-vad bge-zh modnet gtcrn smart-turn yolox-nano depth-anything \
	tinyclip chronos-bolt mobilesam pp-ocrv5 tinystories realesrgan campplus yunet \
	rtmpose ced-tiny snac minilm-reranker ettin openwakeword smollm2 smolvlm opus-mt glossa \
	openmed-pii

ALL_WASM_CRATES := tensa-zoo-rt $(addsuffix -core,$(ALL_MODEL_DIRS))
TRAIN_CRATES := chotu-tts tinyasr glossa

# Parameterized WASM build table: <target>:<model-dir>:<opt-level>:<single|dual>
WASM_BUILD_SPECS := \
	build-wasm:chotu-tts:s:single \
	build-asr-wasm:tinyasr:3:dual \
	build-moonshine-wasm:moonshine-tiny:3:dual \
	build-vad-wasm:silero-vad:s:single \
	build-bge-wasm:bge-zh:3:dual \
	build-modnet-wasm:modnet:3:dual \
	build-gtcrn-wasm:gtcrn:s:single \
	build-smart-turn-wasm:smart-turn:3:dual \
	build-yolox-wasm:yolox-nano:3:dual \
	build-depth-wasm:depth-anything:3:dual \
	build-tinyclip-wasm:tinyclip:3:dual \
	build-chronos-wasm:chronos-bolt:3:dual \
	build-mobilesam-wasm:mobilesam:3:dual \
	build-ppocr-wasm:pp-ocrv5:3:dual \
	build-tinystories-wasm:tinystories:3:dual \
	build-realesrgan-wasm:realesrgan:3:dual \
	build-campplus-wasm:campplus:3:dual \
	build-yunet-wasm:yunet:s:single \
	build-rtmpose-wasm:rtmpose:3:dual \
	build-ced-wasm:ced-tiny:3:dual \
	build-snac-wasm:snac:3:dual \
	build-minilm-wasm:minilm-reranker:3:dual \
	build-ettin-wasm:ettin:3:dual \
	build-openwakeword-wasm:openwakeword:3:dual \
	build-smollm2-wasm:smollm2:3:dual \
	build-smolvlm-wasm:smolvlm:3:dual \
	build-opus-mt-wasm:opus-mt:3:dual \
	build-glossa-wasm:glossa:p:dual \
	build-pii-wasm:openmed-pii:3:dual

ALL_WASM_TARGETS := $(foreach s,$(WASM_BUILD_SPECS),$(word 1,$(subst :, ,$(s))))

.PHONY: check check-chotu check-tinyasr check-vad check-glossa check-glossa-cli check-train check-native-ffi check-release \
	pack-inspect test test-browser clippy fmt build-all-wasm build-chotu-wasm build-tinyasr-wasm build-silero-wasm \
	$(ALL_WASM_TARGETS) build-rt-web build-all-web build-studio studio studio-dev demo demo-tinyasr \
	build-glossa-extension check-glossa-extension package-glossa-extension install-glossa \
	pack-lexicon fetch-weights fetch-all-weights publish-crate pack-npm-dry-run

RUST_OPT_FLAG = $(if $(filter p,$(1)),,-C opt-level=$(1))
WASM_OPT_LEVEL = $(if $(filter p,$(1)),3,$(1))

define build_wasm_single
	CARGO_PROFILE_RELEASE_LTO=fat \
	RUSTFLAGS="-C target-feature=+simd128 -C panic=abort $(call RUST_OPT_FLAG,$(4))" \
		cargo rustc --release --target wasm32-unknown-unknown -p $(1) --features wasm --lib --crate-type cdylib
	mkdir -p models/$(2)/web/wasm $(STUDIO_VENDOR)
	$(WASM_BINDGEN) $(TARGET_DIR)/wasm32-unknown-unknown/release/$(3).wasm \
		--out-dir models/$(2)/web/wasm --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O$(call WASM_OPT_LEVEL,$(4)) --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			models/$(2)/web/wasm/$(3)_bg.wasm -o models/$(2)/web/wasm/$(3)_bg.opt.wasm && \
		mv models/$(2)/web/wasm/$(3)_bg.opt.wasm models/$(2)/web/wasm/$(3)_bg.wasm; \
	fi
	cp models/$(2)/web/wasm/$(3).js models/$(2)/web/wasm/$(3)_bg.wasm $(STUDIO_VENDOR)/
	ls -lh models/$(2)/web/wasm/$(3)_bg.wasm models/$(2)/web/wasm/$(3).js
endef

define build_wasm_dual
	$(call build_wasm_single,$(1),$(2),$(3),$(4))
	CARGO_PROFILE_RELEASE_LTO=fat \
	RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd -C panic=abort $(call RUST_OPT_FLAG,$(4))" \
		cargo rustc --release --target wasm32-unknown-unknown -p $(1) --features wasm --lib --crate-type cdylib
	$(WASM_BINDGEN) $(TARGET_DIR)/wasm32-unknown-unknown/release/$(3).wasm \
		--out-dir models/$(2)/web/wasm/relaxed --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O$(call WASM_OPT_LEVEL,$(4)) --enable-simd --enable-relaxed-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			models/$(2)/web/wasm/relaxed/$(3)_bg.wasm -o models/$(2)/web/wasm/$(3)_relaxed_bg.wasm; \
	else \
		cp models/$(2)/web/wasm/relaxed/$(3)_bg.wasm models/$(2)/web/wasm/$(3)_relaxed_bg.wasm; \
	fi
	rm -rf models/$(2)/web/wasm/relaxed
	cp models/$(2)/web/wasm/$(3)_relaxed_bg.wasm $(STUDIO_VENDOR)/
	ls -lh models/$(2)/web/wasm/$(3)_relaxed_bg.wasm
endef

define BUILD_WASM_RULE
$(1):
	$$(call build_wasm_$(4),$(2)-core,$(2),$(subst -,_,$(2))_core,$(3))
endef

$(foreach s,$(WASM_BUILD_SPECS),$(eval $(call BUILD_WASM_RULE,$(word 1,$(subst :, ,$(s))),$(word 2,$(subst :, ,$(s))),$(word 3,$(subst :, ,$(s))),$(word 4,$(subst :, ,$(s))))))

build-chotu-wasm: build-wasm
build-tinyasr-wasm: build-asr-wasm
build-silero-wasm: build-vad-wasm
build-all-wasm: $(ALL_WASM_TARGETS)

fmt:
	cargo fmt --all -- --check
	@set -e; for m in $(TRAIN_CRATES); do \
		cargo fmt --manifest-path models/$$m/train/Cargo.toml -- --check; \
	done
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

test-browser:
	bun studio/tests/browser-e2e.ts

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

define CHECK_MODEL_RULE
$(1):
	cargo clippy -p $(2)-core --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p $(2)-core --features wasm -- -D warnings
	cargo test -p $(2)-core $(3)
	cd models/$(2)/web && (bun install --frozen-lockfile || bun install) && bun run typecheck && bun test && bun run build
endef

$(eval $(call CHECK_MODEL_RULE,check-chotu,chotu-tts,))
$(eval $(call CHECK_MODEL_RULE,check-tinyasr,tinyasr,))
$(eval $(call CHECK_MODEL_RULE,check-vad,silero-vad,))
$(eval $(call CHECK_MODEL_RULE,check-glossa,glossa,--release))

check-glossa-cli:
	cargo clippy -p glossa-cli --all-targets -- -D warnings
	cargo test -p glossa-cli --release

build-glossa-extension: build-rt-web build-glossa-wasm
	cd models/glossa/extension && (bun install --frozen-lockfile || bun install) && bun run build

check-glossa-extension: build-rt-web build-glossa-wasm
	cd models/glossa/extension && (bun install --frozen-lockfile || bun install) && bun run typecheck && bun run test && bun run build

package-glossa-extension: build-rt-web build-glossa-wasm
	cd models/glossa/extension && (bun install --frozen-lockfile || bun install) && bun run package

GLOSSA_CACHE_DIR ?= $(HOME)/.cache/tensa-zoo/models
GLOSSA_MODEL_FILES := glossa_en2zh_v6_q4_mixed.glm glossa_en2zh_v5_6.glx glossa_vocab_32k.json

install-glossa:
	cargo install --path models/glossa/cli --locked --force
	mkdir -p "$(GLOSSA_CACHE_DIR)"
	@set -e; for f in $(GLOSSA_MODEL_FILES); do \
		dst="$(GLOSSA_CACHE_DIR)/$$f"; \
		if [ -s "$$dst" ]; then \
			echo "Cached: $$dst"; \
		elif [ -s "$(STUDIO_MODELS)/$$f" ]; then \
			echo "Copying $(STUDIO_MODELS)/$$f -> $$dst"; \
			cp "$(STUDIO_MODELS)/$$f" "$$dst"; \
		else \
			echo "Downloading $(HF_MODELS_BASE)/$$f -> $$dst"; \
			curl -fsSL "$(HF_MODELS_BASE)/$$f" -o "$$dst.tmp" && mv "$$dst.tmp" "$$dst"; \
		fi; \
	done
	@echo "Installed glossa to $$(command -v glossa || echo "$(HOME)/.cargo/bin/glossa") with models in $(GLOSSA_CACHE_DIR)"

check-train:
	@set -e; for m in $(TRAIN_CRATES); do \
		cargo clippy --manifest-path models/$$m/train/Cargo.toml --all-targets -- -D warnings; \
		cargo test --release --manifest-path models/$$m/train/Cargo.toml; \
	done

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
	bge_small_zh_v15_q4.bge campplus_voxceleb_i8.camp ced_tiny_q4.ced chronos_bolt_tiny_q4.cbolt \
	depth_anything_v2_small_q4.dpt ettin_encoder_17m_q4.ettin glossa_en2zh_v5_6.glx \
	glossa_en2zh_v6_q4_mixed.glm glossa_vocab_32k.json gtcrn_fp16.gtcrn minilm_l6_reranker_q4.rerank \
	mobilesam_q4.msam modnet_i8.mnet moonshine_tiny_q4.mshn openmed_pii_33m_q4.pii openwakeword_v01_i8.oww opus_mt_en_zh_q4.omt \
	pp_ocrv5_mobile_i8.pocr realesrgan_general_x4v3_i8.esr rtmpose_t_i8.rpose \
	silero_vad_v5_fp16.svad silero_vad_v5_i8.svad smart_turn_v3_q4.sturn \
	smollm2_135m_instruct_q4.sllm smolvlm_256m_q4.svlm snac_24khz_i8.snac tinyasr_zh_rvq3b.tzf.gz \
	tinyasr_zh_mixed23b.tzf.gz tinyclip_vit8m_q4.tclip tinystories_33m_q4.tllm \
	yolox_nano_i8.yolox yunet_2023mar_fp16.ynet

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

TOP_NPM_MODEL_DIRS := silero-vad gtcrn openwakeword yunet bge-zh pp-ocrv5 smollm2 glossa opus-mt minilm-reranker

pack-npm-dry-run: build-rt-web build-vad-wasm build-gtcrn-wasm build-openwakeword-wasm build-yunet-wasm build-bge-wasm build-ppocr-wasm build-smollm2-wasm build-glossa-wasm build-opus-mt-wasm build-minilm-wasm
	@set -e; \
		cleanup() { \
			rm -f crates/tensa-zoo-rt/web/LICENSE crates/tensa-zoo-rt/web/NOTICE; \
			for m in $(TOP_NPM_MODEL_DIRS); do \
				rm -f "models/$$m/web/LICENSE" "models/$$m/web/NOTICE"; \
			done; \
		}; \
		trap cleanup EXIT; \
		echo "=== npm pack --dry-run: crates/tensa-zoo-rt/web ==="; \
		cp LICENSE NOTICE crates/tensa-zoo-rt/web/; \
		(cd crates/tensa-zoo-rt/web && bun run typecheck && bun test && bun run build && npm pack --dry-run); \
		for m in $(TOP_NPM_MODEL_DIRS); do \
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
