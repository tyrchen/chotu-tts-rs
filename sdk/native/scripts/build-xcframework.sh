#!/usr/bin/env bash
# build-xcframework.sh — Build an Apple XCFramework (TensaZoo.xcframework) from
# libtensa_zoo_ffi.a, include/tensa_zoo.h, and a generated module.modulemap.
#
# Usage:
#   sdk/native/scripts/build-xcframework.sh [options]
#
# Options:
#   --output <path>     Output .xcframework path (default: <target_dir>/TensaZoo.xcframework)
#   --targets <list>    Comma-separated Rust Apple targets
#                       (default: aarch64-apple-darwin,aarch64-apple-ios,aarch64-apple-ios-sim)
#   --skip-build        Reuse existing release staticlibs instead of running cargo build
#   -h, --help          Show this help text

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MANIFEST_PATH="${SDK_DIR}/Cargo.toml"
HEADER_SRC="${SDK_DIR}/include/tensa_zoo.h"

TARGETS_CSV="aarch64-apple-darwin,aarch64-apple-ios,aarch64-apple-ios-sim"
OUTPUT_PATH=""
SKIP_BUILD=0

usage() {
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --output)
            [ $# -ge 2 ] || { echo "error: --output requires a path" >&2; exit 2; }
            OUTPUT_PATH="$2"
            shift 2
            ;;
        --targets)
            [ $# -ge 2 ] || { echo "error: --targets requires a comma-separated list" >&2; exit 2; }
            TARGETS_CSV="$2"
            shift 2
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ ! -f "${MANIFEST_PATH}" ]; then
    echo "error: Cargo.toml not found at ${MANIFEST_PATH}" >&2
    exit 1
fi
if [ ! -f "${HEADER_SRC}" ]; then
    echo "error: header not found at ${HEADER_SRC}" >&2
    exit 1
fi
if ! command -v xcodebuild >/dev/null 2>&1; then
    echo "error: xcodebuild is required (macOS + Xcode Command Line Tools)" >&2
    exit 1
fi

# Resolve Cargo target_directory without Python (supports jq, bun, or POSIX sed fallback).
resolve_target_dir() {
    local meta
    meta="$(cargo metadata --manifest-path "${MANIFEST_PATH}" --format-version 1 --no-deps)"
    if command -v jq >/dev/null 2>&1; then
        printf '%s' "${meta}" | jq -r '.target_directory'
    elif command -v bun >/dev/null 2>&1; then
        printf '%s' "${meta}" | bun -e 'const m = JSON.parse(await Bun.stdin.text()); console.log(m.target_directory);'
    else
        printf '%s' "${meta}" | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p'
    fi
}

TARGET_DIR="$(resolve_target_dir)"
if [ -z "${TARGET_DIR}" ]; then
    echo "error: failed to resolve Cargo target_directory" >&2
    exit 1
fi

if [ -z "${OUTPUT_PATH}" ]; then
    OUTPUT_PATH="${TARGET_DIR}/TensaZoo.xcframework"
fi

# Stage clean headers directory with tensa_zoo.h + module.modulemap for Swift/Clang import.
STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tensa-zoo-xcfw.XXXXXX")"
trap 'rm -rf "${STAGE_DIR}"' EXIT

HEADERS_DIR="${STAGE_DIR}/include"
mkdir -p "${HEADERS_DIR}"
cp "${HEADER_SRC}" "${HEADERS_DIR}/tensa_zoo.h"
cat > "${HEADERS_DIR}/module.modulemap" <<'EOF'
module CTensaZoo {
    header "tensa_zoo.h"
    export *
}
EOF

IFS=',' read -r -a TARGETS <<< "${TARGETS_CSV}"
XCFW_ARGS=()

for target in "${TARGETS[@]}"; do
    [ -n "${target}" ] || continue
    if [ "${SKIP_BUILD}" -eq 0 ]; then
        echo "[XCFramework] Building libtensa_zoo_ffi.a for ${target}..."
        cargo build --release --target "${target}" --manifest-path "${MANIFEST_PATH}"
    fi
    lib_path="${TARGET_DIR}/${target}/release/libtensa_zoo_ffi.a"
    if [ ! -f "${lib_path}" ]; then
        echo "error: static library not found at ${lib_path}" >&2
        exit 1
    fi
    XCFW_ARGS+=(-library "${lib_path}" -headers "${HEADERS_DIR}")
done

if [ "${#XCFW_ARGS[@]}" -eq 0 ]; then
    echo "error: no valid targets specified" >&2
    exit 1
fi

rm -rf "${OUTPUT_PATH}"
mkdir -p "$(dirname "${OUTPUT_PATH}")"

echo "[XCFramework] Packaging ${OUTPUT_PATH}..."
xcodebuild -create-xcframework "${XCFW_ARGS[@]}" -output "${OUTPUT_PATH}"
echo "[XCFramework] Done: ${OUTPUT_PATH}"
