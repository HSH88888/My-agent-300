#!/bin/sh
# 순수 러스트 엔진 → 안드로이드 arm64-v8a JNI .so
#
# 결과: app/src/main/jniLibs/arm64-v8a/librma_agent.so
# 요구: rustup target add aarch64-linux-android
#       ANDROID_NDK_HOME (r26+) — clang 이 있으면 그걸 링커로 쓰고,
#       부분 NDK(clang 없음)면 rust-lld 로 링크한다(tools/lld-linker.py).
#
# 사용:
#   ANDROID_NDK_HOME=/path/to/ndk ./build-native.sh
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
RUST_DIR="$ROOT/rust-agent"
OUT="$HERE/app/src/main/jniLibs/arm64-v8a/librma_agent.so"
API="${ANDROID_API:-26}"
TARGET=aarch64-linux-android

if [ -z "${ANDROID_NDK_HOME:-}" ]; then
  for cand in "$HOME/Android/Sdk/ndk/"* "$HOME/Library/Android/sdk/ndk/"*; do
    [ -d "$cand" ] && ANDROID_NDK_HOME="$cand" && break
  done
fi
[ -d "${ANDROID_NDK_HOME:-}" ] || { echo "ANDROID_NDK_HOME 를 지정하세요" >&2; exit 1; }

PRE="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt"
for h in linux-x86_64 darwin-x86_64 darwin-arm64; do
  [ -d "$PRE/$h" ] && HOSTDIR="$PRE/$h" && break
done
[ -n "${HOSTDIR:-}" ] || { echo "NDK prebuilt 툴체인을 찾지 못했습니다" >&2; exit 1; }
SYS="$HOSTDIR/sysroot"
CRT="$SYS/usr/lib/aarch64-linux-android/$API"
CLANG="$HOSTDIR/bin/aarch64-linux-android$API-clang"

mkdir -p "$(dirname "$OUT")"
cd "$RUST_DIR"

if [ -x "$CLANG" ]; then
  echo "링커: $CLANG"
  CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG" \
    cargo build --release --lib --target "$TARGET"
else
  echo "NDK clang 없음 → rust-lld 로 링크 (tools/lld-linker.py)"
  # 부분 NDK 에는 libunwind.a 가 없어 panic=abort 로 링크한다(FFI 는 Result 기반 오류처리).
  STUB="$RUST_DIR/target/ndk-stub"
  mkdir -p "$STUB"
  [ -f "$STUB/libunwind.a" ] || ar rcs "$STUB/libunwind.a"
  CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$HERE/tools/lld-linker.py" \
  RUSTFLAGS="-C panic=abort -C link-arg=-L$STUB -C link-arg=-L$CRT -C link-arg=$CRT/crtbegin_so.o -C link-arg=$CRT/crtend_so.o" \
    cargo build --release --lib --target "$TARGET"
fi

cp "$RUST_DIR/target/$TARGET/release/librma300.so" "$OUT"
echo "생성: $OUT"
ls -la "$OUT"
