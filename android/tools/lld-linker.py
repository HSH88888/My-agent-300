#!/usr/bin/env python3
"""rust-lld 를 "C 컴파일러 드라이버처럼" 보이게 해 주는 링커 래퍼.

러스트는 안드로이드 타깃에서 링커를 clang 드라이버로 가정하고 `-Wl,...` 형태의
인자를 넘긴다. 그런데 이 저장소는 NDK C 컴파일러가 없는 환경(부분 NDK)에서도
`.so` 를 만들 수 있어야 하므로, rust-lld 를 직접 부르되 드라이버식 인자를
풀어 주는 얇은 래퍼를 둔다.

사용:
    CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=android/tools/lld-linker.py \
    RUSTFLAGS="-C panic=abort -C link-arg=-L<sysroot>/usr/lib/aarch64-linux-android/26 ..." \
    cargo build --release --target aarch64-linux-android
"""

import os
import subprocess
import sys

DROP = {"-nodefaultlibs", "-nostartfiles", "-nostdlib"}


def find_rust_lld() -> str:
    env = os.environ.get("RUST_LLD")
    if env and os.path.exists(env):
        return env
    sysroot = (
        subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True)
        .stdout.strip()
    )
    host = subprocess.run(
        ["rustc", "-vV"], capture_output=True, text=True
    ).stdout
    triple = ""
    for line in host.splitlines():
        if line.startswith("host:"):
            triple = line.split(":", 1)[1].strip()
    for cand in (
        os.path.join(sysroot, "lib", "rustlib", triple, "bin", "rust-lld"),
        os.path.join(sysroot, "lib", "rustlib", triple, "bin", "rust-lld.exe"),
    ):
        if os.path.exists(cand):
            return cand
    raise SystemExit("rust-lld 를 찾지 못했습니다. RUST_LLD 환경변수로 지정하세요.")


def main() -> int:
    lld = find_rust_lld()
    out = [lld, "-flavor", "gnu"]
    for a in sys.argv[1:]:
        if a in DROP:
            continue
        if a.startswith("-Wl,"):
            out.extend(a[4:].split(","))
        else:
            out.append(a)
    return subprocess.call(out)


if __name__ == "__main__":
    sys.exit(main())
