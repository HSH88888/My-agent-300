#!/usr/bin/env python3
"""Qwen2.5 계열 오픈 소형 모델 → `.rma300` 변환기 (numpy만 사용, torch/safetensors 불필요)

사용 예
------
    # 1) 공식 배포본을 그대로 받아 변환 (약 300MB INT4)
    python3 scripts/convert_qwen_to_rma.py --model Qwen/Qwen2.5-0.5B-Instruct \\
        --out models/qwen2.5-0.5b-instruct-q4.rma300

    # 2) 이미 받아 둔 디렉터리로 변환
    python3 scripts/convert_qwen_to_rma.py --model-dir ./Qwen2.5-0.5B-Instruct --out out.rma300

    # 3) 네트워크 없이 E2E 검증용 초소형 픽스처 생성 (+ numpy 기준 로짓)
    python3 scripts/convert_qwen_to_rma.py --synthetic rust-agent/tests/fixtures/tiny.rma300 \\
        --reference rust-agent/tests/fixtures/tiny_ref.json

`.rma300` 포맷은 rust-agent/src/model.rs 상단 주석과 같다. 양자화는 Q4_0 유사
(블록 32개, f16 스케일 + 4bit 니블, 약 4.5bit/weight)이며 Rust 구현과 비트 단위로 일치해야 한다.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import urllib.request

import numpy as np

MAGIC = b"RMA300\x00\x01"
FORMAT_VERSION = 1
DTYPE_F32, DTYPE_I8, DTYPE_Q4 = 0, 1, 2
BLOCK = 32
Q4_BLOCK_BYTES = 18

# ------------------------------------------------------------------ 토크나이저


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2/Qwen 의 byte↔unicode 표."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_UNI = bytes_to_unicode()
UNI_TO_BYTE = {v: k for k, v in BYTE_TO_UNI.items()}


def token_to_bytes(tok: str) -> bytes:
    """GPT-2 표기 토큰 → 원시 바이트."""
    out = bytearray()
    for ch in tok:
        if ch in UNI_TO_BYTE:
            out.append(UNI_TO_BYTE[ch])
        else:
            # Qwen 의 added token 처럼 그대로 읽히는 문자
            out.extend(ch.encode("utf-8"))
    return bytes(out)


# ------------------------------------------------------------------ 양자화


def round_half_away(x: np.ndarray) -> np.ndarray:
    """Rust `f32::round()` 와 같은 반올림(0에서 멀어지는 방향)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize_q4_chunk(block: np.ndarray) -> bytes:
    """(rows, cols) f32 → Q4 블록 바이트(행 순서). `quantize_q4_row` 와 비트 단위로 같다.

    행 루프를 numpy 블록 연산으로 옮겨 1.5B 급 모델도 몇 분 안에 변환한다.
    """
    block = np.ascontiguousarray(block, dtype=np.float32)
    rows, cols = block.shape
    nb = (cols + BLOCK - 1) // BLOCK
    if cols % BLOCK:
        padded = np.zeros((rows, nb * BLOCK), dtype=np.float32)
        padded[:, :cols] = block
    else:
        padded = block
    b = padded.reshape(rows * nb, BLOCK)
    max_abs = np.max(np.abs(b), axis=1)
    d = np.where(max_abs > 0, max_abs / 7.0, 0.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    q = round_half_away(b * inv[:, None])
    q = (np.clip(q, -7, 7).astype(np.int16) + 8).astype(np.uint8)
    lo = q[:, : BLOCK // 2]
    hi = q[:, BLOCK // 2 :]
    packed = (lo | (hi << 4)).astype(np.uint8)
    dh = np.minimum(d, np.float32(65504.0)).astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.empty((rows * nb, Q4_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = dh
    out[:, 2:] = packed
    return out.tobytes()


def quantize_q4_row(row: np.ndarray) -> bytes:
    """1행(길이 cols) → Q4 블록 바이트."""
    return quantize_q4_chunk(np.asarray(row, dtype=np.float32).reshape(1, -1))


def quantize_i8_row(row: np.ndarray) -> bytes:
    cols = row.shape[0]
    nb = (cols + BLOCK - 1) // BLOCK
    padded = np.zeros(nb * BLOCK, dtype=np.float32)
    padded[:cols] = row.astype(np.float32)
    blocks = padded.reshape(nb, BLOCK)
    out = bytearray()
    for b in range(nb):
        mx = float(np.max(np.abs(blocks[b])))
        scale = mx / 127.0 if mx > 0 else 0.0
        rec = 1.0 / scale if scale > 0 else 0.0
        q = np.clip(round_half_away(blocks[b] * rec), -127, 127).astype(np.int8)
        out += struct.pack("<f", scale)
        out += q.tobytes()
    return bytes(out)


def dequant_q4_row(raw: bytes, cols: int) -> np.ndarray:
    nb = (cols + BLOCK - 1) // BLOCK
    out = np.zeros(nb * BLOCK, dtype=np.float32)
    for b in range(nb):
        off = b * Q4_BLOCK_BYTES
        d = float(np.frombuffer(raw[off : off + 2], dtype=np.float16)[0])
        qs = np.frombuffer(raw[off + 2 : off + 18], dtype=np.uint8)
        lo = (qs & 0x0F).astype(np.float32) - 8.0
        hi = (qs >> 4).astype(np.float32) - 8.0
        out[b * BLOCK : b * BLOCK + 16] = d * lo
        out[b * BLOCK + 16 : b * BLOCK + 32] = d * hi
    return out[:cols]


def dequant_f32_row(raw: bytes, cols: int) -> np.ndarray:
    return np.frombuffer(raw[: cols * 4], dtype="<f4").astype(np.float32)


# ------------------------------------------------------------------ safetensors


class PartsReader:
    """파일 크기 제한(예: 512MB) 때문에 나눠 받은 조각들을 하나의 파일처럼 읽는다."""

    def __init__(self, paths: list[str]):
        self.paths = paths
        self.sizes = [os.path.getsize(p) for p in paths]
        self.starts = []
        acc = 0
        for sz in self.sizes:
            self.starts.append(acc)
            acc += sz
        self.total = acc
        self._mm = [np.memmap(p, dtype=np.uint8, mode="r") for p in paths]

    def read(self, off: int, n: int) -> bytes:
        out = bytearray()
        end = off + n
        for i, start in enumerate(self.starts):
            stop = start + self.sizes[i]
            if end <= start or off >= stop:
                continue
            lo = max(off, start) - start
            hi = min(end, stop) - start
            out += self._mm[i][lo:hi].tobytes()
        if len(out) != n:
            raise SystemExit(f"조각 읽기 실패: {off}+{n} (총 {self.total})")
        return bytes(out)


def decode_tensor_bytes(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
    raise SystemExit(f"지원하지 않는 dtype: {dtype}")


def read_safetensors_header(path: str):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
        data_start = 8 + hlen
    return header, data_start


def load_tensor(reader: "PartsReader", info: dict, base: int = 0) -> np.ndarray:
    """safetensors 의 data_offsets 는 헤더 **뒤** 데이터 구역 기준이므로 base 를 더한다."""
    b, e = info["data_offsets"]
    raw = reader.read(base + b, e - b)
    return decode_tensor_bytes(raw, info["dtype"]).reshape(info["shape"])


# ------------------------------------------------------------------ rma300 쓰기


class SplitWriter:
    """출력 파일 크기 제한(예: 512MB)이 있는 환경에서 `.rma300` 을 조각으로 나눠 쓴다.

    파일 이름은 `<base>.part01`, `.part02`, … (1부터). 조각을 이어 붙이면 원본과 같다.
    """

    def __init__(self, base: str, limit: int):
        self.base = base
        self.limit = int(limit)
        self.fh = None
        self.total = 0
        self.cur = 0
        self.files: list[str] = []

    def _roll(self):
        if self.fh is not None:
            self.fh.close()
        name = f"{self.base}.part{len(self.files) + 1:02d}"
        self.fh = open(name, "wb")
        self.cur = 0
        self.files.append(name)

    def write(self, b):
        mv = memoryview(b).cast("B")
        while len(mv):
            if self.fh is None or self.cur >= self.limit:
                self._roll()
            n = min(len(mv), self.limit - self.cur)
            self.fh.write(mv[:n])
            self.cur += n
            self.total += n
            mv = mv[n:]
        return len(b)

    def tell(self) -> int:
        return self.total

    def flush(self):
        if self.fh is not None:
            self.fh.flush()

    def close(self):
        if self.fh is not None:
            self.fh.close()
            self.fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class RmaWriter:
    def __init__(self, fh, cfg: dict, vocab: list[bytes], merges: list[tuple[bytes, bytes]], dtype_default: int):
        self.fh = fh
        self.cfg = cfg
        self.tensors: list[tuple[str, int, tuple[int, ...], bytes | None, object]] = []
        dtype_default = dtype_default

    def write_header(self, vocab, merges, dtype_default):
        c = self.cfg
        fh = self.fh
        fh.write(MAGIC)
        fh.write(struct.pack("<I", FORMAT_VERSION))
        fh.write(struct.pack("<B", dtype_default))
        for k in ("n_layers", "hidden", "n_heads", "n_kv_heads", "head_dim", "ffn_hidden", "vocab_size", "max_seq"):
            fh.write(struct.pack("<I", int(c[k])))
        fh.write(struct.pack("<f", float(c["rope_theta"])))
        fh.write(struct.pack("<f", float(c["norm_eps"])))
        for k in ("bos_id", "eos_id", "im_start_id", "im_end_id"):
            fh.write(struct.pack("<I", int(c[k])))
        name = c["name"].encode("utf-8")
        fh.write(struct.pack("<I", len(name)))
        fh.write(name)
        # 토크나이저
        fh.write(struct.pack("<I", len(vocab)))
        for v in vocab:
            fh.write(struct.pack("<I", len(v)))
            fh.write(v)
        fh.write(struct.pack("<I", len(merges)))
        for a, b in merges:
            fh.write(struct.pack("<I", len(a)))
            fh.write(a)
            fh.write(struct.pack("<I", len(b)))
            fh.write(b)

    def add_2d_q4(self, name: str, reader: "PartsReader", off: int, rows: int, cols: int,
                  dtype: str, chunk_rows: int = 512):
        """2D 가중치를 행 단위로 스트리밍 양자화해 바로 기록 (메모리 사용 최소화)."""
        fh = self.fh
        nb = name.encode()
        fh.write(struct.pack("<I", len(nb)))
        fh.write(nb)
        fh.write(struct.pack("<B", DTYPE_Q4))
        fh.write(struct.pack("<B", 2))
        fh.write(struct.pack("<I", rows))
        fh.write(struct.pack("<I", cols))
        row_bytes = ((cols + BLOCK - 1) // BLOCK) * Q4_BLOCK_BYTES
        fh.write(struct.pack("<Q", rows * row_bytes))
        itemsize = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        row_src = cols * itemsize
        for s0 in range(0, rows, chunk_rows):
            n = min(rows - s0, chunk_rows)
            raw = reader.read(off + s0 * row_src, n * row_src)
            block = decode_tensor_bytes(raw, dtype).reshape(n, cols)
            fh.write(quantize_q4_chunk(block))

    def add_1d_f32(self, name: str, arr: np.ndarray):
        fh = self.fh
        a = np.asarray(arr, dtype=np.float32).reshape(-1)
        fh.write(struct.pack("<I", len(name.encode())))
        fh.write(name.encode())
        fh.write(struct.pack("<B", DTYPE_F32))
        fh.write(struct.pack("<B", 1))
        fh.write(struct.pack("<I", a.shape[0]))
        fh.write(struct.pack("<Q", a.nbytes))
        fh.write(a.astype("<f4").tobytes())


# ------------------------------------------------------------------ 기준 구현(numpy)


def rmsnorm(x, w, eps):
    ms = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def rope(x, pos, theta, head_dim):
    """rotate-half RoPE. x: [n_heads, head_dim]"""
    half = head_dim // 2
    idx = np.arange(half, dtype=np.float32)
    freq = theta ** (-(2.0 * idx) / head_dim)
    ang = pos * freq
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    out = np.empty_like(x)
    out[:, :half] = x[:, :half] * cos - x[:, half:] * sin
    out[:, half:] = x[:, half:] * cos + x[:, :half] * sin
    return out


def ref_forward(t: dict, cfg: dict, tokens: list[int], q4_tensors: set[str]) -> list[list[float]]:
    """t: 이름 → 텐서(2D는 이미 역양자화된 f32). 마지막 위치 로짓만 돌려준다."""
    hidden, heads, kv_heads = cfg["hidden"], cfg["n_heads"], cfg["n_kv_heads"]
    hd, layers, eps, theta = cfg["head_dim"], cfg["n_layers"], cfg["norm_eps"], cfg["rope_theta"]
    group = heads // kv_heads
    all_logits = []
    past_k = [[] for _ in range(layers)]
    past_v = [[] for _ in range(layers)]
    for pos, tok in enumerate(tokens):
        x = t["model.embed_tokens.weight"][tok].astype(np.float32).copy()
        for l in range(layers):
            p = f"model.layers.{l}."
            h = rmsnorm(x, t[p + "input_layernorm.weight"], eps)
            q = (t[p + "self_attn.q_proj.weight"] @ h).astype(np.float32)
            k = (t[p + "self_attn.k_proj.weight"] @ h).astype(np.float32)
            v = (t[p + "self_attn.v_proj.weight"] @ h).astype(np.float32)
            for nm, vec in (("q", q), ("k", k), ("v", v)):
                key = p + f"self_attn.{nm}_proj.bias"
                if key in t:
                    vec += t[key]
            q = q.reshape(heads, hd)
            k = k.reshape(kv_heads, hd)
            v = v.reshape(kv_heads, hd)
            q = rope(q, pos, theta, hd)
            k = rope(k, pos, theta, hd)
            past_k[l].append(k)
            past_v[l].append(v)
            K = np.stack(past_k[l])  # [t, kv_heads, hd]
            V = np.stack(past_v[l])
            attn = np.zeros((heads, hd), dtype=np.float32)
            for hh in range(heads):
                kvh = hh // group
                scores = np.einsum("d,td->t", q[hh], K[:, kvh]) / np.sqrt(hd)
                m = scores.max()
                e = np.exp(scores - m)
                w = e / e.sum()
                attn[hh] = np.einsum("t,td->d", w.astype(np.float32), V[:, kvh])
            o = (t[p + "self_attn.o_proj.weight"] @ attn.reshape(-1)).astype(np.float32)
            x = x + o
            h2 = rmsnorm(x, t[p + "post_attention_layernorm.weight"], eps)
            g = (t[p + "mlp.gate_proj.weight"] @ h2).astype(np.float32)
            u = (t[p + "mlp.up_proj.weight"] @ h2).astype(np.float32)
            a = (g / (1.0 + np.exp(-g))) * u
            d = (t[p + "mlp.down_proj.weight"] @ a).astype(np.float32)
            x = x + d
        x = rmsnorm(x, t["model.norm.weight"], eps)
        head = t.get("lm_head.weight", t["model.embed_tokens.weight"])
        logits = (head @ x).astype(np.float32)
        all_logits.append(logits.tolist())
    return all_logits


# ------------------------------------------------------------------ 실제 모델 변환

CONFIG_KEYS = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
               "intermediate_size", "vocab_size", "max_position_embeddings", "rope_theta",
               "rms_norm_eps", "tie_word_embeddings")


def download(url: str, dest: str):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".part"
    print(f"  내려받는 중: {url}")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = done * 100 / total
                print(f"\r    {done/1e6:7.1f}MB / {total/1e6:.1f}MB ({pct:5.1f}%)", end="")
    print()
    os.replace(tmp, dest)
    return dest


def fetch_model(model_id: str, workdir: str) -> str:
    base = f"https://huggingface.co/{model_id}/resolve/main"
    os.makedirs(workdir, exist_ok=True)
    for fn in ("config.json", "tokenizer.json", "model.safetensors"):
        download(f"{base}/{fn}", os.path.join(workdir, fn))
    return workdir


def read_config(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "config.json")) as f:
        c = json.load(f)
    tc = c.get("text_config", c)  # 일부 멀티모달 래퍼 대응
    return {
        "hidden_size": tc["hidden_size"],
        "num_hidden_layers": tc["num_hidden_layers"],
        "num_attention_heads": tc["num_attention_heads"],
        "num_key_value_heads": tc.get("num_key_value_heads", tc["num_attention_heads"]),
        "intermediate_size": tc["intermediate_size"],
        "vocab_size": tc["vocab_size"],
        "max_position_embeddings": tc.get("max_position_embeddings", 32768),
        "rope_theta": float(tc.get("rope_theta", 10000.0)),
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "tie_word_embeddings": bool(tc.get("tie_word_embeddings", False)),
        "torch_dtype": tc.get("torch_dtype", "bfloat16"),
    }


def load_tokenizer_json(model_dir: str, vocab_size: int):
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        tj = json.load(f)
    model = tj.get("model", {})
    if model.get("type") not in ("BPE", None):
        raise SystemExit(f"BPE 토크나이저가 아닙니다: {model.get('type')}")
    vocab_map = model.get("vocab", {})
    id2bytes: list[bytes] = [b""] * vocab_size
    for tok, idx in vocab_map.items():
        if 0 <= idx < vocab_size:
            id2bytes[idx] = token_to_bytes(tok)
    for at in tj.get("added_tokens", []):
        idx = at.get("id", -1)
        if 0 <= idx < vocab_size:
            id2bytes[idx] = at["content"].encode("utf-8")
    merges = []
    for m in model.get("merges", []):
        parts = m.split(" ") if isinstance(m, str) else m
        if len(parts) == 2:
            merges.append((token_to_bytes(parts[0]), token_to_bytes(parts[1])))
    special = {at["content"]: at["id"] for at in tj.get("added_tokens", [])}
    ids = {
        "bos_id": special.get("<|im_start|>", 0),
        "eos_id": special.get("<|im_end|>", special.get("<|endoftext|>", 0)),
        "im_start_id": special.get("<|im_start|>", 0),
        "im_end_id": special.get("<|im_end|>", 0),
    }
    return id2bytes, merges, ids


def both_required(name: str) -> bool:
    """핵심 텐서가 빠지면 경고를 남긴다 (lm_head 는 tie 시 없을 수 있음)."""
    return not name.startswith("lm_head")


def convert_real(model_dir: str, out_path: str, log=print, split_bytes: int = 0) -> dict:
    cfg = read_config(model_dir)
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    head_dim = hidden // heads
    vocab_size = cfg["vocab_size"]
    st_paths = sorted(
        os.path.join(model_dir, f)
        for f in os.listdir(model_dir)
        if f.startswith("model.safetensors") and ".part" not in f or f.startswith("model.safetensors.part")
    )
    if not st_paths:
        raise SystemExit(f"safetensors 없음: {model_dir}")
    header, data_start = read_safetensors_header(st_paths[0])
    reader = PartsReader(st_paths)
    log(f"  safetensors 텐서 {len(header)-1}개, 데이터 {reader.total/1e6:.0f}MB ({len(st_paths)}조각)")

    vocab, merges, ids = load_tokenizer_json(model_dir, vocab_size)
    log(f"  토크나이저: vocab {vocab_size}, merges {len(merges)}")

    rcfg = {
        "n_layers": cfg["num_hidden_layers"],
        "hidden": hidden,
        "n_heads": heads,
        "n_kv_heads": cfg["num_key_value_heads"],
        "head_dim": head_dim,
        "ffn_hidden": cfg["intermediate_size"],
        "vocab_size": vocab_size,
        "max_seq": min(int(cfg["max_position_embeddings"]), 4096),
        "rope_theta": cfg["rope_theta"],
        "norm_eps": cfg["rms_norm_eps"],
        "name": os.path.basename(model_dir.rstrip("/")) or "qwen2.5",
        **ids,
    }

    # 어떤 텐서를 어떤 순서로 쓸지 먼저 정한다 (n_tensors 를 헤더 뒤에 바로 써야 하므로)
    present = {n: header[n] for n in header if n != "__metadata__"}
    order: list[str] = ["model.embed_tokens.weight"]
    for l in range(rcfg["n_layers"]):
        for part in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                     "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            order.append(f"model.layers.{l}.{part}.weight")
    for l in range(rcfg["n_layers"]):
        for part in ("self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias",
                     "self_attn.o_proj.bias"):
            order.append(f"model.layers.{l}.{part}")
    for l in range(rcfg["n_layers"]):
        for part in ("input_layernorm", "post_attention_layernorm"):
            order.append(f"model.layers.{l}.{part}.weight")
    order.append("model.norm.weight")
    order.append("lm_head.weight")

    plan = [n for n in order if n in present]
    missing = [n for n in order if n not in present and both_required(n)]
    log(f"  기록할 텐서 {len(plan)}개 (누락 {len(missing)}개)")
    if missing:
        log(f"  누락 예: {missing[:6]}")

    writer = SplitWriter(out_path, split_bytes) if split_bytes else open(out_path, "wb")
    with writer as fh:
        w = RmaWriter(fh, rcfg, vocab, merges, DTYPE_Q4)
        w.write_header(vocab, merges, DTYPE_Q4)
        fh.write(struct.pack("<I", len(plan)))
        count = 0
        for name in plan:
            info = present[name]
            b0, _b1 = info["data_offsets"]
            shape = info["shape"]
            if len(shape) == 2:
                w.add_2d_q4(name, reader, data_start + b0, shape[0], shape[1], info["dtype"])
            else:
                w.add_1d_f32(name, load_tensor(reader, info, data_start))
            count += 1
            if count % 12 == 0:
                log(f"\r    {count}/{len(plan)} 텐서 ({fh.tell()/1e6:.0f}MB)", end="")
        log()
        fh.flush()
    return rcfg


# ------------------------------------------------------------------ 합성 픽스처


def make_synthetic(out_path: str, ref_path: str, seed: int = 1234):
    rng = np.random.default_rng(seed)
    cfg = {
        "n_layers": 2,
        "hidden": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 8,
        "ffn_hidden": 64,
        "vocab_size": 260,
        "max_seq": 16,
        "rope_theta": 10000.0,
        "norm_eps": 1e-6,
        "name": "tiny-fixture",
        "bos_id": 258,
        "eos_id": 259,
        "im_start_id": 258,
        "im_end_id": 259,
    }
    vocab = [bytes([i]) for i in range(256)] + [b"th", b"the", b"<|im_start|>", b"<|im_end|>"]
    merges = [(b"t", b"h"), (b"th", b"e")]
    assert len(vocab) == cfg["vocab_size"]

    def rnd(*shape, scale=0.08):
        return (rng.standard_normal(shape).astype(np.float32) * scale).astype(np.float32)

    tensors: dict[str, np.ndarray] = {}
    tensors["model.embed_tokens.weight"] = rnd(cfg["vocab_size"], cfg["hidden"], scale=0.3)
    for l in range(cfg["n_layers"]):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = rnd(32, 32)
        tensors[p + "self_attn.k_proj.weight"] = rnd(16, 32)
        tensors[p + "self_attn.v_proj.weight"] = rnd(16, 32)
        tensors[p + "self_attn.o_proj.weight"] = rnd(32, 32)
        tensors[p + "self_attn.q_proj.bias"] = rnd(32, scale=0.01)
        tensors[p + "self_attn.k_proj.bias"] = rnd(16, scale=0.01)
        tensors[p + "self_attn.v_proj.bias"] = rnd(16, scale=0.01)
        tensors[p + "mlp.gate_proj.weight"] = rnd(64, 32)
        tensors[p + "mlp.up_proj.weight"] = rnd(64, 32)
        tensors[p + "mlp.down_proj.weight"] = rnd(32, 64)
        tensors[p + "input_layernorm.weight"] = (1.0 + rnd(32, scale=0.05)).astype(np.float32)
        tensors[p + "post_attention_layernorm.weight"] = (1.0 + rnd(32, scale=0.05)).astype(np.float32)
    tensors["model.norm.weight"] = (1.0 + rnd(32, scale=0.05)).astype(np.float32)

    with open(out_path, "wb") as fh:
        w = RmaWriter(fh, cfg, vocab, merges, DTYPE_Q4)
        w.write_header(vocab, merges, DTYPE_Q4)
        # n_tensors 를 나중에 끼워 넣기 위해 자리 표시 후 스트리밍 방식: 여기선 작으니 두 번 쓴다
        body = {}
        for name, arr in tensors.items():
            if arr.ndim == 2:
                rows, cols = arr.shape
                raw = b"".join(quantize_q4_row(arr[r]) for r in range(rows))
                body[name] = (DTYPE_Q4, (rows, cols), raw)
            else:
                a = arr.reshape(-1)
                body[name] = (DTYPE_F32, (a.shape[0],), a.astype("<f4").tobytes())
        # 헤더 이후 위치를 기억해 두고 n_tensors 를 쓴 뒤 본문을 쓴다
        fh.write(struct.pack("<I", len(body)))
        for name, (dtype, dims, raw) in body.items():
            nb = name.encode()
            fh.write(struct.pack("<I", len(nb)))
            fh.write(nb)
            fh.write(struct.pack("<B", dtype))
            fh.write(struct.pack("<B", len(dims)))
            for d in dims:
                fh.write(struct.pack("<I", d))
            fh.write(struct.pack("<Q", len(raw)))
            fh.write(raw)

    # 파일에서 역양자화해 기준 로짓 계산 → 엔진-변환기 일치 검증
    deq = _load_rma300_tensors(out_path)
    prompt = "the hi"
    tokens = encode_simple(prompt, vocab, merges)
    logits = ref_forward(deq, cfg, tokens, set())
    ref = {
        "cfg": cfg,
        "prompt": prompt,
        "tokens": tokens,
        "logits_last": logits[-1],
        "logits_each": logits,
        "argmax_last": int(np.argmax(logits[-1])),
        "file_bytes": os.path.getsize(out_path),
    }
    with open(ref_path, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False)
    return ref


def _load_rma300_tensors(path: str) -> dict[str, np.ndarray]:
    """작성한 .rma300 을 다시 읽어 f32 텐서로 (기준 구현용)."""
    with open(path, "rb") as f:
        data = f.read()
    i = 0
    assert data[:8] == MAGIC
    i = 8
    (version,) = struct.unpack_from("<I", data, i)
    i += 4
    i += 1
    fields = struct.unpack_from("<8I", data, i)
    i += 32
    theta, eps = struct.unpack_from("<2f", data, i)
    i += 8
    i += 16
    (nlen,) = struct.unpack_from("<I", data, i)
    i += 4 + nlen
    (n_vocab,) = struct.unpack_from("<I", data, i)
    i += 4
    vocab = []
    for _ in range(n_vocab):
        (l,) = struct.unpack_from("<I", data, i)
        i += 4
        vocab.append(data[i : i + l])
        i += l
    (n_merges,) = struct.unpack_from("<I", data, i)
    i += 4
    for _ in range(n_merges):
        (ll,) = struct.unpack_from("<I", data, i)
        i += 4 + ll
        (rl,) = struct.unpack_from("<I", data, i)
        i += 4 + rl
    (n_t,) = struct.unpack_from("<I", data, i)
    i += 4
    out = {}
    for _ in range(n_t):
        (nl,) = struct.unpack_from("<I", data, i)
        i += 4
        name = data[i : i + nl].decode()
        i += nl
        dtype = data[i]
        i += 1
        rank = data[i]
        i += 1
        dims = list(struct.unpack_from(f"<{rank}I", data, i))
        i += 4 * rank
        (nbytes,) = struct.unpack_from("<Q", data, i)
        i += 8
        raw = data[i : i + nbytes]
        i += nbytes
        if rank == 2:
            rows, cols = dims
            if dtype == DTYPE_Q4:
                rb = ((cols + BLOCK - 1) // BLOCK) * Q4_BLOCK_BYTES
                arr = np.stack([dequant_q4_row(raw[r * rb : (r + 1) * rb], cols) for r in range(rows)])
            else:
                arr = np.stack([dequant_f32_row(raw[r * cols * 4 : (r + 1) * cols * 4], cols) for r in range(rows)])
        else:
            arr = dequant_f32_row(raw, dims[0]) if dtype == DTYPE_F32 else np.zeros(dims[0], dtype=np.float32)
        out[name] = arr
    return out


def encode_simple(text: str, vocab: list[bytes], merges: list[tuple[bytes, bytes]]) -> list[int]:
    """픽스처 검증용 최소 BPE (공백 포함 그대로 바이트 단위 병합)."""
    rank = {(a, b): i for i, (a, b) in enumerate(merges)}
    vidx = {v: i for i, v in enumerate(vocab)}
    syms = [bytes([b]) for b in text.encode("utf-8")]
    changed = True
    while changed:
        changed = False
        best = None
        for i in range(len(syms) - 1):
            r = rank.get((syms[i], syms[i + 1]))
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best:
            _, i = best
            syms[i : i + 2] = [syms[i] + syms[i + 1]]
            changed = True
    return [vidx[s] for s in syms]


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description="Qwen2.5 → .rma300 변환기 (numpy only)")
    ap.add_argument("--model", help="HuggingFace 모델 ID (예: Qwen/Qwen2.5-0.5B-Instruct)")
    ap.add_argument("--model-dir", help="이미 받아 둔 모델 디렉터리")
    ap.add_argument("--out", help="출력 .rma300 경로")
    ap.add_argument("--workdir", default="models/src", help="모델 다운로드 위치")
    ap.add_argument(
        "--split-bytes",
        type=int,
        default=0,
        help="0 이 아니면 출력을 이 크기 이하 조각(<out>.part01, .part02, …)으로 나눠 쓴다",
    )
    ap.add_argument("--synthetic", help="초소형 테스트 픽스처 .rma300 경로 생성")
    ap.add_argument("--reference", help="합성 픽스처의 numpy 기준 로짓 JSON 경로")
    args = ap.parse_args()

    if args.synthetic:
        ref = make_synthetic(args.synthetic, args.reference)
        print(f"합성 픽스처 생성: {args.synthetic} ({ref['file_bytes']} bytes)")
        print(f"기준 로짓: {args.reference} (prompt={ref['prompt']!r}, tokens={ref['tokens']})")
        return

    if not args.out:
        raise SystemExit("--out 이 필요합니다")
    model_dir = args.model_dir
    if not model_dir:
        if not args.model:
            raise SystemExit("--model 또는 --model-dir 중 하나가 필요합니다")
        model_dir = fetch_model(args.model, os.path.join(args.workdir, args.model.split("/")[-1]))
    print(f"변환: {model_dir} → {args.out}")
    t0 = __import__("time").time()
    cfg = convert_real(model_dir, args.out, log=print, split_bytes=args.split_bytes)
    dt = __import__("time").time() - t0
    if args.split_bytes:
        parts = sorted(
            os.path.join(os.path.dirname(args.out) or ".", f)
            for f in os.listdir(os.path.dirname(args.out) or ".")
            if f.startswith(os.path.basename(args.out) + ".part")
        )
        import hashlib
        combined = hashlib.sha256()
        total = 0
        lines = []
        for p in parts:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
                    combined.update(chunk)
            sz = os.path.getsize(p)
            total += sz
            lines.append(f"{h.hexdigest()}  {os.path.basename(p)}")
            print(f"  {os.path.basename(p)}  {sz:,} 바이트  {h.hexdigest()}")
        sums = os.path.join(os.path.dirname(args.out) or ".", "SHA256SUMS")
        with open(sums, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        size = total
        print(f"완료: {args.out}.part01…{len(parts):02d} ({size:,} 바이트, {dt:.1f}s)")
        print(f"  합계 SHA-256: {combined.hexdigest()}")
        print(f"  SHA256SUMS: {sums}")
    else:
        size = os.path.getsize(args.out)
        print(f"완료: {args.out} ({size/1e6:.1f}MB, {dt:.1f}s)")
    print(f"  층 {cfg['n_layers']}, hidden {cfg['hidden']}, heads {cfg['n_heads']}/{cfg['n_kv_heads']}, vocab {cfg['vocab_size']}")
    print(f"  추론: ./target/release/agent-cli gen {args.out} \"안녕하세요\" --max 32")


if __name__ == "__main__":
    main()
