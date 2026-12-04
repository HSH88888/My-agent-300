//! 양자화: `.rma300` 파일의 가중치 표현.
//!
//! | 코드 | 이름         | 블록(32개 가중치)당 바이트 | 비고 |
//! |------|--------------|------------------------------|------|
//! | 0    | `F32`        | 4                            | 원본 그대로 (RMSNorm 등) |
//! | 1    | `I8`         | 4 + 32 = 36                  | 대칭 INT8 (f32 스케일) |
//! | 2    | `Q4_0` 유사  | 2 + 16 = 18                  | f16 스케일 + 4bit 니블 (약 4.5 bit/weight) |
//!
//! Q4 블록: `d = max_abs / 7.0`, `q = clamp(round(x / d) + 8, 0, 15)`,
//! 역양자화 `x̂ = d * (q - 8)`. 니블 배치는 GGML Q4_0와 같다
//! (`qs[i]` 하위 4bit = 값 i, 상위 4bit = 값 i+16).

pub const BLOCK: usize = 32;
pub const Q4_BLOCK_BYTES: usize = 18;
pub const I8_BLOCK_BYTES: usize = 36;

pub const DTYPE_F32: u8 = 0;
pub const DTYPE_I8: u8 = 1;
pub const DTYPE_Q4: u8 = 2;

/// f32 -> IEEE754 half (round-to-nearest-even), 외부 크레이트 없이 구현.
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32;
    let mut man = bits & 0x7f_ffff;

    if exp == 0xff {
        // Inf / NaN
        let m = if man != 0 { 0x200 } else { 0 };
        return sign | 0x7c00 | m;
    }

    exp = exp - 127 + 15;
    if exp >= 0x1f {
        // overflow -> Inf
        return sign | 0x7c00;
    }
    if exp <= 0 {
        // subnormal
        if exp < -10 {
            return sign;
        }
        man |= 0x80_0000;
        let shift = (14 - exp) as u32;
        let q = man >> shift;
        let rem = man & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let mut out = q as u16;
        if rem > half || (rem == half && (q & 1) == 1) {
            out = out.wrapping_add(1);
        }
        return sign | out;
    }
    let mut out = (sign | ((exp as u16) << 10)) | (man >> 13) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) == 1) {
        out = out.wrapping_add(1);
    }
    out
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

pub fn n_blocks(cols: usize) -> usize {
    cols.div_ceil(BLOCK)
}

pub fn block_bytes(dtype: u8) -> usize {
    match dtype {
        DTYPE_F32 => 4,
        DTYPE_I8 => I8_BLOCK_BYTES,
        _ => Q4_BLOCK_BYTES,
    }
}

// ---------------------------------------------------------------- 양자화기

pub fn quantize_q4(x: &[f32]) -> Vec<u8> {
    let nb = n_blocks(x.len());
    let mut out = vec![0u8; nb * Q4_BLOCK_BYTES];
    for b in 0..nb {
        let s = b * BLOCK;
        let e = (s + BLOCK).min(x.len());
        let mut max_abs = 0f32;
        for &v in &x[s..e] {
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
        let d = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
        let rec = 1.0 / d;
        let o = &mut out[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
        o[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut qs = [0u8; BLOCK];
        for i in 0..BLOCK {
            let v = if s + i < e { x[s + i] } else { 0.0 };
            let q = if d == 0.0 { 0.0 } else { (v * rec).round() };
            let q = q.clamp(-7.0, 7.0) + 8.0;
            qs[i] = q as u8;
        }
        for i in 0..BLOCK / 2 {
            o[2 + i] = qs[i] | (qs[i + BLOCK / 2] << 4);
        }
    }
    out
}

pub fn dequant_q4(blocks: &[u8], out: &mut [f32]) {
    for b in 0..n_blocks(out.len()) {
        let o = &blocks[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([o[0], o[1]]));
        for i in 0..BLOCK {
            let byte = o[2 + (i % (BLOCK / 2))];
            let q = if i < BLOCK / 2 {
                byte & 0x0f
            } else {
                byte >> 4
            };
            let idx = b * BLOCK + i;
            if idx < out.len() {
                out[idx] = d * (q as f32 - 8.0);
            }
        }
    }
}

pub fn quantize_i8(x: &[f32]) -> Vec<u8> {
    let nb = n_blocks(x.len());
    let mut out = vec![0u8; nb * I8_BLOCK_BYTES];
    for b in 0..nb {
        let s = b * BLOCK;
        let e = (s + BLOCK).min(x.len());
        let mut max_abs = 0f32;
        for &v in &x[s..e] {
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let rec = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let base = b * I8_BLOCK_BYTES;
        out[base..base + 4].copy_from_slice(&scale.to_le_bytes());
        for i in 0..BLOCK {
            let v = if s + i < e { x[s + i] } else { 0.0 };
            let q = (v * rec).round().clamp(-127.0, 127.0) as i8;
            out[base + 4 + i] = q as u8;
        }
    }
    out
}

pub fn dequant_i8(blocks: &[u8], out: &mut [f32]) {
    for b in 0..n_blocks(out.len()) {
        let base = b * I8_BLOCK_BYTES;
        let scale = f32::from_le_bytes([
            blocks[base],
            blocks[base + 1],
            blocks[base + 2],
            blocks[base + 3],
        ]);
        for i in 0..BLOCK {
            let idx = b * BLOCK + i;
            if idx < out.len() {
                out[idx] = scale * (blocks[base + 4 + i] as i8) as f32;
            }
        }
    }
}

// ---------------------------------------------------------------- 내적(f32)

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: aarch64 의 NEON 은 필수 기능이고, 읽기 범위는 슬라이스 길이로 한정된다.
            return unsafe { neon::dot_f32(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// 스칼라 기준 구현(NEON 결과를 견줄 때 쓴다). 4개 누산기로 나누어 더한다.
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0f32;
    let mut s1 = 0f32;
    let mut s2 = 0f32;
    let mut s3 = 0f32;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        s0 += a[i] * b[i];
        i += 1;
    }
    s0 + s1 + s2 + s3
}

/// Q4 블록들과 f32 벡터의 내적 (역양자화 없이 바로).
///
/// aarch64 에서는 NEON 128-bit 벡터로 니블을 펼쳐 32개를 한 번에 계산하고,
/// 나머지 플랫폼에서는 블록 안쪽 루프를 4개 누산기로 고정 길이(16회) 돌며
/// 분기·나머지 연산을 없앤 스칼라 코드를 쓴다.
pub fn dot_q4(blocks: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON 은 aarch64 필수 기능. 블록·벡터 범위는 아래 스칼라와 같은 식으로 검사된다.
            return unsafe { neon::dot_q4(blocks, x) };
        }
    }
    dot_q4_scalar(blocks, x)
}

/// Q4 스칼라 기준 구현(비교·테스트·NEON 미지원 경로 공용).
pub fn dot_q4_scalar(blocks: &[u8], x: &[f32]) -> f32 {
    let nfull = x.len() / BLOCK;
    let mut acc = 0f32;
    for b in 0..nfull {
        let o = &blocks[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([o[0], o[1]]));
        let xb = &x[b * BLOCK..(b + 1) * BLOCK];
        let qs = &o[2..2 + BLOCK / 2];
        let mut s0 = 0f32;
        let mut s1 = 0f32;
        let mut s2 = 0f32;
        let mut s3 = 0f32;
        // qs[i] 하위 니블 = i번 가중치, 상위 니블 = i+16번 가중치 (GGML Q4_0 배치)
        let mut i = 0;
        while i + 2 <= BLOCK / 2 {
            let q0 = qs[i];
            let q1 = qs[i + 1];
            s0 += ((q0 & 0x0f) as f32 - 8.0) * xb[i];
            s1 += ((q0 >> 4) as f32 - 8.0) * xb[i + BLOCK / 2];
            s2 += ((q1 & 0x0f) as f32 - 8.0) * xb[i + 1];
            s3 += ((q1 >> 4) as f32 - 8.0) * xb[i + 1 + BLOCK / 2];
            i += 2;
        }
        acc += d * ((s0 + s1) + (s2 + s3));
    }
    // 32의 배수가 아닌 꼬리
    acc + q4_tail(blocks, x, nfull)
}

/// 32의 배수가 아닌 마지막 블록 꼬리 — NEON·스칼라 공통.
pub(crate) fn q4_tail(blocks: &[u8], x: &[f32], nfull: usize) -> f32 {
    if x.len() % BLOCK == 0 {
        return 0.0;
    }
    let b = nfull;
    let o = &blocks[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
    let d = f16_to_f32(u16::from_le_bytes([o[0], o[1]]));
    let mut s = 0f32;
    for (idx, &xv) in x.iter().enumerate().skip(b * BLOCK) {
        let j = idx - b * BLOCK;
        let byte = o[2 + (j % (BLOCK / 2))];
        let q = if j < BLOCK / 2 { byte & 0x0f } else { byte >> 4 };
        s += (q as f32 - 8.0) * xv;
    }
    d * s
}

pub fn dot_i8(blocks: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON 은 aarch64 필수 기능. 읽기 범위는 스칼라와 같은 식으로 한정된다.
            return unsafe { neon::dot_i8(blocks, x) };
        }
    }
    dot_i8_scalar(blocks, x)
}

/// I8 스칼라 기준 구현(비교·테스트·NEON 미지원 경로 공용).
pub fn dot_i8_scalar(blocks: &[u8], x: &[f32]) -> f32 {
    let nfull = x.len() / BLOCK;
    let mut acc = 0f32;
    for b in 0..nfull {
        let base = b * I8_BLOCK_BYTES;
        let scale = f32::from_le_bytes([
            blocks[base],
            blocks[base + 1],
            blocks[base + 2],
            blocks[base + 3],
        ]);
        let xb = &x[b * BLOCK..(b + 1) * BLOCK];
        let qs = &blocks[base + 4..base + 4 + BLOCK];
        let mut s0 = 0f32;
        let mut s1 = 0f32;
        let mut s2 = 0f32;
        let mut s3 = 0f32;
        let mut i = 0;
        while i + 4 <= BLOCK {
            s0 += (qs[i] as i8) as f32 * xb[i];
            s1 += (qs[i + 1] as i8) as f32 * xb[i + 1];
            s2 += (qs[i + 2] as i8) as f32 * xb[i + 2];
            s3 += (qs[i + 3] as i8) as f32 * xb[i + 3];
            i += 4;
        }
        acc += scale * ((s0 + s1) + (s2 + s3));
    }
    acc + i8_tail(blocks, x, nfull)
}

/// 32의 배수가 아닌 마지막 I8 블록 꼬리 — NEON·스칼라 공통.
pub(crate) fn i8_tail(blocks: &[u8], x: &[f32], nfull: usize) -> f32 {
    if x.len() % BLOCK == 0 {
        return 0.0;
    }
    let b = nfull;
    let base = b * I8_BLOCK_BYTES;
    let scale = f32::from_le_bytes([
        blocks[base],
        blocks[base + 1],
        blocks[base + 2],
        blocks[base + 3],
    ]);
    let mut s = 0f32;
    for (idx, &xv) in x.iter().enumerate().skip(b * BLOCK) {
        let j = idx - b * BLOCK;
        s += (blocks[base + 4 + j] as i8) as f32 * xv;
    }
    scale * s
}

/// dtype에 맞는 내적. F32 경로는 벡터를 만들지 않고 바로 읽는다(행마다 할당 없음).
pub fn dot(dtype: u8, raw: &[u8], x: &[f32]) -> f32 {
    match dtype {
        DTYPE_F32 => dot_f32_bytes(raw, x),
        DTYPE_I8 => dot_i8(raw, x),
        _ => dot_q4(raw, x),
    }
}

/// 리틀엔디언 f32 바이트들과의 내적. 4바이트 정렬이면 NEON 경로로 바로 읽는다.
fn dot_f32_bytes(raw: &[u8], x: &[f32]) -> f32 {
    let n = x.len().min(raw.len() / 4);
    #[cfg(target_arch = "aarch64")]
    {
        if n > 0
            && (raw.as_ptr() as usize) % 4 == 0
            && std::arch::is_aarch64_feature_detected!("neon")
        {
            // SAFETY: 시작 주소가 4바이트 정렬이고 n*4 바이트가 슬라이스 안에 있다.
            let w = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, n) };
            return dot_f32(&w[..n], &x[..n]);
        }
    }
    let mut s0 = 0f32;
    let mut s1 = 0f32;
    let mut i = 0;
    while i + 2 <= n {
        let a = &raw[i * 4..i * 4 + 4];
        let b = &raw[(i + 1) * 4..(i + 1) * 4 + 4];
        s0 += f32::from_le_bytes([a[0], a[1], a[2], a[3]]) * x[i];
        s1 += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * x[i + 1];
        i += 2;
    }
    while i < n {
        let a = &raw[i * 4..i * 4 + 4];
        s0 += f32::from_le_bytes([a[0], a[1], a[2], a[3]]) * x[i];
        i += 1;
    }
    s0 + s1
}

/// 한 행 전체를 f32로 역양자화.
pub fn dequant_row(dtype: u8, raw: &[u8], cols: usize, out: &mut [f32]) {
    let out = &mut out[..cols];
    match dtype {
        DTYPE_F32 => {
            for i in 0..cols {
                let b = &raw[i * 4..i * 4 + 4];
                out[i] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        DTYPE_I8 => dequant_i8(raw, out),
        _ => dequant_q4(raw, out),
    }
}

// ---------------------------------------------------------- NEON (aarch64)
//
// 안드로이드(arm64-v8a)에서는 `std::arch::aarch64` 인트린식만으로 양자화 내적을
// 128-bit 벡터로 계산한다(외부 크레이트 0개, `std` 만). 니블·int8 → f32 확장은
// 정수 widen(vmovl)이라 값이 정확히 같고, 달라질 수 있는 것은 f32 덧셈 순서뿐이다.

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{f16_to_f32, i8_tail, q4_tail, BLOCK, I8_BLOCK_BYTES, Q4_BLOCK_BYTES};
    use core::arch::aarch64::*;

    /// Q4 블록 32개(니블 16바이트)와 f32 32개의 내적.
    ///
    /// qs[i] 하위 니블 = i번 가중치, 상위 니블 = i+16번 가중치(GGML Q4_0 배치).
    /// 8바이트씩 두 번 읽어, 하위 니블은 x[8h..], 상위 니블은 x[16+8h..] 와 곱한다.
    #[inline]
    unsafe fn block_q4(qs: *const u8, xb: *const f32) -> f32 {
        let eight = vdupq_n_f32(8.0);
        let mut acc = vdupq_n_f32(0.0);
        for half in 0..2usize {
            let bytes = vld1_u8(qs.add(half * 8));
            let lo = vmovl_u8(vand_u8(bytes, vdup_n_u8(0x0f))); // u8x8 -> u16x8
            let hi = vmovl_u8(vshr_n_u8::<4>(bytes));
            let lo0 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), eight);
            let lo1 = vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(lo)), eight);
            let hi0 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), eight);
            let hi1 = vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(hi)), eight);
            let xlo = xb.add(half * 8);
            let xhi = xb.add(BLOCK / 2 + half * 8);
            acc = vfmaq_f32(acc, lo0, vld1q_f32(xlo));
            acc = vfmaq_f32(acc, lo1, vld1q_f32(xlo.add(4)));
            acc = vfmaq_f32(acc, hi0, vld1q_f32(xhi));
            acc = vfmaq_f32(acc, hi1, vld1q_f32(xhi.add(4)));
        }
        vaddvq_f32(acc)
    }

    pub unsafe fn dot_q4(blocks: &[u8], x: &[f32]) -> f32 {
        let nfull = x.len() / BLOCK;
        let mut acc = 0f32;
        let bp = blocks.as_ptr();
        let xp = x.as_ptr();
        for b in 0..nfull {
            let o = bp.add(b * Q4_BLOCK_BYTES);
            let d = f16_to_f32(u16::from_le_bytes([*o, *o.add(1)]));
            acc += d * block_q4(o.add(2), xp.add(b * BLOCK));
        }
        acc + q4_tail(blocks, x, nfull)
    }

    /// I8 블록 32개(int8 32개)와 f32 32개의 내적.
    #[inline]
    unsafe fn block_i8(qs: *const i8, xb: *const f32) -> f32 {
        let mut acc = vdupq_n_f32(0.0);
        for half in 0..2usize {
            let w = vmovl_s8(vld1_s8(qs.add(half * 8))); // i8x8 -> i16x8
            let lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w)));
            let hi = vcvtq_f32_s32(vmovl_high_s16(w));
            let xb0 = xb.add(half * 8);
            acc = vfmaq_f32(acc, lo, vld1q_f32(xb0));
            acc = vfmaq_f32(acc, hi, vld1q_f32(xb0.add(4)));
        }
        vaddvq_f32(acc)
    }

    pub unsafe fn dot_i8(blocks: &[u8], x: &[f32]) -> f32 {
        let nfull = x.len() / BLOCK;
        let mut acc = 0f32;
        let bp = blocks.as_ptr();
        let xp = x.as_ptr();
        for b in 0..nfull {
            let o = bp.add(b * I8_BLOCK_BYTES);
            let s = f32::from_le_bytes([*o, *o.add(1), *o.add(2), *o.add(3)]);
            acc += s * block_i8(o.add(4) as *const i8, xp.add(b * BLOCK));
        }
        acc + i8_tail(blocks, x, nfull)
    }

    /// f32 내적 — 16개씩 4개 누산기에 FMA 로 더하고 마지막에 가로 합산.
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
            acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            i += 16;
        }
        let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        while i < n {
            s += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_roundtrip_representative() {
        for &v in &[
            0.0f32, -0.0, 1.0, -1.0, 0.5, 0.1, -2.5, 1234.0, 6.1e-5, -7.25,
        ] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            if v.abs() > 6e-5 {
                assert!(
                    (back - v).abs() <= v.abs() * 1e-3 + 1e-6,
                    "{v} -> {back}"
                );
            } else {
                assert!(back.abs() < 1e-4);
            }
        }
        assert_eq!(f16_to_f32(f32_to_f16(f32::INFINITY)), f32::INFINITY);
    }

    fn sample(n: usize, seed: u64) -> Vec<f32> {
        let mut r = crate::rng::Rng::new(seed);
        (0..n).map(|_| r.next_f32() * 2.0 - 1.0).collect()
    }

    #[test]
    fn q4_roundtrip_error_bounded() {
        let x = sample(96, 7);
        let q = quantize_q4(&x);
        assert_eq!(q.len(), 3 * Q4_BLOCK_BYTES);
        let mut back = vec![0f32; 96];
        dequant_q4(&q, &mut back);
        let mut max_err: f32 = 0.0;
        for (a, b) in x.iter().zip(back.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        // 4bit 대칭 양자화: 블록 최대값의 1/7 스텝 이하
        assert!(max_err <= 1.0 / 7.0 + 1e-3, "max_err={max_err}");
        // 내적도 같은 순서로 근사
        let d = dot_q4(&q, &x);
        let exact = dot_f32(&x, &x);
        assert!((d - exact).abs() < exact.abs() * 0.12);
    }

    #[test]
    fn i8_roundtrip_error_bounded() {
        let x = sample(64, 11);
        let q = quantize_i8(&x);
        let mut back = vec![0f32; 64];
        dequant_i8(&q, &mut back);
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() < 0.02, "{a} vs {b}");
        }
    }

    #[test]
    fn non_multiple_of_block_padded() {
        let x = sample(40, 3);
        let q = quantize_q4(&x);
        assert_eq!(q.len(), 2 * Q4_BLOCK_BYTES);
        let mut back = vec![0f32; 40];
        dequant_q4(&q, &mut back);
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() <= 1.0 / 7.0 + 1e-3);
        }
    }

    // ------------------------------------------------ NEON 경로와의 수치 동등성

    /// NEON `block_q4` 와 **같은 순서**(8바이트씩 니블 전개, 4레인 누산)로
    /// 계산하는 순수 스칼라 에뮬레이션 — 모든 플랫폼에서 니블 배치·인덱스 규칙을
    /// 검증하기 위해 둔다.
    fn dot_q4_lanes(blocks: &[u8], x: &[f32]) -> f32 {
        let nfull = x.len() / BLOCK;
        let mut acc = 0f32;
        for b in 0..nfull {
            let o = &blocks[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([o[0], o[1]]));
            let xb = &x[b * BLOCK..(b + 1) * BLOCK];
            let qs = &o[2..2 + BLOCK / 2];
            let mut lane = [0f32; 4];
            for half in 0..2usize {
                for j in 0..8usize {
                    let i = half * 8 + j;
                    let byte = qs[i];
                    let qlo = (byte & 0x0f) as f32 - 8.0;
                    let qhi = (byte >> 4) as f32 - 8.0;
                    lane[j % 4] += qlo * xb[i];
                    lane[j % 4] += qhi * xb[16 + i];
                }
            }
            acc += d * (lane[0] + lane[1] + lane[2] + lane[3]);
        }
        acc + q4_tail(blocks, x, nfull)
    }

    /// NEON `block_i8` 와 같은 순서(i8 8개씩 widen, 4레인 누산)의 스칼라 에뮬레이션.
    fn dot_i8_lanes(blocks: &[u8], x: &[f32]) -> f32 {
        let nfull = x.len() / BLOCK;
        let mut acc = 0f32;
        for b in 0..nfull {
            let base = b * I8_BLOCK_BYTES;
            let scale = f32::from_le_bytes([
                blocks[base],
                blocks[base + 1],
                blocks[base + 2],
                blocks[base + 3],
            ]);
            let xb = &x[b * BLOCK..(b + 1) * BLOCK];
            let mut lane = [0f32; 4];
            for j in 0..BLOCK {
                let q = (blocks[base + 4 + j] as i8) as f32;
                lane[j % 4] += q * xb[j];
            }
            acc += scale * (lane[0] + lane[1] + lane[2] + lane[3]);
        }
        acc + i8_tail(blocks, x, nfull)
    }

    fn close(a: f32, b: f32) -> bool {
        let d = (a - b).abs();
        d <= 1e-4 * (a.abs().max(b.abs()).max(1.0))
    }

    #[test]
    fn lane_order_matches_scalar_q4() {
        for (n, seed) in [(64usize + 32, 21u64), (256, 22), (40, 23)] {
            let x = sample(n, seed);
            let q = quantize_q4(&x);
            let lanes = dot_q4_lanes(&q, &x);
            let scalar = dot_q4_scalar(&q, &x);
            assert!(
                close(lanes, scalar),
                "n={n} lanes={lanes} scalar={scalar}"
            );
        }
    }

    #[test]
    fn lane_order_matches_scalar_i8() {
        for (n, seed) in [(96usize, 31u64), (40, 32)] {
            let x = sample(n, seed);
            let q = quantize_i8(&x);
            let lanes = dot_i8_lanes(&q, &x);
            let scalar = dot_i8_scalar(&q, &x);
            assert!(close(lanes, scalar), "n={n} lanes={lanes} scalar={scalar}");
        }
    }

    #[test]
    fn lanes_agree_on_quantized_data_not_only_identity() {
        // 내적 대상이 x 자신이 아니라 다른 벡터일 때(실제 추론과 같은 모양)
        let w = sample(288, 41);
        let x = sample(288, 42);
        let q = quantize_q4(&w);
        let lanes = dot_q4_lanes(&q, &x);
        let scalar = dot_q4_scalar(&q, &x);
        assert!(close(lanes, scalar), "lanes={lanes} scalar={scalar}");
        // 두 값 모두 순수 f32 내적 근사치와 크게 어긋나지 않는다
        let exact = dot_f32_scalar(&w, &x);
        assert!((scalar - exact).abs() < exact.abs() * 0.15 + 1.0);
    }

    /// aarch64 기기(안드로이드)에서만 도는 실제 NEON vs 스칼라 비교.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matches_scalar_reference() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        for (n, seed) in [(512usize, 51u64), (288, 52), (40, 53)] {
            let w = sample(n, seed);
            let x = sample(n, seed + 100);
            let q4 = quantize_q4(&w);
            assert!(
                close(dot_q4(&q4, &x), dot_q4_scalar(&q4, &x)),
                "q4 n={n}"
            );
            let q8 = quantize_i8(&w);
            assert!(
                close(dot_i8(&q8, &x), dot_i8_scalar(&q8, &x)),
                "i8 n={n}"
            );
            assert!(close(dot_f32(&w, &x), dot_f32_scalar(&w, &x)), "f32 n={n}");
        }
    }
}

