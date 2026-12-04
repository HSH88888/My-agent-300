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
/// 블록 안쪽 루프는 4개 누산기로 고정 길이(16회)를 돌며 분기·나머지 연산을 없앤다.
/// 모바일 ARM 코어에서는 이 분기 제거만으로도 체감 차이가 크다.
pub fn dot_q4(blocks: &[u8], x: &[f32]) -> f32 {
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
    if x.len() % BLOCK != 0 {
        let b = nfull;
        let o = &blocks[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([o[0], o[1]]));
        let mut s = 0f32;
        for idx in b * BLOCK..x.len() {
            let j = idx - b * BLOCK;
            let byte = o[2 + (j % (BLOCK / 2))];
            let q = if j < BLOCK / 2 { byte & 0x0f } else { byte >> 4 };
            s += (q as f32 - 8.0) * x[idx];
        }
        acc += d * s;
    }
    acc
}

pub fn dot_i8(blocks: &[u8], x: &[f32]) -> f32 {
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
    if x.len() % BLOCK != 0 {
        let b = nfull;
        let base = b * I8_BLOCK_BYTES;
        let scale = f32::from_le_bytes([
            blocks[base],
            blocks[base + 1],
            blocks[base + 2],
            blocks[base + 3],
        ]);
        let mut s = 0f32;
        for idx in b * BLOCK..x.len() {
            let j = idx - b * BLOCK;
            s += (blocks[base + 4 + j] as i8) as f32 * x[idx];
        }
        acc += scale * s;
    }
    acc
}

/// dtype에 맞는 내적. F32 경로는 벡터를 만들지 않고 바로 읽는다(행마다 할당 없음).
pub fn dot(dtype: u8, raw: &[u8], x: &[f32]) -> f32 {
    match dtype {
        DTYPE_F32 => {
            let n = x.len().min(raw.len() / 4);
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
        DTYPE_I8 => dot_i8(raw, x),
        _ => dot_q4(raw, x),
    }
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
}
