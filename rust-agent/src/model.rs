//! `.rma300` 모델 포맷과 Decoder-only Transformer 추론.
//!
//! # 파일 포맷 (리틀 엔디언)
//! ```text
//! magic[8]   = "RMA300\0\1"
//! u32 version = 1
//! u8  dtype_default (0=F32,1=I8,2=Q4)
//! u32 n_layers, hidden, n_heads, n_kv_heads, head_dim, ffn_hidden, vocab_size, max_seq
//! f32 rope_theta, f32 norm_eps
//! u32 bos, eos, im_start, im_end
//! u32 name_len + name bytes
//! --- 토크나이저 ---
//! u32 n_vocab + [u32 len + bytes] * n_vocab
//! u32 n_merges + [u32 llen + lb + u32 rlen + rb] * n_merges
//! --- 가중치 ---
//! u32 n_tensors
//! 반복: u32 name_len + name, u8 dtype, u8 rank, u32 dims[rank], u64 nbytes, data
//! ```
//!
//! # 연산
//! RoPE(rotate-half) → RMSNorm → QKV(GQA) → causal attention(KV-cache) → O → residual
//! → RMSNorm → SwiGLU(gate/up/down) → residual → final RMSNorm → lm_head(임베딩 공유 가능).

use crate::json::Json;
use crate::quant;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub const MAGIC: [u8; 8] = *b"RMA300\x00\x01";
pub const FORMAT_VERSION: u32 = 1;

/// 모바일에서는 빅코어 수(대개 4~6)까지만 쓴다. 그 이상은 메모리 대역폭이 병목이라
/// 스레드 생성 비용만 늘어난다.
pub const MAX_THREADS: usize = 6;

/// 이보다 작은 행렬은 스레드를 나누는 비용이 더 크다(행×열 곱셈 횟수 기준).
const PAR_MIN_WORK: usize = 200_000;

static THREAD_LIMIT: AtomicUsize = AtomicUsize::new(0); // 0 = 자동
static ENV_THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// 추론에 쓸 스레드 수 상한을 고정한다(0 = 자동). 벤치·저전력 모드용.
pub fn set_thread_limit(n: usize) {
    THREAD_LIMIT.store(n.min(MAX_THREADS), Ordering::Relaxed);
}

/// 지금 설정으로 쓸 스레드 수: `set_thread_limit` > `RMA_THREADS` 환경변수 > CPU 수.
pub fn thread_cap() -> usize {
    let fixed = THREAD_LIMIT.load(Ordering::Relaxed);
    if fixed > 0 {
        return fixed.min(MAX_THREADS).max(1);
    }
    let env = *ENV_THREADS.get_or_init(|| {
        std::env::var("RMA_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .map(|n| n.min(MAX_THREADS).max(1))
            .unwrap_or(0)
    });
    if env > 0 {
        return env;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(MAX_THREADS)
        .max(1)
}

/// 이 행렬을 몇 스레드로 나눌지. 행이 적거나 전체 일이 작으면 1(순차).
pub fn plan_threads(rows: usize, cols: usize) -> usize {
    let cap = thread_cap();
    if cap <= 1 || rows == 0 {
        return 1;
    }
    if rows.saturating_mul(cols) < PAR_MIN_WORK {
        return 1;
    }
    // 한 스레드에 최소 32행은 맡긴다(작은 조각으로 쪼개면 이득이 사라진다)
    cap.min((rows / 32).max(1))
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub n_layers: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_hidden: usize,
    pub vocab_size: usize,
    pub max_seq: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub bos_id: u32,
    pub eos_id: u32,
    pub im_start_id: u32,
    pub im_end_id: u32,
    pub name: String,
}

impl Config {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    pub fn kv_group(&self) -> usize {
        (self.n_heads / self.n_kv_heads).max(1)
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("name", Json::Str(self.name.clone()));
        o.set("n_layers", Json::Num(self.n_layers as f64));
        o.set("hidden", Json::Num(self.hidden as f64));
        o.set("n_heads", Json::Num(self.n_heads as f64));
        o.set("n_kv_heads", Json::Num(self.n_kv_heads as f64));
        o.set("head_dim", Json::Num(self.head_dim as f64));
        o.set("ffn_hidden", Json::Num(self.ffn_hidden as f64));
        o.set("vocab_size", Json::Num(self.vocab_size as f64));
        o.set("max_seq", Json::Num(self.max_seq as f64));
        o.set("rope_theta", Json::Num(self.rope_theta as f64));
        o.set("norm_eps", Json::Num(self.norm_eps as f64));
        o
    }
}

#[derive(Debug, Clone)]
pub struct TensorRef {
    pub dtype: u8,
    pub dims: Vec<usize>,
    pub off: usize,
    pub len: usize,
}

impl TensorRef {
    pub fn rows(&self) -> usize {
        *self.dims.first().unwrap_or(&0)
    }
    pub fn cols(&self) -> usize {
        if self.dims.len() >= 2 {
            self.dims[1]
        } else {
            1
        }
    }
    pub fn row_bytes(&self) -> usize {
        row_bytes(self.dtype, self.cols())
    }
}

pub fn row_bytes(dtype: u8, cols: usize) -> usize {
    match dtype {
        quant::DTYPE_F32 => cols * 4,
        quant::DTYPE_I8 => quant::n_blocks(cols) * quant::I8_BLOCK_BYTES,
        _ => quant::n_blocks(cols) * quant::Q4_BLOCK_BYTES,
    }
}

pub struct Model {
    pub cfg: Config,
    pub tok: Tokenizer,
    pub tensors: HashMap<String, TensorRef>,
    pub dtype_default: u8,
    buf: Vec<u8>,
    /// 조각 파일들을 가상 주소에서 이어 붙여 읽는 경우의 매핑(`load_parts`).
    map: Option<Map>,
}

/// 조각 파일 여러 개를 **가상 주소에서 연속**이 되게 매핑한 영역.
///
/// 파일 하나 크기를 제한하는 환경(예: 512MB)에서도 합친 `.rma300` 을 만들지 않고
/// 추론할 수 있다. 실제 메모리는 접근한 페이지만큼(페이지 캐시) 쓰고, 커널이 필요하면
/// 회수하므로 모델 크기가 RAM 보다 커도 동작한다.
#[cfg(unix)]
struct Map {
    addr: usize,
    len: usize,
}

#[cfg(unix)]
impl Map {
    fn slice(&self) -> &[u8] {
        // 매핑은 읽기 전용이며 Model 이 사는 동안 유지된다.
        unsafe { std::slice::from_raw_parts(self.addr as *const u8, self.len) }
    }
}

#[cfg(unix)]
impl Drop for Map {
    fn drop(&mut self) {
        unsafe {
            munmap(self.addr as *mut u8, self.len);
        }
    }
}

#[cfg(unix)]
extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

#[cfg(unix)]
const PROT_NONE: i32 = 0;
#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const MAP_SHARED: i32 = 0x01;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 0x02;
#[cfg(unix)]
const MAP_FIXED: i32 = 0x10;
#[cfg(unix)]
const MAP_ANONYMOUS: i32 = 0x20;
#[cfg(unix)]
const MAP_NORESERVE: i32 = 0x4000;

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    fn u8(&mut self) -> Result<u8> {
        let v = *self.b.get(self.i).ok_or_else(|| Error::Format("eof".into()))?;
        self.i += 1;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32> {
        let s = self
            .b
            .get(self.i..self.i + 4)
            .ok_or_else(|| Error::Format("eof u32".into()))?;
        self.i += 4;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn u64(&mut self) -> Result<u64> {
        let s = self
            .b
            .get(self.i..self.i + 8)
            .ok_or_else(|| Error::Format("eof u64".into()))?;
        self.i += 8;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self
            .b
            .get(self.i..self.i + n)
            .ok_or_else(|| Error::Format(format!("eof bytes {n}")))?;
        self.i += n;
        Ok(s)
    }
}

impl Model {
    pub fn load(path: &str) -> Result<Model> {
        let buf = std::fs::read(path)?;
        Model::from_bytes(buf)
    }

    /// 조각 파일들(`.part01`, `.part02`, …)을 한 파일처럼 읽어 모델을 만든다.
    /// 병합 파일을 만들 수 없거나(크기 상한) 메모리에 다 올리기 어려울 때 쓴다.
    #[cfg(unix)]
    pub fn load_parts<P: AsRef<std::path::Path>>(paths: &[P]) -> Result<Model> {
        use std::os::unix::io::AsRawFd;
        if paths.is_empty() {
            return Err(Error::Missing("no model parts".into()));
        }
        let mut sizes = Vec::with_capacity(paths.len());
        for p in paths {
            let len = std::fs::metadata(p.as_ref())?.len() as usize;
            if len == 0 {
                return Err(Error::Format(format!("empty part: {}", p.as_ref().display())));
            }
            sizes.push(len);
        }
        let total: usize = sizes.iter().sum();
        // 1) 주소 공간만 예약한다(실제 메모리는 쓰지 않는다).
        let base = unsafe {
            mmap(
                std::ptr::null_mut(),
                total,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                -1,
                0,
            )
        };
        if base as isize == -1 || base.is_null() {
            return Err(Error::Io(std::io::Error::other("mmap reserve failed")));
        }
        // 2) 조각을 예약한 주소에 차례로 고정해 가상 주소에서 이어 붙인다.
        let mut off = 0usize;
        for (p, len) in paths.iter().zip(sizes.iter()) {
            let f = std::fs::File::open(p.as_ref())?;
            let at = unsafe { base.add(off) };
            let got = unsafe {
                mmap(
                    at,
                    *len,
                    PROT_READ,
                    MAP_SHARED | MAP_FIXED,
                    f.as_raw_fd(),
                    0,
                )
            };
            if got as isize == -1 || got.is_null() {
                unsafe {
                    munmap(base, total);
                }
                return Err(Error::Io(std::io::Error::other(format!(
                    "mmap part failed: {}",
                    p.as_ref().display()
                ))));
            }
            off += *len;
        }
        let map = Map {
            addr: base as usize,
            len: total,
        };
        let (cfg, tok, tensors, dtype_default) = Self::parse_meta(map.slice())?;
        Ok(Model {
            cfg,
            tok,
            tensors,
            dtype_default,
            buf: Vec::new(),
            map: Some(map),
        })
    }

    /// 매핑이 없으면 에러(다른 플랫폼).
    #[cfg(not(unix))]
    pub fn load_parts<P: AsRef<std::path::Path>>(_paths: &[P]) -> Result<Model> {
        Err(Error::Unsupported("load_parts (unix only)".into()))
    }

    pub fn from_bytes(buf: Vec<u8>) -> Result<Model> {
        let (cfg, tok, tensors, dtype_default) = Self::parse_meta(&buf)?;
        Ok(Model {
            cfg,
            tok,
            tensors,
            dtype_default,
            buf,
            map: None,
        })
    }

    fn parse_meta(bytes: &[u8]) -> Result<(Config, Tokenizer, HashMap<String, TensorRef>, u8)> {
        let mut r = Reader { b: bytes, i: 0 };
        let magic = r.bytes(8)?;
        if magic != MAGIC {
            return Err(Error::Format("magic mismatch (not .rma300)".into()));
        }
        let version = r.u32()?;
        if version != FORMAT_VERSION {
            return Err(Error::Unsupported(format!("version {version}")));
        }
        let dtype_default = r.u8()?;
        let n_layers = r.u32()? as usize;
        let hidden = r.u32()? as usize;
        let n_heads = r.u32()? as usize;
        let n_kv_heads = r.u32()? as usize;
        let head_dim = r.u32()? as usize;
        let ffn_hidden = r.u32()? as usize;
        let vocab_size = r.u32()? as usize;
        let max_seq = r.u32()? as usize;
        let rope_theta = r.f32()?;
        let norm_eps = r.f32()?;
        let bos_id = r.u32()?;
        let eos_id = r.u32()?;
        let im_start_id = r.u32()?;
        let im_end_id = r.u32()?;
        let name_len = r.u32()? as usize;
        let name = String::from_utf8_lossy(r.bytes(name_len)?).to_string();

        if hidden != n_heads * head_dim && head_dim != 0 {
            // hidden % n_heads == 0 이어야 하지만, head_dim이 명시되면 그대로 신뢰
        }
        if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(Error::Format("n_heads % n_kv_heads != 0".into()));
        }

        let cfg = Config {
            n_layers,
            hidden,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_hidden,
            vocab_size,
            max_seq,
            rope_theta,
            norm_eps,
            bos_id,
            eos_id,
            im_start_id,
            im_end_id,
            name,
        };

        // 토크나이저
        let n_vocab = r.u32()? as usize;
        let mut vocab = Vec::with_capacity(n_vocab);
        for _ in 0..n_vocab {
            let l = r.u32()? as usize;
            vocab.push(r.bytes(l)?.to_vec());
        }
        let n_merges = r.u32()? as usize;
        let mut merges = Vec::with_capacity(n_merges);
        for _ in 0..n_merges {
            let ll = r.u32()? as usize;
            let lb = r.bytes(ll)?.to_vec();
            let rl = r.u32()? as usize;
            let rb = r.bytes(rl)?.to_vec();
            merges.push((lb, rb));
        }
        if vocab.len() != cfg.vocab_size {
            return Err(Error::Format(format!(
                "vocab {} != cfg {}",
                vocab.len(),
                cfg.vocab_size
            )));
        }
        let specials: Vec<(Vec<u8>, u32)> = [
            (b"<|im_start|>".to_vec(), cfg.im_start_id),
            (b"<|im_end|>".to_vec(), cfg.im_end_id),
            (b"<|endoftext|>".to_vec(), cfg.eos_id),
        ]
        .into_iter()
        .filter(|(s, _)| vocab.iter().any(|v| v == s))
        .collect();
        let tok = Tokenizer::new(vocab, merges).with_special(&specials);

        // 가중치
        let n_tensors = r.u32()? as usize;
        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let nl = r.u32()? as usize;
            let nm = String::from_utf8_lossy(r.bytes(nl)?).to_string();
            let dtype = r.u8()?;
            let rank = r.u8()? as usize;
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(r.u32()? as usize);
            }
            let nbytes = r.u64()? as usize;
            let off = r.i;
            // 데이터 길이 검증
            if r.b.len() < off + nbytes {
                return Err(Error::Format(format!("tensor {nm} truncated")));
            }
            let expect = match rank {
                2 => {
                    let rb = row_bytes(dtype, dims[1]);
                    rb * dims[0]
                }
                1 => match dtype {
                    quant::DTYPE_F32 => dims[0] * 4,
                    _ => row_bytes(dtype, dims[0]),
                },
                _ => nbytes,
            };
            if expect != nbytes {
                return Err(Error::Format(format!(
                    "tensor {nm} size {nbytes} != expected {expect}"
                )));
            }
            r.i += nbytes;
            tensors.insert(
                nm,
                TensorRef {
                    dtype,
                    dims,
                    off,
                    len: nbytes,
                },
            );
        }

        Ok((cfg, tok, tensors, dtype_default))
    }

    pub fn t(&self, name: &str) -> Result<&TensorRef> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::Missing(name.to_string()))
    }

    /// 모델 파일 전체 바이트(단일 파일이면 소유 버퍼, 조각이면 매핑).
    pub fn bytes(&self) -> &[u8] {
        match &self.map {
            Some(m) => m.slice(),
            None => &self.buf,
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn data(&self, t: &TensorRef) -> &[u8] {
        &self.bytes()[t.off..t.off + t.len]
    }

    /// 2D 가중치 행 하나의 바이트 슬라이스.
    pub fn row<'a>(&'a self, name: &str, r: usize) -> Result<&'a [u8]> {
        let t = self.t(name)?;
        let rb = t.row_bytes();
        if (r + 1) * rb > t.len {
            return Err(Error::Format(format!("row {r} out of range for {name}")));
        }
        Ok(&self.bytes()[t.off + r * rb..t.off + (r + 1) * rb])
    }

    /// y = W·x (W: [rows, cols]) — 행 단위 역양자화 내적.
    /// 행이 충분히 많으면 여러 코어로 나누고, 아니면 한 스레드로 돌린다.
    pub fn matvec(&self, name: &str, x: &[f32], out: &mut [f32]) -> Result<()> {
        let rows = self.t(name)?.dims.first().copied().unwrap_or(0).min(out.len());
        let cols = self.t(name)?.cols();
        self.matvec_with_threads(name, x, out, plan_threads(rows, cols))
    }

    /// `nthreads` 를 직접 지정하는 matvec(테스트·벤치용). 결과는 스레드 수와 무관하게 같다.
    pub fn matvec_with_threads(
        &self,
        name: &str,
        x: &[f32],
        out: &mut [f32],
        nthreads: usize,
    ) -> Result<()> {
        let t = self.t(name)?;
        if t.dims.len() != 2 {
            return Err(Error::Format(format!("{name} is not 2D")));
        }
        let cols = t.dims[1];
        if x.len() < cols {
            return Err(Error::Format(format!("{name}: x len {} < cols {cols}", x.len())));
        }
        let rows = t.dims[0].min(out.len());
        if rows == 0 {
            return Ok(());
        }
        let x = &x[..cols];
        let dtype = t.dtype;
        let rb = t.row_bytes();
        let base = t.off;
        let n = nthreads.clamp(1, MAX_THREADS).min(rows);
        if n <= 1 {
            matvec_rows(self.bytes(), dtype, base, rb, x, &mut out[..rows]);
            return Ok(());
        }
        let chunk = rows.div_ceil(n);
        // 행 구간을 상주 워커 풀에 맡긴다(호출마다 스레드를 만들지 않는다).
        run_rows_pooled(self.bytes(), dtype, base, rb, x, &mut out[..rows], chunk)
    }

    /// 1D 벡터 텐서를 f32로 (bias, norm weight). 없으면 에러.
    pub fn vec_f32(&self, name: &str, out: &mut [f32]) -> Result<()> {
        let t = self.t(name)?;
        let cols = t.dims.first().copied().unwrap_or(0).min(out.len());
        let raw = self.data(t);
        quant::dequant_row(t.dtype, raw, cols, out);
        Ok(())
    }

    /// 선택적 1D 텐서 (bias 등). 없으면 `false`.
    pub fn opt_vec_f32(&self, name: &str, out: &mut [f32]) -> Result<bool> {
        let Ok(t) = self.t(name) else { return Ok(false) };
        let cols = t.dims.first().copied().unwrap_or(0).min(out.len());
        let raw = self.data(t);
        quant::dequant_row(t.dtype, raw, cols, out);
        Ok(true)
    }

    pub fn add_bias(&self, name: &str, out: &mut [f32]) -> Result<()> {
        let mut tmp = vec![0f32; out.len()];
        if self.opt_vec_f32(name, &mut tmp)? {
            for i in 0..out.len() {
                out[i] += tmp[i];
            }
        }
        Ok(())
    }

    pub fn embedding_row(&self, name: &str, id: u32, out: &mut [f32]) -> Result<()> {
        let t = self.t(name)?;
        let row = id as usize;
        if row >= t.dims[0] {
            return Err(Error::Format(format!("token id {id} >= vocab")));
        }
        let cols = t.dims[1].min(out.len());
        let rb = t.row_bytes();
        let raw = &self.bytes()[t.off + row * rb..t.off + (row + 1) * rb];
        quant::dequant_row(t.dtype, raw, cols, out);
        Ok(())
    }

    fn lm_head_name(&self) -> &'static str {
        if self.has("lm_head.weight") {
            "lm_head.weight"
        } else {
            "model.embed_tokens.weight"
        }
    }

    /// 마지막 은닉 상태 → 로짓 (vocab 크기)
    pub fn logits(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.cfg.vocab_size];
        self.matvec(self.lm_head_name(), x, &mut out)?;
        Ok(out)
    }
}

#[inline]
fn dot_raw(dtype: u8, raw: &[u8], x: &[f32]) -> f32 {
    quant::dot(dtype, raw, x)
}

/// `rows`개 행을 순서대로 내적한다. 여러 스레드가 서로 다른 구간을 맡으므로
/// 결과는 스레드 수와 상관없이 비트 단위로 같다.
fn matvec_rows(buf: &[u8], dtype: u8, base: usize, rb: usize, x: &[f32], out: &mut [f32]) {
    for (i, slot) in out.iter_mut().enumerate() {
        let off = base + i * rb;
        *slot = dot_raw(dtype, &buf[off..off + rb], x);
    }
}

// ------------------------------------------------------------- 상주 워커 풀
//
// matvec 한 번마다 `std::thread::scope` 로 스레드를 만들고 없애면, 토큰 하나에
// 수십 번씩 부르는 디코딩에서 생성/해제 비용이 그대로 쌓인다. 그래서 프로세스당
// 한 번만 워커 스레드를 띄워 두고(Condvar 로 재우기), 일감이 있으면 깨우는
// “역할 분담” 방식으로 바꿨다. 작업 단위는 행 구간이고 각 워커가 커서를 하나씩
// 가져가므로(work-stealing), 계산되는 행과 그 순서는 예전과 같다
// → 행별 결과는 스레드 수와 관계없이 비트 단위로 동일하다.

/// matvec 한 번의 일감을 기술하는 평범한 값(워커가 뮤텍스 안에서 복사해 간다).
///
/// 포인터는 주소(usize)로 담아 `Send`/`Sync` 를 만족시킨다. 디스패처는
/// 모든 구간이 끝날 때까지(직접 대기) 반환하지 않으므로, 주소가 가리키는
/// 버퍼·슬라이스의 수명은 작업 내내 유지된다. 각 구간은 서로 다른 출력
/// 원소만 쓰므로 동시에 만져도 겹치지 않는다.
#[derive(Clone, Copy)]
struct RowJob {
    buf: usize,
    buflen: usize,
    dtype: u8,
    base: usize,
    rb: usize,
    rows: usize,
    chunk: usize,
    x: usize,
    xlen: usize,
    out: usize,
}

#[derive(Default)]
struct PoolState {
    job: Option<RowJob>,
    /// 다음에 가져갈 구간 번호(워커들이 경쟁적으로 증가시킨다).
    cursor: usize,
    /// 끝난 구간 수.
    done: usize,
    nchunks: usize,
    /// 일감이 바뀔 때마다 1씩 증가 — 워커가 헛깨기 없이 일감을 알아챈다.
    epoch: u64,
    /// 워커가 패닉했을 때 옮겨 두는 문자열.
    panic: Option<String>,
}

struct Pool {
    state: Mutex<PoolState>,
    cv: Condvar,
}

static POOL: OnceLock<Option<Arc<Pool>>> = OnceLock::new();

/// 프로세스당 한 번만 만드는 상주 풀. 만들지 못했으면 `None`(순차 실행으로 대체).
fn pool() -> Option<Arc<Pool>> {
    POOL.get_or_init(|| Pool::start(MAX_THREADS)).clone()
}

fn lock_state(p: &Pool) -> std::sync::MutexGuard<'_, PoolState> {
    // 워커 패닉으로 뮤텍스가 독이 되어도 계속 쓸 수 있게 안쪽 값을 꺼낸다.
    p.state.lock().unwrap_or_else(|e| e.into_inner())
}

impl Pool {
    /// 워커를 `workers` 개 띄우고 풀을 만든다. 하나도 못 띄우면 `None`(순차 실행).
    fn start(workers: usize) -> Option<Arc<Pool>> {
        let pool = Arc::new(Pool {
            state: Mutex::new(PoolState::default()),
            cv: Condvar::new(),
        });
        let mut live = 0usize;
        for i in 0..workers {
            let shared = Arc::clone(&pool);
            let spawned = std::thread::Builder::new()
                .name(format!("rma-matvec-{i}"))
                .stack_size(256 * 1024)
                .spawn(move || worker_loop(&shared))
                .is_ok();
            if spawned {
                live += 1;
            }
        }
        if live == 0 {
            return None;
        }
        Some(pool)
    }
}

/// 워커 스레드 본체 — 일감(epoch 가 바뀔 때)을 기다렸다가 구간을 나눠 맡는다.
fn worker_loop(pool: &Pool) {
    let mut seen_epoch = 0u64;
    loop {
        let job: RowJob;
        let my_epoch: u64;
        {
            let mut st = lock_state(pool);
            loop {
                if st.epoch != seen_epoch && st.job.is_some() {
                    my_epoch = st.epoch;
                    seen_epoch = st.epoch;
                    job = st.job.expect("checked above");
                    break;
                }
                st = pool.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
        // 이 일감의 구간을 커서로 나눠 가진다. 남는 구간은 다른 워커가 가져간다.
        loop {
            let next = {
                let mut st = lock_state(pool);
                // 일감이 이미 끝나 다음 일감으로 바뀌었으면(늦게 깬 워커) 손대지 않는다.
                if st.epoch != my_epoch || st.cursor >= st.nchunks {
                    None
                } else {
                    let c = st.cursor;
                    st.cursor += 1;
                    Some(c)
                }
            };
            let Some(ci) = next else { break };
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_row_chunk(&job, ci);
            }));
            let mut st = lock_state(pool);
            if let Err(e) = outcome {
                if st.panic.is_none() {
                    st.panic = Some(panic_text(&e));
                }
            }
            if st.epoch == my_epoch {
                st.done += 1;
                if st.done >= st.nchunks {
                    pool.cv.notify_all();
                }
            }
        }
    }
}

fn panic_text(e: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = e.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = e.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// 구간 `ci` 의 행을 계산한다. `matvec_rows` 와 같은 순서·같은 함수를 쓰므로 결과는 비트 단위로 같다.
fn run_row_chunk(job: &RowJob, ci: usize) {
    let lo = ci * job.chunk;
    if lo >= job.rows {
        return;
    }
    let hi = (lo + job.chunk).min(job.rows);
    // SAFETY: 디스패처가 이 함수가 끝날 때까지 기다리고, 구간마다 출력 원소가 겹치지 않는다.
    unsafe {
        let buf = std::slice::from_raw_parts(job.buf as *const u8, job.buflen);
        let x = std::slice::from_raw_parts(job.x as *const f32, job.xlen);
        let out = std::slice::from_raw_parts_mut((job.out as *mut f32).add(lo), hi - lo);
        matvec_rows(buf, job.dtype, job.base + lo * job.rb, job.rb, x, out);
    }
}

/// 행 구간을 상주 풀에 맡기고 모두 끝날 때까지 기다린다.
fn run_rows_pooled(
    buf: &[u8],
    dtype: u8,
    base: usize,
    rb: usize,
    x: &[f32],
    out: &mut [f32],
    chunk: usize,
) -> Result<()> {
    let rows = out.len();
    let nchunks = rows.div_ceil(chunk.max(1));
    let Some(pool) = pool() else {
        // 워커를 하나도 못 띄웠으면(예: 프로세스 스레드 한도) 순차로 돈다.
        matvec_rows(buf, dtype, base, rb, x, out);
        return Ok(());
    };
    let job = RowJob {
        buf: buf.as_ptr() as usize,
        buflen: buf.len(),
        dtype,
        base,
        rb,
        rows,
        chunk,
        x: x.as_ptr() as usize,
        xlen: x.len(),
        out: out.as_mut_ptr() as usize,
    };
    let mut st = lock_state(&pool);
    // 앞선 일감이 남아 있으면 먼저 끝내 준다(정상 경로에서는 이미 끝나 있다).
    while st.job.is_some() {
        st = pool.cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.job = Some(job);
    st.cursor = 0;
    st.done = 0;
    st.nchunks = nchunks;
    st.panic = None;
    st.epoch = st.epoch.wrapping_add(1);
    pool.cv.notify_all();
    // 모든 구간이 끝날 때까지 기다린다 — 끝나기 전에 반환하면 워커가 해제된 메모리를 본다.
    while st.done < nchunks {
        st = pool.cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.job = None;
    let panicked = st.panic.take();
    drop(st);
    pool.cv.notify_all(); // 일감이 비었다고 기다리는 쪽(다음 디스패처)을 깨운다
    match panicked {
        Some(msg) => Err(Error::Format(format!("matvec worker panic: {msg}"))),
        None => Ok(()),
    }
}

// ------------------------------------------------------------- transformer

pub struct Session<'m> {
    pub model: &'m Model,
    /// 있으면 `lm_head` 로짓에 LoRA 어댑터 출력을 더한다(본체는 그대로).
    adapter: Option<&'m crate::adapter::Adapter>,
    max_seq: usize,
    kcache: Vec<f32>,
    vcache: Vec<f32>,
    pub pos: usize,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    attn: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    tmp: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    scores: Vec<f32>,
    /// 토큰마다 다시 만들지 않는 RMSNorm 가중치 버퍼
    norm_w: Vec<f32>,
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ms = 0f32;
    for &v in x {
        ms += v * v;
    }
    ms /= x.len().max(1) as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for i in 0..x.len() {
        let wi = if i < w.len() { w[i] } else { 1.0 };
        out[i] = x[i] * inv * wi;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl<'m> Session<'m> {
    pub fn new(model: &'m Model, max_seq: usize) -> Session<'m> {
        Session::with_adapter(model, max_seq, None)
    }

    /// 어댑터를 붙인 세션. 학습된 `adapter.rmalora` 를 추론에 반영할 때 쓴다.
    pub fn with_adapter(
        model: &'m Model,
        max_seq: usize,
        adapter: Option<&'m crate::adapter::Adapter>,
    ) -> Session<'m> {
        let max_seq = max_seq.min(model.cfg.max_seq.max(1));
        let cfg = &model.cfg;
        let kv_dim = cfg.kv_dim();
        let half = cfg.head_dim / 2;
        Session {
            model,
            adapter,
            max_seq,
            kcache: vec![0f32; cfg.n_layers * max_seq * kv_dim],
            vcache: vec![0f32; cfg.n_layers * max_seq * kv_dim],
            pos: 0,
            x: vec![0f32; cfg.hidden],
            h: vec![0f32; cfg.hidden],
            q: vec![0f32; cfg.q_dim()],
            k: vec![0f32; kv_dim],
            v: vec![0f32; kv_dim],
            o: vec![0f32; cfg.q_dim()],
            attn: vec![0f32; cfg.hidden],
            gate: vec![0f32; cfg.ffn_hidden],
            up: vec![0f32; cfg.ffn_hidden],
            tmp: vec![0f32; cfg.ffn_hidden.max(cfg.hidden).max(cfg.q_dim())],
            cos: vec![0f32; half],
            sin: vec![0f32; half],
            scores: vec![0f32; max_seq],
            norm_w: vec![0f32; cfg.hidden],
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.kcache.iter_mut().for_each(|v| *v = 0.0);
        self.vcache.iter_mut().for_each(|v| *v = 0.0);
    }

    pub fn kv_bytes(&self) -> usize {
        (self.kcache.len() + self.vcache.len()) * 4
    }

    /// 마지막 `forward` 가 남긴 최종 정규화 은닉 상태(hidden).
    /// 어댑터 학습이 이 값을 입력으로 쓴다.
    pub fn last_hidden(&self) -> &[f32] {
        &self.h[..self.model.cfg.hidden.min(self.h.len())]
    }

    fn rope(&mut self, pos: usize) {
        let cfg = &self.model.cfg;
        let head_dim = cfg.head_dim;
        let half = head_dim / 2;
        for i in 0..half {
            let freq = cfg.rope_theta.powf(-(2.0 * i as f32) / head_dim as f32);
            let ang = pos as f32 * freq;
            self.cos[i] = ang.cos();
            self.sin[i] = ang.sin();
        }
    }

    fn apply_rope(vec: &mut [f32], cos: &[f32], sin: &[f32], head_dim: usize) {
        let half = head_dim / 2;
        for h in 0..vec.len() / head_dim {
            let base = h * head_dim;
            for i in 0..half {
                let a = vec[base + i];
                let b = vec[base + i + half];
                vec[base + i] = a * cos[i] - b * sin[i];
                vec[base + i + half] = b * cos[i] + a * sin[i];
            }
        }
    }

    /// 토큰 하나를 넣고 다음 토큰 로짓을 돌려준다(Prefill·생성 공용).
    /// 호출마다 새 백터를 만들지 않고 `self.logits_buf` 를 재사용한다.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        self.forward_into(token, &mut logits)?;
        Ok(logits)
    }

    /// 토큰 하나를 넣고 로짓을 `logits` 에 채운다. 버퍼를 재사용하려면 이 함수를 쓴다.
    pub fn forward_into(&mut self, token: u32, logits: &mut Vec<f32>) -> Result<()> {
        if self.pos >= self.max_seq {
            return Err(Error::Unsupported(format!(
                "sequence full ({} tokens); increase max_seq / reset",
                self.max_seq
            )));
        }
        let m = self.model;
        let cfg = &m.cfg;
        let hidden = cfg.hidden;
        let head_dim = cfg.head_dim;
        let n_heads = cfg.n_heads;
        let n_kv = cfg.n_kv_heads;
        let kv_dim = cfg.kv_dim();
        let group = cfg.kv_group();
        let pos = self.pos;
        self.rope(pos);

        m.embedding_row("model.embed_tokens.weight", token, &mut self.x)?;

        for l in 0..cfg.n_layers {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            // --- attention ---
            m.vec_f32(&p("input_layernorm.weight"), &mut self.norm_w)?;
            rmsnorm(&self.x, &self.norm_w, cfg.norm_eps, &mut self.h);

            m.matvec(&p("self_attn.q_proj.weight"), &self.h, &mut self.q)?;
            m.matvec(&p("self_attn.k_proj.weight"), &self.h, &mut self.k)?;
            m.matvec(&p("self_attn.v_proj.weight"), &self.h, &mut self.v)?;
            // bias (Qwen2 계열은 q/k/v 에 bias 가 있다). 없으면 0.
            for i in 0..self.tmp.len() {
                self.tmp[i] = 0.0;
            }
            m.opt_vec_f32(&p("self_attn.q_proj.bias"), &mut self.tmp)?;
            for i in 0..self.q.len() {
                self.q[i] += self.tmp[i];
            }
            for i in 0..self.tmp.len() {
                self.tmp[i] = 0.0;
            }
            m.opt_vec_f32(&p("self_attn.k_proj.bias"), &mut self.tmp)?;
            for i in 0..self.k.len() {
                self.k[i] += self.tmp[i];
            }
            for i in 0..self.tmp.len() {
                self.tmp[i] = 0.0;
            }
            m.opt_vec_f32(&p("self_attn.v_proj.bias"), &mut self.tmp)?;
            for i in 0..self.v.len() {
                self.v[i] += self.tmp[i];
            }

            Self::apply_rope(&mut self.q, &self.cos, &self.sin, head_dim);
            Self::apply_rope(&mut self.k, &self.cos, &self.sin, head_dim);

            // KV 캐시 저장
            let base = l * self.max_seq * kv_dim + pos * kv_dim;
            self.kcache[base..base + kv_dim].copy_from_slice(&self.k);
            self.vcache[base..base + kv_dim].copy_from_slice(&self.v);

            let scale = 1.0 / (head_dim as f32).sqrt();
            for hh in 0..n_heads {
                let kvh = hh / group;
                let q_off = hh * head_dim;
                let kv_off = kvh * head_dim;
                let mut maxs = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let kb = l * self.max_seq * kv_dim + t * kv_dim + kv_off;
                    let mut s = 0f32;
                    for d in 0..head_dim {
                        s += self.q[q_off + d] * self.kcache[kb + d];
                    }
                    s *= scale;
                    self.scores[t] = s;
                    if s > maxs {
                        maxs = s;
                    }
                }
                let mut sum = 0f32;
                for t in 0..=pos {
                    let e = (self.scores[t] - maxs).exp();
                    self.scores[t] = e;
                    sum += e;
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for d in 0..head_dim {
                    self.attn[q_off + d] = 0.0;
                }
                for t in 0..=pos {
                    let w = self.scores[t] * inv;
                    let vb = l * self.max_seq * kv_dim + t * kv_dim + kv_off;
                    for d in 0..head_dim {
                        self.attn[q_off + d] += w * self.vcache[vb + d];
                    }
                }
            }
            let _ = n_kv;
            m.matvec(&p("self_attn.o_proj.weight"), &self.attn, &mut self.o)?;
            // 잔차
            for i in 0..hidden {
                self.x[i] += self.o[i];
            }

            // --- MLP (SwiGLU) ---
            m.vec_f32(&p("post_attention_layernorm.weight"), &mut self.norm_w)?;
            rmsnorm(&self.x, &self.norm_w, cfg.norm_eps, &mut self.h);
            m.matvec(&p("mlp.gate_proj.weight"), &self.h, &mut self.gate)?;
            m.matvec(&p("mlp.up_proj.weight"), &self.h, &mut self.up)?;
            for i in 0..cfg.ffn_hidden {
                self.gate[i] = silu(self.gate[i]) * self.up[i];
            }
            m.matvec(&p("mlp.down_proj.weight"), &self.gate, &mut self.tmp)?;
            for i in 0..hidden {
                self.x[i] += self.tmp[i];
            }
        }

        m.vec_f32("model.norm.weight", &mut self.norm_w)?;
        rmsnorm(&self.x, &self.norm_w, cfg.norm_eps, &mut self.h);
        self.pos += 1;
        logits.clear();
        logits.resize(cfg.vocab_size, 0.0);
        m.matvec(m.lm_head_name(), &self.h, logits)?;
        // LoRA: 본체 로짓 + scale·B(A·h). 학습 전(B=0)에는 값이 그대로다.
        if let Some(ad) = self.adapter {
            ad.apply(&self.h, logits);
        }
        Ok(())
    }
}

/// ChatML 프롬프트 (Qwen2.5-Instruct 계열과 동일한 형식)
pub fn chatml_prompt(system: Option<&str>, history: &[(bool, String)], user: &str) -> String {
    let mut s = String::new();
    if let Some(sys) = system {
        s.push_str("<|im_start|>system\n");
        s.push_str(sys);
        s.push_str("<|im_end|>\n");
    }
    for (is_user, msg) in history {
        s.push_str(if *is_user {
            "<|im_start|>user\n"
        } else {
            "<|im_start|>assistant\n"
        });
        s.push_str(msg);
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>user\n");
    s.push_str(user);
    s.push_str("<|im_end|>\n<|im_start|>assistant\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_format() {
        let p = chatml_prompt(Some("S"), &[(true, "안녕".into())], "질문");
        assert!(p.starts_with("<|im_start|>system\nS<|im_end|>\n"));
        assert!(p.ends_with("<|im_start|>assistant\n"));
        assert!(p.contains("<|im_start|>user\n질문<|im_end|>\n"));
    }

    #[test]
    #[cfg(unix)]
    fn load_parts_matches_single_file() {
        // 픽스처를 텐서 경계와 무관한 지점(파일 크기의 1/3)에서둘로 잘라
        // 가상 주소 연속 매핑이 단일 파일과 같은 바이트를 보는지 확인한다.
        let raw = std::fs::read("tests/fixtures/tiny.rma300").expect("fixture");
        let dir = std::env::temp_dir().join(format!(
            "rma-parts-{}-{}",
            crate::now_unix(),
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // mmap 은 페이지 단위 주소에만 고정할 수 있으므로, 조각 경계는 4KB 배수여야 한다.
        let cut = (raw.len() / 3 / 4096).max(1) * 4096;
        assert!(cut < raw.len());
        let a = dir.join("tiny.rma300.part01");
        let b = dir.join("tiny.rma300.part02");
        std::fs::write(&a, &raw[..cut]).unwrap();
        std::fs::write(&b, &raw[cut..]).unwrap();

        let single = Model::load("tests/fixtures/tiny.rma300").unwrap();
        let parts = Model::load_parts(&[a.to_str().unwrap(), b.to_str().unwrap()]).unwrap();
        assert_eq!(parts.cfg.n_layers, single.cfg.n_layers);
        assert_eq!(parts.cfg.vocab_size, single.cfg.vocab_size);
        assert_eq!(parts.bytes(), single.bytes(), "매핑된 바이트가 원본과 다름");

        let ids = single.tok.encode("the hi");
        let mut s1 = Session::new(&single, single.cfg.max_seq);
        let mut s2 = Session::new(&parts, parts.cfg.max_seq);
        let mut l1 = Vec::new();
        let mut l2 = Vec::new();
        for &t in &ids {
            l1 = s1.forward(t).unwrap();
            l2 = s2.forward(t).unwrap();
        }
        assert_eq!(l1, l2, "조각 로드 로짓이 단일 파일과 다름");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn row_bytes_math() {
        assert_eq!(row_bytes(quant::DTYPE_F32, 10), 40);
        assert_eq!(row_bytes(quant::DTYPE_Q4, 32), 18);
        assert_eq!(row_bytes(quant::DTYPE_Q4, 33), 36);
    }

    #[test]
    fn thread_cap_is_bounded() {
        set_thread_limit(1);
        assert_eq!(thread_cap(), 1);
        set_thread_limit(99);
        assert_eq!(thread_cap(), MAX_THREADS);
        set_thread_limit(0);
        assert!((1..=MAX_THREADS).contains(&thread_cap()));
    }

    #[test]
    fn small_matrices_stay_single_threaded() {
        set_thread_limit(6);
        // 128x128 = 16K — 스레드 비용이 더 큰 구간
        assert_eq!(plan_threads(128, 128), 1);
        // 출력 투영처럼 큰 행렬만 나눈다
        assert!(plan_threads(896, 896) > 1);
        // 행이 아주 적으면(1) 무조건 순차
        assert_eq!(plan_threads(1, 100_000), 1);
        set_thread_limit(0);
    }
}
