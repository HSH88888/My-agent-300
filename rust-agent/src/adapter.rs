//! 순수 러스트 온디바이스 LoRA(저랭크 출력 어댑터).
//!
//! 268MB `.rma300` 본체는 **읽기 전용**으로 두고, 그 옆에 작은 어댑터 파일
//! (`adapter.rmalora`)만 저장한다. 구조는 마지막 은닉 상태 `h`(hidden) → 저랭크
//! `A`(rank×hidden) → `B`(vocab×rank) 이고, 추론할 때 `lm_head` 로짓에
//! `scale · B(A·h)` 를 더한다. `B` 를 0으로 시작하므로 학습 전에는 출력이 본체와
//! 똑같고, 학습하면 바뀐 부분만 파일에 남는다.
//!
//! 학습(`learn_pair`)은 실제 모델 forward 로 각 타깃 토큰 위치의 hidden state 와
//! **베이스 로짓**을 모은 뒤(본체는 고정), cross-entropy 그래디언트로 `A`,`B` 를
//! AdamW 로 갱신한다. 외부 크레이트 없이 `std` 만 쓴다.
//!
//! 파일 포맷(리틀 엔디언):
//! ```text
//! magic[8] "RMALORA\0"
//! u32 version=1, u32 rank, u32 in_dim, u32 out_dim
//! f32 scale, u64 steps, u64 trained_tokens, f32 last_loss
//! u32 name_len + name bytes
//! f32 A[rank*in_dim], f32 B[out_dim*rank]
//! ```

use crate::model::{Model, Session};
use crate::rng::Rng;
use crate::{now_unix, Error, Result};
use std::fs;
use std::path::{Path, PathBuf};

pub const ADAPTER_FILE: &str = "adapter.rmalora";
pub const MAGIC: [u8; 8] = *b"RMALORA\0";
pub const FORMAT_VERSION: u32 = 1;
/// 모바일에서도 부담 없는 기본 랭크.
pub const DEFAULT_RANK: usize = 4;

#[derive(Debug, Clone)]
pub struct Adapter {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    /// 어댑터 출력의 세기(1.0 = 학습한 그대로).
    pub scale: f32,
    pub model_name: String,
    /// A: rank × in_dim (행 단위)
    pub a: Vec<f32>,
    /// B: out_dim × rank (행 단위)
    pub b: Vec<f32>,
    pub steps: u64,
    pub trained_tokens: u64,
    pub last_loss: f32,
    pub path: Option<PathBuf>,
    // AdamW 상태(파일에는 저장하지 않는다)
    m_a: Vec<f32>,
    v_a: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
    t: u64,
}

#[derive(Debug, Clone)]
pub struct LearnConfig {
    /// 같은 문장을 몇 번 반복해 학습할지.
    pub epochs: usize,
    /// 한 번에 학습할 타깃 토큰 수 상한(모바일 지연 제한).
    pub max_target_tokens: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
}

impl Default for LearnConfig {
    fn default() -> Self {
        LearnConfig {
            // 스텝(역전파)은 싸고 forward 만 비싸다. epoch 를 늘려 loss 를 확실히 낮춘다.
            epochs: 8,
            max_target_tokens: 12,
            lr: 0.01,
            weight_decay: 0.01,
            grad_clip: 5.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LearnReport {
    pub steps: u64,
    pub target_tokens: usize,
    pub epochs: usize,
    /// 첫 에폭의 평균 loss
    pub loss_first: f32,
    /// 마지막 에폭의 평균 loss
    pub loss_last: f32,
}

impl LearnReport {
    pub fn loss_delta(&self) -> f32 {
        self.loss_first - self.loss_last
    }
}

impl Adapter {
    /// 새 어댑터. `B = 0` 이라 학습 전에는 본체 출력을 바꾸지 않는다.
    pub fn new(rank: usize, in_dim: usize, out_dim: usize, model_name: &str) -> Adapter {
        let rank = rank.max(1);
        let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15 ^ now_unix());
        let a: Vec<f32> = (0..rank * in_dim)
            .map(|_| (rng.next_f32() - 0.5) * 0.04)
            .collect();
        let b = vec![0f32; out_dim * rank];
        Adapter {
            rank,
            in_dim,
            out_dim,
            scale: 1.0,
            model_name: model_name.to_string(),
            m_a: vec![0f32; a.len()],
            v_a: vec![0f32; a.len()],
            m_b: vec![0f32; b.len()],
            v_b: vec![0f32; b.len()],
            a,
            b,
            steps: 0,
            trained_tokens: 0,
            last_loss: 0.0,
            path: None,
            t: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.out_dim == 0 || self.in_dim == 0
    }

    /// 이 모델에 그대로 쓸 수 있는 어댑터인지(차원·모델 이름).
    pub fn matches_model(&self, model: &Model) -> bool {
        self.in_dim == model.cfg.hidden
            && self.out_dim == model.cfg.vocab_size
            && (self.model_name.is_empty() || self.model_name == model.cfg.name)
    }

    /// 모델 차원에 맞춘다. 다르면 새로 만든다(다른 모델의 어댑터는 쓰지 않는다).
    pub fn ensure_model(&mut self, model: &Model) -> bool {
        if self.matches_model(model) {
            return false;
        }
        let rank = if self.rank == 0 { DEFAULT_RANK } else { self.rank };
        *self = Adapter::new(rank, model.cfg.hidden, model.cfg.vocab_size, &model.cfg.name);
        true
    }

    /// `h` → 저랭크 `z = A·h`
    fn project(&self, h: &[f32], out: &mut [f32]) {
        for j in 0..self.rank {
            let row = &self.a[j * self.in_dim..(j + 1) * self.in_dim];
            let mut s = 0f32;
            for i in 0..self.in_dim {
                s += row[i] * h[i];
            }
            out[j] = s;
        }
    }

    /// 로짓에 `scale · B(A·h)` 를 더한다. 차원이 맞지 않으면 아무것도 하지 않는다.
    pub fn apply(&self, h: &[f32], logits: &mut [f32]) {
        if self.is_empty() || h.len() != self.in_dim || logits.len() != self.out_dim {
            return;
        }
        let mut z = vec![0f32; self.rank];
        self.project(h, &mut z);
        for v in 0..self.out_dim {
            let row = &self.b[v * self.rank..(v + 1) * self.rank];
            let mut s = 0f32;
            for j in 0..self.rank {
                s += row[j] * z[j];
            }
            logits[v] += self.scale * s;
        }
    }

    /// 어댑터만의 출력(테스트·설명용).
    pub fn delta(&self, h: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.out_dim];
        self.apply(h, &mut out);
        out
    }

    // ------------------------------------------------------------- 학습

    /// `prompt` 뒤에 `target` 이 오도록 모델을 돌려 hidden state 를 모으고,
    /// 각 타깃 토큰에 대해 cross-entropy 로 `A`,`B` 를 `cfg.epochs` 회 갱신한다.
    ///
    /// 본체 가중치는 건드리지 않는다(베이스 로짓은 한 번만 계산해 재사용).
    pub fn learn_pair(
        &mut self,
        model: &Model,
        prompt: &str,
        target: &str,
        cfg: &LearnConfig,
    ) -> Result<LearnReport> {
        self.ensure_model(model);
        let mut target_ids = model.tok.encode(target);
        if target_ids.is_empty() {
            return Err(Error::Unsupported("learn_pair: target 이 비었습니다".into()));
        }
        let cap = cfg.max_target_tokens.max(1);
        target_ids.truncate(cap);

        let max_seq = model.cfg.max_seq.max(2);
        let mut prompt_ids = model.tok.encode(prompt);
        // 시퀀스가 넘치면 프롬프트 앞쪽을 버리고 타깃은 끝까지 남긴다.
        let room = max_seq.saturating_sub(target_ids.len() + 1);
        if prompt_ids.len() > room {
            let drop = prompt_ids.len() - room;
            prompt_ids.drain(0..drop);
        }
        if prompt_ids.is_empty() {
            // 프롬프트가 없으면 시작 토큰(bos/im_start)을 쓴다.
            prompt_ids.push(model.cfg.bos_id);
        }

        let mut sess = Session::new(model, max_seq);
        let mut scratch: Vec<f32> = Vec::new();
        for &t in &prompt_ids {
            sess.forward_into(t, &mut scratch)?;
        }

        // 타깃 각 위치의 (hidden, base_logits, 정답 토큰)
        let mut samples: Vec<(Vec<f32>, Vec<f32>, u32)> = Vec::new();
        for &t in &target_ids {
            let h = sess.last_hidden().to_vec();
            let base = model.logits(&h)?;
            samples.push((h, base, t));
            if sess.forward_into(t, &mut scratch).is_err() {
                break; // 시퀀스가 가득 차면 모은 위치까지만 학습
            }
        }
        if samples.is_empty() {
            return Ok(LearnReport::default());
        }

        let epochs = cfg.epochs.max(1);
        let mut report = LearnReport {
            target_tokens: samples.len(),
            epochs,
            ..Default::default()
        };
        let mut logits: Vec<f32> = Vec::new();
        let mut grad: Vec<f32> = vec![0f32; self.out_dim];
        // 학습 전 기준 loss(현재 어댑터 그대로) — 이 값보다 낮아져야 "배웠다"고 본다.
        let mut base_sum = 0f32;
        for (h, base, want) in &samples {
            logits.clear();
            logits.extend_from_slice(base);
            self.apply(h, &mut logits);
            base_sum += softmax_ce_grad(&logits, *want, &mut grad);
        }
        report.loss_first = base_sum / samples.len() as f32;
        report.loss_last = report.loss_first;
        for _ in 0..epochs {
            let mut sum = 0f32;
            for (h, base, want) in &samples {
                logits.clear();
                logits.extend_from_slice(base);
                self.apply(h, &mut logits);
                let loss = softmax_ce_grad(&logits, *want, &mut grad);
                sum += loss;
                self.adamw_step(h, &grad, cfg);
                report.steps += 1;
                self.steps += 1;
            }
            report.loss_last = sum / samples.len() as f32;
            self.trained_tokens += samples.len() as u64;
        }
        self.last_loss = report.loss_last;
        Ok(report)
    }

    /// cross-entropy 그래디언트 `p - onehot` 로 AdamW 한 스텝.
    fn adamw_step(&mut self, h: &[f32], g: &[f32], cfg: &LearnConfig) {
        let r = self.rank;
        let n_in = self.in_dim;
        let n_out = self.out_dim;
        if r == 0 || n_in == 0 || n_out == 0 || g.len() != n_out || h.len() != n_in {
            return;
        }
        let mut z = vec![0f32; r];
        self.project(h, &mut z);

        let mut ga = vec![0f32; r * n_in];
        let mut gb = vec![0f32; n_out * r];
        // gB[v][j] = scale · g[v] · z[j]
        for v in 0..n_out {
            let gv = g[v] * self.scale;
            if gv == 0.0 {
                continue;
            }
            let row = &mut gb[v * r..(v + 1) * r];
            for j in 0..r {
                row[j] = gv * z[j];
            }
        }
        // gA[j][i] = scale · (Σ_v g[v]·B[v][j]) · h[i]
        let mut gz = vec![0f32; r];
        for v in 0..n_out {
            let gv = g[v] * self.scale;
            if gv == 0.0 {
                continue;
            }
            for j in 0..r {
                gz[j] += gv * self.b[v * r + j];
            }
        }
        for j in 0..r {
            for i in 0..n_in {
                ga[j * n_in + i] = gz[j] * h[i];
            }
        }

        // 그래디언트 클리핑(폭주 방지)
        let norm: f32 = ga
            .iter()
            .chain(gb.iter())
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        let clip = if cfg.grad_clip > 0.0 && norm > cfg.grad_clip {
            cfg.grad_clip / norm
        } else {
            1.0
        };

        self.t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 - b1.powi(self.t.min(1_000_000) as i32);
        let bc2 = 1.0 - b2.powi(self.t.min(1_000_000) as i32);
        let lr = cfg.lr.max(1e-6);
        let wd = cfg.weight_decay.max(0.0);

        for i in 0..ga.len() {
            let g = ga[i] * clip;
            self.m_a[i] = b1 * self.m_a[i] + (1.0 - b1) * g;
            self.v_a[i] = b2 * self.v_a[i] + (1.0 - b2) * g * g;
            let mh = self.m_a[i] / bc1;
            let vh = self.v_a[i] / bc2;
            self.a[i] -= lr * (mh / (vh.sqrt() + eps) + wd * self.a[i]);
        }
        for i in 0..gb.len() {
            let g = gb[i] * clip;
            self.m_b[i] = b1 * self.m_b[i] + (1.0 - b1) * g;
            self.v_b[i] = b2 * self.v_b[i] + (1.0 - b2) * g * g;
            let mh = self.m_b[i] / bc1;
            let vh = self.v_b[i] / bc2;
            self.b[i] -= lr * (mh / (vh.sqrt() + eps) + wd * self.b[i]);
        }
    }

    // ------------------------------------------------------------- 파일

    /// 파일에 저장할 바이트 수(헤더 + 가중치).
    pub fn encoded_len(&self) -> u64 {
        (8 + 4 * 4 + 4 + 8 + 8 + 4 + 4 + self.model_name.len()
            + self.a.len() * 4
            + self.b.len() * 4) as u64
    }

    /// 저장된 파일 크기(없으면 저장될 크기).
    pub fn file_bytes(&self) -> u64 {
        match &self.path {
            Some(p) => fs::metadata(p).map(|m| m.len()).unwrap_or_else(|_| self.encoded_len()),
            None => self.encoded_len(),
        }
    }

    pub fn save<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let path = path.as_ref().to_path_buf();
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        let mut out = Vec::with_capacity(self.encoded_len() as usize);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.rank as u32).to_le_bytes());
        out.extend_from_slice(&(self.in_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.out_dim as u32).to_le_bytes());
        out.extend_from_slice(&self.scale.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        out.extend_from_slice(&self.trained_tokens.to_le_bytes());
        out.extend_from_slice(&self.last_loss.to_le_bytes());
        let name = self.model_name.as_bytes();
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name);
        for x in &self.a {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.b {
            out.extend_from_slice(&x.to_le_bytes());
        }
        let tmp = path.with_extension("rmalora.tmp");
        fs::write(&tmp, &out)?;
        fs::rename(&tmp, &path)?;
        self.path = Some(path);
        Ok(())
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Adapter> {
        let path = path.as_ref().to_path_buf();
        let buf = fs::read(&path)?;
        let mut r = Rd { b: &buf, i: 0 };
        if r.bytes(8)? != MAGIC {
            return Err(Error::Format("adapter magic mismatch".into()));
        }
        let ver = r.u32()?;
        if ver != FORMAT_VERSION {
            return Err(Error::Unsupported(format!("adapter version {ver}")));
        }
        let rank = r.u32()? as usize;
        let in_dim = r.u32()? as usize;
        let out_dim = r.u32()? as usize;
        let scale = r.f32()?;
        let steps = r.u64()?;
        let trained_tokens = r.u64()?;
        let last_loss = r.f32()?;
        let nl = r.u32()? as usize;
        let model_name = String::from_utf8_lossy(r.bytes(nl)?).to_string();
        let mut a = Vec::with_capacity(rank * in_dim);
        for _ in 0..rank * in_dim {
            a.push(r.f32()?);
        }
        let mut b = Vec::with_capacity(out_dim * rank);
        for _ in 0..out_dim * rank {
            b.push(r.f32()?);
        }
        Ok(Adapter {
            m_a: vec![0f32; a.len()],
            v_a: vec![0f32; a.len()],
            m_b: vec![0f32; b.len()],
            v_b: vec![0f32; b.len()],
            rank,
            in_dim,
            out_dim,
            scale,
            model_name,
            a,
            b,
            steps,
            trained_tokens,
            last_loss,
            path: Some(path),
            t: 0,
        })
    }

    /// 사람이 읽는 한 줄 요약.
    pub fn summary(&self) -> String {
        format!(
            "어댑터 rank {} · {}스텝 · loss {:.4} · {:.2}MB",
            self.rank,
            self.steps,
            self.last_loss,
            self.file_bytes() as f64 / (1024.0 * 1024.0)
        )
    }
}

/// softmax + cross-entropy. 로짓을 확률로 바꾸고 `want` 의 확률을 1 떨어뜨려
/// 그래디언트(`p - onehot`)를 `grad` 에 쓴 뒤 loss 를 돌려준다.
fn softmax_ce_grad(logits: &[f32], want: u32, grad: &mut [f32]) -> f32 {
    let n = logits.len().min(grad.len());
    let mut max = f32::NEG_INFINITY;
    for &v in &logits[..n] {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0f32;
    for i in 0..n {
        let e = (logits[i] - max).exp();
        grad[i] = e;
        sum += e;
    }
    if !(sum > 0.0) || !sum.is_finite() {
        grad[..n].iter_mut().for_each(|x| *x = 0.0);
        return 0.0;
    }
    let inv = 1.0 / sum;
    for i in 0..n {
        grad[i] *= inv;
    }
    let w = (want as usize).min(n.saturating_sub(1));
    let p = grad[w].max(1e-12);
    grad[w] -= 1.0;
    -p.ln()
}

struct Rd<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Rd<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self
            .b
            .get(self.i..self.i + n)
            .ok_or_else(|| Error::Format("adapter eof".into()))?;
        self.i += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        let s = self.bytes(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let s = self.bytes(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rma-adapter-{tag}-{}-{}",
            now_unix(),
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn fixture() -> Model {
        Model::load("tests/fixtures/tiny.rma300").expect("tiny fixture")
    }

    #[test]
    fn new_adapter_is_noop_on_logits() {
        let m = fixture();
        let ad = Adapter::new(4, m.cfg.hidden, m.cfg.vocab_size, &m.cfg.name);
        let mut s = Session::new(&m, m.cfg.max_seq);
        let mut logits = Vec::new();
        for t in m.tok.encode("the") {
            s.forward_into(t, &mut logits).unwrap();
        }
        let h = s.last_hidden().to_vec();
        let base = m.logits(&h).unwrap();
        let mut with = base.clone();
        ad.apply(&h, &mut with);
        assert_eq!(base, with, "B=0 이면 어댑터는 출력을 바꾸지 않는다");
    }

    #[test]
    fn adapter_learns_persists_and_reloads() {
        let m = fixture();
        let d = tmpdir("learn");
        let path = d.join(ADAPTER_FILE);
        let mut ad = Adapter::new(4, m.cfg.hidden, m.cfg.vocab_size, &m.cfg.name);

        let cfg = LearnConfig::default();
        let rep = ad
            .learn_pair(&m, "the hi", "hi", &cfg)
            .expect("learn_pair");
        assert!(rep.steps > 0, "학습 스텝이 있어야 한다");
        assert!(
            rep.loss_last < rep.loss_first,
            "loss 가 줄어야 한다: {} → {}",
            rep.loss_first,
            rep.loss_last
        );
        assert!(ad.file_bytes() > 1024, "어댑터 파일 크기가 잡혀야 한다");

        ad.save(&path).unwrap();
        assert!(path.is_file());
        let size = fs::metadata(&path).unwrap().len();
        assert!(size > 1024);

        let loaded = Adapter::load(&path).unwrap();
        assert_eq!(loaded.steps, ad.steps);
        assert_eq!(loaded.rank, 4);
        assert!(loaded.last_loss == ad.last_loss || (loaded.last_loss - ad.last_loss).abs() < 1e-6);

        // 같은 hidden state 에서 학습한 어댑터와 다시 읽은 어댑터가 같은 출력을 낸다
        let mut s = Session::new(&m, m.cfg.max_seq);
        let mut logits = Vec::new();
        for t in m.tok.encode("the hi") {
            s.forward_into(t, &mut logits).unwrap();
        }
        let h = s.last_hidden().to_vec();
        let mut a1 = m.logits(&h).unwrap();
        let base = a1.clone();
        ad.apply(&h, &mut a1);
        let mut a2 = base.clone();
        loaded.apply(&h, &mut a2);
        for (x, y) in a1.iter().zip(a2.iter()) {
            assert!((x - y).abs() < 1e-5, "재로드 어댑터 출력이 다르다");
        }
        let changed = a1
            .iter()
            .zip(base.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(changed > 1e-4, "학습 후 출력이 달라져야 한다 ({changed})");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn wrong_model_adapter_is_replaced() {
        let m = fixture();
        let mut ad = Adapter::new(4, 999, 7, "다른 모델");
        assert!(ad.ensure_model(&m));
        assert_eq!(ad.in_dim, m.cfg.hidden);
        assert_eq!(ad.out_dim, m.cfg.vocab_size);
        assert_eq!(ad.steps, 0);
    }

    #[test]
    fn session_with_adapter_changes_logits() {
        let m = fixture();
        let mut ad = Adapter::new(4, m.cfg.hidden, m.cfg.vocab_size, &m.cfg.name);
        let cfg = LearnConfig::default();
        ad.learn_pair(&m, "the", "hi", &cfg).unwrap();
        let ids = m.tok.encode("the");
        let mut plain = Session::new(&m, m.cfg.max_seq);
        let mut tuned = Session::with_adapter(&m, m.cfg.max_seq, Some(&ad));
        let mut l0 = Vec::new();
        let mut l1 = Vec::new();
        for &t in &ids {
            plain.forward_into(t, &mut l0).unwrap();
            tuned.forward_into(t, &mut l1).unwrap();
        }
        let diff = l0
            .iter()
            .zip(l1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(diff > 1e-4, "Session 이 어댑터를 적용해야 한다 ({diff})");
    }
}
