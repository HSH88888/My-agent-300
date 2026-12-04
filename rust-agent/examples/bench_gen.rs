//! 실제 `.rma300` 모델로 prefill·생성 속도를 재는 벤치(릴리스 전용).
//!
//! ```text
//! cargo run --release --example bench_gen -- models/qwen2.5-0.5b-instruct-q4.rma300 16
//! RMA_THREADS=1 cargo run --release --example bench_gen     # 순차(병렬화 전) 기준
//! ```
//!
//! 출력: 모델 로드 시간, 프롬프트 토큰 수, prefill ms/tok, 생성 ms/tok, 사용 스레드 수.

use rma300::model::{set_thread_limit, Model, Session};
use rma300::sampler::argmax;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "models/qwen2.5-0.5b-instruct-q4.rma300".to_string());
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    if let Some(t) = args.get(3).and_then(|s| s.parse::<usize>().ok()) {
        set_thread_limit(t);
    }

    let t = Instant::now();
    let m = Model::load(&path).expect("모델 로드");
    let load_ms = t.elapsed().as_secs_f64() * 1000.0;

    let prompt = "<|im_start|>system\n너는 사용자 전용 온디바이스 비서다. 짧게 답한다.<|im_end|>\n\
                  <|im_start|>user\n오늘 기분이 어때요?<|im_end|>\n<|im_start|>assistant\n";
    let ids = m.tok.encode(prompt);
    let cfg = &m.cfg;
    println!(
        "모델: {} · {:.1}MB · layers {} hidden {} heads {}/{} ffn {} vocab {} max_seq {}",
        cfg.name,
        std::fs::metadata(&path).map(|x| x.len()).unwrap_or(0) as f64 / 1048576.0,
        cfg.n_layers,
        cfg.hidden,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.ffn_hidden,
        cfg.vocab_size,
        cfg.max_seq
    );
    println!(
        "스레드: {} · 로드 {:.0} ms · 프롬프트 {}토큰 · 생성 {}토큰",
        rma300::model::thread_cap(),
        load_ms,
        ids.len(),
        n
    );

    let mut s = Session::new(&m, 512);
    let t = Instant::now();
    let mut logits = Vec::new();
    for &id in &ids {
        logits = s.forward(id).expect("prefill");
    }
    let prefill = t.elapsed().as_secs_f64();
    println!(
        "prefill: {:.0} ms ({:.1} ms/tok)",
        prefill * 1000.0,
        prefill * 1000.0 / ids.len().max(1) as f64
    );

    let mut tok = argmax(&logits);
    let t = Instant::now();
    let mut text = String::new();
    for _ in 0..n {
        text.push_str(&m.tok.decode(&[tok]));
        logits = s.forward(tok).expect("decode");
        tok = argmax(&logits);
    }
    let el = t.elapsed().as_secs_f64();
    println!(
        "생성: {:.1} ms/tok ({}토큰 {:.1} s) · 샘플 {}",
        el * 1000.0 / n.max(1) as f64,
        n,
        el,
        text.chars().take(40).collect::<String>().replace('\n', " ")
    );
}
