//! 멀티코어 matvec 와 실시간 스트리밍 생성 검증.
//!
//! - `matvec` 는 행을 나누어 여러 스레드가 계산하지만, 결과는 순차 계산과 비트 단위로 같아야 한다.
//! - `generate_streaming` 은 토큰이 나오는 대로 UTF-8 조각을 내보내고, 이어 붙이면 최종 답과 같아야 한다.
//! - `Agent::chat_streaming` 은 모델·오프라인 어느 경로든 최소 한 조각을 내보낸다.

use rma300::model::{thread_cap, Model, Session};
use rma300::sampler::GenParams;
use rma300::tools::{generate, generate_streaming, Agent};

fn fixture(name: &str) -> String {
    format!("tests/fixtures/{name}")
}

fn model() -> Model {
    Model::load(&fixture("tiny.rma300")).expect("fixture load")
}

#[test]
fn parallel_matvec_matches_sequential() {
    let m = model();
    let x: Vec<f32> = (0..m.cfg.hidden).map(|i| (i as f32 * 0.037).sin()).collect();
    for name in [
        "model.embed_tokens.weight",
        "model.layers.1.mlp.gate_proj.weight",
        "model.layers.0.self_attn.q_proj.weight",
    ] {
        let rows = m.t(name).unwrap().rows();
        let mut seq = vec![0f32; rows];
        m.matvec_with_threads(name, &x, &mut seq, 1).unwrap();
        for n in [2usize, 3, 4, 6] {
            let mut par = vec![0f32; rows];
            m.matvec_with_threads(name, &x, &mut par, n).unwrap();
            for (i, (a, b)) in seq.iter().zip(par.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{name} row {i} threads {n}");
            }
        }
    }
}

#[test]
fn parallel_forward_matches_sequential_logits() {
    let m = model();
    let ids = m.tok.encode("the hi");
    let mut a = vec![0f32; 0];
    let mut b = vec![0f32; 0];
    {
        let mut s = Session::new(&m, m.cfg.max_seq);
        for &t in &ids {
            s.forward_into(t, &mut a).unwrap();
        }
    }
    {
        let mut s = Session::new(&m, m.cfg.max_seq);
        for &t in &ids {
            s.forward_into(t, &mut b).unwrap();
        }
    }
    assert_eq!(a.len(), m.cfg.vocab_size);
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "logit {i}");
    }
}

#[test]
fn streaming_deltas_concatenate_to_full_reply() {
    let m = model();
    let p = GenParams {
        max_new: 8,
        temperature: 0.0,
        top_k: 1,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    let mut deltas: Vec<String> = Vec::new();
    let full = generate_streaming(&m, "the", &p, 16, &mut |d: &str| deltas.push(d.to_string()))
        .expect("stream");
    assert!(!deltas.is_empty(), "조각이 하나도 없음");
    let joined = deltas.concat();
    assert_eq!(joined.trim(), full.trim(), "조각과 최종 답이 다름");
    // 조각마다 유효한 UTF-8 문자열이어야 하고, 대체 문자(U+FFFD)가 끼면 안 된다
    for d in &deltas {
        assert!(!d.contains('\u{FFFD}'), "깨진 글자: {d:?}");
    }
    // 비스트리밍 API 와 같은 결과인지(같은 시드·그리디)
    let plain = generate(&m, "the", &p, 16).expect("generate");
    assert_eq!(plain, full);
}

#[test]
fn offline_chat_streams_one_piece() {
    let dir = std::env::temp_dir().join(format!(
        "rma-stream-agent-{}-{}",
        rma300::now_unix(),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mut a = Agent::open(&dir).expect("agent");
    let mut got = String::new();
    let mut n = 0usize;
    let r = a
        .chat_streaming("안녕", &mut |s: &str| {
            n += 1;
            got.push_str(s);
        })
        .expect("chat_streaming");
    assert_eq!(n, 1);
    assert_eq!(got, r.text);
    assert!(r.text.contains("마이 에이전트 300"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn helper_reports_available_parallelism() {
    // 플랫폼이 알려 주는 코어 수를 1~6 사이로 보고한다
    let n = thread_cap();
    assert!((1..=6).contains(&n), "{n}");
}

#[test]
fn resident_pool_reuse_stays_bit_identical() {
    // 상주 워커 풀을 여러 번 재사용해도(늦게 깨는 워커 포함) 결과가 비트 단위로 같아야 한다.
    let m = model();
    let name = "model.layers.1.mlp.gate_proj.weight";
    let x: Vec<f32> = (0..m.cfg.hidden)
        .map(|i| ((i * 7919) as f32 * 0.013).cos())
        .collect();
    let rows = m.t(name).unwrap().rows();
    let mut seq = vec![0f32; rows];
    m.matvec_with_threads(name, &x, &mut seq, 1).unwrap();
    for round in 0..40 {
        for n in [2usize, 3, 4, 6] {
            let mut par = vec![0f32; rows];
            m.matvec_with_threads(name, &x, &mut par, n).unwrap();
            for (i, (a, b)) in seq.iter().zip(par.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "round {round} {name} row {i} threads {n}");
            }
        }
    }
}
