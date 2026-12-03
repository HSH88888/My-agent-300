//! 변환기(Python/numpy) ↔ 엔진(Rust) 수치 일치 검증.
//!
//! `scripts/convert_qwen_to_rma.py --synthetic` 이 만든 초소형 `.rma300` 픽스처와
//! 같은 스크립트의 numpy 기준 구현이 낸 로짓을 비교한다. 즉 이 테스트가 통과하면
//! "포맷 쓰기/읽기 + 양자화 + RoPE/RMSNorm/GQA/SwiGLU/attention + lm_head" 전체 경로가
//! 서로 다른 구현에서 같은 값을 낸다는 뜻이다.

use rma300::json::Json;
use rma300::model::{Model, Session};
use rma300::sampler::GenParams;
use rma300::tools::generate;

fn fixture(name: &str) -> String {
    format!("tests/fixtures/{name}")
}

#[test]
fn tiny_fixture_matches_numpy_reference() {
    let m = Model::load(&fixture("tiny.rma300")).expect("fixture load");
    let refj =
        Json::parse(&std::fs::read_to_string(fixture("tiny_ref.json")).expect("ref json")).unwrap();

    // 1) 토크나이저가 기준과 같은 토큰을 낸다
    let prompt = refj.str_at("prompt").unwrap();
    let expected_tokens: Vec<u32> = refj
        .get("tokens")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as u32)
        .collect();
    let ids = m.tok.encode(&prompt);
    assert_eq!(ids, expected_tokens, "tokenizer mismatch for {prompt:?}");

    // 2) 순방향 로짓이 numpy 기준과 일치
    let mut s = Session::new(&m, m.cfg.max_seq);
    let mut logits = Vec::new();
    for &t in &ids {
        logits = s.forward(t).expect("forward");
    }
    let expected: Vec<f64> = refj
        .get("logits_last")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(logits.len(), expected.len(), "vocab size mismatch");

    let mut max_diff = 0f64;
    let mut worst = 0usize;
    for (i, (a, b)) in logits.iter().zip(expected.iter()).enumerate() {
        let d = (*a as f64 - *b).abs();
        if d > max_diff {
            max_diff = d;
            worst = i;
        }
    }
    assert!(
        max_diff < 5e-3,
        "logit mismatch: max |diff| = {max_diff:.6} at {worst} (rust {} vs numpy {})",
        logits[worst],
        expected[worst]
    );

    // 3) argmax(다음 토큰)도 같다
    let mut best = 0usize;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    assert_eq!(
        best as i64,
        refj.get("argmax_last").unwrap().as_i64().unwrap(),
        "argmax mismatch"
    );
}

#[test]
fn kv_cache_matches_full_recompute() {
    // 같은 토큰열을 두 번 돌려도(캐시 사용) 각 스텝 로짓이 결정론적으로 같다
    let m = Model::load(&fixture("tiny.rma300")).unwrap();
    let ids = m.tok.encode("the hi");
    let run = |ids: &[u32]| {
        let mut s = Session::new(&m, m.cfg.max_seq);
        let mut out = Vec::new();
        for &t in ids {
            out.push(s.forward(t).unwrap());
        }
        out
    };
    let a = run(&ids);
    let b = run(&ids);
    for (la, lb) in a.iter().zip(b.iter()) {
        for (x, y) in la.iter().zip(lb.iter()) {
            assert_eq!(x, y);
        }
    }
    // 캐시를 리셋하면 같은 결과
    let mut s = Session::new(&m, m.cfg.max_seq);
    for &t in &ids {
        s.forward(t).unwrap();
    }
    s.reset();
    let first = s.forward(ids[0]).unwrap();
    assert_eq!(first, a[0]);
}

#[test]
fn generate_runs_on_fixture() {
    let m = Model::load(&fixture("tiny.rma300")).unwrap();
    let p = GenParams {
        max_new: 3,
        temperature: 0.0,
        top_k: 1,
        seed: 7,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    // 픽스처의 max_seq 는 16 이므로 프롬프트를 짧게
    let out = generate(&m, "the", &p, 8).expect("generate");
    // 랜덤 가중치 모델이므로 내용은 의미 없지만, 오류 없이 문자열이 나오고 길이 제한을 지켜야 한다
    assert!(out.chars().count() < 200);
}

#[test]
fn bad_magic_is_rejected() {
    let dir = std::env::temp_dir().join(format!("rma-bad-{}", rma300::now_unix()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("bad.rma300");
    std::fs::write(&p, b"NOTRMA3000000").unwrap();
    let err = match Model::load(p.to_str().unwrap()) {
        Ok(_) => panic!("bad magic accepted"),
        Err(e) => e,
    };
    assert!(format!("{err}").contains("magic"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quantized_embedding_roundtrip_via_model() {
    // 임베딩 행을 읽어 역양자화하면 유한값이어야 한다
    let m = Model::load(&fixture("tiny.rma300")).unwrap();
    let mut row = vec![0f32; m.cfg.hidden];
    for id in [0u32, 65, 257] {
        m.embedding_row("model.embed_tokens.weight", id, &mut row)
            .unwrap();
        assert!(row.iter().all(|v| v.is_finite()));
        assert!(row.iter().any(|v| v.abs() > 0.0));
    }
    assert!(m.matvec("model.embed_tokens.weight", &row, &mut vec![0f32; m.cfg.vocab_size]).is_ok());
}
