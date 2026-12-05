//! 1.0.6 LoRA 폭주 수정 스모크 테스트 — **진짜 모델**로 확인한다.
//!
//! ```text
//! cargo run --release --example grow_smoke -- /path/to/qwen0.5b.rma300
//! cargo run --release --example grow_smoke -- /path/to/qwen0.5b.rma300 --repro
//! ```
//!
//! 하는 일
//! 1. 모델을 켜고 `안녕` · `??` 의 기준 답을 찍는다.
//! 2. 뉴스 말머리(`[포토] A2 …`)가 붙은 HTML 로 `self_grow.step` 을 3번 연속 실행한다
//!    (기억 저장 + LoRA 어댑터 학습).
//! 3. 다시 `안녕` · `??` 를 물어 한국어가 나오는지, `A2` 가 도배되지 않는지 본다.
//! 4. 어댑터 `max|B|` · 적용되는 로짓 변화 최대값을 찍는다(≤ 1.2).
//!
//! `--repro` 를 주면 v1.0.5 설정(lr 0.01 · grad_clip 5 · epoch 8)으로 같은 글을 16스텝
//! 학습해 `A2 A2 A2` 폭주가 **재현**되는지 보고, 1.0.6 설정으로는 폭주하지 않음을 나란히 보여 준다.
//! (둘 다 로짓 클램프가 걸리므로, 실제 폭주 여부는 `max|B|` 와 출력으로 판단한다.)

use rma300::adapter::{Adapter, LearnConfig, ADAPTER_FILE};
use rma300::json::{quote, Json};
use rma300::sampler::GenParams;
use rma300::tools::Agent;

fn news_html(n: usize) -> String {
    format!(
        "<html><head><title>[포토] A2 A2 부산 불꽃축제 현장 {n} - 연합뉴스</title></head><body>\
         <div class=\"news\"><a href=\"#\">[속보] A2 부산 불꽃축제가 해운대에서 시작됐습니다.</a>\
         <p>[포토] A2 A2 광안대교 위로 불꽃이 터지고 관광객이 몰렸습니다.</p>\
         <p>[단독] A2 A2 A2 축제 첫날 교통 통제 구간은 오후 6시부터입니다.</p>\
         <p>부산 불꽃축제는 매년 가을 해운대 해수욕장에서 열리는 대표 축제입니다.</p>\
         <p>올해는 시민 100만 명이 방문할 것으로 예상됩니다.</p></div></body></html>"
    )
}

fn rep(text: &str) -> usize {
    // 같은 말(공백 단위)이 연달아 나온 최대 횟수
    let mut best = 0usize;
    let mut cur = 1usize;
    let mut prev = "";
    for w in text.split_whitespace() {
        if w == prev {
            cur += 1;
        } else {
            cur = 1;
            prev = w;
        }
        best = best.max(cur);
    }
    best
}

fn a2(text: &str) -> usize {
    text.matches("A2").count()
}

fn ask(a: &mut Agent, label: &str, prompt: &str) -> String {
    let t0 = std::time::Instant::now();
    let r = a.chat(prompt).expect("chat");
    let text = r.text.replace('\n', " ");
    println!(
        "  {label} \"{prompt}\" → [{:.1}s · intent={} · model={}] {}",
        t0.elapsed().as_secs_f32(),
        r.intent,
        r.used_model,
        text
    );
    println!(
        "      · 반복 최대 {}/연속 · \"A2\" {}회",
        rep(&text),
        a2(&text)
    );
    text
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(model_path) = args.first() else {
        eprintln!("사용법: grow_smoke <모델.rma300> [--repro]");
        std::process::exit(2);
    };
    let repro = args.iter().any(|a| a == "--repro");

    let dir = std::env::temp_dir().join(format!("rma-grow-smoke-{}", rma300::now_unix()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut a = Agent::open(&dir).unwrap();
    a.load_model(model_path).unwrap();
    a.params = GenParams {
        max_new: 24,
        ..GenParams::default()
    };
    println!("모델: {model_path}");
    println!("=== 1) 학습 전 기준 답 ===");
    let before_greet = ask(&mut a, "전", "안녕");
    ask(&mut a, "전", "??");

    println!("=== 2) self_grow.step 3회 (뉴스 [포토] A2 글) ===");
    for i in 0..3 {
        let req = format!(
            "{{\"tool\":\"self_grow.step\",\"query\":\"부산 불꽃축제 {}\",\"url\":\"https://n/{}\",\"html\":{},\"source\":\"seed\"}}",
            i,
            i,
            quote(&news_html(i))
        );
        let t0 = std::time::Instant::now();
        let out = a.dispatch(&req);
        let j = Json::parse(&out).unwrap();
        println!(
            "  {i}: {:.1}s status={} 제목={:?} 사실={} · {}",
            t0.elapsed().as_secs_f32(),
            j.get("status").and_then(|v| v.as_str()).unwrap_or("?"),
            j.get("title").and_then(|v| v.as_str()).unwrap_or(""),
            j.get("facts").and_then(|v| v.as_i64()).unwrap_or(0),
            j.get("note").and_then(|v| v.as_str()).unwrap_or("")
        );
    }

    println!("=== 3) 학습 후 답 (한국어 · A2 도배 없음이어야 함) ===");
    let after_greet = ask(&mut a, "후", "안녕");
    ask(&mut a, "후", "??");
    // 같은 질문에 대한 답이 학습 전과 크게 달라지지 않아야 한다(본체 보존).
    println!(
        "  · \"안녕\" 답 학습 전/후 일치: {}",
        before_greet == after_greet
    );

    let ad = a.adapter.as_ref().unwrap();
    let model = a.model.as_ref().unwrap();
    let mut s = rma300::model::Session::new(model, model.cfg.max_seq.min(512));
    let mut logits = Vec::new();
    for t in model.tok.encode("안녕") {
        s.forward_into(t, &mut logits).unwrap();
    }
    let delta = ad.delta(&s.last_hidden().to_vec());
    let max_delta = delta.iter().fold(0f32, |m, x| m.max(x.abs()));
    println!(
        "=== 4) 어댑터 ===\n  steps={} trained_tokens={} last_loss={:.3} max|B|={:.5} max|delta|={:.4} (한계 {}) file={}B",
        ad.steps,
        ad.trained_tokens,
        ad.last_loss,
        ad.max_abs_b(),
        max_delta,
        rma300::adapter::MAX_DELTA,
        ad.file_bytes()
    );
    println!("  저장 파일: {}", dir.join(ADAPTER_FILE).display());
    // v1.0.5 폰에 남아 있던 폭주 어댑터를 흉내 내 읽어 보기(자동 초기화 확인).
    {
        let mut bad = Adapter::new(4, model.cfg.hidden, model.cfg.vocab_size, &model.cfg.name);
        bad.b.iter_mut().for_each(|x| *x = 3.0);
        bad.steps = 16;
        let p = dir.join("poison.rmalora");
        bad.save(&p).unwrap();
        let loaded = Adapter::load(&p).unwrap();
        println!(
            "  폭주 어댑터(B=3.0) 로드 → max|B|={:.3} steps={} (0 이면 자동 초기화됨)",
            loaded.max_abs_b(),
            loaded.steps
        );
    }

    if repro {
        // 두 모델을 동시에 들고 있으면 1.5~2GB 컨테이너에서 OOM 이 나므로 먼저 놓아준다.
        drop(a);
        println!("=== 5) --repro: v1.0.5 설정(lr 0.01)으로 200스텝 vs 1.0.6 설정 ===");
        println!("   (24시간 [스스로 성장] 이 5분마다 돌면 몇 시간 만에 수백 스텝이 쌓인다)");
        let d2 = std::env::temp_dir().join(format!("rma-repro-{}", rma300::now_unix()));
        let _ = std::fs::remove_dir_all(&d2);
        std::fs::create_dir_all(&d2).unwrap();
        let mut b = Agent::open(&d2).unwrap();
        b.load_model(model_path).unwrap();
        b.params = GenParams {
            max_new: 24,
            ..GenParams::default()
        };
        let entry = rma300::naver_learn::build_entry(
            "부산 불꽃축제",
            "https://n/repro",
            &news_html(9),
            6,
        )
        .unwrap();
        let target = if entry.summary.is_empty() {
            entry.facts.join(" ")
        } else {
            entry.summary.clone()
        };
        println!("  학습 타깃(말머리 제거 후): {:?}", target);
        // v1.0.5 그대로
        let old = LearnConfig {
            epochs: 8,
            max_target_tokens: 6,
            lr: 0.01,
            weight_decay: 0.01,
            grad_clip: 5.0,
        };
        {
            let model = b.model.as_ref().unwrap();
            let ad = b.adapter.as_mut().unwrap();
            let t0 = std::time::Instant::now();
            while ad.steps < 200 {
                ad.learn_pair(model, "부산 불꽃축제이란 무엇인가?", &target, &old)
                    .unwrap();
            }
            println!(
                "  v1.0.5: steps={} max|B|={:.4} ({:.1}s)",
                ad.steps,
                ad.max_abs_b(),
                t0.elapsed().as_secs_f32()
            );
        }
        ask(&mut b, "v1.0.5", "??");
        // 1.0.6 그대로
        if let Some(ad) = b.adapter.as_mut() {
            ad.sanitize();
        }
        let new = LearnConfig {
            epochs: 1,
            max_target_tokens: 6,
            lr: 0.0002,
            ..LearnConfig::default()
        };
        {
            let model = b.model.as_ref().unwrap();
            let ad = b.adapter.as_mut().unwrap();
            let t0 = std::time::Instant::now();
            while ad.steps < 200 {
                ad.learn_pair(model, "부산 불꽃축제이란 무엇인가?", &target, &new)
                    .unwrap();
            }
            println!(
                "  1.0.6 : steps={} max|B|={:.4} ({:.1}s)",
                ad.steps,
                ad.max_abs_b(),
                t0.elapsed().as_secs_f32()
            );
        }
        ask(&mut b, "1.0.6", "??");
        let _ = std::fs::remove_dir_all(&d2);
    }
}
