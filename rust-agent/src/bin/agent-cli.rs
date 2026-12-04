//! PC CLI: `agent-cli`
//!
//! ```text
//! agent-cli chat   <저장소디렉터리> [--model m.rma300]     대화형 REPL
//! agent-cli ask    <저장소디렉터리> "질문" [--model m]      한 번 묻기
//! agent-cli learn  <저장소디렉터리> "네이버 검색어"          네이버 검색 → 영구 기억
//! agent-cli learn-html <저장소디렉터리> "검색어" file.html [--url u]
//! agent-cli memory <저장소디렉터리> [list|search "q"|forget id]
//! agent-cli growth <저장소디렉터리>
//! agent-cli feedback <저장소디렉터리> "원래" "교정"
//! agent-cli stock  <저장소디렉터리> '{"symbol":"005930",...}'
//! agent-cli device-facts <저장소디렉터리> "기기|OS|앱수"
//! agent-cli tool   <저장소디렉터리> '{"tool":"...","...":...}'
//! agent-cli info   <모델.rma300>                           헤더/설정 출력
//! agent-cli tokens <모델.rma300> "텍스트"                  토크나이즈 확인
//! agent-cli gen    <모델.rma300> "프롬프트" [--max N] [--temp T] [--seed S]
//! agent-cli gen-parts "프롬프트" <part1> <part2> … [--max N]   조각을 합치지 않고 추론
//! agent-cli serve  <저장소디렉터리> [--model m] [--port 8787]  로컬 JSON HTTP API
//! ```

use rma300::json::Json;
use rma300::model::Model;
use rma300::naver_learn;
use rma300::sampler::GenParams;
use rma300::tools::{self, Agent};
use std::io::{BufRead, Write};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_help();
        return;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let code = match cmd {
        "chat" => cmd_chat(rest, true),
        "ask" => cmd_chat(rest, false),
        "learn" => cmd_learn(rest),
        "learn-html" => cmd_learn_html(rest),
        "memory" => cmd_memory(rest),
        "growth" => cmd_growth(rest),
        "feedback" => cmd_feedback(rest),
        "stock" => cmd_stock(rest),
        "device-facts" => cmd_device(rest),
        "tool" => cmd_tool(rest),
        "info" => cmd_info(rest),
        "tokens" => cmd_tokens(rest),
        "gen" => cmd_gen(rest),
        "gen-parts" => cmd_gen_parts(rest),
        "serve" => cmd_serve(rest),
        other => {
            eprintln!("알 수 없는 명령: {other}");
            print_help();
            2
        }
    };
    std::process::exit(code);
}

fn print_help() {
    println!(
        "My-agent-300 CLI (순수 러스트, 외부 크레이트 0)\n\
         사용법: agent-cli <명령> ...\n\
         명령: chat | ask | learn | learn-html | memory | growth | feedback | stock |\n\
         \x20     device-facts | tool | info | tokens | gen | serve"
    );
}

fn model_arg(rest: &[String]) -> Option<String> {
    rest.iter()
        .position(|a| a == "--model")
        .and_then(|i| rest.get(i + 1))
        .cloned()
}

fn flag_f32(rest: &[String], name: &str, def: f32) -> f32 {
    rest.iter()
        .position(|a| a == name)
        .and_then(|i| rest.get(i + 1))
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(def)
}

fn flag_u64(rest: &[String], name: &str, def: u64) -> u64 {
    rest.iter()
        .position(|a| a == name)
        .and_then(|i| rest.get(i + 1))
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(def)
}

fn positional(rest: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip = false;
    for (i, a) in rest.iter().enumerate() {
        if skip {
            skip = false;
            continue;
        }
        if a.starts_with("--") {
            // 값이 있는 플래그면 다음 인자도 건너뛴다
            if matches!(a.as_str(), "--model" | "--max" | "--temp" | "--seed" | "--url" | "--port" | "--topk" | "--topp") {
                let _ = i;
                skip = true;
            }
            continue;
        }
        out.push(a.clone());
    }
    out
}

fn open_agent(dir: &str, rest: &[String]) -> Result<Agent, String> {
    let mut a = Agent::open(dir).map_err(|e| format!("저장소 열기 실패: {e}"))?;
    if let Some(m) = model_arg(rest) {
        match a.load_model(&m) {
            Ok(cfg) => {
                eprintln!(
                    "[모델] {} ({}층, hidden {}, vocab {})",
                    cfg.str_at("name").unwrap_or_default(),
                    cfg.f64_at("n_layers").unwrap_or(0.0),
                    cfg.f64_at("hidden").unwrap_or(0.0),
                    cfg.f64_at("vocab_size").unwrap_or(0.0)
                );
            }
            Err(e) => eprintln!("[모델] 로드 실패: {e} (규칙/기억 모드로 진행)"),
        }
    }
    Ok(a)
}

fn cmd_chat(rest: &[String], repl: bool) -> i32 {
    let pos = positional(rest);
    if pos.is_empty() {
        eprintln!("사용법: agent-cli chat <디렉터리> [--model m.rma300]");
        return 2;
    }
    let mut a = match open_agent(&pos[0], rest) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    if !repl {
        let q = pos.get(1).cloned().unwrap_or_default();
        match a.chat(&q) {
            Ok(r) => {
                println!("{}", r.text);
                return 0;
            }
            Err(e) => {
                eprintln!("오류: {e}");
                return 1;
            }
        }
    }
    println!(
        "마이 에이전트 300 · 모델 {} · 기억 {}건 · 종료: /quit",
        if a.model.is_some() { "연결됨" } else { "없음(기억 모드)" },
        a.store.len()
    );
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match t {
            "/quit" | "/exit" => break,
            "/growth" => {
                println!("{}", a.growth_text());
                continue;
            }
            "/memories" => {
                println!("{}", a.memory_list_text(10));
                continue;
            }
            "/help" => {
                println!("/growth /memories /quit");
                continue;
            }
            _ => {}
        }
        match a.chat(t) {
            Ok(r) => println!(
                "{}",
                r.text
            ),
            Err(e) => eprintln!("오류: {e}"),
        }
    }
    0
}

fn cmd_learn(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.len() < 2 {
        eprintln!("사용법: agent-cli learn <디렉터리> \"검색어\"");
        return 2;
    }
    let mut a = match open_agent(&pos[0], rest) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    match naver_learn::learn_naver(&mut a.store, &pos[1]) {
        Ok(l) => {
            println!("{}", naver_learn::learned_reply(&l));
            println!("[경로] {}", l.used);
            0
        }
        Err(e) => {
            eprintln!("학습 실패: {e}");
            eprintln!("힌트: https 는 RMA_HTTPS_CMD 로 TLS 도구를 지정하거나 learn-html 로 HTML을 직접 주세요.");
            1
        }
    }
}

fn cmd_learn_html(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.len() < 3 {
        eprintln!("사용법: agent-cli learn-html <디렉터리> \"검색어\" page.html [--url URL]");
        return 2;
    }
    let mut a = match open_agent(&pos[0], rest) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let html = match std::fs::read_to_string(&pos[2]) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("HTML 읽기 실패: {e}");
            return 1;
        }
    };
    let url = rest
        .iter()
        .position(|a| a == "--url")
        .and_then(|i| rest.get(i + 1))
        .cloned()
        .unwrap_or_else(|| pos[2].clone());
    match naver_learn::learn_from_html(&mut a.store, &pos[1], &url, &html, 6) {
        Ok(l) => {
            println!("{}", naver_learn::learned_reply(&l));
            0
        }
        Err(e) => {
            eprintln!("학습 실패: {e}");
            1
        }
    }
}

fn cmd_memory(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.is_empty() {
        eprintln!("사용법: agent-cli memory <디렉터리> [list|search q|forget id]");
        return 2;
    }
    let mut a = match open_agent(&pos[0], rest) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let sub = pos.get(1).map(|s| s.as_str()).unwrap_or("list");
    match sub {
        "list" => println!("{}", a.memory_list_text(30)),
        "search" => {
            let q = pos.get(2).cloned().unwrap_or_default();
            let hits = a.store.search_entries(&q, 5);
            if hits.is_empty() {
                println!("관련 기억 없음");
            }
            for (e, s) in hits {
                println!("· ({s:.2}) [{}] {} — {}", e.kind, e.one_line(50), e.id);
                for f in e.facts.iter().take(2) {
                    println!("    {f}");
                }
            }
        }
        "forget" => {
            let id = pos.get(2).cloned().unwrap_or_default();
            match a.store.forget(&id) {
                Ok(true) => println!("삭제됨: {id}"),
                Ok(false) => println!("없음: {id}"),
                Err(e) => {
                    eprintln!("삭제 실패: {e}");
                    return 1;
                }
            }
        }
        other => {
            eprintln!("알 수 없는 하위 명령: {other}");
            return 2;
        }
    }
    0
}

fn cmd_growth(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.is_empty() {
        eprintln!("사용법: agent-cli growth <디렉터리>");
        return 2;
    }
    match open_agent(&pos[0], rest) {
        Ok(a) => {
            println!("{}", a.growth_text());
            println!("{}", a.growth().dumps());
            0
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn cmd_feedback(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.len() < 3 {
        eprintln!("사용법: agent-cli feedback <디렉터리> \"원래\" \"교정\"");
        return 2;
    }
    match open_agent(&pos[0], rest) {
        Ok(mut a) => match a.store.add_feedback(&pos[1], &pos[2], "") {
            Ok(f) => {
                println!("교정 기록됨 ({}) — 다음부터 \"{}\" → \"{}\"", f.id, pos[1], pos[2]);
                0
            }
            Err(e) => {
                eprintln!("기록 실패: {e}");
                1
            }
        },
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn cmd_stock(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.is_empty() {
        eprintln!("사용법: agent-cli stock <디렉터리> '{{\"symbol\":\"005930\",...}}'");
        return 2;
    }
    let json = pos.get(1).cloned().unwrap_or_default();
    let mut a = match open_agent(&pos[0], rest) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let out = a.dispatch(&format!("{}", ensure_tool(&json, "stock.judge")));
    print_dispatch(&out)
}

fn ensure_tool(json: &str, tool: &str) -> String {
    match Json::parse(json) {
        Ok(mut j) => {
            if let Json::Obj(m) = &mut j {
                if !m.contains_key("tool") {
                    m.insert("tool".into(), Json::Str(tool.into()));
                }
            }
            j.dumps()
        }
        Err(_) => format!("{{\"tool\":{},\"message\":{}}}", rma300::json::quote(tool), rma300::json::quote(json)),
    }
}

fn cmd_device(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.len() < 2 {
        eprintln!("사용법: agent-cli device-facts <디렉터리> \"기기|OS|앱수\"");
        return 2;
    }
    let mut a = match open_agent(&pos[0], rest) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let req = format!(
        "{{\"tool\":\"device_facts\",\"facts\":{}}}",
        rma300::json::quote(&pos[1])
    );
    print_dispatch(&a.dispatch(&req))
}

fn cmd_tool(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.len() < 2 {
        eprintln!("사용법: agent-cli tool <디렉터리> '{{...}}'");
        return 2;
    }
    let mut a = match open_agent(&pos[0], rest) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let out = a.dispatch(&pos[1]);
    print_dispatch(&out)
}

fn print_dispatch(out: &str) -> i32 {
    match Json::parse(out) {
        Ok(j) => {
            if let Some(t) = j.get("text").and_then(|v| v.as_str()) {
                println!("{t}");
            } else if let Some(r) = j.get("reply").and_then(|v| v.as_str()) {
                println!("{r}");
            } else {
                println!("{}", j.dumps());
            }
            if j.get("ok").and_then(|v| v.as_bool()) == Some(false) {
                1
            } else {
                0
            }
        }
        Err(_) => {
            println!("{out}");
            0
        }
    }
}

fn cmd_info(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.is_empty() {
        eprintln!("사용법: agent-cli info <모델.rma300>");
        return 2;
    }
    match Model::load(&pos[0]) {
        Ok(m) => {
            let size = std::fs::metadata(&pos[0]).map(|x| x.len()).unwrap_or(0);
            println!("파일: {} ({:.1} MB)", pos[0], size as f64 / 1e6);
            println!("설정: {}", m.cfg.to_json().dumps());
            println!("어휘: {} 토큰", m.tok.vocab_size());
            println!("텐서: {} 개", m.tensors.len());
            0
        }
        Err(e) => {
            eprintln!("로드 실패: {e}");
            1
        }
    }
}

fn cmd_tokens(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.len() < 2 {
        eprintln!("사용법: agent-cli tokens <모델.rma300> \"텍스트\"");
        return 2;
    }
    match Model::load(&pos[0]) {
        Ok(m) => {
            let ids = m.tok.encode(&pos[1]);
            println!("ids: {ids:?}");
            let parts: Vec<String> = ids
                .iter()
                .map(|&i| String::from_utf8_lossy(m.tok.token_bytes(i)).to_string())
                .collect();
            println!("토큰: {parts:?}");
            println!("복원: {}", m.tok.decode(&ids));
            0
        }
        Err(e) => {
            eprintln!("로드 실패: {e}");
            1
        }
    }
}

/// 조각 파일들을 합치지 않고 바로 추론한다(파일 크기 상한이 있는 환경용).
fn cmd_gen_parts(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.len() < 3 {
        eprintln!("사용법: agent-cli gen-parts \"프롬프트\" <part1> <part2> … [--max N] [--temp T]");
        return 2;
    }
    let parts: Vec<String> = pos[1..].to_vec();
    let model = match Model::load_parts(&parts) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("로드 실패: {e}");
            return 1;
        }
    };
    eprintln!(
        "조각 {}개 · {}층 · hidden {} · vocab {} · {}",
        parts.len(),
        model.cfg.n_layers,
        model.cfg.hidden,
        model.cfg.vocab_size,
        model.cfg.name
    );
    let params = GenParams {
        max_new: flag_u64(rest, "--max", 32) as usize,
        temperature: flag_f32(rest, "--temp", 0.28),
        top_k: flag_u64(rest, "--topk", 20) as usize,
        top_p: flag_f32(rest, "--topp", 0.85),
        seed: flag_u64(rest, "--seed", 1234),
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    match tools::generate(&model, &pos[0], &params, model.cfg.max_seq.min(512)) {
        Ok(out) => {
            let dt = t0.elapsed().as_secs_f32();
            println!("{out}");
            eprintln!("[{:.2}s]", dt);
            0
        }
        Err(e) => {
            eprintln!("생성 실패: {e}");
            1
        }
    }
}

fn cmd_gen(rest: &[String]) -> i32 {
    let pos = positional(rest);
    if pos.len() < 2 {
        eprintln!("사용법: agent-cli gen <모델.rma300> \"프롬프트\" [--max N] [--temp T] [--seed S]");
        return 2;
    }
    let model = match Model::load(&pos[0]) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("로드 실패: {e}");
            return 1;
        }
    };
    let params = GenParams {
        max_new: flag_u64(rest, "--max", 32) as usize,
        temperature: flag_f32(rest, "--temp", 0.7),
        top_k: flag_u64(rest, "--topk", 40) as usize,
        top_p: flag_f32(rest, "--topp", 0.9),
        seed: flag_u64(rest, "--seed", 1234),
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    match tools::generate(&model, &pos[1], &params, model.cfg.max_seq.min(512)) {
        Ok(out) => {
            let dt = t0.elapsed().as_secs_f32();
            println!("{out}");
            eprintln!("[{:.2}s]", dt);
            0
        }
        Err(e) => {
            eprintln!("생성 실패: {e}");
            1
        }
    }
}

/// 아주 단순한 로컬 HTTP API (POST / → dispatch JSON).
fn cmd_serve(rest: &[String]) -> i32 {
    use std::io::Read;
    use std::net::TcpListener;
    let pos = positional(rest);
    if pos.is_empty() {
        eprintln!("사용법: agent-cli serve <디렉터리> [--model m] [--port 8787]");
        return 2;
    }
    let port = flag_u64(rest, "--port", 8787) as u16;
    let agent = match open_agent(&pos[0], rest) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let agent = std::sync::Arc::new(std::sync::Mutex::new(agent));
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("바인드 실패: {e}");
            return 1;
        }
    };
    eprintln!("http://127.0.0.1:{port} 에서 대기 중 (POST / 로 JSON 디스패치)");
    for stream in listener.incoming() {
        let Ok(mut s) = stream else { continue };
        let agent = agent.clone();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let mut tmp = [0u8; 8192];
            // 헤더만 먼저
            let mut header_end = None;
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if header_end.is_none() {
                            if let Some(p) = find_sub(&buf, b"\r\n\r\n") {
                                header_end = Some(p + 4);
                            }
                        }
                        if let Some(h) = header_end {
                            let head = String::from_utf8_lossy(&buf[..h]).to_lowercase();
                            let cl = head
                                .lines()
                                .find(|l| l.starts_with("content-length:"))
                                .and_then(|l| l.split(':').nth(1))
                                .and_then(|v| v.trim().parse::<usize>().ok())
                                .unwrap_or(0);
                            if buf.len() >= h + cl {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let body = match header_end {
                Some(h) => String::from_utf8_lossy(&buf[h..]).to_string(),
                None => String::new(),
            };
            let req = if body.trim().is_empty() {
                "{\"tool\":\"status\"}".to_string()
            } else {
                body
            };
            let resp = match agent.lock() {
                Ok(mut a) => a.dispatch(&req),
                Err(_) => tools::err_json("poisoned"),
            };
            let out = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp.as_bytes().len(),
                resp
            );
            let _ = s.write_all(out.as_bytes());
        });
    }
    0
}

fn find_sub(h: &[u8], n: &[u8]) -> Option<usize> {
    if n.len() > h.len() {
        return None;
    }
    (0..=h.len() - n.len()).find(|&i| &h[i..i + n.len()] == n)
}
