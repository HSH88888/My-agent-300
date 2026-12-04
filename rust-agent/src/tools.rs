//! 도구 디스패처: CLI·C ABI·JNI·다른 앱이 모두 같은 JSON 인터페이스로 엔진을 쓴다.
//!
//! 요청: `{"tool":"chat","message":"..."}` (또는 자연어 한 줄)
//! 응답: JSON 문자열 (`{"ok":true,...}`)
//!
//! 지원 도구
//! | tool | 인자 | 설명 |
//! |------|------|------|
//! | `chat` | message | 로컬 모델(없으면 규칙/기억 기반) 대화 |
//! | `learn_naver` | query | 네이버 검색 HTML을 받아 영구 기억에 저장 (PC: TLS 래퍼 사용) |
//! | `learn_html` | query, url, html | 이미 받은 HTML을 학습 (안드로이드 HttpURLConnection 경로) |
//! | `memory.list` | limit | 기억 목록 |
//! | `memory.search` | q, limit | 기억 검색 |
//! | `memory.forget` | id | 기억 삭제 |
//! | `feedback` | original, correction, note | 교정 기록(자기 개선) |
//! | `growth` | — | 성장 통계 |
//! | `device_facts` | facts(문자열/배열/객체) | 폰 정보 스냅샷 저장 |
//! | `stock.judge` | symbol, price, ... | BUY/HOLD/SELL 판단 |
//! | `model.load` | path | `.rma300` 로드 |
//! | `status` | — | 엔진 상태 |

use crate::json::Json;
use crate::memory::{Entry, MemoryStore};
use crate::model::{chatml_prompt, Model, Session};
use crate::naver_learn::{self, learned_reply};
use crate::sampler::{sample, GenParams};
use crate::stock_support::{self, StockContext};
use crate::tokenizer::Utf8Stream;
use crate::{now_unix, rng::Rng, Result};
use std::path::Path;

pub const DEFAULT_SYSTEM: &str = "너는 사용자 전용 온디바이스 비서 '마이 에이전트 300'이다. \
짧고 정확한 한국어로 답한다. [기억]의 내용은 사용자가 학습시킨 지식이니 관련 있으면 근거로 쓰고, \
없으면 모른다고 말한다. 추측을 사실처럼 말하지 않는다.";

#[derive(Debug, Clone)]
pub struct ChatReply {
    pub text: String,
    pub used_model: bool,
    pub memories_used: usize,
    pub intent: String,
}

pub struct Agent {
    pub store: MemoryStore,
    pub model: Option<Model>,
    pub history: Vec<(bool, String)>,
    pub params: GenParams,
    pub max_seq: usize,
    pub model_path: Option<String>,
    pub system: String,
}

impl Agent {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Agent> {
        let store = MemoryStore::open(dir)?;
        Ok(Agent {
            store,
            model: None,
            history: Vec::new(),
            params: GenParams::default(),
            max_seq: 512,
            model_path: None,
            system: DEFAULT_SYSTEM.to_string(),
        })
    }

    pub fn load_model(&mut self, path: &str) -> Result<Json> {
        let m = Model::load(path)?;
        let mut cfg = m.cfg.to_json();
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        cfg.set("path", Json::Str(path.to_string()));
        cfg.set("bytes", Json::Num(size as f64));
        cfg.set("q4", Json::Bool(m.dtype_default == crate::quant::DTYPE_Q4));
        // 모바일 메모리를 고려해 KV 캐시 상한을 1024 토큰으로 둔다
        self.max_seq = m.cfg.max_seq.min(1024);
        self.model = Some(m);
        self.model_path = Some(path.to_string());
        Ok(cfg)
    }

    pub fn status(&self) -> Json {
        let mut o = Json::obj();
        o.set("ok", Json::Bool(true));
        o.set("model_loaded", Json::Bool(self.model.is_some()));
        o.set("memories", Json::Num(self.store.len() as f64));
        o.set("engine", Json::Str("rma300 (pure rust, std only)".into()));
        if let Some(m) = &self.model {
            o.set("model", m.cfg.to_json());
        }
        if let Some(p) = &self.model_path {
            o.set("model_path", Json::Str(p.clone()));
        }
        o.set("version", Json::Str(env!("CARGO_PKG_VERSION").into()));
        o
    }

    pub fn growth(&self) -> Json {
        self.store.growth_json()
    }

    // ------------------------------------------------------------- 대화

    pub fn chat(&mut self, user: &str) -> Result<ChatReply> {
        let intent = detect_intent(user);
        match intent {
            Intent::NaverLearn { query } => {
                // PC: 직접 네이버에서 가져와 학습. 실패하면 안내만.
                match naver_learn::learn_naver(&mut self.store, &query) {
                    Ok(l) => Ok(ChatReply {
                        text: learned_reply(&l),
                        used_model: false,
                        memories_used: 1,
                        intent: "learn_naver".into(),
                    }),
                    Err(e) => Ok(ChatReply {
                        text: format!(
                            "「{query}」를 네이버에서 가져오지 못했어요 ({e}).\n\
                             PC에서는 curl 같은 TLS 도구가 필요하고, 안드로이드 앱에서는 \
                             HttpURLConnection으로 받아 저장합니다. 검색 결과 HTML을 주시면 바로 학습할게요."
                        ),
                        used_model: false,
                        memories_used: 0,
                        intent: "learn_naver_failed".into(),
                    }),
                }
            }
            Intent::MemoryList => Ok(ChatReply {
                text: self.memory_list_text(10),
                used_model: false,
                memories_used: self.store.len(),
                intent: "memory_list".into(),
            }),
            Intent::MemoryForget { id } => {
                let removed = self.store.forget(&id)?;
                Ok(ChatReply {
                    text: if removed {
                        format!("기억 {id} 를 지웠어요.")
                    } else {
                        format!("{id} 라는 기억을 찾지 못했어요.")
                    },
                    used_model: false,
                    memories_used: self.store.len(),
                    intent: "memory_forget".into(),
                })
            }
            Intent::Growth => Ok(ChatReply {
                text: self.growth_text(),
                used_model: false,
                memories_used: self.store.len(),
                intent: "growth".into(),
            }),
            Intent::Chat => self.chat_plain(user),
        }
    }

    /// 대화를 하면서 토큰이 나오는 대로 화면에 보낼 수 있는 경로.
    ///
    /// 모델 경로는 생성 중간 텍스트를, 학습·기억·성장 같은 도구 경로는 완성된 답을 한 조각으로 넘긴다.
    /// 반환값은 `chat()` 과 같은 최종 결과이므로, UI 는 완료 시 이 값으로 한 번 더 맞추면 된다.
    pub fn chat_streaming<F: FnMut(&str)>(&mut self, user: &str, on_delta: &mut F) -> Result<ChatReply> {
        match detect_intent(user) {
            Intent::Chat => self.chat_plain_with(user, on_delta),
            _ => {
                let r = self.chat(user)?;
                if !r.text.is_empty() {
                    on_delta(&r.text);
                }
                Ok(r)
            }
        }
    }

    fn chat_plain(&mut self, user: &str) -> Result<ChatReply> {
        self.chat_plain_with(user, &mut |_| {})
    }

    fn chat_plain_with<F: FnMut(&str)>(
        &mut self,
        user: &str,
        on_delta: &mut F,
    ) -> Result<ChatReply> {
        let ctx = self.store.context_block(user, 3);
        let memories_used = if ctx.contains("[기억]") {
            ctx.lines().filter(|l| l.starts_with("- ")).count()
        } else {
            0
        };
        if let Some(model) = &self.model {
            let system = if ctx.is_empty() {
                self.system.clone()
            } else {
                format!("{}\n\n{}", self.system, ctx)
            };
            let prompt = chatml_prompt(Some(&system), &self.history, user);
            let params = self.params;
            let max_seq = self.max_seq.max(64);
            let text = generate_streaming(model, &prompt, &params, max_seq, on_delta)?;
            if !text.trim().is_empty() {
                self.push_history(user, &text);
                return Ok(ChatReply {
                    text,
                    used_model: true,
                    memories_used,
                    intent: "chat".into(),
                });
            }
        }
        let text = self.offline_reply(user, &ctx);
        if !text.is_empty() {
            on_delta(&text);
        }
        self.push_history(user, &text);
        Ok(ChatReply {
            text,
            used_model: false,
            memories_used,
            intent: "offline".into(),
        })
    }

    fn push_history(&mut self, user: &str, reply: &str) {
        self.history.push((true, user.to_string()));
        self.history.push((false, reply.to_string()));
        if self.history.len() > 12 {
            let drop = self.history.len() - 12;
            self.history.drain(0..drop);
        }
    }

    /// 모델이 없을 때도 동작하는 규칙/기억 기반 대화.
    pub fn offline_reply(&self, user: &str, ctx: &str) -> String {
        let l = user.trim();
        let low = l.to_lowercase();
        if l.is_empty() {
            return "무엇을 물어보시겠어요?".into();
        }
        if low.contains("안녕") || low.contains("반가") {
            return format!(
                "안녕하세요. 마이 에이전트 300이에요. 지금 기억 {}건을 갖고 있어요.\n\
                 모델 파일(.rma300)을 연결하면 순수 러스트 엔진으로 대화하고, \
                 지금은 기억과 규칙으로 답할 수 있어요.",
                self.store.len()
            );
        }
        if low.contains("누구") && (low.contains("너") || low.contains("당신")) {
            return "저는 사용자 전용 로컬 에이전트 '마이 에이전트 300'이에요. \
                    인터넷 없이 이 기기 안에서 기억을 찾아 답합니다."
                    .into();
        }
        if low.contains("기억") && (low.contains("몇") || low.contains("얼마") || low.contains("개수")) {
            return self.growth_text();
        }
        if let Some(a) = self.store.answer_from_memory(l) {
            return a;
        }
        if !ctx.is_empty() {
            return format!(
                "기억에서 찾은 관련 내용이에요.\n{}\n(모델 파일을 연결하면 더 자연스럽게 설명할 수 있어요)",
                ctx.trim()
            );
        }
        format!(
            "아직 그건 기억에 없어요. 지금 기억 {}건이에요.\n\
             · \"네이버에서 (주제) 검색해서 기억해 둬\" 라고 하면 학습합니다.\n\
             · 모델 파일(.rma300)을 연결하면 일반 대화도 가능해요.",
            self.store.len()
        )
    }

    pub fn memory_list_text(&self, limit: usize) -> String {
        if self.store.is_empty() {
            return "아직 기억이 없어요. \"네이버에서 OO 검색해서 기억해 둬\"로 학습시킬 수 있어요.".into();
        }
        let mut s = format!("기억 {}건 (최근 {limit}건)\n", self.store.len());
        for e in self.store.entries().iter().rev().take(limit) {
            s.push_str(&format!(
                "· [{}] {} — {} (id {})\n",
                e.kind,
                e.one_line(40),
                e.facts.len(),
                e.id
            ));
        }
        s
    }

    pub fn growth_text(&self) -> String {
        let g = self.growth();
        let n = |k: &str| g.get(k).and_then(|v| v.as_i64()).unwrap_or(0);
        format!(
            "성장 현황\n· 처음: 기억 {}건 / {}KB\n· 지금: 기억 {}건 / {:.1}KB\n· 증가: +{}건 / +{:.1}KB\n· 네이버 학습 {}건 · 폰 정보 {}건 · 교정 {}건",
            n("initial_memories"),
            n("initial_bytes") / 1024,
            n("current_memories"),
            n("current_bytes") as f64 / 1024.0,
            n("memories_delta"),
            n("bytes_delta") as f64 / 1024.0,
            n("naver_learned_count"),
            n("device_facts_count"),
            n("self_corrections"),
        )
    }

    // ------------------------------------------------------------- 디스패처

    pub fn dispatch(&mut self, input: &str) -> String {
        let trimmed = input.trim();
        // 자연어 한 줄이면 의도를 판단해 JSON 요청으로 바꾼 뒤 다시 들어간다.
        if !trimmed.starts_with('{') {
            let text = trimmed.to_string();
            let json_req = match detect_intent(&text) {
                Intent::NaverLearn { query } => format!(
                    "{{\"tool\":\"learn_naver\",\"query\":{}}}",
                    crate::json::quote(&query)
                ),
                Intent::Growth => "{\"tool\":\"growth\"}".to_string(),
                Intent::MemoryList => "{\"tool\":\"memory.list\"}".to_string(),
                Intent::MemoryForget { id } => format!(
                    "{{\"tool\":\"memory.forget\",\"id\":{}}}",
                    crate::json::quote(&id)
                ),
                Intent::Chat => format!(
                    "{{\"tool\":\"chat\",\"message\":{}}}",
                    crate::json::quote(&text)
                ),
            };
            return self.dispatch(&json_req);
        }
        let req = match Json::parse(trimmed) {
            Ok(j) => j,
            Err(e) => return err_json(&format!("bad json: {e}")),
        };
        let tool = req.str_at("tool").unwrap_or_else(|| "chat".into());

        let result: Result<Json> = match tool.as_str() {
            "status" => Ok(self.status()),
            "growth" => Ok(self.growth()),
            "chat" => {
                let msg = req.str_at("message").unwrap_or_default();
                self.chat(&msg).map(|r| {
                    let mut o = Json::obj();
                    o.set("ok", Json::Bool(true));
                    o.set("reply", Json::Str(r.text));
                    o.set("used_model", Json::Bool(r.used_model));
                    o.set("memories_used", Json::Num(r.memories_used as f64));
                    o.set("intent", Json::Str(r.intent));
                    o
                })
            }
            "learn_naver" => {
                let q = req.str_at("query").unwrap_or_default();
                naver_learn::learn_naver(&mut self.store, &q).map(|l| {
                    let mut o = naver_learn::stats_json(&l, &self.store);
                    o.set("reply", Json::Str(learned_reply(&l)));
                    o
                })
            }
            "learn_html" => {
                let q = req.str_at("query").unwrap_or_default();
                let url = req.str_at("url").unwrap_or_default();
                let html = req.str_at("html").unwrap_or_default();
                let max_facts = req.f64_at("max_facts").unwrap_or(6.0) as usize;
                naver_learn::learn_from_html(&mut self.store, &q, &url, &html, max_facts).map(|l| {
                    let mut o = naver_learn::stats_json(&l, &self.store);
                    o.set("reply", Json::Str(learned_reply(&l)));
                    o
                })
            }
            "memory.list" => {
                let limit = req.f64_at("limit").unwrap_or(20.0) as usize;
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                let arr: Vec<Json> = self
                    .store
                    .entries()
                    .iter()
                    .rev()
                    .take(limit)
                    .map(|e| e.to_json())
                    .collect();
                o.set("count", Json::Num(self.store.len() as f64));
                o.set("items", Json::Arr(arr));
                Ok(o)
            }
            "memory.search" => {
                let q = req.str_at("q").unwrap_or_default();
                let limit = req.f64_at("limit").unwrap_or(5.0) as usize;
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                let items: Vec<Json> = self
                    .store
                    .search_entries(&q, limit)
                    .into_iter()
                    .map(|(e, s)| {
                        let mut j = e.to_json();
                        j.set("score", Json::Num(s as f64));
                        j
                    })
                    .collect();
                o.set("items", Json::Arr(items));
                Ok(o)
            }
            "memory.forget" => {
                let id = req.str_at("id").unwrap_or_default();
                let removed = match self.store.forget(&id) {
                    Ok(v) => v,
                    Err(e) => return err_json(&e.to_string()),
                };
                let mut o = Json::obj();
                o.set("ok", Json::Bool(removed));
                o.set("id", Json::Str(id));
                o.set("memories", Json::Num(self.store.len() as f64));
                Ok(o)
            }
            "feedback" => {
                let orig = req.str_at("original").unwrap_or_default();
                let corr = req.str_at("correction").unwrap_or_default();
                let note = req.str_at("note").unwrap_or_default();
                let f = match self.store.add_feedback(&orig, &corr, &note) {
                    Ok(v) => v,
                    Err(e) => return err_json(&e.to_string()),
                };
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                o.set("id", Json::Str(f.id));
                o.set("self_corrections", Json::Num(self.store.feedback().len() as f64));
                Ok(o)
            }
            "device_facts" => {
                let facts: Vec<String> = match req.get("facts") {
                    Some(Json::Str(s)) => s
                        .split(['\n', '|'])
                        .map(|x| x.trim().to_string())
                        .filter(|x| !x.is_empty())
                        .collect(),
                    Some(Json::Arr(a)) => a
                        .iter()
                        .map(|v| match v {
                            Json::Str(s) => s.clone(),
                            other => other.dumps(),
                        })
                        .collect(),
                    Some(Json::Obj(m)) => m
                        .iter()
                        .map(|(k, v)| match v {
                            Json::Str(s) => format!("{k}: {s}"),
                            other => format!("{k}: {}", other.dumps()),
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                if facts.is_empty() {
                    return err_json("device_facts: empty facts");
                }
                let title = req.str_at("title").unwrap_or_else(|| "폰 정보 스냅샷".into());
                let e = Entry {
                    id: String::new(),
                    ts: now_unix(),
                    kind: "device".into(),
                    query: title.clone(),
                    title,
                    url: String::new(),
                    summary: facts.iter().take(3).cloned().collect::<Vec<_>>().join(" / "),
                    facts,
                    tags: vec!["device".into(), "phone".into()],
                };
                let saved = match self.store.add(e) {
                    Ok(v) => v,
                    Err(e) => return err_json(&e.to_string()),
                };
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                o.set("id", Json::Str(saved.id));
                o.set("device_facts_count", Json::Num(self.store.count_kind("device") as f64));
                Ok(o)
            }
            "stock.judge" => {
                let ctx = StockContext::from_json(&req);
                let q = if ctx.name.is_empty() {
                    ctx.symbol.clone()
                } else {
                    ctx.name.clone()
                };
                let mems = self.store.search_entries(&format!("{q} 전략 매매 원칙"), 3);
                let j = stock_support::judge(&ctx, &mems);
                let o = j.to_json();
                let mut base = Json::obj();
                base.set("ok", Json::Bool(true));
                if let Json::Obj(m) = o {
                    for (k, v) in m {
                        base.set(&k, v);
                    }
                }
                base.set("text", Json::Str(j.format_text(&ctx)));
                Ok(base)
            }
            "model.load" => {
                let p = req.str_at("path").unwrap_or_default();
                self.load_model(&p).map(|mut o| {
                    o.set("ok", Json::Bool(true));
                    o
                })
            }
            "memory.context" => {
                let q = req.str_at("q").unwrap_or_default();
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                o.set("context", Json::Str(self.store.context_block(&q, 3)));
                Ok(o)
            }
            other => Err(crate::Error::Unsupported(format!("unknown tool {other}"))),
        };

        match result {
            Ok(o) => o.dumps(),
            Err(e) => err_json(&e.to_string()),
        }
    }
}

pub fn err_json(msg: &str) -> String {
    let mut o = Json::obj();
    o.set("ok", Json::Bool(false));
    o.set("error", Json::Str(msg.to_string()));
    o.dumps()
}

/// 모델로 생성. 프롬프트가 max_seq를 넘으면 뒤쪽을 남긴다.
/// 토큰이 나올 때마다 이미 완성된 UTF-8 텍스트 조각(delta)을 `on_delta` 로 넘긴다.
/// 반환값은 전체 응답(trim)이며, 조각을 모두 이어 붙인 것과 내용이 같다.
pub fn generate_streaming<F: FnMut(&str)>(
    model: &Model,
    prompt: &str,
    p: &GenParams,
    max_seq: usize,
    on_delta: &mut F,
) -> Result<String> {
    let mut ids = model.tok.encode(prompt);
    let budget = max_seq.saturating_sub(p.max_new.min(max_seq / 2)).max(16);
    if ids.len() > budget {
        ids = ids[ids.len() - budget..].to_vec();
    }
    let mut sess = Session::new(model, max_seq);
    let mut logits: Vec<f32> = Vec::new();
    for &t in &ids {
        sess.forward_into(t, &mut logits)?;
    }
    let mut rng = Rng::new(p.seed ^ now_unix());
    let mut out: Vec<u32> = Vec::new();
    let stop = [model.cfg.eos_id, model.cfg.im_end_id];
    // 토큰이 한글 음절 중간에서 끊겨도 글자가 깨지지 않게 완성된 UTF-8 만 내보낸다.
    let mut stream = Utf8Stream::new();
    for _ in 0..p.max_new {
        if p.repetition_penalty != 1.0 {
            for &t in ids.iter().chain(out.iter()).rev().take(48) {
                let i = t as usize;
                if i < logits.len() {
                    logits[i] = if logits[i] > 0.0 {
                        logits[i] / p.repetition_penalty
                    } else {
                        logits[i] * p.repetition_penalty
                    };
                }
            }
        }
        let tok = sample(&logits, p, &mut rng);
        if stop.contains(&tok) {
            break;
        }
        out.push(tok);
        if let Some(s) = stream.push(model.tok.token_bytes(tok)) {
            on_delta(s);
        }
        // 사용자 턴 시작은 생성 중단 신호
        if stream.text().trim_end().ends_with("<|im_start|>") {
            break;
        }
        // 시퀀스가 가득 차면 생성만 멈추고 지금까지를 돌려준다
        if sess.forward_into(tok, &mut logits).is_err() {
            break;
        }
    }
    if let Some(s) = stream.flush() {
        on_delta(s);
    }
    Ok(model.tok.decode(&out).trim().to_string())
}

/// 스트리밍 없이 한 번에 받는 기존 API.
pub fn generate(model: &Model, prompt: &str, p: &GenParams, max_seq: usize) -> Result<String> {
    generate_streaming(model, prompt, p, max_seq, &mut |_| {})
}

// ------------------------------------------------------------- 의도 판단

#[derive(Debug, Clone, PartialEq)]
pub enum Intent {
    NaverLearn { query: String },
    MemoryList,
    MemoryForget { id: String },
    Growth,
    Chat,
}

pub fn detect_intent(text: &str) -> Intent {
    let t = text.trim();
    let low = t.to_lowercase();
    let has_naver = low.contains("네이버") || low.contains("naver") || low.contains("인터넷");
    let has_search = ["검색", "찾아", "알아봐", "알아봐줘", "조사", "서치"]
        .iter()
        .any(|k| low.contains(k));
    if has_naver
        && (has_search || low.contains("기억해") || low.contains("학습"))
        && !low.contains("기억 목록")
    {
        return Intent::NaverLearn {
            query: extract_query(t),
        };
    }
    if low.contains("기억")
        && (low.contains("목록") || low.contains("보여") || low.contains("뭐뭐") || low.contains("리스트"))
    {
        return Intent::MemoryList;
    }
    if (low.contains("지워") || low.contains("삭제") || low.contains("잊어"))
        && (low.contains("기억") || low.contains("memory"))
    {
        let id = t
            .split_whitespace()
            .find(|w| w.contains('-') && w.chars().any(|c| c.is_ascii_digit()))
            .unwrap_or("")
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
            .to_string();
        return Intent::MemoryForget { id };
    }
    if ["성장", "얼마나 컸", "얼마나 늘", "기억 몇", "용량"].iter().any(|k| low.contains(k)) {
        return Intent::Growth;
    }
    Intent::Chat
}

/// "네이버에서 부산 날씨 검색해서 기억해 둬" → "부산 날씨"
pub fn extract_query(text: &str) -> String {
    let mut s = text.to_string();
    let drop = [
        "검색해서 기억해 둬", "검색해서 기억해줘", "검색해서 기억해", "검색해서 알려줘",
        "검색해서", "찾아서 기억해 둬", "찾아서 기억해줘", "찾아서 기억해", "찾아서",
        "네이버에서", "네이버에", "네이버로", "네이버", "인터넷에서", "인터넷으로", "인터넷",
        "검색해 둬", "검색해줘", "검색해", "검색", "찾아봐", "찾아 줘", "알아봐 줘", "알아봐줘",
        "알아봐", "조사해", "조사", "기억해 둬", "기억해줘", "기억해", "학습해", "저장해",
        "좀", "다시", "빨리",
    ];
    for d in drop {
        s = s.replace(d, " ");
    }
    let cleaned = s
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches(|c: char| c.is_whitespace() || c == ',' || c == '?' || c == '.' || c == '!')
        .to_string();
    if cleaned.is_empty() {
        text.trim().to_string()
    } else {
        cleaned
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("rma-agent-{tag}-{}-{}", now_unix(), std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn intent_detection() {
        assert_eq!(
            detect_intent("네이버에서 부산 날씨 검색해서 기억해 둬"),
            Intent::NaverLearn {
                query: "부산 날씨".into()
            }
        );
        assert_eq!(detect_intent("기억 목록 보여줘"), Intent::MemoryList);
        assert_eq!(detect_intent("얼마나 컸어?"), Intent::Growth);
        assert_eq!(
            detect_intent("기억에서 m-123-4 지워줘"),
            Intent::MemoryForget {
                id: "m-123-4".into()
            }
        );
        assert_eq!(detect_intent("오늘 뭐 하지"), Intent::Chat);
    }

    #[test]
    fn extract_query_variants() {
        assert_eq!(extract_query("네이버에 업비트 수수료 검색해줘"), "업비트 수수료");
        assert_eq!(extract_query("인터넷에서 고양이 사료 찾아봐"), "고양이 사료");
    }

    #[test]
    fn dispatch_learn_html_and_chat_offline() {
        let d = tmpdir("dispatch");
        let mut a = Agent::open(&d).unwrap();
        let html = "<html><head><title>테스트 문서</title></head><body><p>이 문서는 순수 러스트 엔진의 오프라인 기억 테스트용 문장입니다.</p></body></html>";
        let req = format!(
            "{{\"tool\":\"learn_html\",\"query\":\"순수 러스트\",\"url\":\"https://x\",\"html\":{}}}",
            crate::json::quote(html)
        );
        let out = a.dispatch(&req);
        let j = Json::parse(&out).unwrap();
        assert_eq!(j.get("ok").unwrap().as_bool(), Some(true), "{out}");
        assert_eq!(a.store.len(), 1);

        // 모델이 없어도 기억으로 답한다
        let r = a.chat("순수 러스트 기억 알려줘").unwrap();
        assert!(!r.used_model);
        assert!(r.text.contains("순수 러스트") || r.text.contains("테스트"));

        let g = a.growth();
        assert_eq!(g.get("naver_learned_count").unwrap().as_i64(), Some(1));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn dispatch_memory_tools_and_feedback() {
        let d = tmpdir("tools");
        let mut a = Agent::open(&d).unwrap();
        a.store
            .add(Entry {
                kind: "naver".into(),
                query: "업비트".into(),
                title: "업비트 수수료".into(),
                summary: "지정가 0.139%".into(),
                facts: vec!["지정가 0.139%".into()],
                ..Default::default()
            })
            .unwrap();
        let out = a.dispatch("{\"tool\":\"memory.search\",\"q\":\"업비트 수수료\"}");
        let j = Json::parse(&out).unwrap();
        assert_eq!(j.get("items").unwrap().as_arr().unwrap().len(), 1);

        let fb = a.dispatch("{\"tool\":\"feedback\",\"original\":\"보고서\",\"correction\":\"리포트\"}");
        assert_eq!(
            Json::parse(&fb).unwrap().get("self_corrections").unwrap().as_i64(),
            Some(1)
        );

        let df = a.dispatch("{\"tool\":\"device_facts\",\"facts\":[\"Pixel 7\",\"Android 14\"]}");
        assert_eq!(
            Json::parse(&df).unwrap().get("device_facts_count").unwrap().as_i64(),
            Some(1)
        );

        let st = Json::parse(&a.status().dumps()).unwrap();
        assert_eq!(st.get("model_loaded").unwrap().as_bool(), Some(false));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn dispatch_stock_judge() {
        let d = tmpdir("stock");
        let mut a = Agent::open(&d).unwrap();
        let out = a.dispatch(
            "{\"tool\":\"stock.judge\",\"symbol\":\"005930\",\"name\":\"삼성전자\",\"price\":82000,\"change_pct\":2.5,\"volume_ratio\":1.9,\"rsi14\":55,\"ma5\":81000,\"ma20\":78000,\"macd_hist\":300}",
        );
        let j = Json::parse(&out).unwrap();
        assert_eq!(j.get("decision").unwrap().as_str(), Some("BUY"), "{out}");
        assert!(j.get("text").unwrap().as_str().unwrap().contains("매수"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn offline_reply_mentions_counts() {
        let d = tmpdir("offline");
        let a = Agent::open(&d).unwrap();
        let r = a.offline_reply("안녕", "");
        assert!(r.contains("기억 0건"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn json_error_path() {
        let d = tmpdir("err");
        let mut a = Agent::open(&d).unwrap();
        let out = a.dispatch("{not json");
        assert!(out.contains("\"ok\":false"));
        let _ = fs::remove_dir_all(&d);
    }
}
