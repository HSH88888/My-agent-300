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
//! | `reset_history` | — | 대화 이력 비우기(영구 기억은 유지) |
//! | `growth` | — | 성장 통계 |
//! | `device_facts` | facts(문자열/배열/객체) | 폰 정보 스냅샷 저장 |
//! | `stock.judge` | symbol, price, ... | BUY/HOLD/SELL 판단 |
//! | `model.load` | path | `.rma300` 로드 |
//! | `status` | — | 엔진 상태 |

use crate::adapter::{Adapter, LearnConfig, ADAPTER_FILE, DEFAULT_RANK};
use crate::json::Json;
use crate::memory::{Entry, GrowLogEntry, MemoryStore};
use crate::model::{chatml_prompt, Model, Session};
use crate::naver_learn::{self, learned_reply};
use crate::profile::{self, AgentProfile, ProfileEvent};
use crate::sampler::{apply_repetition_penalty, sample, GenParams};
use crate::stock_support::{self, StockContext};
use crate::tokenizer::Utf8Stream;
use crate::{now_unix, rng::Rng, Result};
use std::path::Path;

/// 스스로 성장이 쓸 기본 씨앗 주제 — IT·AI·영어단어·경제·과학·상식.
/// 꼬리물기 후보가 없을 때 앞에서부터 아직 검색하지 않은 것을 고른다.
pub const SELF_GROW_SEEDS: &[&str] = &[
    "인공지능 역사",
    "머신러닝 뜻",
    "파이썬 기초 문법",
    "자바스크립트 비동기 처리",
    "리눅스 기본 명령어",
    "클라우드 컴퓨팅 뜻",
    "REST API 설계",
    "데이터베이스 인덱스",
    "깃 브랜치 전략",
    "도커 컨테이너 뜻",
    "영어단어 serendipity 뜻",
    "영어단어 ubiquitous 뜻",
    "영어단어 alleviate 뜻",
    "영어 회화 유용한 표현",
    "금리와 채권 관계",
    "인플레이션 원인",
    "환율 결정 요인",
    "주식 PER 뜻",
    "비트코인 반감기",
    "가계부 작성법",
    "광합성 원리",
    "블랙홀 뜻",
    "양자컴퓨터 원리",
    "면역력 높이는 방법",
    "수면 단계",
    "조선 세종대왕 업적",
    "르네상스 뜻",
    "사막이 생기는 이유",
    "응급처치 기본 상식",
    "혈액형 성격설 근거",
    "기후변화 원인",
    "전기차 배터리 종류",
    "대출 금리 계산법",
    "한국 공무원 시험 제도",
    "챗봇 프롬프트 작성법",
    "스마트폰 배터리 관리",
];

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
    /// 대화에서 배운 이름·호칭·규칙(`profile.json`).
    pub profile: AgentProfile,
    /// 순수 러스트 LoRA 출력 어댑터(`adapter.rmalora`). 모델이 있을 때만 학습한다.
    pub adapter: Option<Adapter>,
    /// 어댑터 파일 경로(기억 저장소 디렉터리).
    pub adapter_path: std::path::PathBuf,
}

impl Agent {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Agent> {
        let store = MemoryStore::open(dir)?;
        let adapter_path = store.dir.join(ADAPTER_FILE);
        let profile = AgentProfile::load(&store.dir);
        let adapter = Adapter::load(&adapter_path).ok();
        Ok(Agent {
            store,
            model: None,
            history: Vec::new(),
            params: GenParams::default(),
            max_seq: 512,
            model_path: None,
            system: DEFAULT_SYSTEM.to_string(),
            profile,
            adapter,
            adapter_path,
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
        // 어댑터는 모델 차원에 맞춰야 한다. 다른 모델의 어댑터는 .bak 으로 남기고 새로 시작.
        let old_path = self.adapter.as_ref().and_then(|a| a.path.clone());
        let mut ad = match self.adapter.take() {
            Some(a) => a,
            None => Adapter::new(DEFAULT_RANK, 0, 0, ""),
        };
        let replaced = ad.ensure_model(&m);
        if replaced {
            if let Some(p) = old_path {
                if p.is_file() {
                    let bak = p.with_extension("rmalora.bak");
                    let _ = std::fs::rename(&p, bak);
                }
            }
        }
        self.adapter = Some(ad);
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
        o.set("profile", self.profile.to_json());
        if let Some(a) = &self.adapter {
            let mut ad = Json::obj();
            ad.set("rank", Json::Num(a.rank as f64));
            ad.set("steps", Json::Num(a.steps as f64));
            ad.set("trained_tokens", Json::Num(a.trained_tokens as f64));
            ad.set("last_loss", Json::Num(a.last_loss as f64));
            ad.set("max_b", Json::Num(a.max_abs_b() as f64));
            ad.set("needs_reset", Json::Bool(a.looks_poisoned()));
            ad.set("bytes", Json::Num(a.file_bytes() as f64));
            ad.set("path", Json::Str(self.adapter_path.display().to_string()));
            o.set("adapter", ad);
        }
        if let Some(m) = &self.model {
            o.set("model", m.cfg.to_json());
        }
        if let Some(p) = &self.model_path {
            o.set("model_path", Json::Str(p.clone()));
        }
        o.set("version", Json::Str(env!("CARGO_PKG_VERSION").into()));
        o
    }

    /// 성장 통계 + 어댑터(가중치 자기 개선) 상태.
    pub fn growth(&self) -> Json {
        let mut o = self.store.growth_json();
        let (rank, steps, tokens, loss, bytes) = match &self.adapter {
            Some(a) => (
                a.rank,
                a.steps,
                a.trained_tokens,
                a.last_loss,
                a.file_bytes(),
            ),
            None => (0, 0, 0, 0.0, 0),
        };
        o.set("adapter_rank", Json::Num(rank as f64));
        o.set("adapter_steps", Json::Num(steps as f64));
        o.set("adapter_trained_tokens", Json::Num(tokens as f64));
        o.set("adapter_last_loss", Json::Num(loss as f64));
        o.set("adapter_bytes", Json::Num(bytes as f64));
        // 폭주 진단 — 이 값이 0.25 를 넘으면 어댑터 초기화를 권한다(v1.0.6).
        let max_b = self.adapter.as_ref().map(|a| a.max_abs_b()).unwrap_or(0.0);
        o.set("adapter_max_b", Json::Num(max_b as f64));
        o.set(
            "adapter_needs_reset",
            Json::Bool(self.adapter.as_ref().map(|a| a.looks_poisoned()).unwrap_or(false)),
        );
        o.set(
            "adapter_present",
            Json::Bool(self.adapter_path.is_file() || steps > 0),
        );
        o.set("profile_summary", Json::Str(self.profile.one_line()));
        // 스스로 성장(24시간 학습) 현황
        o.set("grow_log_count", Json::Num(self.store.grow_log_count() as f64));
        o.set("grow_learned_count", Json::Num(self.store.count_grow_learned() as f64));
        o.set("pending_topics", Json::Num(self.store.pending_count() as f64));
        if let Some(last) = self.store.grow_log().last() {
            o.set("last_grow_topic", Json::Str(last.query.clone()));
            o.set("last_grow_status", Json::Str(last.status.clone()));
            o.set("last_grow_ts", Json::Num(last.ts as f64));
        }
        o
    }

    // ------------------------------------------------------------- 스스로 성장

    /// 다음에 스스로 공부할 주제를 고른다.
    ///
    /// 1. 최근에 답하지 못한 요청(대기 주제) → 2. 기억에서 아직 검색하지 않은 연관 낱말(꼬리물기)
    /// → 3. 기본 씨앗 주제(아직 안 한 것부터, 다 했으면 순환).
    pub fn next_self_grow_topic(&self) -> (String, String) {
        if let Some(q) = self.store.pending_topics().into_iter().next() {
            return (q, "pending".into());
        }
        if let Some(k) = self.store.unseen_keywords(1).into_iter().next() {
            return (k, "chain".into());
        }
        for s in SELF_GROW_SEEDS {
            if !self.store.has_searched(s) {
                return ((*s).to_string(), "seed".into());
            }
        }
        let i = self.store.grow_log_count() % SELF_GROW_SEEDS.len();
        (SELF_GROW_SEEDS[i].to_string(), "seed-cycle".into())
    }

    /// 스스로 성장 한 걸음 — 네이버 HTML 을 기억에 저장하고 LoRA 어댑터를 1~2스텝 학습한다.
    ///
    /// 반환 JSON: `{ok, query, title, status, new_memories, memories, adapter_steps,
    /// adapter_step_delta, loss_before, loss_after, source, note}`
    pub fn self_grow_step(
        &mut self,
        query: &str,
        url: &str,
        html: &str,
        source: &str,
    ) -> Result<Json> {
        let q = query.trim().to_string();
        if q.is_empty() {
            return Err(crate::Error::Unsupported(
                "self_grow_step: 학습 주제가 비었습니다".into(),
            ));
        }
        let (steps_before, loss_before) = match &self.adapter {
            Some(a) => (a.steps, a.last_loss),
            None => (0, 0.0),
        };
        let entry = match naver_learn::build_entry(&q, url, html, 6) {
            Ok(e) => e,
            Err(e) => {
                // 실패도 성장 로그에 남긴다(알림·타임라인에서 원인을 본다).
                let _ = self.store.add_grow_log(GrowLogEntry {
                    ts: now_unix(),
                    query: q.clone(),
                    url: url.to_string(),
                    source: source.to_string(),
                    status: "error".into(),
                    note: e.to_string(),
                    adapter_steps_before: steps_before,
                    adapter_steps_after: steps_before,
                    loss_before,
                    loss_after: loss_before,
                    ..Default::default()
                });
                return Err(e);
            }
        };

        let mut status = "learned".to_string();
        let mut new_memories = 0usize;
        let mut mem_id = String::new();
        if self.store.has_naver_entry(&q, &entry.title) {
            // 같은 주제·같은 문서는 다시 저장하지 않는다(중복·빈 글 제외).
            status = "duplicate".into();
        } else {
            let saved = self.store.add(entry.clone())?;
            new_memories = 1;
            mem_id = saved.id.clone();
        }
        self.store.clear_pending(&q);

        // 같은 걸음에서 LoRA 어댑터도 온라인 학습(모델이 있을 때만).
        let mut steps_after = steps_before;
        let mut loss_after = loss_before;
        let note;
        if status == "learned" {
            if let Some((line, steps, loss)) = self.train_web_text(&q, &entry) {
                note = line;
                steps_after = steps;
                loss_after = loss;
            } else {
                note = "모델 없음(기억만 저장)".into();
            }
        } else {
            note = "이미 아는 주제".into();
        }

        let logged = self.store.add_grow_log(GrowLogEntry {
            ts: now_unix(),
            query: q.clone(),
            title: entry.title.clone(),
            url: url.to_string(),
            source: source.to_string(),
            status: status.clone(),
            note: note.clone(),
            new_memories,
            facts: entry.facts.len(),
            adapter_steps_before: steps_before,
            adapter_steps_after: steps_after,
            loss_before,
            loss_after,
        })?;

        let mut o = logged.to_json();
        o.set("ok", Json::Bool(true));
        o.set("memories", Json::Num(self.store.len() as f64));
        o.set("adapter_steps", Json::Num(steps_after as f64));
        o.set("adapter_last_loss", Json::Num(loss_after as f64));
        if !mem_id.is_empty() {
            o.set("id", Json::Str(mem_id));
        }
        Ok(o)
    }

    /// 웹에서 배운 글을 어댑터 가중치로 1스텝 굳힌다(본체는 고정).
    ///
    /// v1.0.6: 15만 어휘의 `B` 행을 한 번에 밀어 올리지 않도록 학습량을 줄인다
    /// (epoch 1 · 타깃 6토큰 · lr 0.0002). 폰에서 5분마다 돌아도 본체를 덮어쓰지 않는다.
    fn train_web_text(&mut self, query: &str, entry: &Entry) -> Option<(String, u64, f32)> {
        let model = self.model.as_ref()?;
        let cfg = LearnConfig {
            epochs: 1,
            max_target_tokens: 6,
            lr: 0.0002,
            ..LearnConfig::default()
        };
        let prompt = format!("{query}이란 무엇인가?");
        let target = if !entry.summary.is_empty() {
            entry.summary.clone()
        } else {
            entry.facts.join(" ")
        };
        if target.trim().is_empty() {
            return None;
        }
        let path = self.adapter_path.clone();
        let ad = self.adapter.as_mut()?;
        match ad.learn_pair(model, &prompt, &target, &cfg) {
            Ok(rep) => {
                let saved = ad.save(&path).is_ok();
                let loss = ad.last_loss;
                Some((
                    format!(
                        "LoRA {}스텝 · loss {:.3} → {:.3}{}",
                        rep.steps,
                        rep.loss_first,
                        rep.loss_last,
                        if saved { " · 저장" } else { "" }
                    ),
                    ad.steps,
                    loss,
                ))
            }
            Err(e) => Some((format!("어댑터 학습 건너뜀 ({e})"), ad.steps, ad.last_loss)),
        }
    }

    /// 어댑터(`adapter.rmalora`)를 초기화한다.
    ///
    /// v1.0.5 에서 학습률이 너무 세 `[포토] A2 A2 A2…` 처럼 출력이 망가진 폰을 위해,
    /// 설정 화면의 [어댑터 초기화] 가 이 함수를 부른다. 원본은 `adapter.rmalora.bak` 으로
    /// 남겨 두고 메모리의 어댑터는 `B = 0`(본체와 같은 출력)인 새 상태로 바꾼다.
    pub fn reset_adapter(&mut self) -> Result<Json> {
        let path = self.adapter_path.clone();
        let mut backup = String::new();
        let mut removed = false;
        if path.is_file() {
            let bak = path.with_extension("rmalora.bak");
            std::fs::rename(&path, &bak)?;
            backup = bak.display().to_string();
            removed = true;
        }
        let rank = self
            .adapter
            .as_ref()
            .map(|a| a.rank)
            .filter(|r| *r > 0)
            .unwrap_or(DEFAULT_RANK);
        let mut ad = match &self.model {
            Some(m) => Adapter::new(rank, m.cfg.hidden, m.cfg.vocab_size, &m.cfg.name),
            None => Adapter::new(rank, 0, 0, ""),
        };
        ad.path = Some(path.clone());
        self.adapter = Some(ad);

        let mut o = Json::obj();
        o.set("ok", Json::Bool(true));
        o.set("removed", Json::Bool(removed));
        o.set("backup", Json::Str(backup));
        o.set("adapter_steps", Json::Num(0.0));
        o.set("adapter_bytes", Json::Num(0.0));
        o.set(
            "reply",
            Json::Str(if removed {
                "어댑터를 초기화했어요. 이제 본체 모델 그대로 답하고, 학습은 처음부터 다시 쌓여요."
                    .into()
            } else {
                "초기화할 어댑터가 없어요. 이미 본체 모델 그대로 동작하고 있어요.".into()
            }),
        );
        Ok(o)
    }

    /// 성장 로그(실시간 학습 로그) JSON — 최신부터 limit 개.
    pub fn grow_log_json(&self, limit: usize) -> Json {
        let mut o = self.store.grow_log_json(limit);
        let (steps, loss) = match &self.adapter {
            Some(a) => (a.steps, a.last_loss),
            None => (0, 0.0),
        };
        o.set("adapter_steps", Json::Num(steps as f64));
        o.set("adapter_last_loss", Json::Num(loss as f64));
        o.set("memories", Json::Num(self.store.len() as f64));
        o
    }

    // ------------------------------------------------------------- 대화

    /// 대화 이력을 비운다(영구 기억은 그대로). 새 대화를 시작할 때 쓴다.
    pub fn reset_history(&mut self) -> usize {
        let n = self.history.len();
        self.history.clear();
        n
    }

    pub fn chat(&mut self, user: &str) -> Result<ChatReply> {
        // 1) 대화 속 이름·규칙 가르침은 모델 유무와 상관없이 바로 프로필에 반영한다.
        if let Some(r) = self.handle_profile_event(user)? {
            return Ok(r);
        }
        if let Some(r) = self.handle_learn_request(user)? {
            return Ok(r);
        }
        let intent = detect_intent(user);
        match intent {
            Intent::NaverLearn { query } => self.learn_or_answer(&query, true),
            // "스스로 공부해 봐" — 주제가 있으면 그 주제를, 없으면 스스로 성장 안내를 돌려준다.
            Intent::SelfGrow { query } => {
                if !query.trim().is_empty() {
                    self.learn_or_answer(&query, true)
                } else {
                    Ok(ChatReply {
                        text: self.self_grow_guide(),
                        used_model: false,
                        memories_used: self.store.len(),
                        intent: "self_grow".into(),
                    })
                }
            }
            // 단어 뜻·사실 질문: 로컬 기억에 답이 있으면 그것으로, 없으면 네이버 학습으로.
            Intent::Knowledge { query } => self.learn_or_answer(&query, false),
            Intent::ResetHistory => {
                let n = self.reset_history();
                Ok(ChatReply {
                    text: format!("대화를 새로 시작했어요. (이전 대화 {n}줄 비움 · 기억은 그대로)"),
                    used_model: false,
                    memories_used: self.store.len(),
                    intent: "reset_history".into(),
                })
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

    /// 네이버 학습 경로. `explicit` 이면 사용자가 직접 시킨 검색이라 기억보다 먼저 새로 받고,
    /// 지식 질문이면 로컬 기억에 답이 있을 때 인터넷을 쓰지 않는다.
    fn learn_or_answer(&mut self, query: &str, explicit: bool) -> Result<ChatReply> {
        if !explicit {
            if let Some(a) = self.store.answer_from_memory(query) {
                return Ok(ChatReply {
                    text: a,
                    used_model: false,
                    memories_used: 1,
                    intent: "memory_answer".into(),
                });
            }
        }
        match naver_learn::learn_naver(&mut self.store, query) {
            Ok(l) => Ok(ChatReply {
                text: learned_reply(&l),
                used_model: false,
                memories_used: 1,
                intent: "learn_naver".into(),
            }),
            Err(e) => {
                // 답하지 못한 주제는 다음 스스로 성장 대상으로 남긴다(주기 학습에서 다시 시도).
                if !query.trim().is_empty() {
                    self.store.mark_pending(query);
                }
                Ok(ChatReply {
                    text: format!(
                        "「{query}」를 네이버에서 가져오지 못했어요 ({e}).\n\
                         PC에서는 curl 같은 TLS 도구가 필요하고, 안드로이드 앱에서는 \
                         HttpURLConnection으로 받아 저장합니다. 검색 결과 HTML을 주시면 바로 학습할게요.\n\
                         이 질문은 다음 스스로 성장 주제로 남겨 둘게요."
                    ),
                    used_model: false,
                    memories_used: 0,
                    intent: "learn_naver_failed".into(),
                })
            }
        }
    }

    /// 대화를 하면서 토큰이 나오는 대로 화면에 보낼 수 있는 경로.
    ///
    /// 모델 경로는 생성 중간 텍스트를, 학습·기억·성장 같은 도구 경로는 완성된 답을 한 조각으로 넘긴다.
    /// 반환값은 `chat()` 과 같은 최종 결과이므로, UI 는 완료 시 이 값으로 한 번 더 맞추면 된다.
    pub fn chat_streaming<F: FnMut(&str)>(&mut self, user: &str, on_delta: &mut F) -> Result<ChatReply> {
        // 프로필/학습 요청도 스트리밍 경로에서 같은 답을 보이도록 한 곳에서 처리한다.
        if let Some(r) = self.handle_profile_event(user)? {
            if !r.text.is_empty() {
                on_delta(&r.text);
            }
            return Ok(r);
        }
        if let Some(r) = self.handle_learn_request(user)? {
            if !r.text.is_empty() {
                on_delta(&r.text);
            }
            return Ok(r);
        }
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

    // ------------------------------------------------------------- 프로필·가중치 학습

    /// "너의 이름은 이제부터 ○○야", "이제부터 ~해", "~라고 기억해", "방금 틀렸어 ~라고 답해"
    /// 를 프로필과 기억 DB 에 남기고, 모델이 있으면 어댑터 가중치도 함께 학습한다.
    fn handle_profile_event(&mut self, user: &str) -> Result<Option<ChatReply>> {
        let Some(ev) = profile::detect(user) else {
            return Ok(None);
        };
        let (text, kind, title, facts, learn): (
            String,
            &str,
            String,
            Vec<String>,
            Option<(String, String)>,
        ) = match ev {
            ProfileEvent::Name(name) => {
                self.profile.set_agent_name(&name);
                let text = profile::name_reply(&name);
                (
                    text.clone(),
                    "profile",
                    format!("에이전트 이름: {name}"),
                    vec![format!("에이전트 이름은 {name}")],
                    Some((user.to_string(), text)),
                )
            }
            ProfileEvent::CallName(name) => {
                self.profile.user_callname = name.clone();
                let text = format!("알겠어요, 이제부터 {name}이라고 부를게요.");
                (
                    text.clone(),
                    "profile",
                    format!("사용자 호칭: {name}"),
                    vec![format!("사용자를 {name}이라고 부른다")],
                    Some((user.to_string(), text)),
                )
            }
            ProfileEvent::UserName(name) => {
                self.profile.user_name = name.clone();
                let text = format!("알겠어요, {name}님이시군요. 기억할게요.");
                (
                    text.clone(),
                    "profile",
                    format!("사용자 이름: {name}"),
                    vec![format!("사용자 이름은 {name}")],
                    Some((user.to_string(), text)),
                )
            }
            ProfileEvent::Rule(rule) => {
                self.profile.add_rule(&rule);
                let text = profile::rule_reply(&rule);
                (
                    text.clone(),
                    "user",
                    format!("사용자 규칙: {rule}"),
                    vec![rule],
                    Some((user.to_string(), text)),
                )
            }
            ProfileEvent::Note(note) => {
                self.profile.add_note(&note);
                let text = format!("알겠어요, 기억할게요: {note}");
                (
                    text.clone(),
                    "user",
                    format!("사용자 기억: {note}"),
                    vec![note],
                    Some((user.to_string(), text)),
                )
            }
            ProfileEvent::Correction { target } => {
                let original = self
                    .last_user_message()
                    .unwrap_or_else(|| user.to_string());
                self.store
                    .add_feedback(&original, &target, "사용자 교정")?;
                let text = format!("알겠어요. 다음부터는 \"{target}\"라고 답할게요.");
                (
                    text.clone(),
                    "feedback",
                    format!("교정: {target}"),
                    vec![format!("\"{original}\" → \"{target}\"")],
                    Some((original, target)),
                )
            }
        };

        // 보이는 곳: 프로필 파일 + 기억 DB
        self.profile.save(&self.store.dir)?;
        let entry = Entry {
            id: String::new(),
            ts: now_unix(),
            kind: kind.to_string(),
            query: title.clone(),
            title,
            url: String::new(),
            summary: facts.first().cloned().unwrap_or_default(),
            facts,
            tags: vec![kind.to_string(), "auto".into(), "profile".into()],
        };
        let saved = self.store.add(entry)?;

        // 보이지 않는 곳: 어댑터 가중치 1~몇 스텝 온라인 학습(모델이 있을 때만)
        let mut text = text;
        if let Some((prompt, target)) = learn {
            if let Some(line) = self.train_adapter(&prompt, &target) {
                text.push('\n');
                text.push_str(&line);
            }
        }
        self.push_history(user, &text);
        Ok(Some(ChatReply {
            text,
            used_model: false,
            memories_used: self.store.len().max(1),
            intent: format!("profile:{kind}:{}", saved.id),
        }))
    }

    /// "학습해", "기억해" 처럼 방금 대화를 가중치로 굳히라는 요청.
    fn handle_learn_request(&mut self, user: &str) -> Result<Option<ChatReply>> {
        let t = user.trim();
        let low = t.to_lowercase();
        let bare = ["학습해", "학습해줘", "학습해 줘", "기억해", "기억해줘", "기억해 줘", "방금 거 학습해", "이거 학습해"]
            .iter()
            .any(|k| low == *k);
        if !bare {
            return Ok(None);
        }
        let (Some(u), Some(a)) = (self.last_user_message(), self.last_assistant_message()) else {
            return Ok(Some(ChatReply {
                text: "학습할 대화가 아직 없어요. 먼저 이야기한 뒤 \"학습해\"라고 해 주세요.".into(),
                used_model: false,
                memories_used: self.store.len(),
                intent: "learn_request".into(),
            }));
        };
        let mut text = String::from("방금 대화를 학습했어요.");
        if let Some(line) = self.train_adapter(&u, &a) {
            text.push('\n');
            text.push_str(&line);
        }
        Ok(Some(ChatReply {
            text,
            used_model: false,
            memories_used: self.store.len(),
            intent: "learn_request".into(),
        }))
    }

    fn last_user_message(&self) -> Option<String> {
        self.history
            .iter()
            .rev()
            .find(|(is_user, _)| *is_user)
            .map(|(_, s)| s.clone())
    }

    fn last_assistant_message(&self) -> Option<String> {
        self.history
            .iter()
            .rev()
            .find(|(is_user, _)| !*is_user)
            .map(|(_, s)| s.clone())
    }

    /// 어댑터 가중치를 `prompt → target` 쌍으로 몇 스텝 학습하고 파일에 남긴다.
    /// 모델이 없거나 학습이 실패하면 `None`(대화는 계속된다).
    fn train_adapter(&mut self, prompt: &str, target: &str) -> Option<String> {
        let model = self.model.as_ref()?;
        let ad = self.adapter.as_mut()?;
        let cfg = LearnConfig::default();
        match ad.learn_pair(model, prompt, target, &cfg) {
            Ok(rep) => {
                let path = self.adapter_path.clone();
                let saved = ad.save(&path).is_ok();
                Some(format!(
                    "🔧 가중치 어댑터 {}스텝 학습 · loss {:.3} → {:.3}{}",
                    rep.steps,
                    rep.loss_first,
                    rep.loss_last,
                    if saved { " · 저장됨" } else { " (저장 실패)" }
                ))
            }
            Err(e) => Some(format!("🔧 어댑터 학습은 건너뛰었어요 ({e})")),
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
            let system = self.build_system(&ctx);
            let prompt = chatml_prompt(Some(&system), &self.history, user);
            let params = self.params;
            let max_seq = self.max_seq.max(64);
            let text = generate_streaming_with_adapter(
                model,
                &prompt,
                &params,
                max_seq,
                self.adapter.as_ref(),
                on_delta,
            )?;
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

    /// 시스템 프롬프트 = 프로필(이름·규칙) → 기본 지시 → 검색된 기억.
    /// 프로필은 반드시 맨 앞에 둔다(모델이 이름을 우선으로 보게).
    fn build_system(&self, ctx: &str) -> String {
        let mut s = self.profile.system_block();
        s.push('\n');
        s.push_str(&self.system);
        if !ctx.is_empty() {
            s.push_str("\n\n");
            s.push_str(ctx);
        }
        s
    }

    fn push_history(&mut self, user: &str, reply: &str) {        self.history.push((true, user.to_string()));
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
                "안녕하세요. {}{} 지금 기억 {}건을 갖고 있어요.\n\
                 모델 파일(.rma300)을 연결하면 순수 러스트 엔진으로 대화하고, \
                 지금은 기억과 규칙으로 답할 수 있어요.",
                self.profile.agent_name,
                profile::ieyo(&self.profile.agent_name),
                self.store.len()
            );
        }
        // 이름을 물으면 프로필에 바뀐 이름으로 답한다(모델이 없어도).
        let asks_name = (low.contains("이름")
            && (low.contains("뭐") || low.contains("누구") || low.contains("무엇") || low.contains("어때")))
            || low.contains("누구세요")
            || low.contains("누구야")
            || low.contains("네 이름")
            || low.contains("너 이름");
        if asks_name {
            return format!(
                "제 이름은 {}{}.",
                self.profile.agent_name,
                profile::ieyo(&self.profile.agent_name)
            );
        }
        if low.contains("누구") && (low.contains("너") || low.contains("당신")) {
            return format!(
                "저는 사용자 전용 로컬 에이전트 '{}'{}요. 인터넷 없이 이 기기 안에서 기억을 찾아 답합니다.",
                self.profile.agent_name,
                profile::ieyo(&self.profile.agent_name)
            );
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

    /// "웹에서 검색해서 공부해" 같은 요청에 대한 안내 — 앱의 [스스로 성장] 이 실제로 돈다.
    pub fn self_grow_guide(&self) -> String {
        let (topic, source) = self.next_self_grow_topic();
        let src = match source.as_str() {
            "pending" => "최근에 답하지 못한 질문",
            "chain" => "기억에서 이어진 연관 낱말",
            "seed-cycle" => "기본 주제(한 바퀴 돌아 다시)",
            _ => "기본 주제",
        };
        format!(
            "좋아요, 스스로 공부 모드로 할게요.\n\
             · 화면 위 [스스로 성장] 을 켜면 5분마다 네이버에서 주제를 찾아 기억하고 LoRA 어댑터를 학습합니다.\n\
             · 지금 기억 {}건 · 어댑터 {}스텝 · 대기 중인 질문 {}건\n\
             · 다음 주제: 「{}」 (근거: {})\n\
             바로 한 주제를 맡기려면 \"네이버에서 양자컴퓨터 검색해서 공부해\" 처럼 주제를 함께 말해 주세요.",
            self.store.len(),
            self.adapter.as_ref().map(|a| a.steps).unwrap_or(0),
            self.store.pending_count(),
            topic,
            src
        )
    }

    pub fn growth_text(&self) -> String {
        let g = self.growth();
        let n = |k: &str| g.get(k).and_then(|v| v.as_i64()).unwrap_or(0);
        let loss = g
            .get("adapter_last_loss")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let ab = n("adapter_bytes") as f64;
        let ab_text = if ab >= 1024.0 * 1024.0 {
            format!("{:.2}MB", ab / (1024.0 * 1024.0))
        } else {
            format!("{:.1}KB", ab / 1024.0)
        };
        format!(
            "성장 현황\n· 처음: 기억 {}건 / {}KB\n· 지금: 기억 {}건 / {:.1}KB\n· 증가: +{}건 / +{:.1}KB\n· 네이버 학습 {}건 · 폰 정보 {}건 · 교정 {}건\n· 어댑터 학습 {}스텝 · 최근 loss {:.3} · 파일 {}",
            n("initial_memories"),
            n("initial_bytes") / 1024,
            n("current_memories"),
            n("current_bytes") as f64 / 1024.0,
            n("memories_delta"),
            n("bytes_delta") as f64 / 1024.0,
            n("naver_learned_count"),
            n("device_facts_count"),
            n("self_corrections"),
            n("adapter_steps"),
            loss,
            ab_text,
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
                Intent::ResetHistory => "{\"tool\":\"reset_history\"}".to_string(),
                // 스스로 성장 안내·주제 학습은 chat 이 처리한다.
                Intent::SelfGrow { .. } => format!(
                    "{{\"tool\":\"chat\",\"message\":{}}}",
                    crate::json::quote(&text)
                ),
                // 지식 질문은 chat 이 기억 → 네이버 학습 순서로 처리한다.
                Intent::Knowledge { .. } | Intent::Chat => format!(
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
            "adapter.reset" | "adapter_reset" => self.reset_adapter(),
            "grow.log" => {
                let limit = req.f64_at("limit").unwrap_or(20.0) as usize;
                Ok(self.grow_log_json(limit))
            }
            "self_grow.topic" => {
                let (topic, source) = self.next_self_grow_topic();
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                o.set("topic", Json::Str(topic));
                o.set("source", Json::Str(source));
                o.set("memories", Json::Num(self.store.len() as f64));
                o.set("pending", Json::Num(self.store.pending_count() as f64));
                o.set(
                    "adapter_steps",
                    Json::Num(self.adapter.as_ref().map(|a| a.steps).unwrap_or(0) as f64),
                );
                Ok(o)
            }
            "self_grow.step" => {
                let q = req.str_at("query").unwrap_or_default();
                let url = req.str_at("url").unwrap_or_default();
                let html = req.str_at("html").unwrap_or_default();
                let source = req.str_at("source").unwrap_or_else(|| "manual".into());
                self.self_grow_step(&q, &url, &html, &source)
            }
            "self_grow.pending" => {
                let q = req.str_at("query").unwrap_or_default();
                let added = self.store.mark_pending(&q);
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                o.set("added", Json::Bool(added));
                o.set("pending", Json::Num(self.store.pending_count() as f64));
                Ok(o)
            }
            "reset_history" | "history.reset" => {
                let cleared = self.reset_history();
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                o.set("cleared", Json::Num(cleared as f64));
                o.set("reply", Json::Str(format!("대화를 새로 시작했어요. (이전 대화 {cleared}줄 지움 · 기억은 그대로)")));
                Ok(o)
            }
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
    generate_streaming_with_adapter(model, prompt, p, max_seq, None, on_delta)
}

/// 스트리밍 생성 + (선택) LoRA 어댑터. `adapter` 가 있으면 매 토큰 로짓에 어댑터를 더한다.
pub fn generate_streaming_with_adapter<F: FnMut(&str)>(
    model: &Model,
    prompt: &str,
    p: &GenParams,
    max_seq: usize,
    adapter: Option<&Adapter>,
    on_delta: &mut F,
) -> Result<String> {
    let max_seq = max_seq.min(model.cfg.max_seq.max(2)).max(2);
    let mut ids = model.tok.encode(prompt);
    let budget = max_seq.saturating_sub(p.max_new.min(max_seq / 2)).max(16);
    if ids.len() > budget {
        ids = ids[ids.len() - budget..].to_vec();
    }
    let mut sess = Session::with_adapter(model, max_seq, adapter);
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
        // 반복 패널티는 **최근 생성 토큰**에만 건다(프롬프트 단어를 억지로 피하지 않게).
        apply_repetition_penalty(&mut logits, &out, p.repetition_penalty);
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
    /// "웹에서 검색해서 공부해" · "스스로 공부해 봐" — 주제가 있으면 학습, 없으면 안내(스스로 성장).
    SelfGrow { query: String },
    /// 단어 뜻·사실·인물 같은 지식 질문 — 기억에 없으면 네이버 학습으로 넘긴다.
    Knowledge { query: String },
    ResetHistory,
    MemoryList,
    MemoryForget { id: String },
    Growth,
    Chat,
}

pub fn detect_intent(text: &str) -> Intent {
    let t = text.trim();
    let low = t.to_lowercase();
    if ["새 대화", "새대화", "대화 초기화", "대화 지워", "대화 비워", "history reset"]
        .iter()
        .any(|k| low.contains(k))
    {
        return Intent::ResetHistory;
    }
    // 스스로 공부 요청은 성장 현황(Intent::Growth)보다 먼저 본다.
    // ("얼마나 성장했어" 는 공부·검색이 없어 그대로 Growth 로 간다)
    if is_self_grow_command(&low) {
        let q = extract_query(t);
        if q.trim().is_empty() {
            return Intent::SelfGrow { query: String::new() };
        }
        return Intent::NaverLearn { query: q };
    }
    let has_naver = low.contains("네이버")
        || low.contains("naver")
        || low.contains("인터넷")
        || low.contains("웹에서")
        || low.contains("웹 검색");
    let has_search = ["검색", "찾아", "알아봐", "알아봐줘", "조사", "서치"]
        .iter()
        .any(|k| low.contains(k));
    let has_remember = low.contains("기억해")
        || low.contains("기억 하")
        || low.contains("기억하")
        || low.contains("학습")
        || low.contains("저장해");
    // 기억 **안에서** 찾는 요청("기억에서 찾아줘", "기억 목록 보여줘")은 검색 학습이 아니다.
    let memory_lookup = low.contains("기억에서")
        || low.contains("기억 중")
        || low.contains("기억 목록")
        || low.contains("기억목록");
    // v1.0.6: "네이버에서" 없이 "OO에 대해서 검색하고 기억해줘"라고만 해도 네이버 학습으로 보낸다.
    let wants_learn = has_search
        && has_remember
        && !memory_lookup
        && !low.contains("는지")
        && !low.contains("나요");
    if ((has_naver && (has_search || has_remember)) || wants_learn) && !memory_lookup {
        let q = extract_query(t);
        if q.trim().is_empty() {
            return Intent::SelfGrow { query: String::new() };
        }
        return Intent::NaverLearn { query: q };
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
    // 명시적 명령이 아닌 자연어 지식 질문("OO 뜻이 뭐야", "OO 누구야", "OO 알려줘").
    if let Some(query) = knowledge_query(t) {
        return Intent::Knowledge { query };
    }
    Intent::Chat
}

/// 스스로 공부하라는 요청인가 — "웹에서 검색해서 공부해" · "스스로 공부해 봐" · "웹에서 검색할 순 없니".
fn is_self_grow_command(low: &str) -> bool {
    let learn = ["공부", "학습", "배워", "배우"]
        .iter()
        .any(|k| low.contains(k));
    let web = ["검색", "찾아", "알아봐", "조사"]
        .iter()
        .any(|k| low.contains(k));
    let web_place = low.contains("네이버")
        || low.contains("naver")
        || low.contains("인터넷")
        || low.contains("웹");
    if learn && (web || web_place) {
        return true;
    }
    // "스스로/혼자" + 학습 동사
    if learn && (low.contains("스스로") || low.contains("혼자") || low.contains("알아서")) {
        return true;
    }
    // "웹에서 검색할 순 없니" 처럼 검색이 안 된다고 물어보는 말
    if web_place
        && web
        && (low.contains("없니")
            || low.contains("없어")
            || low.contains("못하")
            || low.contains("못 해")
            || low.contains("못해")
            || low.contains("안 되")
            || low.contains("안되"))
    {
        return true;
    }
    false
}

/// 지식 질문에서 검색어만 뽑는다. 지식 질문이 아니면 `None`.
///
/// 기억·검색 같은 명시적 명령과 자기 자신에 대한 질문("너 누구야")은 대화로 남긴다.
pub fn knowledge_query(text: &str) -> Option<String> {
    let t = text.trim();
    if t.is_empty() {
        return None;
    }
    let low = t.to_lowercase();
    const NOT_KNOWLEDGE: &[&str] = &[
        "검색", "찾아", "기억", "목록", "성장", "지워", "삭제", "잊어", "새 대화", "주식",
        "판단", "용량", "매수", "매도", "학습", "저장", "알림", "예약", "일정",
    ];
    if NOT_KNOWLEDGE.iter().any(|k| low.contains(k)) {
        return None;
    }
    // 자기 자신에 대한 질문은 지식 검색 대상이 아니다.
    if (low.contains("너") || low.contains("당신"))
        && (low.contains("누구") || low.contains("뭐") || low.contains("무엇"))
    {
        return None;
    }
    let is_question = [
        "뜻", "의미", "뭐야", "뭐지", "뭐예요", "뭐에요", "무엇인가요", "무엇이야", "무슨",
        "누구야", "누구지", "누구인가요", "누구세요", "알려줘", "알려 주세요", "알려주세요",
        "가르쳐줘", "가르쳐 주세요", "설명해줘", "설명해 주세요",
    ]
    .iter()
    .any(|k| low.contains(k));
    if !is_question {
        return None;
    }
    let q = strip_question_words(t);
    if q.is_empty() {
        None
    } else {
        Some(q)
    }
}

fn strip_question_words(text: &str) -> String {
    const DROP: &[&str] = &[
        "이라는 단어의 뜻을 아냐",
        "이라는 단어의 뜻",
        "라는 단어의 뜻",
        "이라는 단어",
        "라는 단어",
        "단어의 뜻",
        "단어 뜻",
        "의 뜻",
        "뜻이 뭐야",
        "뜻은 뭐야",
        "뜻이 뭐지",
        "의미가 뭐야",
        "의미는",
        "뜻",
        "의미",
        "무엇인가요",
        "무엇이야",
        "뭐예요",
        "뭐에요",
        "뭐야",
        "뭐지",
        "누구인가요",
        "누구세요",
        "누구야",
        "누구지",
        "알려 주세요",
        "알려주세요",
        "알려줘",
        "가르쳐 주세요",
        "가르쳐줘",
        "설명해 주세요",
        "설명해줘",
        "무슨",
        "대해서",
        "에 대해",
        "아냐",
        "아세요",
        "혹시",
        "좀",
    ];
    let mut s = text.to_string();
    for d in DROP {
        s = s.replace(d, " ");
    }
    const STOP: &[&str] = &[
        "이거", "그거", "저거", "이게", "그게", "저게", "이건", "그건", "저건", "단어", "말",
        "것", "거", "나", "너", "당신", "정말", "진짜", "좀", "이거는", "그거는",
    ];
    let mut words: Vec<String> = s
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| c.is_whitespace() || "?.!,~'\"」』".contains(c))
                .to_string()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if let Some(last) = words.last_mut() {
        *last = trim_tail_particle(last);
    }
    words.retain(|w| !w.is_empty() && !STOP.contains(&w.as_str()));
    words.join(" ")
}

/// "세종대왕이" → "세종대왕", "미라클이라는" → "미라클". 한 글자만 남으면 그대로 둔다.
fn trim_tail_particle(word: &str) -> String {
    const TAIL: &[&str] = &[
        "이라는", "라는", "이란", "란", "에서는", "에서", "에게", "으로", "로", "은", "는", "이",
        "가", "을", "를", "의", "에", "도", "만",
    ];
    for p in TAIL {
        if let Some(stem) = word.strip_suffix(p) {
            // "미라클"처럼 받침 있는 말에서 "이/가"가 붙은 경우만 떼고,
            // 한 글자 남는 경우(예: "이", "가")는 그대로 둔다.
            if stem.chars().count() >= 2 {
                return stem.to_string();
            }
        }
    }
    word.to_string()
}

/// "네이버에서 부산 날씨 검색해서 기억해 둬" → "부산 날씨"
///
/// "네이버에서 주식 검색해 줘" 처럼 `해 줘` 가 띄어 써 있어도 검색어만 남긴다.
/// 마지막에 남은 군더더기(줘/해 줘/좀 …)는 낱말 단위로 한 번 더 걷어 낸다.
/// v1.0.6: `네이버` 없이 "인지에 대해서 검색하고 기억해줘" 처럼 말해도 `인지` 만 남긴다.
pub fn extract_query(text: &str) -> String {
    let mut s = text.to_string();
    let drop = [
        "검색해서 기억해 둬", "검색해서 기억해줘", "검색해서 기억해", "검색해서 알려줘",
        "검색해서 공부해", "검색해서 공부하자", "찾아서 공부해",
        // v1.0.6: "OO 검색하고 기억해줘" · "OO 찾고 기억해" (네이버 없이)
        "검색하고 기억해 둬", "검색하고 기억해줘", "검색하고 기억해", "검색하고 알려줘",
        "찾고 기억해 둬", "찾고 기억해줘", "찾고 기억해",
        "검색해서", "찾아서 기억해 둬", "찾아서 기억해줘", "찾아서 기억해", "찾아서",
        "네이버에서", "네이버에", "네이버로", "네이버", "인터넷에서", "인터넷으로", "인터넷",
        "웹에서", "웹으로", "웹 검색", "웹",
        "검색해 주세요", "검색해 줘", "검색해 둬", "검색해줘", "검색해", "검색",
        "찾아 주세요", "찾아 줘", "찾아봐", "찾아봐 줘",
        "알아봐 주세요", "알아봐 줘", "알아봐줘", "알아봐",
        "조사해 주세요", "조사해", "조사",
        "할 순 없니", "할 수 없니", "순 없니", "수 없니", "할 순 없어", "할 수 없어",
        "공부해 봐", "공부해봐", "공부하자", "공부해", "공부",
        "학습해 봐", "학습해봐", "학습해", "배워 봐", "배워봐", "배워", "배우자",
        "스스로", "혼자", "알아서", "해 봐",
        "기억해 둬", "기억해줘", "기억해", "저장해",
        // "인지에 대해서 검색하고 기억해줘" → "인지" (조사 제거)
        "에 대해서", "에대해서", "대해서", "에 대해", "에대해", "대해",
        "좀", "다시", "빨리",
    ];
    for d in drop {
        s = s.replace(d, " ");
    }
    let mut parts: Vec<&str> = s.split_whitespace().collect();
    // 남은 후행 조사/어미("줘", "해 줘" → "줘" …)를 낱말 단위로 제거
    const TAIL: &[&str] = &[
        "줘", "줘요", "주세요", "해줘", "해", "해요", "좀", "제발", "부탁해", "알려줘", "알려줘요",
        "봐", "봐요", "보자",
    ];
    while let Some(last) = parts.last() {
        if TAIL.contains(last) {
            parts.pop();
        } else {
            break;
        }
    }
    // 마지막 낱말에 붙은 조사("광합성이란" → "광합성", "인지에" → "인지")를 뗀다.
    let mut words: Vec<String> = parts.iter().map(|w| w.to_string()).collect();
    if let Some(last) = words.last_mut() {
        *last = trim_tail_particle(last);
        if last.ends_with("이란") && last.chars().count() >= 3 {
            *last = last.trim_end_matches("이란").to_string();
        }
    }
    words.retain(|w| !w.is_empty());
    let cleaned = words
        .join(" ")
        .trim_matches(|c: char| c.is_whitespace() || c == ',' || c == '?' || c == '.' || c == '!')
        .to_string();
    if cleaned.is_empty() {
        // 주제가 없는 요청("웹에서 검색해서 공부해")은 빈 문자열 — 호출부가 스스로 성장으로 보낸다.
        String::new()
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
        // v1.0.4: "검색해 줘" 가 띄어 써 있어도 "주식 줘" 로 잘리지 않는다
        assert_eq!(extract_query("네이버에서 주식 검색해 줘"), "주식");
        assert_eq!(extract_query("네이버에서 주식 검색해 주세요"), "주식");
        assert_eq!(
            detect_intent("네이버에서 주식 검색해 줘"),
            Intent::NaverLearn {
                query: "주식".into()
            }
        );
    }

    #[test]
    fn search_and_remember_without_naver_routes_to_learn() {
        // v1.0.6: "네이버에서" 없이도 검색 + 기억 요청은 네이버 학습이다.
        assert_eq!(
            detect_intent("인지에 대해서 검색하고 기억해줘"),
            Intent::NaverLearn {
                query: "인지".into()
            }
        );
        assert_eq!(
            detect_intent("광합성 검색해서 기억해"),
            Intent::NaverLearn {
                query: "광합성".into()
            }
        );
        assert_eq!(
            detect_intent("업비트 수수료 찾아서 기억해"),
            Intent::NaverLearn {
                query: "업비트 수수료".into()
            }
        );
        assert_eq!(extract_query("인지에 대해서 검색하고 기억해줘"), "인지");
        assert_eq!(extract_query("광합성이란 검색해서 기억해"), "광합성");
        // 기억 안에서 찾는 요청·일반 질문은 그대로 남는다(기존 동작 유지).
        assert_eq!(detect_intent("기억 목록 보여줘"), Intent::MemoryList);
        assert_eq!(detect_intent("기억에서 찾아줘"), Intent::Chat);
        assert_eq!(detect_intent("오늘 뭐 하지"), Intent::Chat);
        assert_eq!(detect_intent("너 누구야"), Intent::Chat);
    }

    #[test]
    fn reset_adapter_clears_weights_and_keeps_model() {
        let d = tmpdir("adapter-reset");
        let mut a = Agent::open(&d).unwrap();
        a.load_model("tests/fixtures/tiny.rma300").unwrap();
        a.chat("이제부터 귀요미야").unwrap();
        let path = d.join(crate::adapter::ADAPTER_FILE);
        assert!(path.is_file());
        assert!(a.adapter.as_ref().unwrap().steps > 0);

        let j = Json::parse(&a.dispatch("{\"tool\":\"adapter.reset\"}")).unwrap();
        assert_eq!(j.get("ok").unwrap().as_bool(), Some(true));
        assert_eq!(j.get("removed").unwrap().as_bool(), Some(true));
        assert!(!path.is_file(), "어댑터 파일은 치워진다");
        assert!(d.join("adapter.rmalora.bak").is_file(), "원본은 남긴다");
        assert_eq!(a.adapter.as_ref().unwrap().steps, 0);
        assert_eq!(a.adapter.as_ref().unwrap().max_abs_b(), 0.0);
        assert!(a.model.is_some(), "본체 모델은 그대로다");

        // 모델이 없으면 빈 어댑터 — 다시 불러도 오류 없이 동작한다.
        let d2 = tmpdir("adapter-reset-empty");
        let mut b = Agent::open(&d2).unwrap();
        let j2 = Json::parse(&b.dispatch("{\"tool\":\"adapter.reset\"}")).unwrap();
        assert_eq!(j2.get("removed").unwrap().as_bool(), Some(false));
        assert_eq!(
            b.growth().get("adapter_steps").unwrap().as_i64(),
            Some(0)
        );
        let _ = fs::remove_dir_all(&d);
        let _ = fs::remove_dir_all(&d2);
    }

    #[test]
    fn name_change_is_learned_into_profile_and_adapter() {
        let d = tmpdir("profile-learn");
        let mut a = Agent::open(&d).unwrap();
        a.load_model("tests/fixtures/tiny.rma300").unwrap();

        let r = a.chat("이제부터 귀요미야").unwrap();
        assert!(r.text.contains("내 이름은 귀요미야"), "{}", r.text);
        assert_eq!(a.profile.agent_name, "귀요미");
        // 프로필은 파일에 남아 다시 열어도 유지된다
        let reopened = Agent::open(&d).unwrap();
        assert_eq!(reopened.profile.agent_name, "귀요미");
        // 시스템 프롬프트 맨 앞에 바뀐 이름이 들어간다
        let sys = a.build_system("");
        assert!(
            sys.starts_with("당신의 이름은 \"귀요미\"입니다."),
            "{sys}"
        );
        // 기억 DB 에도 남는다
        assert_eq!(a.store.count_kind("profile"), 1);

        // 어댑터 가중치도 실제로 학습·저장된다
        let g = a.growth();
        assert!(
            g.get("adapter_steps").unwrap().as_i64().unwrap() > 0,
            "adapter_steps"
        );
        assert!(d.join(crate::adapter::ADAPTER_FILE).is_file());
        let steps1 = g.get("adapter_steps").unwrap().as_i64().unwrap();

        // 두 번째 이름 변경은 스텝이 더 쌓인다
        let r2 = a.chat("이제부터 토리야").unwrap();
        assert!(r2.text.contains("토리"), "{}", r2.text);
        let steps2 = a
            .growth()
            .get("adapter_steps")
            .unwrap()
            .as_i64()
            .unwrap();
        assert!(steps2 > steps1, "{steps1} → {steps2}");
        assert!(a.growth_text().contains("어댑터 학습"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn name_question_answers_with_changed_name_without_model() {
        let d = tmpdir("profile-name");
        {
            let mut a = Agent::open(&d).unwrap();
            let r = a.chat("너의 이름은 이제부터 귀요미야").unwrap();
            assert!(r.text.starts_with("알겠어! 이제부터 내 이름은 귀요미야."), "{}", r.text);
        }
        let mut a = Agent::open(&d).unwrap();
        let r = a.chat("너 이름이 뭐니").unwrap();
        assert!(!r.used_model);
        assert!(r.text.contains("귀요미"), "{}", r.text);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn rule_is_stored_and_injected() {
        let d = tmpdir("profile-rule");
        let mut a = Agent::open(&d).unwrap();
        let r = a.chat("이제부터 반말로 해").unwrap();
        assert!(r.text.contains("반말로 해"), "{}", r.text);
        let reopened = Agent::open(&d).unwrap();
        assert!(reopened
            .profile
            .style_rules
            .iter()
            .any(|x| x.contains("반말로 해")));
        assert!(reopened.build_system("").contains("[사용자 규칙]"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn correction_records_feedback_and_trains_adapter() {
        let d = tmpdir("profile-correction");
        let mut a = Agent::open(&d).unwrap();
        a.load_model("tests/fixtures/tiny.rma300").unwrap();
        // 직전 사용자 발화가 있어야 교정 대상이 잡힌다
        a.history.push((true, "강아지 영어로 뭐야?".into()));
        a.history.push((false, "cat".into()));
        let r = a
            .chat("방금 틀렸어, 'dog'라고 답해")
            .unwrap();
        assert!(r.text.contains("dog"), "{}", r.text);
        assert_eq!(a.store.feedback().len(), 1);
        assert!(a.store.feedback()[0].correction == "dog");
        assert!(a
            .growth()
            .get("adapter_steps")
            .unwrap()
            .as_i64()
            .unwrap()
            > 0);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn knowledge_questions_route_to_lookup() {
        assert_eq!(
            detect_intent("미라클이라는 단어의 뜻을 아냐?"),
            Intent::Knowledge {
                query: "미라클".into()
            }
        );
        assert_eq!(
            detect_intent("광합성이 뭐야?"),
            Intent::Knowledge {
                query: "광합성".into()
            }
        );
        assert_eq!(
            detect_intent("세종대왕이 누구야"),
            Intent::Knowledge {
                query: "세종대왕".into()
            }
        );
        assert_eq!(
            detect_intent("커피 알려줘"),
            Intent::Knowledge {
                query: "커피".into()
            }
        );
        // 자기 자신·맥락 없는 질문은 대화로 남는다.
        assert_eq!(detect_intent("너 누구야"), Intent::Chat);
        assert_eq!(detect_intent("이게 뭐야"), Intent::Chat);
        assert_eq!(detect_intent("오늘 뭐 하지"), Intent::Chat);
    }

    #[test]
    fn knowledge_answer_uses_local_memory_first() {
        let d = tmpdir("know");
        let mut a = Agent::open(&d).unwrap();
        a.store
            .add(Entry {
                kind: "naver".into(),
                query: "미라클".into(),
                title: "미라클".into(),
                summary: "기적, 놀라운 일을 뜻한다".into(),
                facts: vec!["기적, 놀라운 일을 뜻한다".into()],
                ..Default::default()
            })
            .unwrap();
        let r = a.chat("미라클이라는 단어의 뜻을 아냐?").unwrap();
        assert_eq!(r.intent, "memory_answer", "{}", r.text);
        assert!(r.text.contains("기적"), "{}", r.text);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn reset_history_clears_only_turns() {
        let d = tmpdir("reset");
        let mut a = Agent::open(&d).unwrap();
        a.store
            .add(Entry {
                kind: "naver".into(),
                query: "업비트".into(),
                title: "업비트".into(),
                ..Default::default()
            })
            .unwrap();
        a.push_history("안녕", "안녕하세요");
        assert_eq!(a.history.len(), 2);
        let out = a.dispatch("{\"tool\":\"reset_history\"}");
        let j = Json::parse(&out).unwrap();
        assert_eq!(j.get("cleared").unwrap().as_i64(), Some(2));
        assert!(a.history.is_empty());
        assert_eq!(a.store.len(), 1, "기억은 남는다");
        // 자연어로도 같은 동작
        a.push_history("안녕", "안녕하세요");
        let r = a.chat("새 대화").unwrap();
        assert_eq!(r.intent, "reset_history");
        assert!(a.history.is_empty());
        let _ = fs::remove_dir_all(&d);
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

    // ---------------------------------------------------- 스스로 성장(1.0.5)

    #[test]
    fn self_grow_intent_branches() {
        // "공부"가 들어간 학습 요청은 성장 현황(Growth)으로 빠지지 않는다.
        assert_eq!(
            detect_intent("웹에서 검색해서 공부해"),
            Intent::SelfGrow {
                query: String::new()
            }
        );
        assert_eq!(
            detect_intent("스스로 공부해 봐"),
            Intent::SelfGrow {
                query: String::new()
            }
        );
        assert_eq!(
            detect_intent("웹에서 검색할 순 없니"),
            Intent::SelfGrow {
                query: String::new()
            }
        );
        // 주제가 있으면 그 주제를 학습한다.
        assert_eq!(
            detect_intent("네이버에서 양자컴퓨터 공부해"),
            Intent::NaverLearn {
                query: "양자컴퓨터".into()
            }
        );
        // 기존 성장 현황 테스트는 그대로 통과한다.
        assert_eq!(detect_intent("성장 현황"), Intent::Growth);
        assert_eq!(detect_intent("얼마나 성장했어"), Intent::Growth);
        assert_eq!(detect_intent("얼마나 컸어?"), Intent::Growth);
    }

    #[test]
    fn self_grow_topic_prefers_pending_then_chain_then_seed() {
        let d = tmpdir("grow-topic");
        let mut a = Agent::open(&d).unwrap();

        // 1) 답하지 못한 질문이 있으면 그것부터.
        assert!(a.store.mark_pending("양자컴퓨터 원리"));
        let (topic, source) = a.next_self_grow_topic();
        assert_eq!(topic, "양자컴퓨터 원리");
        assert_eq!(source, "pending");

        // 2) 기억에서 아직 검색하지 않은 연관 낱말(꼬리물기).
        a.store.clear_pending("양자컴퓨터 원리");
        a.store
            .add(Entry {
                kind: "naver".into(),
                query: "광합성".into(),
                title: "광합성".into(),
                summary: "식물이 빛을 이용해 양분을 만든다".into(),
                facts: vec![
                    "식물이 빛을 이용해 양분을 만든다".into(),
                    "엽록체에서 일어난다".into(),
                ],
                ..Default::default()
            })
            .unwrap();
        let (topic, source) = a.next_self_grow_topic();
        assert_eq!(source, "chain", "{topic} / {source}");
        assert!(!topic.is_empty());
        assert_ne!(topic, "광합성");
        assert!(!a.store.has_searched(&topic));

        // 3) 단서가 없으면 기본 씨앗 주제.
        let d2 = tmpdir("grow-seed");
        let a2 = Agent::open(&d2).unwrap();
        let (seed, source) = a2.next_self_grow_topic();
        assert_eq!(source, "seed");
        assert_eq!(seed, SELF_GROW_SEEDS[0]);

        // 이미 배운 씨앗은 다음 후보에서 빠진다.
        let mut a3 = Agent::open(&d2).unwrap();
        a3.store
            .add_grow_log(GrowLogEntry {
                ts: now_unix(),
                query: SELF_GROW_SEEDS[0].into(),
                status: "learned".into(),
                ..Default::default()
            })
            .unwrap();
        let (next, _) = a3.next_self_grow_topic();
        assert_ne!(next, SELF_GROW_SEEDS[0]);
        assert!(a3.store.has_searched(SELF_GROW_SEEDS[0]));

        let _ = fs::remove_dir_all(&d);
        let _ = fs::remove_dir_all(&d2);
    }

    const GROW_HTML: &str = "<html><head><title>양자컴퓨터 - 위키백과</title></head><body>\
        <p>양자컴퓨터는 큐비트를 사용해 계산하는 컴퓨터다.</p>\
        <p>중첩과 얽힘을 이용해 특정 문제를 빠르게 푼다.</p></body></html>";

    #[test]
    fn self_grow_step_stores_memory_and_updates_lora() {
        let d = tmpdir("grow-step");
        let mut a = Agent::open(&d).unwrap();
        a.load_model("tests/fixtures/tiny.rma300").unwrap();
        let steps0 = a.adapter.as_ref().unwrap().steps;

        let js = a.dispatch(&format!(
            "{{\"tool\":\"self_grow.step\",\"query\":\"양자컴퓨터\",\"url\":\"https://x\",\"html\":{},\"source\":\"seed\"}}",
            crate::json::quote(GROW_HTML)
        ));
        let j = Json::parse(&js).unwrap();
        assert_eq!(j.get("ok").unwrap().as_bool(), Some(true), "{js}");
        assert_eq!(j.get("status").unwrap().as_str(), Some("learned"), "{js}");
        assert_eq!(j.get("new_memories").unwrap().as_i64(), Some(1), "{js}");
        assert_eq!(a.store.len(), 1);

        // LoRA 어댑터가 같은 걸음에서 1~2 스텝 이상 실제로 학습된다.
        let steps1 = a.adapter.as_ref().unwrap().steps;
        assert!(steps1 > steps0, "{steps0} → {steps1}");
        assert!(
            j.get("adapter_step_delta").unwrap().as_i64().unwrap() > 0,
            "{js}"
        );
        let log = a.store.grow_log();
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].status, "learned");
        assert!(log[0].adapter_steps_after > log[0].adapter_steps_before);
        assert!(log[0].loss_after.is_finite());
        assert!(!log[0].title.is_empty());

        // 성장 JSON·로그 JSON 에도 드러난다.
        let g = a.growth();
        assert_eq!(g.get("grow_log_count").unwrap().as_i64(), Some(1));
        assert_eq!(g.get("grow_learned_count").unwrap().as_i64(), Some(1));
        assert_eq!(
            g.get("last_grow_topic").unwrap().as_str(),
            Some("양자컴퓨터")
        );
        let gl = Json::parse(&a.dispatch("{\"tool\":\"grow.log\",\"limit\":5}")).unwrap();
        assert_eq!(gl.get("items").unwrap().as_arr().unwrap().len(), 1);

        // 같은 문서를 또 배우면 중복으로 저장하지 않고 LoRA 도 더 학습하지 않는다.
        let before = a.adapter.as_ref().unwrap().steps;
        let js2 = a.dispatch(&format!(
            "{{\"tool\":\"self_grow.step\",\"query\":\"양자컴퓨터\",\"url\":\"https://x\",\"html\":{},\"source\":\"chain\"}}",
            crate::json::quote(GROW_HTML)
        ));
        let j2 = Json::parse(&js2).unwrap();
        assert_eq!(j2.get("status").unwrap().as_str(), Some("duplicate"), "{js2}");
        assert_eq!(a.store.len(), 1, "중복 기억은 늘지 않는다");
        assert_eq!(a.adapter.as_ref().unwrap().steps, before);
        assert_eq!(a.store.grow_log().len(), 2);

        // 알림 백오프 판단용 상태값도 남는다.
        assert_eq!(a.store.grow_log().last().unwrap().status, "duplicate");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn self_grow_step_rejects_empty_and_blocked_pages() {
        let d = tmpdir("grow-bad");
        let mut a = Agent::open(&d).unwrap();
        // 빈 글은 저장하지 않고 error 로그만 남긴다.
        let out = a.dispatch("{\"tool\":\"self_grow.step\",\"query\":\"빈글\",\"url\":\"https://x\",\"html\":\"\"}");
        let j = Json::parse(&out).unwrap();
        assert_eq!(j.get("ok").unwrap().as_bool(), Some(false), "{out}");
        assert_eq!(a.store.len(), 0);
        assert_eq!(a.store.grow_log().len(), 1);
        assert_eq!(a.store.grow_log()[0].status, "error");
        let _ = fs::remove_dir_all(&d);
    }

    /// 1.0.6 스모크 — 스스로 성장을 3번 연속 돌려 어댑터를 48스텝 이상 쌓은 뒤에도
    /// (1) 뉴스 말머리가 기억에 남지 않고 (2) 적용되는 로짓 변화가 1.2를 넘지 않으며
    /// (3) `B` 가중치가 국소 폭주하지 않는지 확인한다.
    ///
    /// 실제 한국어 출력 확인은 `examples/grow_smoke.rs` 가 진짜 0.5B 모델로 한다
    /// (tiny 픽스처는 어휘 514개 난수 모델이라 문장을 만들지 못한다).
    #[test]
    fn long_growth_training_keeps_adapter_bounded() {
        let d = tmpdir("grow-smoke");
        let mut a = Agent::open(&d).unwrap();
        a.load_model("tests/fixtures/tiny.rma300").unwrap();
        // 말머리([포토]·[속보])가 붙은 뉴스 문서 — v1.0.5 폭주의 씨앗
        let news = |n: usize| {
            format!(
                "<html><head><title>[포토] A2 테스트 뉴스 {n} - 연합뉴스</title></head><body>\
                 <p>[속보] A2 A2 A2 반복하던 기사 본문입니다. 오늘 날씨가 매우 맑습니다.</p>\
                 <p>[단독] 인지 기능을 시험하는 두 번째 문장입니다. 내일은 비가 옵니다.</p>\
                 <p>세 번째 문장은 모델 학습용으로 충분히 긴 한국어 문장입니다.</p></body></html>"
            )
        };
        for i in 0..3 {
            let js = a.dispatch(&format!(
                "{{\"tool\":\"self_grow.step\",\"query\":\"A2 테스트 {}\",\"url\":\"https://x/{}\",\"html\":{},\"source\":\"seed\"}}",
                i,
                i,
                crate::json::quote(&news(i))
            ));
            let j = Json::parse(&js).unwrap();
            assert_eq!(j.get("ok").unwrap().as_bool(), Some(true), "{js}");
            assert_eq!(j.get("status").unwrap().as_str(), Some("learned"), "{js}");
        }
        assert_eq!(a.store.len(), 3);
        for e in a.store.entries() {
            assert!(
                !e.title.contains("[포토]") && !e.title.contains("[속보]"),
                "{}",
                e.title
            );
            assert!(
                e.facts
                    .iter()
                    .all(|f| !f.contains("[포토]") && !f.contains("[속보]")),
                "{:?}",
                e.facts
            );
        }

        // 3 걸음 × 최대 6토큰 = 18스텝. 48스텝까지 더 돌려 v1.0.5 의 16스텝 조건을 넘긴다.
        {
            let model = a.model.as_ref().unwrap();
            let ad = a.adapter.as_mut().unwrap();
            let cfg = LearnConfig {
                epochs: 5,
                max_target_tokens: 6,
                lr: 0.0002,
                weight_decay: 0.01,
                grad_clip: 1.0,
            };
            while ad.steps < 48 {
                ad.learn_pair(model, "A2 테스트", "오늘 날씨가 매우 맑습니다.", &cfg)
                    .unwrap();
            }
        }
        let ad = a.adapter.as_ref().unwrap();
        assert!(ad.steps >= 48, "{}", ad.steps);
        // 안전한 학습률에서는 B 가 커지지 않는다(폰에 폭주로 남을 값이 아니다).
        assert!(ad.max_abs_b() < 0.05, "max|B| = {}", ad.max_abs_b());
        assert!(!ad.looks_poisoned());

        // 어떤 hidden state 에서도 적용되는 로짓 변화는 ±1.2 를 넘지 않는다.
        let model = a.model.as_ref().unwrap();
        let mut s = Session::new(model, model.cfg.max_seq);
        let mut logits = Vec::new();
        for t in model.tok.encode("안녕") {
            s.forward_into(t, &mut logits).unwrap();
        }
        let h = s.last_hidden().to_vec();
        let delta = ad.delta(&h);
        let max_delta = delta.iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(max_delta <= crate::adapter::MAX_DELTA + 1e-5, "{max_delta}");
        assert!(
            delta
                .iter()
                .all(|x| *x < crate::adapter::MAX_DELTA - 1e-4),
            "클램프에 걸릴 만큼 커지지 않았다"
        );
        // 대화 경로가 예외 없이 답한다(모델 문장은 tiny 픽스처라 규칙 답으로 떨어져도 된다).
        assert!(!a.chat("안녕").unwrap().text.trim().is_empty());
        assert!(!a.chat("??").unwrap().text.trim().is_empty());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn self_grow_guide_turns_off_growth_status() {
        let d = tmpdir("grow-guide");
        let mut a = Agent::open(&d).unwrap();
        let r = a.chat("웹에서 검색해서 공부해").unwrap();
        assert_eq!(r.intent, "self_grow", "{}", r.text);
        assert!(r.text.contains("스스로 성장"), "{}", r.text);
        assert!(r.text.contains("다음 주제"), "{}", r.text);
        let _ = fs::remove_dir_all(&d);
    }
}
