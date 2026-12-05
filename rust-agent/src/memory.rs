//! 오프라인 영구 기억 저장소.
//!
//! - 파일 기반 DB: `knowledge.jsonl` (한 줄 = 한 기억), `feedback.jsonl` (교정 기록),
//!   `growth.json` (성장 기준치·타임라인), `grow_log.jsonl` (스스로 성장 학습 로그),
//!   `pending.jsonl` (아직 답하지 못한 주제 = 다음 학습 후보).
//! - 검색: BM25(토큰) + 문자 바이그램 Dice 유사도 혼합 → 네트워크 없이 동작.
//! - 성장 통계: 처음 기준치(initial_*) 대비 현재 기억 수·용량·증가분.
//! - 꼬리물기: 기억에서 아직 검색하지 않은 연관 낱말을 뽑아 다음 학습 주제로 돌려준다.
//!
//! 한국어는 형태소 분석기 없이 음절 바이그램으로 색인해 조사 변화에 강하게 만든다.

use crate::json::Json;
use crate::{now_unix, Result};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct Entry {
    pub id: String,
    pub ts: u64,
    pub kind: String, // naver | device | user | note
    pub query: String,
    pub title: String,
    pub url: String,
    pub summary: String,
    pub facts: Vec<String>,
    pub tags: Vec<String>,
}

impl Entry {
    pub fn text(&self) -> String {
        let mut s = String::new();
        s.push_str(&self.query);
        s.push(' ');
        s.push_str(&self.title);
        s.push(' ');
        s.push_str(&self.summary);
        for f in &self.facts {
            s.push(' ');
            s.push_str(f);
        }
        s.push(' ');
        s.push_str(&self.tags.join(" "));
        s
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("id", Json::Str(self.id.clone()));
        o.set("ts", Json::Num(self.ts as f64));
        o.set("kind", Json::Str(self.kind.clone()));
        o.set("query", Json::Str(self.query.clone()));
        o.set("title", Json::Str(self.title.clone()));
        o.set("url", Json::Str(self.url.clone()));
        o.set("summary", Json::Str(self.summary.clone()));
        o.set(
            "facts",
            Json::Arr(self.facts.iter().map(|f| Json::Str(f.clone())).collect()),
        );
        o.set(
            "tags",
            Json::Arr(self.tags.iter().map(|f| Json::Str(f.clone())).collect()),
        );
        o
    }

    pub fn from_json(j: &Json) -> Option<Entry> {
        let s = |k: &str| j.str_at(k).unwrap_or_default();
        let arr = |k: &str| -> Vec<String> {
            j.get(k)
                .and_then(|v| v.as_arr())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default()
        };
        Some(Entry {
            id: s("id"),
            ts: j.f64_at("ts").unwrap_or(0.0) as u64,
            kind: s("kind"),
            query: s("query"),
            title: s("title"),
            url: s("url"),
            summary: s("summary"),
            facts: arr("facts"),
            tags: arr("tags"),
        })
    }

    /// 사용자에게 보여 줄 한 줄 요약.
    pub fn one_line(&self, max: usize) -> String {
        let mut s = if !self.title.is_empty() {
            self.title.clone()
        } else if !self.summary.is_empty() {
            self.summary.clone()
        } else {
            self.query.clone()
        };
        s = s.split_whitespace().collect::<Vec<_>>().join(" ");
        if s.chars().count() > max {
            let t: String = s.chars().take(max).collect();
            return format!("{t}…");
        }
        s
    }
}

#[derive(Debug, Clone, Default)]
pub struct Feedback {
    pub id: String,
    pub ts: u64,
    pub original: String,
    pub correction: String,
    pub note: String,
}

impl Feedback {
    fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("id", Json::Str(self.id.clone()));
        o.set("ts", Json::Num(self.ts as f64));
        o.set("original", Json::Str(self.original.clone()));
        o.set("correction", Json::Str(self.correction.clone()));
        o.set("note", Json::Str(self.note.clone()));
        o
    }
    fn from_json(j: &Json) -> Option<Feedback> {
        Some(Feedback {
            id: j.str_at("id").unwrap_or_default(),
            ts: j.f64_at("ts").unwrap_or(0.0) as u64,
            original: j.str_at("original").unwrap_or_default(),
            correction: j.str_at("correction").unwrap_or_default(),
            note: j.str_at("note").unwrap_or_default(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct GrowthPoint {
    pub ts: u64,
    pub bytes: u64,
    pub memories: usize,
    pub naver: usize,
    pub corrections: usize,
    pub device: usize,
}

#[derive(Debug, Clone)]
pub struct Growth {
    pub initial_bytes: u64,
    pub initial_memories: usize,
    pub created_at: u64,
    pub history: Vec<GrowthPoint>,
}

impl Default for Growth {
    fn default() -> Self {
        Growth {
            initial_bytes: 0,
            initial_memories: 0,
            created_at: now_unix(),
            history: Vec::new(),
        }
    }
}

impl Growth {
    fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("initial_bytes", Json::Num(self.initial_bytes as f64));
        o.set("initial_memories", Json::Num(self.initial_memories as f64));
        o.set("created_at", Json::Num(self.created_at as f64));
        let hist: Vec<Json> = self
            .history
            .iter()
            .map(|p| {
                let mut h = Json::obj();
                h.set("ts", Json::Num(p.ts as f64));
                h.set("bytes", Json::Num(p.bytes as f64));
                h.set("memories", Json::Num(p.memories as f64));
                h.set("naver", Json::Num(p.naver as f64));
                h.set("corrections", Json::Num(p.corrections as f64));
                h.set("device", Json::Num(p.device as f64));
                h
            })
            .collect();
        o.set("history", Json::Arr(hist));
        o
    }

    fn from_json(j: &Json) -> Growth {
        let history = j
            .get("history")
            .and_then(|v| v.as_arr())
            .map(|a| {
                a.iter()
                    .map(|p| GrowthPoint {
                        ts: p.f64_at("ts").unwrap_or(0.0) as u64,
                        bytes: p.f64_at("bytes").unwrap_or(0.0) as u64,
                        memories: p.f64_at("memories").unwrap_or(0.0) as usize,
                        naver: p.f64_at("naver").unwrap_or(0.0) as usize,
                        corrections: p.f64_at("corrections").unwrap_or(0.0) as usize,
                        device: p.f64_at("device").unwrap_or(0.0) as usize,
                    })
                    .collect()
            })
            .unwrap_or_default();
        Growth {
            initial_bytes: j.f64_at("initial_bytes").unwrap_or(0.0) as u64,
            initial_memories: j.f64_at("initial_memories").unwrap_or(0.0) as usize,
            created_at: j.f64_at("created_at").map(|v| v as u64).unwrap_or_else(now_unix),
            history,
        }
    }
}

/// 스스로 성장 한 걸음의 기록(`grow_log.jsonl`).
///
/// "언제, 무슨 검색어를 찾아, 무엇을 기억했고, LoRA 스텝/loss 가 어떻게 변했는지"를
/// 한 줄로 남겨 성장 탭의 실시간 학습 로그가 시간순으로 보여 준다.
#[derive(Debug, Clone, Default)]
pub struct GrowLogEntry {
    pub ts: u64,
    pub query: String,
    pub title: String,
    pub url: String,
    /// 주제를 고른 이유 — pending(미해결 질문) | chain(꼬리물기) | seed(기본 씨앗) | manual
    pub source: String,
    /// learned | duplicate | error
    pub status: String,
    pub note: String,
    pub new_memories: usize,
    pub facts: usize,
    pub adapter_steps_before: u64,
    pub adapter_steps_after: u64,
    pub loss_before: f32,
    pub loss_after: f32,
}

impl GrowLogEntry {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("ts", Json::Num(self.ts as f64));
        o.set("query", Json::Str(self.query.clone()));
        o.set("title", Json::Str(self.title.clone()));
        o.set("url", Json::Str(self.url.clone()));
        o.set("source", Json::Str(self.source.clone()));
        o.set("status", Json::Str(self.status.clone()));
        o.set("note", Json::Str(self.note.clone()));
        o.set("new_memories", Json::Num(self.new_memories as f64));
        o.set("facts", Json::Num(self.facts as f64));
        o.set(
            "adapter_steps_before",
            Json::Num(self.adapter_steps_before as f64),
        );
        o.set(
            "adapter_steps_after",
            Json::Num(self.adapter_steps_after as f64),
        );
        o.set(
            "adapter_step_delta",
            Json::Num(self.adapter_steps_after.saturating_sub(self.adapter_steps_before) as f64),
        );
        o.set("loss_before", Json::Num(self.loss_before as f64));
        o.set("loss_after", Json::Num(self.loss_after as f64));
        o
    }

    pub fn from_json(j: &Json) -> GrowLogEntry {
        GrowLogEntry {
            ts: j.f64_at("ts").unwrap_or(0.0) as u64,
            query: j.str_at("query").unwrap_or_default(),
            title: j.str_at("title").unwrap_or_default(),
            url: j.str_at("url").unwrap_or_default(),
            source: j.str_at("source").unwrap_or_default(),
            status: j.str_at("status").unwrap_or_default(),
            note: j.str_at("note").unwrap_or_default(),
            new_memories: j.f64_at("new_memories").unwrap_or(0.0) as usize,
            facts: j.f64_at("facts").unwrap_or(0.0) as usize,
            adapter_steps_before: j.f64_at("adapter_steps_before").unwrap_or(0.0) as u64,
            adapter_steps_after: j.f64_at("adapter_steps_after").unwrap_or(0.0) as u64,
            loss_before: j.f64_at("loss_before").unwrap_or(0.0) as f32,
            loss_after: j.f64_at("loss_after").unwrap_or(0.0) as f32,
        }
    }

    /// 한 줄 요약 — 알림·로그용.
    pub fn one_line(&self) -> String {
        let mark = match self.status.as_str() {
            "learned" => "🌱",
            "duplicate" => "↔",
            _ => "⚠",
        };
        let mut s = format!("{mark} {}", self.query);
        if self.new_memories > 0 {
            s.push_str(&format!(" · 기억 +{}", self.new_memories));
        }
        let d = self.adapter_steps_after.saturating_sub(self.adapter_steps_before);
        if d > 0 {
            s.push_str(&format!(" · LoRA +{}스텝", d));
        }
        if !self.note.is_empty() && self.status != "learned" {
            s.push_str(&format!(" ({})", self.note));
        }
        s
    }
}

pub struct MemoryStore {
    pub dir: PathBuf,
    entries: Vec<Entry>,
    feedback: Vec<Feedback>,
    grow_log: Vec<GrowLogEntry>,
    /// 아직 답하지 못한 주제(오래된 것 먼저). 다음 학습 주제 1순위.
    pending: Vec<(u64, String)>,
    df: HashMap<String, usize>,
    avgdl: f32,
    doc_lens: Vec<usize>,
    doc_tokens: Vec<Vec<String>>,
    pub growth: Growth,
    seq: u64,
}

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;

impl MemoryStore {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<MemoryStore> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let mut st = MemoryStore {
            dir: dir.clone(),
            entries: Vec::new(),
            feedback: Vec::new(),
            grow_log: Vec::new(),
            pending: Vec::new(),
            df: HashMap::new(),
            avgdl: 0.0,
            doc_lens: Vec::new(),
            doc_tokens: Vec::new(),
            growth: Growth::default(),
            seq: 0,
        };
        st.reload()?;
        Ok(st)
    }

    pub fn knowledge_path(&self) -> PathBuf {
        self.dir.join("knowledge.jsonl")
    }
    pub fn feedback_path(&self) -> PathBuf {
        self.dir.join("feedback.jsonl")
    }
    pub fn growth_path(&self) -> PathBuf {
        self.dir.join("growth.json")
    }
    pub fn grow_log_path(&self) -> PathBuf {
        self.dir.join("grow_log.jsonl")
    }
    pub fn pending_path(&self) -> PathBuf {
        self.dir.join("pending.jsonl")
    }

    fn reload(&mut self) -> Result<()> {
        self.entries.clear();
        if let Ok(s) = fs::read_to_string(self.knowledge_path()) {
            for line in s.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Ok(j) = Json::parse(line) {
                    if let Some(e) = Entry::from_json(&j) {
                        self.seq = self.seq.max(parse_seq(&e.id));
                        self.entries.push(e);
                    }
                }
            }
        }
        self.feedback.clear();
        if let Ok(s) = fs::read_to_string(self.feedback_path()) {
            for line in s.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Ok(j) = Json::parse(line) {
                    if let Some(f) = Feedback::from_json(&j) {
                        self.feedback.push(f);
                    }
                }
            }
        }
        // 스스로 성장 로그(최근 것만 메모리에 — 파일은 그대로 둔다)
        self.grow_log.clear();
        if let Ok(s) = fs::read_to_string(self.grow_log_path()) {
            for line in s.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Ok(j) = Json::parse(line) {
                    self.grow_log.push(GrowLogEntry::from_json(&j));
                }
            }
        }
        if self.grow_log.len() > 1000 {
            let drop = self.grow_log.len() - 1000;
            self.grow_log.drain(0..drop);
        }
        // 아직 답하지 못한 주제
        self.pending.clear();
        if let Ok(s) = fs::read_to_string(self.pending_path()) {
            for line in s.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Ok(j) = Json::parse(line) {
                    let q = j.str_at("query").unwrap_or_default();
                    if !q.trim().is_empty()
                        && !self.pending.iter().any(|(_, x)| normalize_topic(x) == normalize_topic(&q))
                    {
                        self.pending
                            .push((j.f64_at("ts").unwrap_or(0.0) as u64, q));
                    }
                }
            }
        }
        // 성장 기준치
        match fs::read_to_string(self.growth_path()) {
            Ok(s) => {
                if let Ok(j) = Json::parse(&s) {
                    self.growth = Growth::from_json(&j);
                }
            }
            Err(_) => {
                // 첫 실행: 지금 상태가 "처음 크기"
                let bytes = self.bytes_now();
                self.growth = Growth {
                    initial_bytes: bytes,
                    initial_memories: self.entries.len(),
                    created_at: now_unix(),
                    history: vec![GrowthPoint {
                        ts: now_unix(),
                        bytes,
                        memories: self.entries.len(),
                        naver: self.count_kind("naver"),
                        corrections: self.feedback.len(),
                        device: self.count_kind("device"),
                    }],
                };
                self.save_growth()?;
            }
        }
        self.reindex();
        Ok(())
    }

    fn reindex(&mut self) {
        self.doc_tokens.clear();
        self.doc_lens.clear();
        self.df.clear();
        let mut total = 0usize;
        for e in &self.entries {
            let toks = tokenize(&e.text());
            total += toks.len();
            // df 는 "문서 빈도"다: 한 문서 안 중복 토큰은 한 번만 센다.
            let mut seen: HashMap<&String, ()> = HashMap::new();
            for t in &toks {
                if seen.insert(t, ()).is_none() {
                    *self.df.entry(t.clone()).or_insert(0) += 1;
                }
            }
            self.doc_lens.push(toks.len());
            self.doc_tokens.push(toks);
        }
        self.avgdl = if self.entries.is_empty() {
            0.0
        } else {
            total as f32 / self.entries.len() as f32
        };
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }
    pub fn feedback(&self) -> &[Feedback] {
        &self.feedback
    }

    pub fn count_kind(&self, kind: &str) -> usize {
        self.entries.iter().filter(|e| e.kind == kind).count()
    }

    pub fn bytes_now(&self) -> u64 {
        let mut b = 0u64;
        for p in [self.knowledge_path(), self.feedback_path()] {
            if let Ok(m) = fs::metadata(&p) {
                b += m.len();
            }
        }
        b
    }

    fn next_id(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("{prefix}-{}-{}", now_unix(), self.seq)
    }

    /// 기억 추가 (영구 저장).
    pub fn add(&mut self, e: Entry) -> Result<Entry> {
        let mut e = e;
        if e.id.is_empty() {
            let prefix = if e.kind.is_empty() { "m".to_string() } else { e.kind.clone() };
            e.id = self.next_id(&prefix);
        }
        if e.ts == 0 {
            e.ts = now_unix();
        }
        let line = e.to_json().dumps();
        {
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.knowledge_path())?;
            writeln!(f, "{line}")?;
            f.flush()?;
        }
        self.seq = self.seq.max(parse_seq(&e.id));
        self.entries.push(e.clone());
        self.reindex();
        self.record_growth();
        Ok(e)
    }

    /// 사용자 교정/피드백 기록 = 자기 개선 로그.
    pub fn add_feedback(&mut self, original: &str, correction: &str, note: &str) -> Result<Feedback> {
        let f = Feedback {
            id: format!("f-{}", now_unix()),
            ts: now_unix(),
            original: original.to_string(),
            correction: correction.to_string(),
            note: note.to_string(),
        };
        let line = f.to_json().dumps();
        {
            let mut fh = OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.feedback_path())?;
            writeln!(fh, "{line}")?;
            fh.flush()?;
        }
        self.feedback.push(f.clone());
        self.record_growth();
        Ok(f)
    }

    pub fn forget(&mut self, id: &str) -> Result<bool> {
        let before = self.entries.len();
        self.entries.retain(|e| e.id != id);
        if self.entries.len() == before {
            return Ok(false);
        }
        self.rewrite_knowledge()?;
        self.reindex();
        self.record_growth();
        Ok(true)
    }

    fn rewrite_knowledge(&self) -> Result<()> {
        let tmp = self.dir.join("knowledge.jsonl.tmp");
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp)?;
            for e in &self.entries {
                writeln!(f, "{}", e.to_json().dumps())?;
            }
            f.flush()?;
        }
        fs::rename(&tmp, self.knowledge_path())?;
        Ok(())
    }

    // ------------------------------------------------------------- 검색

    /// BM25 + 바이그램 유사도 혼합 점수 상위 k개.
    pub fn search(&self, query: &str, k: usize) -> Vec<(usize, f32)> {
        if self.entries.is_empty() || query.trim().is_empty() {
            return Vec::new();
        }
        let qt = tokenize(query);
        if qt.is_empty() {
            return Vec::new();
        }
        let n = self.entries.len() as f32;
        let q_bigrams = bigrams(&query.to_lowercase());
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.entries.len());
        for (i, toks) in self.doc_tokens.iter().enumerate() {
            let dl = *self.doc_lens.get(i).unwrap_or(&0) as f32;
            let mut bm25 = 0f32;
            for t in &qt {
                let df = *self.df.get(t).unwrap_or(&0) as f32;
                if df == 0.0 {
                    continue;
                }
                let tf = toks.iter().filter(|x| *x == t).count() as f32;
                if tf == 0.0 {
                    continue;
                }
                let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / self.avgdl.max(1.0));
                bm25 += idf * (tf * (BM25_K1 + 1.0)) / denom;
            }
            let sim = dice(&q_bigrams, &bigrams(&self.entries[i].text().to_lowercase()));
            let score = bm25 + 1.5 * sim;
            if score > 0.0 {
                scored.push((i, score));
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored
    }

    pub fn search_entries(&self, query: &str, k: usize) -> Vec<(Entry, f32)> {
        self.search(query, k)
            .into_iter()
            .map(|(i, s)| (self.entries[i].clone(), s))
            .collect()
    }

    /// 프롬프트에 주입할 기억 컨텍스트 블록. 관련 기억이 없으면 빈 문자열.
    pub fn context_block(&self, query: &str, k: usize) -> String {
        let hits = self.search_entries(query, k);
        let mut s = String::new();
        if !hits.is_empty() && hits[0].1 > 0.6 {
            s.push_str("[기억]\n");
            for (e, _) in hits.iter().filter(|(_, sc)| *sc > 0.6) {
                s.push_str("- ");
                if !e.title.is_empty() {
                    s.push_str(&e.title);
                    s.push_str(": ");
                }
                if !e.summary.is_empty() {
                    s.push_str(&e.summary);
                } else if !e.facts.is_empty() {
                    s.push_str(&e.facts.join(" / "));
                } else {
                    s.push_str(&e.query);
                }
                s.push('\n');
            }
        }
        let lessons = self.lessons();
        if !lessons.is_empty() {
            s.push_str("[교정/학습]\n");
            for l in lessons.iter().take(5) {
                s.push_str("- ");
                s.push_str(l);
                s.push('\n');
            }
        }
        s
    }

    /// 자기 개선: 사용자가 고친 내용을 짧은 규칙 문장으로.
    pub fn lessons(&self) -> Vec<String> {
        self.feedback
            .iter()
            .rev()
            .take(20)
            .map(|f| {
                if f.note.is_empty() {
                    format!("\"{}\" 라고 하면 \"{}\" 로 이해", f.original, f.correction)
                } else {
                    format!("{} ({} → {})", f.note, f.original, f.correction)
                }
            })
            .collect()
    }

    /// 모델 없이도 답할 수 있는 오프라인 기억 답변.
    pub fn answer_from_memory(&self, query: &str) -> Option<String> {
        let hits = self.search_entries(query, 3);
        let Some((best, score)) = hits.first().cloned() else {
            return None;
        };
        if score < 0.6 {
            return None;
        }
        let mut s = String::new();
        if !best.title.is_empty() {
            s.push_str(&best.title);
            s.push('\n');
        }
        if !best.summary.is_empty() {
            s.push_str(&best.summary);
            s.push('\n');
        }
        for f in best.facts.iter().take(4) {
            s.push_str("· ");
            s.push_str(f);
            s.push('\n');
        }
        if !best.url.is_empty() {
            s.push_str(&format!("출처: {}\n", best.url));
        }
        s.push_str("(오프라인 기억에서 찾은 내용이에요)");
        Some(s)
    }

    // ------------------------------------------------------------- 스스로 성장

    /// 학습 로그 전체(오래된 것부터).
    pub fn grow_log(&self) -> &[GrowLogEntry] {
        &self.grow_log
    }

    pub fn grow_log_count(&self) -> usize {
        self.grow_log.len()
    }

    /// 실제로 새로 배운 걸음 수(중복·오류 제외).
    pub fn count_grow_learned(&self) -> usize {
        self.grow_log.iter().filter(|e| e.status == "learned").count()
    }

    /// 학습 로그 한 줄 추가(파일 append).
    pub fn add_grow_log(&mut self, e: GrowLogEntry) -> Result<GrowLogEntry> {
        let mut e = e;
        if e.ts == 0 {
            e.ts = now_unix();
        }
        let line = e.to_json().dumps();
        {
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.grow_log_path())?;
            writeln!(f, "{line}")?;
            f.flush()?;
        }
        self.grow_log.push(e.clone());
        // 메모리에도 로그에도 무한히 쌓지 않는다(최근 2000줄).
        if self.grow_log.len() > 2000 {
            let drop = self.grow_log.len() - 2000;
            self.grow_log.drain(0..drop);
            let _ = self.rewrite_grow_log();
        }
        Ok(e)
    }

    fn rewrite_grow_log(&self) -> Result<()> {
        let tmp = self.dir.join("grow_log.jsonl.tmp");
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp)?;
            for e in &self.grow_log {
                writeln!(f, "{}", e.to_json().dumps())?;
            }
            f.flush()?;
        }
        fs::rename(&tmp, self.grow_log_path())?;
        Ok(())
    }

    /// 최신 로그부터 limit 개.
    pub fn grow_log_recent(&self, limit: usize) -> Vec<GrowLogEntry> {
        self.grow_log.iter().rev().take(limit).cloned().collect()
    }

    /// 이미 학습(또는 중복 확인)한 주제인가.
    pub fn has_searched(&self, topic: &str) -> bool {
        let t = normalize_topic(topic);
        if t.is_empty() {
            return true;
        }
        self.grow_log.iter().any(|e| {
            (e.status == "learned" || e.status == "duplicate") && normalize_topic(&e.query) == t
        })
    }

    /// 같은 주제의 네이버 기억이 이미 있는가(중복 저장 방지).
    pub fn has_naver_entry(&self, query: &str, title: &str) -> bool {
        let q = normalize_topic(query);
        let ti = normalize_topic(title);
        self.entries.iter().any(|e| {
            if e.kind != "naver" {
                return false;
            }
            let eq = normalize_topic(&e.query) == q;
            let et = !ti.is_empty() && normalize_topic(&e.title) == ti;
            eq || et
        })
    }

    /// 답하지 못한 주제를 다음 학습 후보에 넣는다. 이미 있으면 false.
    pub fn mark_pending(&mut self, query: &str) -> bool {
        let q = query.trim();
        if q.is_empty() {
            return false;
        }
        if self.pending.iter().any(|(_, x)| normalize_topic(x) == normalize_topic(q)) {
            return false;
        }
        if self.has_searched(q) {
            return false;
        }
        let ts = now_unix();
        let line = format!(
            "{{\"ts\":{ts},\"query\":{}}}",
            crate::json::quote(q)
        );
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.pending_path())
        {
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
        }
        self.pending.push((ts, q.to_string()));
        true
    }

    pub fn pending_topics(&self) -> Vec<String> {
        self.pending.iter().map(|(_, q)| q.clone()).collect()
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// 학습을 마쳤거나 더 이상 필요 없는 대기 주제를 뺸다.
    pub fn clear_pending(&mut self, query: &str) -> bool {
        let t = normalize_topic(query);
        let before = self.pending.len();
        self.pending.retain(|(_, x)| normalize_topic(x) != t);
        if self.pending.len() == before {
            return false;
        }
        let tmp = self.dir.join("pending.jsonl.tmp");
        let mut buf = String::new();
        for (ts, q) in &self.pending {
            buf.push_str(&format!(
                "{{\"ts\":{ts},\"query\":{}}}\n",
                crate::json::quote(q)
            ));
        }
        if fs::write(&tmp, buf).is_ok() {
            let _ = fs::rename(&tmp, self.pending_path());
        }
        true
    }

    /// 기억 텍스트에서 아직 검색하지 않은 연관 낱말을 뽑는다(꼬리물기).
    ///
    /// 형태소 분석기 없이 공백 단위 낱말과 조사만 다듬는다. 최근 기억에서 여러 번
    /// 나온 낱말을 우선하고, 이미 검색한 주제·기억의 제목은 뺀다.
    pub fn unseen_keywords(&self, limit: usize) -> Vec<String> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut first_seen: HashMap<String, usize> = HashMap::new();
        let mut known: Vec<String> = Vec::new();
        for e in &self.entries {
            known.push(normalize_topic(&e.query));
            known.push(normalize_topic(&e.title));
        }
        for e in &self.grow_log {
            known.push(normalize_topic(&e.query));
        }
        for (idx, e) in self.entries.iter().rev().enumerate() {
            if idx >= 80 {
                break;
            }
            let mut parts: Vec<String> = Vec::new();
            // 제목은 이미 그 주제 자신이라 후보에서 뺄다(주제와 연관된 본문 낱말만).
            parts.push(e.query.clone());
            for f in &e.facts {
                parts.push(f.clone());
            }
            for p in parts {
                for raw in p.split_whitespace() {
                    let w = clean_word(raw);
                    if w.is_empty() {
                        continue;
                    }
                    let n = normalize_topic(&w);
                    if n.is_empty() || known.iter().any(|k| k == &n) {
                        continue;
                    }
                    if self.has_searched(&w) {
                        continue;
                    }
                    *counts.entry(w.clone()).or_insert(0) += 1;
                    first_seen.entry(w).or_insert(idx);
                }
            }
        }
        let mut items: Vec<(String, usize, usize)> = counts
            .into_iter()
            .map(|(w, c)| {
                let f = *first_seen.get(&w).unwrap_or(&usize::MAX);
                (w, c, f)
            })
            .collect();
        // 여러 번 나온 낱말 → 긴 낱말(주제어일 가능성) → 최근 기억에 나온 낱말 순.
        items.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(b.0.chars().count().cmp(&a.0.chars().count()))
                .then(a.2.cmp(&b.2))
                .then(a.0.cmp(&b.0))
        });
        items.into_iter().take(limit).map(|(w, _, _)| w).collect()
    }

    pub fn grow_log_json(&self, limit: usize) -> Json {
        let mut o = Json::obj();
        o.set("ok", Json::Bool(true));
        o.set("count", Json::Num(self.grow_log.len() as f64));
        o.set("pending", Json::Num(self.pending.len() as f64));
        let items: Vec<Json> = self
            .grow_log
            .iter()
            .rev()
            .take(limit.max(1))
            .map(|e| e.to_json())
            .collect();
        o.set("items", Json::Arr(items));
        if let Some(last) = self.grow_log.last() {
            o.set("last_query", Json::Str(last.query.clone()));
            o.set("last_ts", Json::Num(last.ts as f64));
            o.set("last_status", Json::Str(last.status.clone()));
        }
        let mut pend: Vec<Json> = Vec::new();
        for q in self.pending.iter().take(10) {
            pend.push(Json::Str(q.1.clone()));
        }
        o.set("pending_topics", Json::Arr(pend));
        o
    }

    // ------------------------------------------------------------- 성장

    pub fn record_growth(&mut self) {
        let p = GrowthPoint {
            ts: now_unix(),
            bytes: self.bytes_now(),
            memories: self.entries.len(),
            naver: self.count_kind("naver"),
            corrections: self.feedback.len(),
            device: self.count_kind("device"),
        };
        // 60초 안의 같은 크기 변화는 하나로 합친다(과도한 타임라인 방지)
        if let Some(last) = self.growth.history.last_mut() {
            if last.memories == p.memories
                && last.corrections == p.corrections
                && last.device == p.device
                && p.ts.saturating_sub(last.ts) < 60
            {
                last.bytes = p.bytes;
                last.ts = p.ts;
                let _ = self.save_growth();
                return;
            }
        }
        self.growth.history.push(p);
        if self.growth.history.len() > 500 {
            let drop = self.growth.history.len() - 500;
            self.growth.history.drain(0..drop);
        }
        let _ = self.save_growth();
    }

    fn save_growth(&self) -> Result<()> {
        let s = self.growth.to_json().dumps();
        let tmp = self.dir.join("growth.json.tmp");
        fs::write(&tmp, s)?;
        fs::rename(&tmp, self.growth_path())?;
        Ok(())
    }

    pub fn growth_json(&self) -> Json {
        let bytes = self.bytes_now();
        let memories = self.entries.len();
        let naver = self.count_kind("naver");
        let device = self.count_kind("device");
        let corrections = self.feedback.len();
        let mut o = Json::obj();
        o.set("initial_bytes", Json::Num(self.growth.initial_bytes as f64));
        o.set(
            "initial_memories",
            Json::Num(self.growth.initial_memories as f64),
        );
        o.set("current_bytes", Json::Num(bytes as f64));
        o.set("current_memories", Json::Num(memories as f64));
        // 요청 스키마 별칭(같은 값)
        o.set("total_memories", Json::Num(memories as f64));
        o.set(
            "bytes_delta",
            Json::Num(bytes as f64 - self.growth.initial_bytes as f64),
        );
        o.set(
            "memories_delta",
            Json::Num(memories as f64 - self.growth.initial_memories as f64),
        );
        o.set("naver_learned_count", Json::Num(naver as f64));
        o.set("device_facts_count", Json::Num(device as f64));
        o.set("self_corrections", Json::Num(corrections as f64));
        o.set("kb_now", Json::Num(bytes as f64 / 1024.0));
        o.set("created_at", Json::Num(self.growth.created_at as f64));
        let hist: Vec<Json> = self
            .growth
            .history
            .iter()
            .map(|p| {
                let mut h = Json::obj();
                h.set("ts", Json::Num(p.ts as f64));
                h.set("bytes", Json::Num(p.bytes as f64));
                h.set("memories", Json::Num(p.memories as f64));
                h.set("naver", Json::Num(p.naver as f64));
                h.set("corrections", Json::Num(p.corrections as f64));
                h.set("device", Json::Num(p.device as f64));
                h
            })
            .collect();
        o.set("growth_history", Json::Arr(hist.clone()));
        o.set("history", Json::Arr(hist));
        o
    }
}

fn parse_seq(id: &str) -> u64 {
    id.rsplit('-').next().and_then(|s| s.parse().ok()).unwrap_or(0)
}

// ------------------------------------------------------------- 토큰화/유사도

/// 주제 비교용 정규화 — 소문자, 공백 하나, 앞뒤 구두점 제거.
pub fn normalize_topic(s: &str) -> String {
    let mut out = String::new();
    let mut space = false;
    for c in s.trim().chars() {
        if c.is_whitespace() {
            space = true;
            continue;
        }
        if space && !out.is_empty() {
            out.push(' ');
        }
        space = false;
        out.push(c.to_ascii_lowercase());
    }
    out.trim_matches(|c: char| {
        c.is_whitespace() || "?.!,~'\"»】)]}".contains(c)
    })
    .to_string()
}

/// 기억 문장에서 다음 학습 후보가 될 낱말만 남긴다(조사·군더더기·숫자 제거).
fn clean_word(raw: &str) -> String {
    const DROP: &[&str] = &[
        "있습니다", "합니다", "입니다", "합니다", "입니다", "대한", "대해", "대해서", "에서",
        "으로", "그리고", "또는", "때문", "경우", "위한", "하는", "되는", "있다", "없다",
        "한다", "된다", "같은", "다른", "여러", "모든", "일부", "가장", "매우", "정도",
        "이후", "이전", "당시", "지금", "우리", "관련", "내용", "정보", "문서", "페이지",
        "검색", "네이버", "결과", "오늘", "내일", "이런", "저런", "어떤", "따라", "많이",
        "이번", "지난", "해당", "통해", "라고", "라는", "이라", "보다", "부터", "까지",
        "모두", "백과", "백과사전", "사전", "위키", "위키백과", "뉴스", "기사", "블로그",
        "카페", "지식", "정의", "의미", "사용", "이용", "다음", "여기", "거기", "저기",
        "무엇", "그것", "이것", "저것", "하나", "사람", "때문에", "그러나", "하지만",
        "또한", "따라서", "네이버", "검색결과", "출처", "면적", "인구",
    ];
    let mut w: String = raw
        .trim_matches(|c: char| c.is_whitespace() || "\"'“”‘’()[]{}<>「」『』,;:·…?!.~-—/\\".contains(c))
        .to_string();
    // 끝에 붙은 조사·서술어만 한 번 뗀다("광합성은" → "광합성").
    for p in ["에서는", "이라는", "라고는", "에서", "에게", "으로", "라도", "은", "는", "이", "가", "을", "를", "의", "에", "도", "만", "와", "과"] {
        if let Some(stem) = w.strip_suffix(p) {
            if stem.chars().count() >= 2 {
                w = stem.to_string();
                break;
            }
        }
    }
    let n = w.chars().count();
    if n < 2 || n > 16 {
        return String::new();
    }
    if DROP.contains(&w.as_str()) {
        return String::new();
    }
    // 한글·영문이 하나도 없으면(숫자·기호만) 버린다.
    if !w.chars().any(|c| c.is_alphabetic()) {
        return String::new();
    }
    // 문장 부호가 섞인 낱말은 문장 조각이므로 버린다.
    if w.chars().any(|c| "?!,;:()[]{}<>\"'“”‘’".contains(c)) {
        return String::new();
    }
    // "만든다"·"일어난다"처럼 서술어로 끝나는 낱말은 주제가 되기 어렵다(두 글자 명사는 보호).
    if w.chars().count() >= 3
        && (w.ends_with("다")
            || w.ends_with("요")
            || w.ends_with("며")
            || w.ends_with("고")
            || w.ends_with("서")
            || w.ends_with("로")
            || w.ends_with("게")
            || w.ends_with("해")
            || w.ends_with("하"))
    {
        return String::new();
    }
    // 숫자가 섞인 낱말("0과")은 주제가 아니다.
    if w.chars().any(|c| c.is_ascii_digit()) {
        return String::new();
    }
    w
}

/// 검색용 토큰: 소문자, 단어 + 한글 음절 바이그램.
pub fn tokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if cur.is_empty() {
            return;
        }
        let w = cur.to_lowercase();
        out.push(w.clone());
        let chars: Vec<char> = w.chars().collect();
        if chars.len() > 1 {
            for i in 0..chars.len() - 1 {
                out.push(chars[i..i + 2].iter().collect());
            }
        }
        cur.clear();
    };
    for c in s.chars() {
        if c.is_alphanumeric() {
            cur.push(c);
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out.retain(|t| !t.is_empty());
    out
}

/// 문자 바이그램 집합(공백 제거).
pub fn bigrams(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().filter(|c| !c.is_whitespace()).collect();
    let mut out = Vec::new();
    if chars.len() == 1 {
        out.push(chars[0].to_string());
        return out;
    }
    for i in 0..chars.len().saturating_sub(1) {
        out.push(chars[i..i + 2].iter().collect());
    }
    out
}

/// Dice 계수 (0..1)
pub fn dice(a: &[String], b: &[String]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut set: HashMap<&str, i32> = HashMap::new();
    for x in a {
        *set.entry(x.as_str()).or_insert(0) += 1;
    }
    let mut inter = 0i32;
    for y in b {
        if let Some(c) = set.get_mut(y.as_str()) {
            if *c > 0 {
                *c -= 1;
                inter += 1;
            }
        }
    }
    (2 * inter) as f32 / (a.len() + b.len()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rma300-test-{tag}-{}-{:?}",
            now_unix(),
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn entry(kind: &str, q: &str, title: &str, facts: &[&str]) -> Entry {
        Entry {
            kind: kind.into(),
            query: q.into(),
            title: title.into(),
            summary: facts.first().copied().unwrap_or("").into(),
            facts: facts.iter().map(|s| s.to_string()).collect(),
            url: "https://example.com".into(),
            ..Default::default()
        }
    }

    #[test]
    fn add_persist_and_reload() {
        let d = tmpdir("persist");
        {
            let mut st = MemoryStore::open(&d).unwrap();
            st.add(entry("naver", "서울 날씨", "서울 날씨", &["맑음", "최고 20도"]))
                .unwrap();
            assert_eq!(st.len(), 1);
        }
        let st2 = MemoryStore::open(&d).unwrap();
        assert_eq!(st2.len(), 1);
        assert_eq!(st2.entries()[0].title, "서울 날씨");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn bm25_and_bigram_retrieval_is_relevant() {
        let d = tmpdir("search");
        let mut st = MemoryStore::open(&d).unwrap();
        st.add(entry(
            "naver",
            "업비트 자동매매",
            "업비트 API 사용법",
            &["업비트는 초당 요청 제한이 있다"],
        ))
        .unwrap();
        st.add(entry(
            "naver",
            "고양이 사료",
            "고양이 사료 추천",
            &["단백질 함량이 높은 제품"],
        ))
        .unwrap();
        let hits = st.search_entries("업비트 요청 제한", 3);
        assert!(!hits.is_empty());
        assert!(hits[0].0.title.contains("업비트"), "{:?}", hits[0].0.title);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn forget_removes_from_store_and_disk() {
        let d = tmpdir("forget");
        let mut st = MemoryStore::open(&d).unwrap();
        let e = st
            .add(entry("naver", "a", "a", &["x"]))
            .unwrap();
        assert!(st.forget(&e.id).unwrap());
        assert_eq!(st.len(), 0);
        let mut st2 = MemoryStore::open(&d).unwrap();
        assert_eq!(st2.len(), 0);
        assert!(!st2.forget("none").unwrap());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn feedback_lessons_and_count() {
        let d = tmpdir("fb");
        let mut st = MemoryStore::open(&d).unwrap();
        st.add_feedback("보고서", "리포트", "").unwrap();
        assert_eq!(st.feedback().len(), 1);
        let l = st.lessons();
        assert!(l[0].contains("리포트"));
        let g = st.growth_json();
        assert_eq!(g.get("self_corrections").unwrap().as_i64(), Some(1));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn growth_baseline_and_deltas() {
        let d = tmpdir("growth");
        let (i0, m0, b0) = {
            let st = MemoryStore::open(&d).unwrap();
            let g = st.growth_json();
            (
                g.get("initial_memories").unwrap().as_i64().unwrap(),
                g.get("current_memories").unwrap().as_i64().unwrap(),
                g.get("current_bytes").unwrap().as_i64().unwrap(),
            )
        };
        assert_eq!(i0, 0);
        assert_eq!(m0, 0);
        assert_eq!(b0, 0);
        {
            let mut st = MemoryStore::open(&d).unwrap();
            for i in 0..3 {
                st.add(entry("naver", &format!("q{i}"), "t", &["fact"]))
                    .unwrap();
            }
            st.add(entry("device", "device", "폰 정보", &["Pixel"])).unwrap();
            st.add_feedback("a", "b", "").unwrap();
        }
        let st = MemoryStore::open(&d).unwrap();
        let g = st.growth_json();
        assert_eq!(g.get("initial_memories").unwrap().as_i64(), Some(0));
        assert_eq!(g.get("current_memories").unwrap().as_i64(), Some(4));
        assert_eq!(g.get("memories_delta").unwrap().as_i64(), Some(4));
        assert_eq!(g.get("naver_learned_count").unwrap().as_i64(), Some(3));
        assert_eq!(g.get("device_facts_count").unwrap().as_i64(), Some(1));
        assert_eq!(g.get("self_corrections").unwrap().as_i64(), Some(1));
        assert!(g.get("current_bytes").unwrap().as_i64().unwrap() > 0);
        assert!(g.get("history").unwrap().as_arr().unwrap().len() >= 2);
        // 요청 스키마 이름도 함께 제공된다
        assert_eq!(g.get("total_memories").unwrap().as_i64(), Some(4));
        assert!(g.get("growth_history").unwrap().as_arr().unwrap().len() >= 2);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn answer_from_memory_works_offline() {
        let d = tmpdir("answer");
        let mut st = MemoryStore::open(&d).unwrap();
        st.add(entry(
            "naver",
            "부산 날씨",
            "부산 날씨",
            &["흐리고 비", "최고 23도"],
        ))
        .unwrap();
        let a = st.answer_from_memory("부산 날씨 알려줘").unwrap();
        assert!(a.contains("부산"));
        assert!(st.answer_from_memory("전혀 상관없는 양자컴퓨터").is_none());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn tokenizer_bigrams_help_korean() {
        let t = tokenize("서울의 날씨");
        assert!(t.contains(&"서울".to_string()));
        assert!(t.contains(&"서울의".to_string()));
        let d = dice(&bigrams("날씨"), &bigrams("오늘 날씨 어때"));
        assert!(d > 0.0);
    }
}
