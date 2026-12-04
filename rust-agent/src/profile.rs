//! 에이전트 프로필(이름·호칭·사용자 규칙) 자동 학습과 영구 저장.
//!
//! 대화 문장에서 다음 가르침을 찾아 `profile.json` 에 남긴다.
//!
//! - `"너의 이름은 이제부터 ○○야"`, `"네 이름은 ○○"`, `"이름을 ○○로 변경해"` → `agent_name`
//! - `"나를 ○○라고 불러"` → `user_callname`, `"내 이름은 ○○"` → `user_name`
//! - `"이제부터 ~해"`, `"다음부턴 ~"`, `"~라고 기억해"` → 사용자 규칙/기억
//!
//! 저장한 값은 추론 프롬프트 **맨 앞**에 들어가, 이름을 바꾼 뒤에는
//! `"너 이름이 뭐니"` 같은 질문에도 바뀐 이름으로 답하게 한다.
//! 파일은 기억 저장소와 같은 디렉터리(`profile.json`)에 있고, 외부 크레이트 없이
//! [`crate::json`] 으로만 읽고 쓴다.

use crate::json::Json;
use crate::{now_unix, Result};
use std::fs;
use std::path::{Path, PathBuf};

pub const PROFILE_FILE: &str = "profile.json";
pub const DEFAULT_AGENT_NAME: &str = "마이 에이전트 300";

#[derive(Debug, Clone)]
pub struct AgentProfile {
    /// 에이전트가 스스로를 부르는 이름. 기본값은 앱 이름.
    pub agent_name: String,
    /// 사용자를 부를 때 쓰는 호칭(예: "길동님"). 비어 있으면 호칭 없이.
    pub user_callname: String,
    /// 사용자의 이름(들었을 때만).
    pub user_name: String,
    /// "이제부터 ~해" 같은 사용자 규칙(최신 순).
    pub style_rules: Vec<String>,
    /// "~라고 기억해" 로 남긴 사실(최신 순).
    pub notes: Vec<String>,
    pub updated_at: u64,
}

impl Default for AgentProfile {
    fn default() -> Self {
        AgentProfile {
            agent_name: DEFAULT_AGENT_NAME.to_string(),
            user_callname: String::new(),
            user_name: String::new(),
            style_rules: Vec::new(),
            notes: Vec::new(),
            updated_at: 0,
        }
    }
}

impl AgentProfile {
    pub fn path(dir: &Path) -> PathBuf {
        dir.join(PROFILE_FILE)
    }

    /// 저장 파일을 읽는다. 없거나 깨졌으면 기본 프로필(오류 아님).
    pub fn load(dir: &Path) -> AgentProfile {
        let Ok(s) = fs::read_to_string(Self::path(dir)) else {
            return AgentProfile::default();
        };
        let Ok(j) = Json::parse(&s) else {
            return AgentProfile::default();
        };
        let mut p = AgentProfile {
            agent_name: j.str_at("agent_name").unwrap_or_default(),
            user_callname: j.str_at("user_callname").unwrap_or_default(),
            user_name: j.str_at("user_name").unwrap_or_default(),
            style_rules: str_list(&j, "style_rules"),
            notes: str_list(&j, "notes"),
            updated_at: j.f64_at("updated_at").unwrap_or(0.0) as u64,
        };
        if p.agent_name.trim().is_empty() {
            p.agent_name = DEFAULT_AGENT_NAME.to_string();
        }
        p
    }

    /// 원자적 저장(tmp → rename).
    pub fn save(&mut self, dir: &Path) -> Result<()> {
        self.updated_at = now_unix();
        let tmp = dir.join("profile.json.tmp");
        fs::write(&tmp, self.to_json().dumps())?;
        fs::rename(&tmp, Self::path(dir))?;
        Ok(())
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("agent_name", Json::Str(self.agent_name.clone()));
        o.set("user_callname", Json::Str(self.user_callname.clone()));
        o.set("user_name", Json::Str(self.user_name.clone()));
        o.set(
            "style_rules",
            Json::Arr(self.style_rules.iter().map(|s| Json::Str(s.clone())).collect()),
        );
        o.set(
            "notes",
            Json::Arr(self.notes.iter().map(|s| Json::Str(s.clone())).collect()),
        );
        o.set("updated_at", Json::Num(self.updated_at as f64));
        o
    }

    /// 이름을 바꾸고, 같은 이름이 규칙/기억에 중복으로 남지 않게 정리한다.
    pub fn set_agent_name(&mut self, name: &str) {
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        self.agent_name = name.to_string();
    }

    pub fn add_rule(&mut self, rule: &str) {
        let rule = rule.trim();
        if rule.is_empty() {
            return;
        }
        self.style_rules.retain(|r| r != rule);
        self.style_rules.insert(0, rule.to_string());
        if self.style_rules.len() > 30 {
            self.style_rules.truncate(30);
        }
    }

    pub fn add_note(&mut self, note: &str) {
        let note = note.trim();
        if note.is_empty() {
            return;
        }
        self.notes.retain(|n| n != note);
        self.notes.insert(0, note.to_string());
        if self.notes.len() > 50 {
            self.notes.truncate(50);
        }
    }

    /// 추론 시스템 프롬프트 맨 앞에 붙는 블록. 항상 이름 한 줄은 들어간다.
    pub fn system_block(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "당신의 이름은 \"{}\"입니다. 이름을 물으면 반드시 이 이름으로 답합니다.\n",
            self.agent_name
        ));
        if !self.user_callname.is_empty() {
            s.push_str(&format!(
                "사용자를 부를 때는 \"{}\"이라고 부릅니다.\n",
                self.user_callname
            ));
        }
        if !self.user_name.is_empty() && self.user_callname != self.user_name {
            s.push_str(&format!("사용자의 이름은 \"{}\"입니다.\n", self.user_name));
        }
        if !self.style_rules.is_empty() {
            s.push_str("[사용자 규칙]\n");
            for r in self.style_rules.iter().take(10) {
                s.push_str("- ");
                s.push_str(r);
                s.push('\n');
            }
        }
        if !self.notes.is_empty() {
            s.push_str("[사용자가 기억해 달라고 한 것]\n");
            for n in self.notes.iter().take(10) {
                s.push_str("- ");
                s.push_str(n);
                s.push('\n');
            }
        }
        s
    }

    /// 프롬프트에 넣을 한 줄짜리 요약(성장/설정 화면용).
    pub fn one_line(&self) -> String {
        let mut s = format!("이름: {}", self.agent_name);
        if !self.user_callname.is_empty() {
            s.push_str(&format!(" · 호칭: {}", self.user_callname));
        }
        if !self.style_rules.is_empty() {
            s.push_str(&format!(" · 규칙 {}개", self.style_rules.len()));
        }
        if !self.notes.is_empty() {
            s.push_str(&format!(" · 기억 {}개", self.notes.len()));
        }
        s
    }
}

fn str_list(j: &Json, key: &str) -> Vec<String> {
    j.get(key)
        .and_then(|v| v.as_arr())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default()
}

// ------------------------------------------------------------- 문장 해석

/// 대화 한 줄에서 찾아낸 가르침.
#[derive(Debug, Clone, PartialEq)]
pub enum ProfileEvent {
    /// 에이전트 이름 변경.
    Name(String),
    /// 사용자 호칭 지정("나를 ○○라고 불러").
    CallName(String),
    /// 사용자 이름("내 이름은 ○○").
    UserName(String),
    /// 사용자 규칙("이제부터 ~해").
    Rule(String),
    /// 기억해 달라는 사실("~라고 기억해").
    Note(String),
    /// 교정("방금 틀렸어, ~라고 답해").
    Correction { target: String },
}

/// 대화 문장에서 프로필 갱신 이벤트를 찾는다. 없으면 `None`.
pub fn detect(text: &str) -> Option<ProfileEvent> {
    let t = text.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(c) = parse_correction(t) {
        return Some(c);
    }
    let about_user = ["내 이름", "제 이름", "나를", "저를", "내가"]
        .iter()
        .any(|k| t.contains(k));
    if about_user {
        if let Some(n) = parse_user_name(t) {
            return Some(ProfileEvent::UserName(n));
        }
        if let Some(n) = parse_callname(t) {
            return Some(ProfileEvent::CallName(n));
        }
    }
    if let Some(n) = parse_name_change(t) {
        return Some(ProfileEvent::Name(n));
    }
    if let Some(r) = parse_rule(t) {
        return Some(ProfileEvent::Rule(r));
    }
    if let Some(n) = parse_note(t) {
        return Some(ProfileEvent::Note(n));
    }
    None
}

const NAME_MARKERS: &[&str] = &[
    "너의 이름은",
    "너의 이름",
    "네 이름은",
    "네 이름",
    "너 이름은",
    "너 이름",
    "이름을",
    "이름은",
];

// 긴 것부터, 그리고 "으로 …" 를 "로 …" 보다 먼저 두어야 "봇으로 변경해" 가
// "봇으" 로 잘리지 않는다.
const NAME_ENDINGS: &[&str] = &[
    "으로 변경해 주세요",
    "으로 변경해주세요",
    "으로 변경해줘",
    "으로 변경해",
    "로 변경해 주세요",
    "로 변경해주세요",
    "로 변경해줘",
    "로 변경해",
    "으로 바꿔 주세요",
    "으로 바꿔줘",
    "으로 바꿔",
    "로 바꿔 주세요",
    "로 바꿔줘",
    "로 바꿔",
    "이라고 불러 줘",
    "이라고 불러줘",
    "이라고 불러",
    "이라고 기억해",
    "이라고 해줘",
    "이라고 해",
    "이라고 정해",
    "라고 불러 줘",
    "라고 불러줘",
    "라고 불러",
    "라고 해줘",
    "라고 기억해",
    "라고 정해",
    "로 불러줘",
    "로 불러",
    "으로 하자",
    "로 하자",
    "로 할래",
    "이다",
    "이지",
    "야",
];

fn trim_fillers(mut s: &str) -> &str {
    const LEAD: &[&str] = &["이제부터", "지금부터", "앞으로", "당분간"];
    loop {
        let before = s;
        s = s.trim();
        for p in LEAD {
            if let Some(r) = s.strip_prefix(p) {
                s = r.trim_start();
            }
        }
        if s == before {
            break;
        }
    }
    s
}

fn trim_endings(mut s: &str) -> &str {
    loop {
        let before = s;
        s = s.trim_end().trim_end_matches([',', '.', '!', '?', '~']).trim_end();
        for e in NAME_ENDINGS {
            if let Some(r) = s.strip_suffix(e) {
                s = r.trim_end();
                break;
            }
        }
        if s == before {
            break;
        }
    }
    s.trim_matches(|c: char| c == '"' || c == '\'' || c == '`')
}

/// 이름 후보로 말이 되는지. 질문·지시문 조각을 걸러 낸다.
fn valid_name(c: &str) -> bool {
    let c = c.trim();
    if c.is_empty() || c.chars().count() > 20 {
        return false;
    }
    const BAD: &[&str] = &[
        "뭐", "누구", "무엇", "어떻", "어때", "왜 ", "언제", "어디", "변경", "바꿔", "불러",
        "라고", "해줘", "해 줘", "기억해", "학습", "알려", "말해", "니?", "까?",
    ];
    if BAD.iter().any(|b| c.contains(b)) {
        return false;
    }
    if c.ends_with('?') || c.ends_with('까') || c.ends_with("해") || c.ends_with("해요") {
        return false;
    }
    c.chars().any(|ch| ch.is_alphanumeric())
}

/// `"너의 이름은 이제부터 ○○야"` / `"이제부터 ○○야"` → `"○○"`
pub fn parse_name_change(text: &str) -> Option<String> {
    let t = text.trim();
    let low_hint = t.split_whitespace().count();
    // 너무 긴 문장은 이름 변경 지시로 보지 않는다(대화 중 우연한 "이름" 언급 방지)
    if low_hint > 14 {
        return None;
    }
    let mut rest: Option<&str> = None;
    for m in NAME_MARKERS {
        if let Some(i) = t.find(m) {
            rest = Some(&t[i + m.len()..]);
            break;
        }
    }
    let cand = match rest {
        Some(r) => trim_endings(trim_fillers(r)).to_string(),
        None => {
            // 표지 없이 "이제부터 ○○야" / "이제부터 ○○라고 불러"
            let r = trim_fillers(t);
            if r != t {
                let looks_name = r.ends_with('야') && !r.contains('해');
                let looks_call = r.contains("라고 불러") || r.contains("로 불러");
                if !(looks_name || looks_call) {
                    return None;
                }
                trim_endings(r).to_string()
            } else {
                return None;
            }
        }
    };
    if valid_name(&cand) {
        Some(cand)
    } else {
        None
    }
}

fn parse_user_name(t: &str) -> Option<String> {
    for m in ["내 이름은", "제 이름은", "내 이름", "제 이름"] {
        if let Some(i) = t.find(m) {
            let rest = trim_fillers(&t[i + m.len()..]);
            let cand = trim_endings(rest);
            if valid_name(cand) {
                return Some(cand.to_string());
            }
        }
    }
    None
}

fn parse_callname(t: &str) -> Option<String> {
    for m in ["나를", "저를"] {
        if let Some(i) = t.find(m) {
            let rest = &t[i + m.len()..];
            for end in [
                "이라고 불러 줘",
                "이라고 불러줘",
                "이라고 불러",
                "이라고 해",
                "라고 불러 줘",
                "라고 불러줘",
                "라고 불러",
                "로 불러줘",
                "로 불러",
                "라고 해",
            ] {
                if let Some(j) = rest.find(end) {
                let cand = trim_endings(&rest[..j]).trim();
                    if valid_name(cand) {
                        return Some(cand.to_string());
                    }
                }
            }
        }
    }
    None
}

fn parse_rule(t: &str) -> Option<String> {
    const PREFIXES: &[&str] = &["이제부터", "지금부터", "앞으로", "다음부턴", "다음부터는", "다음부터"];
    for p in PREFIXES {
        let hit = t.strip_prefix(p).map(|r| r.trim()).or_else(|| {
            t.find(p).and_then(|i| {
                // 문장 중간의 "이제부터"도 규칙으로 본다(예: "알겠어, 이제부터 반말로 해")
                let after = t[i + p.len()..].trim();
                if i > 0 && !after.is_empty() {
                    Some(after)
                } else {
                    None
                }
            })
        });
        if let Some(rest) = hit {
            let body = rest.trim();
            if body.is_empty() || body.chars().count() < 2 {
                continue;
            }
            // 이름 변경("이제부터 귀요미야")은 규칙이 아니다.
            if body.ends_with('야') && !body.contains('해') {
                continue;
            }
            return Some(t.trim().to_string());
        }
    }
    None
}

fn parse_note(t: &str) -> Option<String> {
    for m in [
        "이라고 기억해 줘",
        "이라고 기억해줘",
        "이라고 기억해",
        "라고 기억해 줘",
        "라고 기억해줘",
        "라고 기억해",
        "라고 외워줘",
        "라고 외워",
        "(이)라고 기억해",
        "고 기억해 둬",
        "라고 저장해",
    ] {
        if let Some(i) = t.rfind(m) {
            let before = t[..i].trim();
            let before = before.trim_matches(|c: char| c == ',' || c == '"' || c == '\'');
            if !before.is_empty() && before.chars().count() >= 2 {
                return Some(before.to_string());
            }
        }
    }
    // "기억해 둬" / "학습해" 처럼 대상 없이 요청만 한 경우는 Note 로 보지 않는다.
    None
}

fn parse_correction(t: &str) -> Option<ProfileEvent> {
    let looks_wrong = t.contains("틀렸") || t.contains("틀려") || t.contains("잘못");
    if !looks_wrong {
        return None;
    }
    for m in [
        "이라고 답해",
        "이라고 답변해",
        "이라고 말해",
        "이라고 해",
        "라고 답해",
        "라고 답변해",
        "라고 말해",
        "라고 해",
    ] {
        if let Some(i) = t.find(m) {
            let before = &t[..i];
            let cand = before
                .rsplit([',', '，', ':', '—'])
                .next()
                .unwrap_or(before)
                .trim();
            let cand = cand
                .trim_matches(|c: char| c == '"' || c == '\'' || c == '`' || c == '“' || c == '”')
                .trim();
            // "방금 틀렸어" 같은 앞부분은 정답이 아니다
            if cand.is_empty()
                || cand.contains("틀렸")
                || cand.contains("틀려")
                || cand.chars().count() > 80
            {
                continue;
            }
            return Some(ProfileEvent::Correction {
                target: cand.to_string(),
            });
        }
    }
    None
}

/// 받침에 맞는 서술격 조사: "귀요미야" / "봇이야"
pub fn copula(name: &str) -> &'static str {
    match name.chars().last() {
        Some(c) if ('가'..='힣').contains(&c) => {
            if ((c as u32).wrapping_sub(0xAC00)) % 28 != 0 {
                "이야"
            } else {
                "야"
            }
        }
        _ => "이야",
    }
}

/// 받침에 맞는 "이에요/예요": "귀요미예요" / "봇이에요"
pub fn ieyo(name: &str) -> &'static str {
    if copula(name) == "이야" {
        "이에요"
    } else {
        "예요"
    }
}

/// 이름 변경에 대한 즉시 확인 응답. 예: `알겠어! 이제부터 내 이름은 귀요미야.`
pub fn name_reply(name: &str) -> String {
    format!("알겠어! 이제부터 내 이름은 {name}{}.", copula(name))
}

/// 규칙을 받아들였을 때의 확인 응답.
pub fn rule_reply(rule: &str) -> String {
    format!("알겠어, 이제부터 기억할게: {rule}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rma-profile-{tag}-{}-{}",
            now_unix(),
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn name_change_variants() {
        assert_eq!(parse_name_change("너의 이름은 이제부터 귀요미야"), Some("귀요미".into()));
        assert_eq!(parse_name_change("네 이름은 토리"), Some("토리".into()));
        assert_eq!(parse_name_change("이름을 봇으로 변경해"), Some("봇".into()));
        assert_eq!(parse_name_change("이제부터 귀요미야"), Some("귀요미".into()));
        assert_eq!(parse_name_change("이제부터 봇이라고 불러"), Some("봇".into()));
    }

    #[test]
    fn name_questions_are_not_changes() {
        assert_eq!(parse_name_change("너 이름이 뭐니"), None);
        assert_eq!(parse_name_change("네 이름은 뭐야?"), None);
        assert_eq!(parse_name_change("이름이 뭐야"), None);
        assert_eq!(detect("너 이름이 뭐니"), None);
    }

    #[test]
    fn rule_and_note_detection() {
        assert_eq!(
            detect("이제부터 존댓말로 해"),
            Some(ProfileEvent::Rule("이제부터 존댓말로 해".into()))
        );
        assert_eq!(
            detect("다음부턴 짧게 답해"),
            Some(ProfileEvent::Rule("다음부턴 짧게 답해".into()))
        );
        assert_eq!(
            detect("내 이름은 황길동이라고 기억해"),
            Some(ProfileEvent::UserName("황길동".into()))
        );
        assert_eq!(
            detect("내 취미는 낚시라고 기억해"),
            Some(ProfileEvent::Note("내 취미는 낚시".into()))
        );
    }

    #[test]
    fn callname_and_correction() {
        assert_eq!(detect("나를 사장님이라고 불러"), Some(ProfileEvent::CallName("사장님".into())));
        assert_eq!(
            detect("방금 틀렸어, '서울'이라고 답해"),
            Some(ProfileEvent::Correction { target: "서울".into() })
        );
    }

    #[test]
    fn profile_persists_and_builds_prompt() {
        let d = tmpdir("persist");
        let mut p = AgentProfile::default();
        p.set_agent_name("귀요미");
        p.add_rule("이제부터 반말로 해");
        p.add_note("내 취미는 낚시");
        p.save(&d).unwrap();

        let q = AgentProfile::load(&d);
        assert_eq!(q.agent_name, "귀요미");
        assert_eq!(q.style_rules.len(), 1);
        assert_eq!(q.notes.len(), 1);
        let block = q.system_block();
        assert!(block.starts_with("당신의 이름은 \"귀요미\"입니다."), "{block}");
        assert!(block.contains("[사용자 규칙]"));
        assert!(block.contains("반말로 해"));
        assert!(name_reply("귀요미").contains("내 이름은 귀요미야"));
        assert!(name_reply("봇").contains("내 이름은 봇이야"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn broken_file_falls_back_to_default() {
        let d = tmpdir("broken");
        fs::write(AgentProfile::path(&d), "{not json").unwrap();
        let p = AgentProfile::load(&d);
        assert_eq!(p.agent_name, DEFAULT_AGENT_NAME);
        let _ = fs::remove_dir_all(&d);
    }
}
