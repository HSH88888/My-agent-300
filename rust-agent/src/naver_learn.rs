//! 네이버 검색 → 오프라인 영구 기억 & 자기 개선.
//!
//! ## 순수 `std`에서 HTTPS를 다루는 현실적인 방법
//! 표준 라이브러리에는 TLS가 없다. 이 엔진은 세 가지 경로를 모두 지원한다.
//!
//! 1. **`http://`** — `std::net::TcpStream`으로 직접 요청/응답 파싱(청크·Content-Length 지원).
//! 2. **`https://` (PC/서버)** — 플랫폼 TLS 래퍼인 `curl`(또는 `wget`) CLI에 위임한다.
//!    `RMA_HTTPS_CMD` 환경변수로 임의의 fetcher를 지정할 수 있다(예: `"mytls fetch"`).
//!    요청은 "curl -sS -L --max-time N -A UA URL" 형태로 실행되고 표준출력이 본문이 된다.
//! 3. **안드로이드** — Java `HttpURLConnection`이 HTML을 받아 `learn_html`로 넘긴다
//!    (`AgentBridge.learnHtml`). 즉 TLS는 OS가 처리하고, 파싱·추출·저장은 순수 러스트가 한다.
//!
//! 어느 경로든 결과 HTML은 동일한 `extract_facts` 파이프라인을 거친다.

use crate::json::Json;
use crate::memory::{Entry, MemoryStore};
use crate::{now_unix, Error, Result};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

pub const USER_AGENT: &str =
    "Mozilla/5.0 (Linux; Android 14; My-agent-300) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36";
pub const MAX_BODY: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub via: String,
}

impl HttpResponse {
    pub fn body_text(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

struct Url {
    scheme: String,
    host: String,
    port: u16,
    path: String,
}

fn parse_url(url: &str) -> Result<Url> {
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| Error::Http(format!("bad url {url}")))?;
    let scheme = scheme.to_ascii_lowercase();
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) if !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()) => (
            h.to_string(),
            p.parse::<u16>().unwrap_or(if scheme == "https" { 443 } else { 80 }),
        ),
        _ => (
            authority.to_string(),
            if scheme == "https" { 443 } else { 80 },
        ),
    };
    if host.is_empty() {
        return Err(Error::Http("empty host".into()));
    }
    Ok(Url {
        scheme,
        host,
        port,
        path: path.to_string(),
    })
}

/// UTF-8 퍼센트 인코딩 (쿼리용)
pub fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char)
            }
            b' ' => out.push_str("%20"),
            b => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub fn naver_search_url(query: &str) -> String {
    format!(
        "https://search.naver.com/search.naver?where=nexearch&ie=utf8&query={}",
        url_encode(query)
    )
}

/// HTTP GET. https는 플랫폼 TLS 래퍼(CLI)에 위임한다.
pub fn http_get(url: &str, timeout_secs: u64) -> Result<HttpResponse> {
    let u = parse_url(url)?;
    if u.scheme == "https" {
        fetch_via_tls_wrapper(url, timeout_secs)
    } else if u.scheme == "http" {
        http_get_plain(&u, timeout_secs)
    } else {
        Err(Error::Unsupported(format!("scheme {}", u.scheme)))
    }
}

fn http_get_plain(u: &Url, timeout_secs: u64) -> Result<HttpResponse> {
    let addr = format!("{}:{}", u.host, u.port);
    let sock = addr
        .to_socket_addrs()
        .map_err(|e| Error::Http(format!("resolve {addr}: {e}")))?
        .next()
        .ok_or_else(|| Error::Http(format!("no address for {addr}")))?;
    let mut s = TcpStream::connect_timeout(&sock, Duration::from_secs(timeout_secs))
        .map_err(|e| Error::Http(format!("connect {addr}: {e}")))?;
    s.set_read_timeout(Some(Duration::from_secs(timeout_secs)))?;
    s.set_write_timeout(Some(Duration::from_secs(timeout_secs)))?;
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: {}\r\nAccept: text/html,application/xhtml+xml\r\nAccept-Language: ko,en;q=0.8\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
        u.path, u.host, USER_AGENT
    );
    s.write_all(req.as_bytes())?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        match s.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > MAX_BODY + 64 * 1024 {
                    break;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Http(format!("read: {e}"))),
        }
    }
    parse_http_response(&buf, "std::net")
}

fn parse_http_response(raw: &[u8], via: &str) -> Result<HttpResponse> {
    // 헤더/본문 분리
    let sep = find(raw, b"\r\n\r\n")
        .map(|i| (i, 4))
        .or_else(|| find(raw, b"\n\n").map(|i| (i, 2)))
        .ok_or_else(|| Error::Http("no header terminator".into()))?;
    let head = String::from_utf8_lossy(&raw[..sep.0]).to_string();
    let mut body = raw[sep.0 + sep.1..].to_vec();
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| Error::Http(format!("bad status line {status_line:?}")))?;
    let mut headers = Vec::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let mut resp = HttpResponse {
        status,
        headers,
        body: Vec::new(),
        via: via.to_string(),
    };
    // 청크 전송 디코딩
    let chunked = resp
        .header("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    if chunked {
        body = decode_chunked(&body)?;
    } else if let Some(cl) = resp.header("content-length").and_then(|v| v.trim().parse::<usize>().ok())
    {
        if body.len() > cl {
            body.truncate(cl);
        }
    }
    if body.len() > MAX_BODY {
        body.truncate(MAX_BODY);
    }
    resp.body = body;
    Ok(resp)
}

fn decode_chunked(mut b: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let pos = find(b, b"\r\n")
            .map(|i| (i, 2))
            .or_else(|| find(b, b"\n").map(|i| (i, 1)));
        let Some((p, nl)) = pos else { break };
        let line = String::from_utf8_lossy(&b[..p]).to_string();
        let size_str = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| Error::Http(format!("bad chunk size {size_str:?}")))?;
        if size == 0 {
            break;
        }
        let start = p + nl;
        let end = (start + size).min(b.len());
        out.extend_from_slice(&b[start..end]);
        let next = (end + 2).min(b.len());
        b = &b[next..];
        if out.len() > MAX_BODY {
            break;
        }
    }
    Ok(out)
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    if n.len() > h.len() {
        return None;
    }
    (0..=h.len() - n.len()).find(|&i| &h[i..i + n.len()] == n)
}

/// https 요청을 플랫폼 TLS 도구에 위임한다.
/// `RMA_HTTPS_CMD`(환경변수)가 있으면 그 명령 뒤에 URL을 붙여 실행한다.
fn fetch_via_tls_wrapper(url: &str, timeout_secs: u64) -> Result<HttpResponse> {
    use std::process::Command;
    let env_cmd = std::env::var("RMA_HTTPS_CMD").ok().filter(|s| !s.trim().is_empty());
    let attempts: Vec<Vec<String>> = match env_cmd {
        Some(c) => vec![c.split_whitespace().map(|s| s.to_string()).collect()],
        None => vec![
            vec![
                "curl".into(),
                "-sS".into(),
                "-L".into(),
                "--max-time".into(),
                timeout_secs.to_string(),
                "-A".into(),
                USER_AGENT.into(),
                "-H".into(),
                "Accept-Encoding: identity".into(),
                "--compressed".into(),
                url.into(),
            ],
            vec![
                "wget".into(),
                "-q".into(),
                "-O".into(),
                "-".into(),
                "--timeout".into(),
                timeout_secs.to_string(),
                format!("--user-agent={USER_AGENT}"),
                url.into(),
            ],
        ],
    };
    let mut last_err = String::from("no TLS fetcher available");
    for cmd in attempts {
        let (prog, args) = cmd.split_first().unwrap();
        let out = Command::new(prog).args(args).output();
        match out {
            Ok(o) if o.status.success() && !o.stdout.is_empty() => {
                let mut body = o.stdout;
                if body.len() > MAX_BODY {
                    body.truncate(MAX_BODY);
                }
                return Ok(HttpResponse {
                    status: 200,
                    headers: Vec::new(),
                    body,
                    via: format!("tls-wrapper:{prog}"),
                });
            }
            Ok(o) => {
                last_err = format!(
                    "{prog} exit {:?}: {}",
                    o.status.code(),
                    String::from_utf8_lossy(&o.stderr).chars().take(200).collect::<String>()
                );
            }
            Err(e) => {
                last_err = format!("{prog}: {e}");
            }
        }
    }
    Err(Error::Http(format!(
        "https fetch failed ({last_err}). RMA_HTTPS_CMD 로 TLS 도구를 지정할 수 있습니다."
    )))
}

// ------------------------------------------------------------- HTML 처리

/// script/style/주석 제거 → 태그를 공백/줄바꿈으로 → 엔티티 디코드 → 공백 정리
pub fn extract_text(html: &str) -> String {
    let no_block = strip_tag_blocks(html, "script");
    let no_block = strip_tag_blocks(&no_block, "style");
    let no_block = strip_tag_blocks(&no_block, "noscript");
    let no_block = strip_comments(&no_block);

    let mut out = String::with_capacity(no_block.len() / 2);
    let mut in_tag = false;
    let mut tag = String::new();
    for c in no_block.chars() {
        if in_tag {
            if c == '>' {
                in_tag = false;
                let t = tag.trim().to_ascii_lowercase();
                let name = t
                    .trim_start_matches('/')
                    .split_whitespace()
                    .next()
                    .unwrap_or("");
                if matches!(
                    name,
                    "br" | "p" | "div" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "section"
                        | "article" | "title" | "span" | "a" | "dd" | "dt"
                ) {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                tag.clear();
            } else {
                tag.push(c);
            }
            continue;
        }
        if c == '<' {
            in_tag = true;
            continue;
        }
        out.push(c);
    }
    let decoded = decode_entities(&out);
    collapse_ws(&decoded)
}

fn strip_tag_blocks(html: &str, tag: &str) -> String {
    let low = html.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}");
    let mut out = String::with_capacity(html.len());
    let mut i = 0usize;
    while i < html.len() {
        if low[i..].starts_with(&open) {
            match low[i..].find(&close) {
                Some(rel) => {
                    let after = i + rel + close.len();
                    match html[after..].find('>') {
                        Some(gt) => {
                            out.push(' ');
                            i = after + gt + 1;
                        }
                        None => break,
                    }
                }
                None => break,
            }
        } else {
            let next = html[i..]
                .char_indices()
                .next()
                .map(|(_, c)| c.len_utf8())
                .unwrap_or(1);
            out.push_str(&html[i..i + next]);
            i += next;
        }
    }
    out
}

fn strip_comments(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut i = 0usize;
    while i < html.len() {
        if html[i..].starts_with("<!--") {
            match html[i + 4..].find("-->") {
                Some(rel) => i = i + 4 + rel + 3,
                None => break,
            }
        } else {
            let next = html[i..]
                .char_indices()
                .next()
                .map(|(_, c)| c.len_utf8())
                .unwrap_or(1);
            out.push_str(&html[i..i + next]);
            i += next;
        }
    }
    out
}

pub fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(p) = rest.find('&') {
        out.push_str(&rest[..p]);
        let after = &rest[p..];
        let window: String = after.chars().take(12).collect();
        let semi = window.find(';');
        let mut done = false;
        if let Some(si) = semi {
            let ent = &after[1..si];
            let rep = match ent {
                "amp" => Some("&".to_string()),
                "lt" => Some("<".to_string()),
                "gt" => Some(">".to_string()),
                "quot" => Some("\"".to_string()),
                "apos" => Some("'".to_string()),
                "nbsp" => Some(" ".to_string()),
                "middot" => Some("·".to_string()),
                "hellip" => Some("…".to_string()),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => u32::from_str_radix(&ent[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string()),
                _ if ent.starts_with('#') => ent[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string()),
                _ => None,
            };
            if let Some(r) = rep {
                out.push_str(&r);
                rest = &after[si + 1..];
                done = true;
            }
        }
        if !done {
            out.push('&');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
    out
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_nl = false;
    let mut last_space = false;
    for c in s.chars() {
        if c == '\n' {
            if !out.is_empty() && !last_nl {
                out.push('\n');
            }
            last_nl = true;
            last_space = false;
        } else if c.is_whitespace() {
            if !last_space && !last_nl && !out.is_empty() {
                out.push(' ');
            }
            last_space = true;
        } else {
            out.push(c);
            last_nl = false;
            last_space = false;
        }
    }
    out.trim().to_string()
}

/// 뉴스 말머리로 쓰이는 대표 괄호 태그.
pub const NEWS_TAGS: &[&str] = &[
    "포토", "사진", "단독", "속보", "영상", "그래픽", "인터뷰", "종합", "특보", "화보",
    "카툰", "만평", "단신", "현장", "1보", "2보", "긴급", "포토뉴스", "뉴시스", "연합뉴스",
    "NOW", "LIVE", "속보영상", "이슈", "사설", "칼럼", "기고", "포토·영상",
];

/// 기사 제목·문장 앞의 말머리(`[포토]`, `[속보]`, `[단독]` …)를 랜다.
///
/// v1.0.5 에서는 `[포토] A2 …` 같은 뉴스 제목이 그대로 기억·LoRA 학습 타깃에 들어가
/// 모델이 `A2` 를 되풀이했다. 저장·학습 전에 이 함수를 거친다.
pub fn strip_news_prefixes(s: &str) -> String {
    let mut rest = s.trim();
    // 앞쪽에 붙은 괄호 말머리를 반복해서 걷워 낸다(짧은 괄호는 모두 말머리로 본다).
    loop {
        let t = rest.trim_start();
        if !t.starts_with('[') {
            rest = t;
            break;
        }
        let Some(end) = t.find(']') else { break };
        let tag = &t[1..end];
        let short = tag.chars().count() <= 8 && !tag.contains('[') && !tag.contains(']');
        if !short {
            rest = t;
            break;
        }
        rest = &t[end + 1..];
    }
    // 문장 중간에 남은 알려진 말머리도 제거한다(기사 목록을 문장으로 합친 경우).
    let mut out = String::with_capacity(rest.len());
    let mut i = 0usize;
    while let Some(p) = rest[i..].find('[') {
        let start = i + p;
        out.push_str(&rest[i..start]);
        let Some(rel_end) = rest[start..].find(']') else {
            out.push_str(&rest[start..]);
            i = rest.len();
            break;
        };
        let end = start + rel_end;
        let tag = &rest[start + 1..end];
        let known = NEWS_TAGS.iter().any(|k| k.eq_ignore_ascii_case(tag));
        if known {
            out.push(' ');
        } else {
            out.push_str(&rest[start..=end]);
        }
        i = end + 1;
        if i >= rest.len() {
            break;
        }
    }
    if i < rest.len() {
        out.push_str(&rest[i..]);
    }
    collapse_ws(&out)
}

pub fn extract_title(html: &str) -> String {
    let low = html.to_ascii_lowercase();
    if let Some(s) = low.find("<title") {
        if let Some(gt) = low[s..].find('>') {
            let start = s + gt + 1;
            if let Some(e) = low[start..].find("</title") {
                let t = decode_entities(&html[start..start + e]);
                let t = collapse_ws(&t);
                if !t.is_empty() {
                    return t;
                }
            }
        }
    }
    // og:title 대체
    if let Some(p) = low.find("property=\"og:title\"") {
        if let Some(c) = low[p..].find("content=\"") {
            let start = p + c + 9;
            if let Some(e) = low[start..].find('"') {
                return collapse_ws(&decode_entities(&html[start..start + e]));
            }
        }
    }
    String::new()
}

/// 문장 분리
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        match c {
            '.' | '!' | '?' | '。' | '！' | '？' | '·' => {
                // 소수점/영문 약어는 문장 끝으로 보지 않는다
                let numeric = c == '.' && cur.chars().last().map(|p| p.is_ascii_digit()).unwrap_or(false);
                cur.push(c);
                if c != '·' && !numeric {
                    out.push(cur.trim().to_string());
                    cur.clear();
                }
            }
            '\n' => {
                if !cur.trim().is_empty() {
                    out.push(cur.trim().to_string());
                }
                cur.clear();
            }
            c => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out.into_iter()
        .map(|s| collapse_ws(&s))
        .filter(|s| s.chars().count() >= 8)
        .collect()
}

/// 질의와 관련된 문장 상위 `max`개 (문서 순서 유지).
pub fn rank_sentences(text: &str, query: &str, max: usize) -> Vec<String> {
    let sents = split_sentences(text);
    if sents.is_empty() {
        return Vec::new();
    }
    let qt: Vec<String> = crate::memory::tokenize(query);
    let qb = crate::memory::bigrams(&query.to_lowercase());
    let mut scored: Vec<(usize, f32)> = sents
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let st: Vec<String> = crate::memory::tokenize(s);
            let mut hit = 0f32;
            for q in &qt {
                if st.iter().any(|t| t == q) {
                    hit += if q.chars().count() > 1 { 1.5 } else { 0.5 };
                }
            }
            let sim = crate::memory::dice(&qb, &crate::memory::bigrams(&s.to_lowercase()));
            // 너무 긴 문장(목록 덩어리)은 약간 감점, 아주 짧은 메뉴/링크 줄은 크게 감점
            let n = s.chars().count() as f32;
            let len_pen = 1.0 / (1.0 + n / 220.0);
            let prose = if n < 15.0 {
                0.35
            } else if n >= 25.0 {
                1.5
            } else {
                1.0
            };
            (i, (hit + 3.0 * sim) * len_pen * prose)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    // 본문다운 문장(15자 이상)이 하나라도 있으면 메뉴/링크 줄은 버린다
    if scored
        .iter()
        .any(|(i, _)| sents[*i].chars().count() >= 15)
    {
        scored.retain(|(i, _)| sents[*i].chars().count() >= 15);
    }
    scored.truncate(max);
    let mut picked: Vec<(usize, f32)> = scored.into_iter().filter(|(_, s)| *s > 0.05).collect();
    picked.sort_by_key(|(i, _)| *i);

    // 같은 문장/제목 메아리(예: "부산 날씨 :: 네이버 검색")는 한 번만, 그리고 가능하면 뒤로 보낸다
    let mut out: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let mut title_echo: Vec<String> = Vec::new();
    for (i, _) in picked {
        let s = sents[i].clone();
        let key: String = s
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
            .to_lowercase();
        if key.is_empty() || seen.contains(&key) {
            continue;
        }
        seen.push(key);
        if s.ends_with("네이버 검색") || s.ends_with(":: 네이버") {
            title_echo.push(s);
        } else {
            out.push(s);
        }
    }
    if out.is_empty() {
        out = title_echo;
    }
    out.into_iter().take(max).collect()
}

/// 네이버가 자동 요청을 차단했을 때의 안내 페이지인지.
pub fn looks_blocked(text: &str) -> bool {
    let t = text;
    (t.contains("이용이 제한") || t.contains("비정상적인 접근") || t.contains("접근이 차단"))
        && (t.contains("검색") || t.contains("보안"))
}

pub struct Learned {
    pub entry: Entry,
    pub used: String,
}

/// 이미 받은 HTML로 기억 항목을 만든다(저장은 하지 않는다).
///
/// `self_grow_step` 처럼 저장 전에 중복을 확인해야 하는 경로가 같은 추출 파이프라인을 쓴다.
pub fn build_entry(query: &str, url: &str, html: &str, max_facts: usize) -> Result<Entry> {
    let query = query.trim();
    if query.is_empty() {
        return Err(Error::Unsupported("학습 주제가 비었습니다".into()));
    }
    let title = {
        let t = strip_news_prefixes(&extract_title(html));
        if t.is_empty() {
            query.to_string()
        } else {
            t
        }
    };
    let text = extract_text(html);
    if looks_blocked(&text) {
        return Err(Error::Http(
            "네이버가 이 네트워크의 자동 검색을 차단했습니다(보안 절차 페이지). \
             휴대폰 네트워크나 다른 회선에서 시도하거나, 검색 결과 HTML을 직접 넘겨 주세요."
                .into(),
        ));
    }
    if text.trim().chars().count() < 20 {
        return Err(Error::Format(
            "페이지에 읽을 내용이 거의 없습니다(빈 글).".into(),
        ));
    }
    let facts: Vec<String> = rank_sentences(&text, query, max_facts.max(1))
        .into_iter()
        .map(|f| strip_news_prefixes(&f))
        .filter(|f| !f.is_empty())
        .collect();
    if facts.is_empty() {
        return Err(Error::Format(
            "페이지에서 사실을 추출하지 못했습니다(자바스크립트로만 렌더링되는 페이지일 수 있어요)".into(),
        ));
    }
    let summary = facts.iter().take(2).cloned().collect::<Vec<_>>().join(" ");
    let mut tags: Vec<String> = Vec::new();
    for t in crate::memory::tokenize(query) {
        if t.chars().count() >= 2 && !tags.contains(&t) {
            tags.push(t);
        }
        if tags.len() >= 8 {
            break;
        }
    }
    Ok(Entry {
        id: String::new(),
        ts: now_unix(),
        kind: "naver".into(),
        query: query.to_string(),
        title,
        url: url.to_string(),
        summary,
        facts,
        tags,
    })
}

/// 이미 받은 HTML로 학습 (안드로이드 HttpURLConnection 경로 포함).
pub fn learn_from_html(
    store: &mut MemoryStore,
    query: &str,
    url: &str,
    html: &str,
    max_facts: usize,
) -> Result<Learned> {
    let entry = build_entry(query, url, html, max_facts)?;
    let entry = store.add(entry)?;
    Ok(Learned {
        entry,
        used: "html".into(),
    })
}

/// URL을 받아와 학습.
pub fn learn_from_url(
    store: &mut MemoryStore,
    query: &str,
    url: &str,
    max_facts: usize,
) -> Result<Learned> {
    let resp = http_get(url, 25)?;
    if resp.status >= 400 {
        return Err(Error::Http(format!("status {} for {url}", resp.status)));
    }
    let html = resp.body_text();
    let mut l = learn_from_html(store, query, url, &html, max_facts)?;
    l.used = resp.via.clone();
    Ok(l)
}

/// 네이버 검색 결과에서 학습 ("OO 네이버에 검색해서 기억해 둬").
pub fn learn_naver(store: &mut MemoryStore, query: &str) -> Result<Learned> {
    let url = naver_search_url(query);
    learn_from_url(store, query, &url, 6)
}

/// 학습 결과를 사용자에게 보여 줄 문장으로.
pub fn learned_reply(l: &Learned) -> String {
    let mut s = String::new();
    s.push_str(&format!("「{}」 검색해서 기억해 뒀어요.\n", l.entry.query));
    if !l.entry.title.is_empty() {
        s.push_str(&format!("· {}\n", l.entry.title));
    }
    for f in l.entry.facts.iter().take(4) {
        s.push_str(&format!("· {f}\n"));
    }
    s.push_str("이제 인터넷 없이도 이 내용으로 답할 수 있어요.");
    s
}

pub fn stats_json(l: &Learned, store: &MemoryStore) -> Json {
    let mut o = Json::obj();
    o.set("ok", Json::Bool(true));
    o.set("id", Json::Str(l.entry.id.clone()));
    o.set("title", Json::Str(l.entry.title.clone()));
    o.set("facts", Json::Num(l.entry.facts.len() as f64));
    o.set("via", Json::Str(l.used.clone()));
    o.set("memories", Json::Num(store.len() as f64));
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    const SAMPLE: &str = r#"<html><head><title>서울 날씨 - 네이버</title>
    <style>.x{color:red}</style><script>var a = "&lt;not text&gt;";</script></head>
    <body><div class="total_wrap"><a href="x" class="link_tit">서울 오늘 날씨</a>
    <p>서울은 오늘 맑고 최고 기온은 20도입니다. 미세먼지는 보통 수준입니다.</p>
    <p>내일은 비가 올 예정이며 우산을 챙기는 것이 좋습니다.</p>
    <span>&amp;nbsp; 광고 &lt;제거&gt;</span></div></body></html>"#;

    #[test]
    fn extract_text_strips_scripts_and_decodes() {
        let t = extract_text(SAMPLE);
        assert!(!t.contains("var a"), "{t}");
        assert!(!t.contains("color:red"), "{t}");
        // 태그 자체는 사라지고, 엔티티로 이스케이프된 꺾쇠는 텍스트로 복원된다
        assert!(!t.contains("<p>") && !t.contains("</div>"), "{t}");
        assert!(t.contains("서울은 오늘 맑고"), "{t}");
        assert!(t.contains("&nbsp;"), "&amp;nbsp; 는 한 번 디코드되어 &nbsp; 로 남는다: {t}");
        assert!(t.contains("<제거>"), "&lt;제거&gt; 는 텍스트로 복원: {t}");
    }

    #[test]
    fn title_and_sentence_ranking() {
        assert_eq!(extract_title(SAMPLE), "서울 날씨 - 네이버");
        let t = extract_text(SAMPLE);
        let top = rank_sentences(&t, "내일 비 우산", 2);
        assert!(top.iter().any(|s| s.contains("비가 올 예정")), "{top:?}");
    }

    #[test]
    fn blocked_page_is_reported_not_stored() {
        let blocked = "<html><head><title>부산 날씨 :: 네이버 검색</title></head><body>            검색 서비스 이용이 제한되었습니다. 프로그램을 이용한 자동 검색을 방지하고자             보안 절차를 거치도록 하고 있습니다.</body></html>";
        let t = extract_text(blocked);
        assert!(looks_blocked(&t), "{t}");
        let d = std::env::temp_dir().join(format!("rma-blocked-{}", now_unix()));
        let _ = fs::remove_dir_all(&d);
        let mut st = MemoryStore::open(&d).unwrap();
        let e = learn_from_html(&mut st, "부산 날씨", "https://x", blocked, 4);
        assert!(e.is_err());
        assert_eq!(st.len(), 0);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn duplicate_sentences_collapse() {
        let html = "<html><title>t</title><body>            <p>업비트 지정가 수수료는 0.139% 입니다.</p>            <p>업비트 지정가 수수료는 0.139% 입니다.</p>            <p>업비트 거래소는 초당 요청 제한이 있습니다.</p></body></html>";
        let t = extract_text(html);
        let facts = rank_sentences(&t, "업비트 수수료", 5);
        assert!(facts.len() <= 2, "{facts:?}");
        assert!(facts[0].contains("0.139"), "{facts:?}");
    }

    #[test]
    fn learn_from_html_persists_entry() {
        let d = std::env::temp_dir().join(format!("rma-naver-{}", now_unix()));
        let _ = fs::remove_dir_all(&d);
        let mut st = MemoryStore::open(&d).unwrap();
        let l = learn_from_html(&mut st, "서울 날씨", "https://example.com", SAMPLE, 4).unwrap();
        assert_eq!(l.entry.kind, "naver");
        assert!(!l.entry.facts.is_empty());
        assert_eq!(st.len(), 1);
        let answer = st.answer_from_memory("서울 날씨").unwrap();
        assert!(answer.contains("서울"));
        let _ = fs::remove_dir_all(&d);
    }

    // ------------------------------------------------ v1.0.6: 뉴스 말머리 정제

    #[test]
    fn news_prefixes_are_stripped() {
        assert_eq!(strip_news_prefixes("[포토] 부산 불꽃축제 현장"), "부산 불꽃축제 현장");
        assert_eq!(strip_news_prefixes("[속보][단독] 삼성전자 실적 발표"), "삼성전자 실적 발표");
        assert_eq!(
            strip_news_prefixes("  [포토]  [영상]  제주 눈 내려  "),
            "제주 눈 내려"
        );
        // 알려진 말머리는 문장 중간에서도 사라진다.
        assert_eq!(
            strip_news_prefixes("목록: [포토] 도쿄 야경 [속보] 전국 폭설"),
            "목록: 도쿄 야경 전국 폭설"
        );
        // 말머리가 아닌 괄호는 남긴다.
        assert_eq!(strip_news_prefixes("이 문장은 [참고] 로 남는다"), "이 문장은 [참고] 로 남는다");
        // 말머리가 없으면 그대로(공백만 정리)
        assert_eq!(strip_news_prefixes("부산 날씨"), "부산 날씨");
    }

    #[test]
    fn build_entry_strips_news_prefixes_from_title_and_facts() {
        let html = "<html><head><title>[포토] 부산 불꽃축제 - 연합뉴스</title></head><body>\
            <p>[포토] 부산 불꽃축제가 해운대에서 열렸습니다.</p>\
            <p>[속보] 광안대로 일부가 통제 중입니다.</p></body></html>";
        let e = build_entry("부산 불꽃축제", "https://x", html, 4).unwrap();
        assert!(!e.title.contains("[포토]"), "{}", e.title);
        assert!(e.title.starts_with("부산 불꽃축제"), "{}", e.title);
        assert!(
            e.facts.iter().all(|f| !f.contains("[포토]") && !f.contains("[속보]")),
            "{:?}",
            e.facts
        );
        assert!(!e.summary.contains("[포토]"), "{}", e.summary);
    }

    #[test]
    fn url_encoding() {
        assert_eq!(url_encode("서울 날씨"), "%EC%84%9C%EC%9A%B8%20%EB%82%A0%EC%94%A8");
        assert!(naver_search_url("a b").contains("query=a%20b"));
    }

    #[test]
    fn plain_http_get_works_with_chunked_response() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf);
                let body = "<html><body><p>청크 응답 테스트 문장입니다</p></body></html>";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });
        let r = http_get(&format!("http://127.0.0.1:{port}/x"), 5).unwrap();
        assert_eq!(r.status, 200);
        assert!(r.body_text().contains("청크 응답"));
        assert_eq!(r.via, "std::net");
        handle.join().unwrap();
    }

    #[test]
    fn parse_content_length_truncates() {
        let raw = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhelloEXTRA";
        let r = parse_http_response(raw, "t").unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.body_text(), "hello");
    }
}
