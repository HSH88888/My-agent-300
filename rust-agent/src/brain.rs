//! 기본 뇌(`.rma300`) 조각 다운로드 **계획·병합·무결성 검증** — 순수 러스트(std only).
//!
//! 왜 러스트인가: 앱(Java)은 TLS 를 가진 `HttpURLConnection` 으로 **바이트만** 받아 오고,
//! "무엇을 몇 조각으로 받을지", "합쳐서 진짜 뇌가 맞는지"(SHA-256 + `RMA300` 헤더)는
//! 전부 여기서 판단한다. 규칙이 한 곳에 있으니 CLI·JNI·테스트가 같은 결과를 낸다.
//!
//! 흐름
//! 1. [`plan_for`] : 입력(빈 값=기본 뇌 / 단일 URL / `.partNN` URL / 여러 줄·쉼표 목록) → [`Plan`]
//! 2. (앱) 각 조각을 `Plan::part_name` 이름으로 `models/` 에 내려받는다(이어받기 가능)
//! 3. [`merge_parts`] : 받은 조각들을 순서대로 합치며 SHA-256 계산 → 크기·해시·매직 헤더 검증
//! 4. 성공 시 조각 파일 정리, 실패 시 조각을 남겨 두어 다시 누르면 이어받는다

use crate::model::MAGIC;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// 기본 뇌 파일 이름(합친 뒤 이름)
pub const DEFAULT_BRAIN_NAME: &str = "qwen2.5-1.5b-instruct-q4.rma300";
/// 합친 기본 뇌의 SHA-256 (v1.0.4 릴리스 `SHA256SUMS` 와 동일)
pub const DEFAULT_BRAIN_SHA256: &str =
    "e61f90fbab6ee8d7aa9e07c99446bb53ad9e8d018f3ccc924e7ffe9f216b2121";
/// 합친 기본 뇌의 크기(바이트) = 14조각 합계
pub const DEFAULT_BRAIN_SIZE: u64 = 872_627_916;
/// 기본 뇌 조각 수
pub const DEFAULT_PART_COUNT: usize = 14;
/// 기본 뇌 조각들이 있는 릴리스 경로(끝에 `.partNN` 이 붙는다)
pub const DEFAULT_PART_BASE: &str =
    "https://github.com/HSH88888/My-agent-300/releases/download/v1.0.4/qwen2.5-1.5b-instruct-q4.rma300";
/// 조각 하나의 기본 크기(마지막 조각만 다르다)
pub const DEFAULT_PART_BYTES: u64 = 67_108_864;
/// 마지막 조각 크기
pub const DEFAULT_LAST_PART_BYTES: u64 = 212_684;
/// 합친 모델의 상한(안전장치) — 1.5B Q4(~870MB)도 받을 수 있게 2GB
pub const MAX_BRAIN_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// 경량(0.5B) 뇌 — v1.0.0 릴리스 5조각. 설정 화면에서 골라 받을 수 있다.
pub const LIGHT_BRAIN_NAME: &str = "qwen2.5-0.5b-instruct-q4.rma300";
pub const LIGHT_BRAIN_SHA256: &str =
    "53a670d36b613ad722002dfaa6ce67a4ab20154061f2f2a173d54d32764bac11";
pub const LIGHT_BRAIN_SIZE: u64 = 281_927_107;
pub const LIGHT_PART_COUNT: usize = 5;
pub const LIGHT_PART_BASE: &str =
    "https://github.com/HSH88888/My-agent-300/releases/download/v1.0.0/qwen2.5-0.5b-instruct-q4.rma300";
pub const LIGHT_PART_BYTES: u64 = 67_108_864;
pub const LIGHT_LAST_PART_BYTES: u64 = 13_491_651;
/// `.part01` 하나만 줬을 때 404 를 만날 때까지 확인할 최대 조각 수
pub const MAX_PROBE_PARTS: usize = 64;

// ---------------------------------------------------------------- SHA-256

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// 스트리밍 SHA-256. 파일을 256KB 씩 읽으며 계산해 300MB 파일도 메모리를 쓰지 않는다.
#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    len: usize,
    total: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Sha256 {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            len: 0,
            total: 0,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        self.update_raw(data);
    }

    fn update_raw(&mut self, mut data: &[u8]) {
        if self.len > 0 {
            let need = 64 - self.len;
            let take = need.min(data.len());
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let add = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            self.h[i] = self.h[i].wrapping_add(add[i]);
        }
    }

    /// 패딩 후 32바이트 다이제스트.
    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.total.wrapping_mul(8);
        let padlen = if self.len < 56 { 56 - self.len } else { 120 - self.len };
        let mut pad = [0u8; 128];
        pad[0] = 0x80;
        self.update_raw(&pad[..padlen]);
        self.update_raw(&bits.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, w) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}

/// 바이트열의 SHA-256 (소문자 hex)
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex(&h.finish())
}

/// 파일의 SHA-256 (소문자 hex). 스트리밍이라 큰 파일도 안전하다.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("{} 열기 실패: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("{} 읽기 실패: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finish()))
}

pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    s
}

// ---------------------------------------------------------------- 계획

/// 조각 하나: 번호·주소·기대 크기(모르면 0)·저장 파일 이름
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub index: usize,
    pub url: String,
    pub expected_size: u64,
    pub file: String,
}

/// `.part01` 하나만 알 때: 01 부터 번호를 올려 404 를 만날 때까지 확인한다.
#[derive(Debug, Clone, PartialEq)]
pub struct Prober {
    /// 숫자 앞 부분(`https://…/model.rma300.part`)
    pub base: String,
    pub start: usize,
    pub width: usize,
    pub max: usize,
}

/// 다운로드 계획 — 앱은 이걸 그대로 실행한다.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// 합친 뒤 파일 이름 (`models/` 안)
    pub target: String,
    /// 기대 SHA-256 (모르면 빈 문자열)
    pub expected_sha256: String,
    /// 기대 총 크기 (모르면 0)
    pub expected_size: u64,
    /// 명시된 조각들 (템플릿이면 비어 있다)
    pub parts: Vec<Part>,
    /// `.partNN` 을 404 까지 늘려 볼 때
    pub prober: Option<Prober>,
    /// 조각 파일 이름 틀. `{index}` 가 번호로 바뀐다.
    pub part_name_template: String,
    /// 조각 번호 자릿수(01 → 2)
    pub part_width: usize,
    /// 기본 뇌(버튼 한 번) 계획인가
    pub is_default: bool,
}

impl Plan {
    /// 조각 번호 → 저장 파일 이름
    pub fn part_name(&self, index: usize) -> String {
        let n = format!("{:0width$}", index, width = self.part_width.max(1));
        self.part_name_template.replace("{index}", &n)
    }

    /// 조각 주소 → 저장 파일 이름 (템플릿이면 주소에서 번호를 뽑아 쓴다)
    pub fn file_for_index(&self, index: usize) -> String {
        if !self.parts.is_empty() {
            if let Some(p) = self.parts.iter().find(|p| p.index == index) {
                return p.file.clone();
            }
        }
        self.part_name(index)
    }

    /// 화면에 보여 줄 전체 기대 크기(모르면 0)
    pub fn total_expected(&self) -> u64 {
        if self.expected_size > 0 {
            return self.expected_size;
        }
        let sum: u64 = self.parts.iter().map(|p| p.expected_size).sum();
        sum
    }

    pub fn to_json(&self) -> String {
        use crate::json::Json;
        let mut o = Json::obj();
        o.set("ok", Json::Bool(true));
        o.set("is_default", Json::Bool(self.is_default));
        o.set("target", Json::Str(self.target.clone()));
        o.set("expected_sha256", Json::Str(self.expected_sha256.clone()));
        o.set("expected_size", Json::Num(self.expected_size as f64));
        o.set("total_expected", Json::Num(self.total_expected() as f64));
        o.set("part_name_template", Json::Str(self.part_name_template.clone()));
        o.set("part_width", Json::Num(self.part_width as f64));
        let parts: Vec<Json> = self
            .parts
            .iter()
            .map(|p| {
                let mut j = Json::obj();
                j.set("index", Json::Num(p.index as f64));
                j.set("url", Json::Str(p.url.clone()));
                j.set("expected_size", Json::Num(p.expected_size as f64));
                j.set("file", Json::Str(p.file.clone()));
                j
            })
            .collect();
        o.set("parts", Json::Arr(parts));
        if let Some(pr) = &self.prober {
            let mut j = Json::obj();
            j.set("base", Json::Str(pr.base.clone()));
            j.set("start", Json::Num(pr.start as f64));
            j.set("width", Json::Num(pr.width as f64));
            j.set("max", Json::Num(pr.max as f64));
            j.set("url_template", Json::Str(format!("{}{{index}}", pr.base)));
            o.set("prober", j);
        } else {
            o.set("prober", Json::Null);
        }
        o.dumps()
    }
}

/// 기본 뇌(버튼 한 번) 계획 — `v1.0.4` 1.5B 14조각, SHA-256·크기 검증 포함.
pub fn default_plan() -> Plan {
    preset_plan(
        DEFAULT_BRAIN_NAME,
        DEFAULT_BRAIN_SHA256,
        DEFAULT_BRAIN_SIZE,
        DEFAULT_PART_COUNT,
        DEFAULT_PART_BASE,
        DEFAULT_PART_BYTES,
        DEFAULT_LAST_PART_BYTES,
    )
}

/// 경량 0.5B 뇌 계획 — `v1.0.0` 5조각.
pub fn light_plan() -> Plan {
    preset_plan(
        LIGHT_BRAIN_NAME,
        LIGHT_BRAIN_SHA256,
        LIGHT_BRAIN_SIZE,
        LIGHT_PART_COUNT,
        LIGHT_PART_BASE,
        LIGHT_PART_BYTES,
        LIGHT_LAST_PART_BYTES,
    )
}

#[allow(clippy::too_many_arguments)]
fn preset_plan(
    name: &str,
    sha: &str,
    size: u64,
    count: usize,
    base: &str,
    part_bytes: u64,
    last_bytes: u64,
) -> Plan {
    let template = format!("{name}.part{{index}}.dl");
    let parts = (1..=count)
        .map(|i| Part {
            index: i,
            url: format!("{base}.part{i:02}"),
            expected_size: if i == count { last_bytes } else { part_bytes },
            file: template.replace("{index}", &format!("{i:02}")),
        })
        .collect();
    Plan {
        target: name.to_string(),
        expected_sha256: sha.to_string(),
        expected_size: size,
        parts,
        prober: None,
        part_name_template: template,
        part_width: 2,
        is_default: true,
    }
}

/// `.partNN` 으로 끝나면 (앞부분, 번호, 자릿수)
fn split_part(url: &str) -> Option<(String, usize, usize)> {
    let pos = url.rfind(".part")?;
    let tail = &url[pos + 5..];
    if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = tail.parse().ok()?;
    if idx == 0 {
        return None;
    }
    Some((url[..pos + 5].to_string(), idx, tail.len()))
}

/// URL/여러 URL/빈 값 → 계획
pub fn plan_for(input: &str) -> Result<Plan, String> {
    let raw = input.trim();
    if raw.is_empty() {
        return Ok(default_plan());
    }
    // 설정 화면의 뇌 선택(1.5B 고성능 / 0.5B 경량)도 같은 계획 경로로 처리한다.
    let key = raw.to_lowercase().replace([' ', '_'], "");
    match key.as_str() {
        "1.5b" | "15b" | "1.5" | "고성능" | "default" | "기본" => return Ok(default_plan()),
        "0.5b" | "05b" | "0.5" | "경량" | "light" => return Ok(light_plan()),
        _ => {}
    }
    let items: Vec<String> = raw
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';' || c == '|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if items.is_empty() {
        return Ok(default_plan());
    }
    for it in &items {
        if !(it.starts_with("http://") || it.starts_with("https://")) {
            return Err(format!("http(s) 주소만 받을 수 있습니다: {it}"));
        }
    }

    // 1) 여러 주소 → 명시 조각 목록 (번호 순서로 정렬)
    if items.len() > 1 {
        let mut parsed: Vec<(usize, usize, String)> = Vec::new();
        for it in &items {
            match split_part(it) {
                Some((base, idx, width)) => parsed.push((idx, width, base)),
                None => {
                    return Err(format!(
                        "여러 주소를 받을 때는 모두 `.partNN` 형식이어야 합니다: {it}"
                    ))
                }
            }
        }
        parsed.sort_by_key(|(idx, _, _)| *idx);
        for w in parsed.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(format!("조각 번호가 겹칩니다: part{}", w[1].0));
            }
        }
        let width = parsed.iter().map(|(_, w, _)| *w).max().unwrap_or(2).max(2);
        let target = target_from_base(&parsed[0].2)?;
        let template = format!("{target}.part{{index}}.dl");
        let parts = parsed
            .iter()
            .map(|(idx, _, base)| Part {
                index: *idx,
                url: format!("{base}{:0width$}", idx, width = width),
                expected_size: 0,
                file: template.replace("{index}", &format!("{:0width$}", idx, width = width)),
            })
            .collect();
        return Ok(Plan {
            target,
            expected_sha256: String::new(),
            expected_size: 0,
            parts,
            prober: None,
            part_name_template: template,
            part_width: width,
            is_default: false,
        });
    }

    // 2) 한 주소
    let url = &items[0];
    if let Some((base, start, width)) = split_part(url) {
        let target = target_from_base(&base)?;
        let template = format!("{target}.part{{index}}.dl");
        return Ok(Plan {
            target,
            expected_sha256: String::new(),
            expected_size: 0,
            parts: Vec::new(),
            prober: Some(Prober {
                base,
                start,
                width,
                max: MAX_PROBE_PARTS,
            }),
            part_name_template: template,
            part_width: width.max(2),
            is_default: false,
        });
    }

    // 3) 단일 `.rma300` 주소
    let target = target_from_url(url)?;
    let template = format!("{target}.part{{index}}.dl");
    Ok(Plan {
        target: target.clone(),
        expected_sha256: String::new(),
        expected_size: 0,
        parts: vec![Part {
            index: 1,
            url: url.to_string(),
            expected_size: 0,
            file: template.replace("{index}", "01"),
        }],
        prober: None,
        part_name_template: template,
        part_width: 2,
        is_default: false,
    })
}

/// `https://host/dir/name.rma300.part` → `name.rma300`
fn target_from_base(base: &str) -> Result<String, String> {
    let stem = base.strip_suffix(".part").unwrap_or(base);
    let name = stem.rsplit('/').next().unwrap_or("");
    finish_target(name)
}

/// `https://host/dir/name.rma300` → `name.rma300`
fn target_from_url(url: &str) -> Result<String, String> {
    let no_query = url.split(['?', '#']).next().unwrap_or(url);
    if no_query.ends_with('/') {
        return Err("파일 이름이 들어 있는 주소를 넣어 주세요 (예: https://…/model.rma300)".to_string());
    }
    let path = no_query.trim_end_matches('/');
    let name = path.rsplit('/').next().unwrap_or("");
    finish_target(name)
}

fn finish_target(name: &str) -> Result<String, String> {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        return Err("주소에서 파일 이름을 찾지 못했습니다".to_string());
    }
    if clean.ends_with(".rma300") {
        Ok(clean)
    } else {
        Ok(format!("{clean}.rma300"))
    }
}

// ---------------------------------------------------------------- 검증·병합

/// 검증 결과
#[derive(Debug, Clone, PartialEq)]
pub struct Verified {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    pub magic_ok: bool,
}

impl Verified {
    pub fn to_json(&self) -> String {
        use crate::json::Json;
        let mut o = Json::obj();
        o.set("ok", Json::Bool(true));
        o.set("path", Json::Str(self.path.clone()));
        o.set("size", Json::Num(self.size as f64));
        o.set("sha256", Json::Str(self.sha256.clone()));
        o.set("magic_ok", Json::Bool(self.magic_ok));
        o.dumps()
    }
}

/// 파일의 크기·SHA-256·매직 헤더를 잰다(실패하면 Err).
pub fn verify_file(path: &Path, expected_sha: &str, expected_size: u64) -> Result<Verified, String> {
    if !path.is_file() {
        return Err(format!("파일이 없습니다: {}", path.display()));
    }
    let mut f = File::open(path).map_err(|e| format!("{} 열기 실패: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut head = [0u8; 8];
    let mut size = 0u64;
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("{} 읽기 실패: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        if size < 8 {
            let take = (8 - size as usize).min(n);
            head[size as usize..size as usize + take].copy_from_slice(&buf[..take]);
        }
        size += n as u64;
        h.update(&buf[..n]);
    }
    let sha = hex(&h.finish());
    let magic_ok = size >= 8 && head == MAGIC;
    if size > MAX_BRAIN_BYTES {
        return Err(format!(
            "모델 파일이 너무 큽니다({} 바이트, 상한 {} 바이트)",
            size, MAX_BRAIN_BYTES
        ));
    }
    if expected_size > 0 && size != expected_size {
        return Err(format!(
            "크기가 맞지 않습니다: 받은 {size} 바이트, 기대 {expected_size} 바이트"
        ));
    }
    if !expected_sha.is_empty() && !sha.eq_ignore_ascii_case(expected_sha) {
        return Err(format!(
            "SHA-256 이 맞지 않습니다: 받은 {sha}, 기대 {}",
            expected_sha.to_lowercase()
        ));
    }
    if !magic_ok {
        return Err("`.rma300` 파일이 아닙니다 (RMA300 헤더 없음)".to_string());
    }
    Ok(Verified {
        path: path.display().to_string(),
        size,
        sha256: sha,
        magic_ok,
    })
}

/// 조각들을 순서대로 합치며 한 번에 SHA-256 을 계산 → 검증 → 최종 이름으로 이동.
///
/// 성공하면 조각 파일을 지우고, 실패하면 **조각을 남긴다**(다시 누르면 이어받기).
pub fn merge_parts(
    dir: &Path,
    files: &[String],
    target: &str,
    expected_sha: &str,
    expected_size: u64,
) -> Result<Verified, String> {
    if files.is_empty() {
        return Err("합칠 조각이 없습니다".to_string());
    }
    let mut paths: Vec<PathBuf> = Vec::with_capacity(files.len());
    let mut sum = 0u64;
    for name in files {
        let p = dir.join(name);
        let meta = fs::metadata(&p).map_err(|e| format!("조각이 없습니다: {} ({e})", p.display()))?;
        if meta.len() == 0 {
            return Err(format!("빈 조각입니다: {}", p.display()));
        }
        sum += meta.len();
        if sum > MAX_BRAIN_BYTES {
            return Err(format!(
                "조각 합계가 너무 큽니다({sum} 바이트, 상한 {MAX_BRAIN_BYTES} 바이트)"
            ));
        }
        paths.push(p);
    }
    if expected_size > 0 && sum != expected_size {
        return Err(format!(
            "조각 크기 합계가 맞지 않습니다: {sum} 바이트, 기대 {expected_size} 바이트"
        ));
    }

    let final_path = pick_target(dir, target);
    let merging = dir.join(format!("{}.merging", final_path.file_name().and_then(|s| s.to_str()).unwrap_or(target)));
    let _ = fs::remove_file(&merging);

    let mut out = BufWriter::new(
        File::create(&merging).map_err(|e| format!("임시 파일 생성 실패: {e}"))?,
    );
    let mut h = Sha256::new();
    let mut head = [0u8; 8];
    let mut written = 0u64;
    let mut buf = vec![0u8; 256 * 1024];
    for p in &paths {
        let mut f = File::open(p).map_err(|e| format!("{} 열기 실패: {e}", p.display()))?;
        loop {
            let n = f
                .read(&mut buf)
                .map_err(|e| format!("{} 읽기 실패: {e}", p.display()))?;
            if n == 0 {
                break;
            }
            if written < 8 {
                let take = (8 - written as usize).min(n);
                head[written as usize..written as usize + take].copy_from_slice(&buf[..take]);
            }
            out.write_all(&buf[..n])
                .map_err(|e| format!("합치는 중 쓰기 실패: {e}"))?;
            h.update(&buf[..n]);
            written += n as u64;
        }
    }
    out.flush().map_err(|e| format!("합치는 중 쓰기 실패: {e}"))?;
    drop(out);

    let sha = hex(&h.finish());
    let mut bad: Option<String> = None;
    if expected_size > 0 && written != expected_size {
        bad = Some(format!(
            "크기가 맞지 않습니다: 합친 {written} 바이트, 기대 {expected_size} 바이트"
        ));
    } else if !expected_sha.is_empty() && !sha.eq_ignore_ascii_case(expected_sha) {
        bad = Some(format!(
            "SHA-256 이 맞지 않습니다: 합친 {sha}, 기대 {}",
            expected_sha.to_lowercase()
        ));
    } else if !(written >= 8 && head == MAGIC) {
        bad = Some("`.rma300` 파일이 아닙니다 (RMA300 헤더 없음)".to_string());
    }
    if let Some(msg) = bad {
        let _ = fs::remove_file(&merging);
        return Err(format!("{msg} — 조각은 남겨 두었으니 다시 받아 보세요"));
    }

    if final_path.exists() {
        let _ = fs::remove_file(&final_path);
    }
    fs::rename(&merging, &final_path).map_err(|e| format!("최종 파일 저장 실패: {e}"))?;
    for p in &paths {
        let _ = fs::remove_file(p);
    }
    Ok(Verified {
        path: final_path.display().to_string(),
        size: written,
        sha256: sha,
        magic_ok: true,
    })
}

/// 같은 이름이 있으면 `-2`, `-3` … 을 붙인다(기존 모델을 지우지 않는다).
fn pick_target(dir: &Path, target: &str) -> PathBuf {
    let f = dir.join(target);
    if !f.exists() {
        return f;
    }
    let (base, ext) = match target.rsplit_once('.') {
        Some((b, e)) if !b.is_empty() => (b.to_string(), format!(".{e}")),
        _ => (target.to_string(), String::new()),
    };
    for i in 2..100 {
        let cand = dir.join(format!("{base}-{i}{ext}"));
        if !cand.exists() {
            return cand;
        }
    }
    dir.join(format!("{base}-{}{ext}", crate::now_unix()))
}

/// 받다 만 조각들 정리(취소·처음부터 다시 받기)
pub fn remove_parts(dir: &Path, files: &[String]) -> usize {
    let mut n = 0;
    for name in files {
        if fs::remove_file(dir.join(name)).is_ok() {
            n += 1;
        }
    }
    n
}

// ---------------------------------------------------------------- 테스트

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rma300-brain-{tag}-{}", crate::now_unix()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"The quick brown fox jumps over the lazy dog"),
            "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"
        );
        // 여러 번 update 로 나눠 넣어도 같아야 한다(스트리밍 경로)
        let mut h = Sha256::new();
        h.update(&b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"[..20]);
        h.update(&b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"[20..]);
        assert_eq!(
            hex(&h.finish()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 백만 개 'a'
        let mut h = Sha256::new();
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            h.update(&chunk);
        }
        assert_eq!(
            hex(&h.finish()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn default_plan_is_1_5b_fourteen_parts() {
        let p = default_plan();
        assert!(p.is_default);
        assert_eq!(p.parts.len(), 14);
        assert_eq!(p.target, "qwen2.5-1.5b-instruct-q4.rma300");
        assert_eq!(p.expected_sha256, DEFAULT_BRAIN_SHA256);
        assert_eq!(p.total_expected(), DEFAULT_BRAIN_SIZE);
        assert_eq!(
            p.parts.iter().map(|x| x.expected_size).sum::<u64>(),
            DEFAULT_BRAIN_SIZE
        );
        assert!(p.parts[0].url.contains("/download/v1.0.4/"));
        assert!(p.parts[0].url.ends_with(".part01"));
        assert!(p.parts[13].url.ends_with(".part14"));
        assert_eq!(p.parts[13].expected_size, DEFAULT_LAST_PART_BYTES);
        assert_eq!(p.parts[0].file, "qwen2.5-1.5b-instruct-q4.rma300.part01.dl");
        assert_eq!(p.part_name(3), "qwen2.5-1.5b-instruct-q4.rma300.part03.dl");
    }

    #[test]
    fn brain_size_limit_allows_1_5b() {
        assert!(MAX_BRAIN_BYTES >= 2 * 1024 * 1024 * 1024);
        assert!(MAX_BRAIN_BYTES > DEFAULT_BRAIN_SIZE);
    }

    #[test]
    fn presets_pick_15b_or_05b() {
        for key in ["1.5b", "고성능", "15b", "1.5"] {
            let p = plan_for(key).unwrap();
            assert_eq!(p.target, DEFAULT_BRAIN_NAME, "{key}");
            assert_eq!(p.expected_sha256, DEFAULT_BRAIN_SHA256);
        }
        for key in ["0.5b", "경량", "light", "0.5"] {
            let p = plan_for(key).unwrap();
            assert_eq!(p.target, LIGHT_BRAIN_NAME, "{key}");
            assert_eq!(p.expected_sha256, LIGHT_BRAIN_SHA256);
            assert_eq!(p.parts.len(), LIGHT_PART_COUNT);
            assert_eq!(p.total_expected(), LIGHT_BRAIN_SIZE);
        }
        // 경량 뇌는 v1.0.0 5조각 릴리스를 그대로 쓴다.
        let light = plan_for("0.5b").unwrap();
        assert!(light.parts[0].url.contains("/download/v1.0.0/"));
    }

    #[test]
    fn default_plan_part_files_follow_release_names() {
        let p = default_plan();
        assert!(p.is_default);
        assert_eq!(p.parts.len(), DEFAULT_PART_COUNT);
        assert_eq!(p.expected_sha256, DEFAULT_BRAIN_SHA256);
        assert_eq!(p.total_expected(), DEFAULT_BRAIN_SIZE);
        assert_eq!(
            p.parts.iter().map(|x| x.expected_size).sum::<u64>(),
            DEFAULT_BRAIN_SIZE
        );
        assert!(p.parts[0].url.ends_with(".part01"));
        assert!(p.parts[4].url.ends_with(".part05"));
        assert_eq!(p.parts[0].file, "qwen2.5-1.5b-instruct-q4.rma300.part01.dl");
        assert_eq!(p.part_name(3), "qwen2.5-1.5b-instruct-q4.rma300.part03.dl");
    }

    #[test]
    fn empty_input_means_default_brain() {
        assert!(plan_for("   ").unwrap().is_default);
    }

    #[test]
    fn single_part_url_probes_until_404() {
        let p = plan_for("https://h/d/model.rma300.part01").unwrap();
        let pr = p.prober.clone().expect("prober");
        assert_eq!(pr.start, 1);
        assert_eq!(pr.width, 2);
        assert_eq!(pr.base, "https://h/d/model.rma300.part");
        assert_eq!(p.target, "model.rma300");
        assert_eq!(p.part_name(7), "model.rma300.part07.dl");
        assert!(p.parts.is_empty());
        assert!(!p.is_default);
    }

    #[test]
    fn part_url_keeps_start_number_and_width() {
        let p = plan_for("https://h/d/brain.rma300.part07").unwrap();
        let pr = p.prober.clone().expect("prober");
        assert_eq!(pr.start, 7);
        assert_eq!(p.part_name(7), "brain.rma300.part07.dl");
        let p3 = plan_for("https://h/d/brain.rma300.part7").unwrap();
        assert_eq!(p3.prober.clone().unwrap().start, 7);
        assert_eq!(p3.part_width, 2, "한 자리 번호도 01 형식으로 저장");
    }

    #[test]
    fn multiline_and_comma_lists_are_sorted() {
        let p = plan_for(
            "https://h/d/m.rma300.part03\nhttps://h/d/m.rma300.part01, https://h/d/m.rma300.part02",
        )
        .unwrap();
        assert!(p.prober.is_none());
        let idx: Vec<usize> = p.parts.iter().map(|x| x.index).collect();
        assert_eq!(idx, vec![1, 2, 3]);
        assert_eq!(p.parts[2].url, "https://h/d/m.rma300.part03");
        assert_eq!(p.parts[1].file, "m.rma300.part02.dl");
    }

    #[test]
    fn duplicate_and_mixed_urls_are_rejected() {
        assert!(plan_for("https://h/a.rma300.part01\nhttps://h/a.rma300.part01").is_err());
        assert!(plan_for("https://h/a.rma300.part01\nhttps://h/b.rma300").is_err());
        assert!(plan_for("file:///etc/passwd").is_err());
        assert!(plan_for("ftp://h/m.rma300").is_err());
    }

    #[test]
    fn single_rma300_url_is_one_part() {
        let p = plan_for("https://h/d/my-model.rma300").unwrap();
        assert_eq!(p.parts.len(), 1);
        assert_eq!(p.target, "my-model.rma300");
        assert_eq!(p.parts[0].url, "https://h/d/my-model.rma300");
        assert_eq!(p.parts[0].file, "my-model.rma300.part01.dl");
    }

    #[test]
    fn target_name_is_sanitized_and_extension_forced() {
        let p = plan_for("https://h/d/a%20b.weights").unwrap();
        assert_eq!(p.target, "a_20b.weights.rma300");
        let q = plan_for("https://h/d/").err();
        assert!(q.is_some());
    }

    fn write_part(dir: &Path, name: &str, data: &[u8]) -> String {
        fs::write(dir.join(name), data).unwrap();
        name.to_string()
    }

    #[test]
    fn merge_verifies_hash_and_header_then_cleans_parts() {
        let dir = tmpdir("merge-ok");
        let mut full = Vec::new();
        full.extend_from_slice(&MAGIC);
        full.extend_from_slice(&vec![0x11u8; 1000]);
        full.extend_from_slice(&vec![0x22u8; 500]);
        let a = write_part(&dir, "m.rma300.part01.dl", &full[..600]);
        let b = write_part(&dir, "m.rma300.part02.dl", &full[600..]);
        let expected = sha256_bytes(&full);
        let v = merge_parts(
            &dir,
            &[a.clone(), b.clone()],
            "m.rma300",
            &expected,
            full.len() as u64,
        )
        .unwrap();
        assert_eq!(v.size, full.len() as u64);
        assert_eq!(v.sha256, expected);
        assert!(v.magic_ok);
        assert!(Path::new(&v.path).is_file());
        assert_eq!(fs::read(&v.path).unwrap(), full);
        assert!(!dir.join(&a).exists(), "조각은 합친 뒤 지운다");
        assert!(!dir.join(&b).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_rejects_wrong_hash_and_keeps_parts() {
        let dir = tmpdir("merge-bad-hash");
        let mut full = Vec::new();
        full.extend_from_slice(&MAGIC);
        full.extend_from_slice(&vec![7u8; 300]);
        let a = write_part(&dir, "m.rma300.part01.dl", &full);
        let err = merge_parts(&dir, &[a.clone()], "m.rma300", &"00".repeat(32), 0).unwrap_err();
        assert!(err.contains("SHA-256"), "{err}");
        assert!(dir.join(&a).exists(), "실패하면 조각을 남긴다");
        assert!(!dir.join("m.rma300").exists(), "깨진 파일을 남기지 않는다");
        assert!(!dir.join("m.rma300.merging").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_rejects_bad_magic_and_size_mismatch() {
        let dir = tmpdir("merge-bad-magic");
        let a = write_part(&dir, "x.part01.dl", b"NOTRMA300DATA");
        let err = merge_parts(&dir, &[a], "x.rma300", "", 0).unwrap_err();
        assert!(err.contains("RMA300"), "{err}");
        let _ = fs::remove_dir_all(&dir);

        let dir = tmpdir("merge-bad-size");
        let mut full = Vec::new();
        full.extend_from_slice(&MAGIC);
        full.extend_from_slice(&[1u8; 10]);
        let a = write_part(&dir, "y.part01.dl", &full);
        let err = merge_parts(&dir, &[a], "y.rma300", "", 9999).unwrap_err();
        assert!(err.contains("합계"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_picks_unique_name_when_target_exists() {
        let dir = tmpdir("merge-unique");
        let mut full = Vec::new();
        full.extend_from_slice(&MAGIC);
        full.extend_from_slice(&[3u8; 50]);
        fs::write(dir.join("m.rma300"), b"old-model").unwrap();
        let a = write_part(&dir, "m.rma300.part01.dl", &full);
        let v = merge_parts(&dir, &[a], "m.rma300", &sha256_bytes(&full), 0).unwrap();
        assert!(v.path.ends_with("m-2.rma300"), "{}", v.path);
        assert_eq!(fs::read(dir.join("m.rma300")).unwrap(), b"old-model");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_file_reports_matches_and_mismatch() {
        let dir = tmpdir("verify");
        let mut full = Vec::new();
        full.extend_from_slice(&MAGIC);
        full.extend_from_slice(&[9u8; 64]);
        let p = dir.join("v.rma300");
        fs::write(&p, &full).unwrap();
        let v = verify_file(&p, &sha256_bytes(&full), full.len() as u64).unwrap();
        assert_eq!(v.size, full.len() as u64);
        assert!(verify_file(&p, &"ff".repeat(32), 0).is_err());
        assert!(verify_file(&p, "", 1).is_err());
        assert!(verify_file(&dir.join("nope.rma300"), "", 0).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_json_round_trips_fields_app_uses() {
        let j = crate::json::Json::parse(&default_plan().to_json()).unwrap();
        assert_eq!(j.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            j.get("parts").and_then(|v| v.as_arr()).map(|a| a.len()),
            Some(DEFAULT_PART_COUNT)
        );
        assert_eq!(j.get("total_expected").and_then(|v| v.as_i64()), Some(DEFAULT_BRAIN_SIZE as i64));
        let single = crate::json::Json::parse(
            &plan_for("https://h/d/m.rma300.part01").unwrap().to_json(),
        )
        .unwrap();
        assert_eq!(
            single
                .get("prober")
                .and_then(|p| p.get("start"))
                .and_then(|v| v.as_i64()),
            Some(1)
        );
    }
}
