//! 순수 러스트 바이트 레벨 BPE 토크나이저 (GPT-2/Qwen 계열 방식).
//!
//! `.rma300` 파일에는 어휘가 **원시 바이트**로 저장된다(변환기가 GPT-2식
//! "byte↔unicode" 표기를 풀어서 기록). 따라서 여기서는 유니코드 매핑 없이
//! 바로 바이트로 BPE를 돌린다.
//!
//! 전처리 분할은 GPT-2 정규식을 근사한 것이다(정규식 크레이트 없이 문자 분류로 구현).
//! 완전한 정규식 동등성은 아니며, README에 근사임을 명시한다.

use crate::json::Json;
use crate::Result;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Space,
    Letter,
    Digit,
    Punct,
}

fn kind_of(c: char) -> Kind {
    if c.is_whitespace() {
        Kind::Space
    } else if c.is_alphabetic() {
        Kind::Letter
    } else if c.is_numeric() {
        Kind::Digit
    } else {
        Kind::Punct
    }
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub vbytes: Vec<Vec<u8>>,
    pub vidx: HashMap<Vec<u8>, u32>,
    pub merges: Vec<(Vec<u8>, Vec<u8>)>,
    pub rank: HashMap<(Vec<u8>, Vec<u8>), usize>,
    /// BPE 병합 대상에서 제외되는 특수 토큰 (문자열 → id)
    pub special: Vec<(Vec<u8>, u32)>,
}

impl Tokenizer {
    pub fn new(vocab: Vec<Vec<u8>>, merges: Vec<(Vec<u8>, Vec<u8>)>) -> Tokenizer {
        let mut vidx = HashMap::with_capacity(vocab.len() * 2);
        for (i, v) in vocab.iter().enumerate() {
            vidx.entry(v.clone()).or_insert(i as u32);
        }
        let mut rank = HashMap::with_capacity(merges.len() * 2);
        for (i, m) in merges.iter().enumerate() {
            rank.entry(m.clone()).or_insert(i);
        }
        Tokenizer {
            vbytes: vocab,
            vidx,
            merges,
            rank,
            special: Vec::new(),
        }
    }

    pub fn with_special(mut self, specials: &[(Vec<u8>, u32)]) -> Tokenizer {
        self.special = specials.to_vec();
        self.sort_special();
        self
    }

    fn sort_special(&mut self) {
        // 긴 특수 토큰부터 매칭 (예: <|im_start|> vs <|im|>)
        self.special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    }

    pub fn vocab_size(&self) -> usize {
        self.vbytes.len()
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.vbytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// 텍스트 → 토큰 id 열. 특수 토큰은 그대로 통과시킨다.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            if let Some((sp, id)) = self
                .special
                .iter()
                .find(|(s, _)| !s.is_empty() && bytes[i..].starts_with(s))
            {
                out.push(*id);
                i += sp.len();
                continue;
            }
            // 다음 특수 토큰 위치까지 잘라서 처리
            let mut end = bytes.len();
            for (s, _) in &self.special {
                if s.is_empty() {
                    continue;
                }
                if let Some(p) = find_sub(&bytes[i..], s) {
                    if i + p < end {
                        end = i + p;
                    }
                }
            }
            let chunk = &bytes[i..end];
            let s = String::from_utf8_lossy(chunk);
            for piece in pre_tokenize(&s) {
                out.extend(self.bpe(&piece));
            }
            i = end;
        }
        out
    }

    /// 한 조각(문자열)을 BPE로 토큰화.
    fn bpe(&self, piece: &str) -> Vec<u32> {
        let mut syms: Vec<Vec<u8>> = piece.bytes().map(|b| vec![b]).collect();
        if syms.is_empty() {
            return Vec::new();
        }
        loop {
            let mut best: Option<(usize, usize)> = None; // (rank, pos)
            for i in 0..syms.len().saturating_sub(1) {
                let key = (syms[i].clone(), syms[i + 1].clone());
                if let Some(&r) = self.rank.get(&key) {
                    if best.map(|(br, _)| r < br).unwrap_or(true) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, pos)) = best else { break };
            let right = syms.remove(pos + 1);
            syms[pos].extend_from_slice(&right);
        }
        syms.into_iter()
            .filter_map(|s| self.vidx.get(&s).copied())
            .collect()
    }

    /// 토큰 id 열 → 문자열 (UTF-8 손실 허용).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut buf = Vec::new();
        for &id in ids {
            buf.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&buf).to_string()
    }

    pub fn id_of(&self, s: &str) -> Option<u32> {
        self.vidx.get(s.as_bytes()).copied()
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        let vocab: Vec<Json> = self
            .vbytes
            .iter()
            .map(|b| Json::Str(String::from_utf8_lossy(b).to_string()))
            .collect();
        o.set("vocab", Json::Arr(vocab));
        let merges: Vec<Json> = self
            .merges
            .iter()
            .map(|(a, b)| {
                let mut s = String::from_utf8_lossy(a).to_string();
                s.push(' ');
                s.push_str(&String::from_utf8_lossy(b));
                Json::Str(s)
            })
            .collect();
        o.set("merges", Json::Arr(merges));
        o
    }
}

fn find_sub(h: &[u8], n: &[u8]) -> Option<usize> {
    if n.is_empty() || n.len() > h.len() {
        return None;
    }
    (0..=h.len() - n.len()).find(|&i| &h[i..i + n.len()] == n)
}

/// GPT-2 `'s|'t|'re|...| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+` 근사.
pub fn pre_tokenize(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let k = kind_of(c);
        if k == Kind::Space {
            let mut j = i;
            while j < chars.len() && kind_of(chars[j]) == Kind::Space {
                j += 1;
            }
            let run = j - i;
            if run == 1 && j < chars.len() {
                // " 단어" 처럼 공백 하나가 다음 조각에 붙는다
                let nk = kind_of(chars[j]);
                let mut e = j;
                while e < chars.len() && kind_of(chars[e]) == nk {
                    e += 1;
                }
                out.push(chars[i..e].iter().collect());
                i = e;
            } else {
                out.push(chars[i..j].iter().collect());
                i = j;
            }
            continue;
        }
        // 아포스트로피 축약형 ('s, 't, ...) 은 그대로 한 덩어리로 둔다
        let mut e = i;
        while e < chars.len() && kind_of(chars[e]) == k {
            e += 1;
        }
        out.push(chars[i..e].iter().collect());
        i = e;
    }
    out
}

/// `.rma300` 로더가 쓰는 토크나이저 역직렬화 헬퍼용: 확장자 없는 단순 생성기(테스트/CLI).
impl Tokenizer {
    pub fn identity_from(ids: &[u32], bytes: Vec<Vec<u8>>) -> Result<Tokenizer> {
        if bytes.len() != ids.len() {
            return Err(crate::Error::Format("vocab size mismatch".into()));
        }
        Ok(Tokenizer::new(bytes, Vec::new()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Tokenizer {
        let mut vocab: Vec<Vec<u8>> = (0u16..256).map(|b| vec![b as u8]).collect();
        // 병합 토큰 추가
        let add = |s: &str, vocab: &mut Vec<Vec<u8>>| vocab.push(s.as_bytes().to_vec());
        add("th", &mut vocab);
        add("the", &mut vocab);
        add("he", &mut vocab);
        add("hell", &mut vocab);
        add("hello", &mut vocab);
        let merges = vec![
            (b"t".to_vec(), b"h".to_vec()),
            (b"th".to_vec(), b"e".to_vec()),
            (b"h".to_vec(), b"e".to_vec()),
            (b"hell".to_vec(), b"o".to_vec()),
        ];
        Tokenizer::new(vocab, merges)
    }

    #[test]
    fn merges_apply_by_rank() {
        let t = toy();
        let ids = t.encode("the");
        assert_eq!(ids.len(), 1);
        assert_eq!(t.decode(&ids), "the");
        assert_eq!(t.token_bytes(ids[0]), b"the".to_vec());
    }

    #[test]
    fn encode_decode_roundtrip_various() {
        let t = toy();
        for s in [
            "hello the world",
            "한글 테스트 123",
            "a b  c",
            "the\nhello!",
            "  leading",
        ] {
            let ids = t.encode(s);
            assert_eq!(t.decode(&ids), s, "roundtrip failed for {s:?}");
        }
    }

    #[test]
    fn special_tokens_pass_through() {
        let mut vocab: Vec<Vec<u8>> = (0u16..256).map(|b| vec![b as u8]).collect();
        vocab.push(b"<|im_start|>".to_vec());
        vocab.push(b"<|im_end|>".to_vec());
        let sid = (vocab.len() - 2) as u32;
        let t = Tokenizer::new(vocab, Vec::new())
            .with_special(&[(b"<|im_start|>".to_vec(), sid), (b"<|im_end|>".to_vec(), sid + 1)]);
        let ids = t.encode("<|im_start|>hi<|im_end|>");
        assert_eq!(ids[0], sid);
        assert_eq!(*ids.last().unwrap(), sid + 1);
        assert_eq!(t.decode(&ids), "<|im_start|>hi<|im_end|>");
    }

    #[test]
    fn pre_tokenize_keeps_leading_space_with_word() {
        let p = pre_tokenize("hello world");
        assert_eq!(p, vec!["hello".to_string(), " world".to_string()]);
        let p2 = pre_tokenize("a   b");
        assert_eq!(p2, vec!["a".to_string(), "   ".to_string(), "b".to_string()]);
    }

    #[test]
    fn unknown_bytes_do_not_panic() {
        let t = toy();
        let ids = t.encode("😀 emoji");
        // 4바이트 이모지는 바이트 토큰으로 남는다
        assert!(!ids.is_empty());
        assert_eq!(t.decode(&ids), "😀 emoji");
    }
}
