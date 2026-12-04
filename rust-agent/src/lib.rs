//! My-agent-300 엔진 (순수 러스트, `std` only, 외부 크레이트 0개)
//!
//! 구성
//! - [`quant`]      : INT4 블록(Q4_0 유사) / INT8 / FP32 역양자화
//! - [`tokenizer`]  : 바이트 레벨 BPE (`encode`/`decode`)
//! - [`model`]      : `.rma300` 포맷 로더, Decoder-only Transformer (RoPE/RMSNorm/GQA/SwiGLU/KV-Cache)
//! - [`sampler`]    : temperature / top-k / top-p
//! - [`memory`]     : 영구 기억 저장소 + BM25/바이그램 검색 + 성장 통계
//! - [`profile`]    : 대화에서 배우는 이름·호칭·규칙 프로필(`profile.json`)
//! - [`adapter`]    : 순수 러스트 LoRA 출력 어댑터(`adapter.rmalora`) 학습·저장·적용
//! - [`naver_learn`]: 네이버 검색 HTML 수집/사실 추출/학습
//! - [`tools`]      : 도구 디스패처 (외부 앱·CLI·JNI 공용 JSON 인터페이스)
//! - [`stock_support`] : 주식 판단 서포트 (BUY/HOLD/SELL + 근거)
//! - [`brain`]      : 기본 뇌 조각 다운로드 계획·병합·SHA-256 무결성 검증
//! - [`ffi`]        : C ABI (`cdylib`/`staticlib`), 안드로이드 JNI는 C 셰임 경유

pub mod json;
pub mod quant;
pub mod tokenizer;
pub mod model;
pub mod sampler;
pub mod memory;
pub mod profile;
pub mod adapter;
pub mod naver_learn;
pub mod rng;
pub mod tools;
pub mod stock_support;
pub mod brain;
pub mod ffi;

use std::fmt;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Format(String),
    Missing(String),
    Http(String),
    Unsupported(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Format(s) => write!(f, "format: {s}"),
            Error::Missing(s) => write!(f, "missing: {s}"),
            Error::Http(s) => write!(f, "http: {s}"),
            Error::Unsupported(s) => write!(f, "unsupported: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// 현재 시각(유닉스 초). 외부 크레이트 없이 `SystemTime`만 사용한다.
pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
