//! 주식 판단 서포트: 시세·지표 컨텍스트를 받아 BUY / HOLD / SELL 3지선다와 근거를 만든다.
//!
//! - 순수 규칙 기반(설명 가능) 스코어링. LLM이 있으면 생성 문장을 덧붙이는 구조로 분리했다.
//! - 기억된 전략(사용자가 학습시킨 규칙)과 결합해 조언 문장을 만든다.
//! - **투자 판단의 최종 책임은 사용자에게 있음**을 항상 명시한다(`disclaimer`).

use crate::json::Json;
use crate::memory::Entry;

#[derive(Debug, Clone, Default)]
pub struct StockContext {
    pub symbol: String,
    pub name: String,
    pub price: f64,
    pub change_pct: f64,
    pub volume_ratio: f64,
    pub rsi14: Option<f64>,
    pub ma5: Option<f64>,
    pub ma20: Option<f64>,
    pub ma60: Option<f64>,
    pub macd_hist: Option<f64>,
    pub foreign_net: Option<f64>,
    pub high_52w: Option<f64>,
    pub low_52w: Option<f64>,
    pub news: Vec<String>,
    pub strategy: Vec<String>,
}

impl StockContext {
    pub fn from_json(j: &Json) -> StockContext {
        let f = |k: &str| j.f64_at(k);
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
        StockContext {
            symbol: s("symbol"),
            name: s("name"),
            price: f("price").unwrap_or(0.0),
            change_pct: f("change_pct").unwrap_or(0.0),
            volume_ratio: f("volume_ratio").unwrap_or(1.0),
            rsi14: f("rsi14"),
            ma5: f("ma5"),
            ma20: f("ma20"),
            ma60: f("ma60"),
            macd_hist: f("macd_hist"),
            foreign_net: f("foreign_net"),
            high_52w: f("high_52w"),
            low_52w: f("low_52w"),
            news: arr("news"),
            strategy: arr("strategy"),
        }
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("symbol", Json::Str(self.symbol.clone()));
        o.set("name", Json::Str(self.name.clone()));
        o.set("price", Json::Num(self.price));
        o.set("change_pct", Json::Num(self.change_pct));
        o.set("volume_ratio", Json::Num(self.volume_ratio));
        if let Some(v) = self.rsi14 {
            o.set("rsi14", Json::Num(v));
        }
        if let Some(v) = self.ma5 {
            o.set("ma5", Json::Num(v));
        }
        if let Some(v) = self.ma20 {
            o.set("ma20", Json::Num(v));
        }
        if let Some(v) = self.ma60 {
            o.set("ma60", Json::Num(v));
        }
        if let Some(v) = self.macd_hist {
            o.set("macd_hist", Json::Num(v));
        }
        o
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Buy,
    Hold,
    Sell,
}

impl Decision {
    pub fn as_str(&self) -> &'static str {
        match self {
            Decision::Buy => "BUY",
            Decision::Hold => "HOLD",
            Decision::Sell => "SELL",
        }
    }
    pub fn ko(&self) -> &'static str {
        match self {
            Decision::Buy => "매수 검토",
            Decision::Hold => "관망",
            Decision::Sell => "매도 검토",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Judgement {
    pub decision: Decision,
    pub score: f64,
    pub confidence: f64,
    pub reasons: Vec<String>,
    pub strategy_notes: Vec<String>,
    pub warnings: Vec<String>,
}

pub const DISCLAIMER: &str =
    "이 판단은 규칙 기반 보조 의견이며 투자 자문이 아닙니다. 최종 결정과 책임은 사용자에게 있습니다.";

fn clip(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

/// 컨텍스트 + (선택) 기억된 전략으로 판단.
pub fn judge(ctx: &StockContext, memories: &[(Entry, f32)]) -> Judgement {
    let mut score = 0f64;
    let mut weight = 0f64;
    let mut reasons: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    // 1) 이동평균 배열 (가격 vs MA20)
    if let Some(ma20) = ctx.ma20.filter(|v| *v > 0.0) {
        let dev = (ctx.price / ma20 - 1.0) * 10.0; // %p → -1..1 스케일(10%p 기준)
        score += clip(dev, -1.0, 1.0) * 1.6;
        weight += 1.6;
        reasons.push(format!(
            "가격이 20일선 대비 {:+.1}% ({})",
            (ctx.price / ma20 - 1.0) * 100.0,
            if ctx.price >= ma20 { "위" } else { "아래" }
        ));
    } else {
        warnings.push("20일 이동평균이 없어 추세 판단이 약합니다".into());
    }

    // 2) 단기/중기 골든·데드 크로스
    if let (Some(m5), Some(m20)) = (ctx.ma5, ctx.ma20) {
        if m20 > 0.0 {
            let gap = (m5 / m20 - 1.0) * 20.0; // 5%p → 1
            score += clip(gap, -1.0, 1.0) * 1.2;
            weight += 1.2;
            if m5 > m20 {
                reasons.push("5일선이 20일선 위(단기 상승 배열)".into());
            } else {
                reasons.push("5일선이 20일선 아래(단기 하락 배열)".into());
            }
        }
    }

    // 3) RSI
    if let Some(rsi) = ctx.rsi14 {
        let s = if rsi >= 70.0 {
            -((rsi - 70.0) / 30.0).min(1.0) - 0.3
        } else if rsi <= 30.0 {
            ((30.0 - rsi) / 30.0).min(1.0) + 0.3
        } else {
            (50.0 - rsi) / 40.0
        };
        score += clip(s, -1.0, 1.0) * 1.0;
        weight += 1.0;
        reasons.push(format!("RSI14 {rsi:.1} ({})", if rsi >= 70.0 {
            "과매수"
        } else if rsi <= 30.0 {
            "과매도"
        } else {
            "중립"
        }));
    }

    // 4) MACD 히스토그램
    if let Some(h) = ctx.macd_hist {
        let scaled = clip(h / (ctx.price.max(1.0) * 0.01), -1.0, 1.0);
        score += scaled * 0.8;
        weight += 0.8;
        reasons.push(format!(
            "MACD 히스토그램 {h:.3} ({})",
            if h >= 0.0 { "양전환/상승" } else { "음전환/하락" }
        ));
    }

    // 5) 당일 등락 + 거래량
    let chg = clip(ctx.change_pct / 5.0, -1.0, 1.0);
    score += chg * 0.6;
    weight += 0.6;
    if ctx.change_pct.abs() >= 0.5 {
        reasons.push(format!("당일 등락 {:+.2}%", ctx.change_pct));
    }
    if ctx.volume_ratio >= 1.5 {
        let s = if ctx.change_pct >= 0.0 { 1.0 } else { -1.0 };
        score += s * 0.5;
        weight += 0.5;
        reasons.push(format!(
            "거래량이 평균의 {:.1}배 ({})",
            ctx.volume_ratio,
            if ctx.change_pct >= 0.0 { "상승 동반" } else { "하락 동반" }
        ));
    } else if ctx.volume_ratio < 0.6 {
        warnings.push("거래량이 평균보다 적어 신호 신뢰도가 낮습니다".into());
    }

    // 6) 외국인/기관 수급
    if let Some(f) = ctx.foreign_net {
        let s = clip(f.signum(), -1.0, 1.0) * (f.abs() / (ctx.price.max(1.0) * 1e6)).min(1.0);
        score += s * 0.4;
        weight += 0.4;
        reasons.push(format!(
            "외국인 순매수 {}",
            if f >= 0.0 { "우위" } else { "순매도" }
        ));
    }

    // 7) 52주 위치 (과열/침체)
    if let (Some(hi), Some(lo)) = (ctx.high_52w, ctx.low_52w) {
        if hi > lo {
            let pos = (ctx.price - lo) / (hi - lo); // 0..1
            if pos > 0.95 {
                score -= 0.3;
                weight += 0.3;
                reasons.push("52주 신고가 부근(차익실현 압력 가능)".into());
            } else if pos < 0.1 {
                score += 0.2;
                weight += 0.2;
                reasons.push("52주 저점 부근(낙폭 과대)".into());
            }
        }
    }

    let norm = if weight > 0.0 { score / weight } else { 0.0 };
    let decision = if norm >= 0.18 {
        Decision::Buy
    } else if norm <= -0.18 {
        Decision::Sell
    } else {
        Decision::Hold
    };
    let confidence = (0.5 + norm.abs() * 0.5).min(0.95);

    if weight < 1.0 {
        warnings.push("지표가 부족해 판단 신뢰도가 낮습니다".into());
        reasons.push("입력된 지표가 거의 없어 관망을 권합니다".into());
    }

    // 기억된 전략 노트 결합
    let mut strategy_notes = Vec::new();
    for (e, sc) in memories.iter().take(3) {
        if *sc <= 0.4 {
            continue;
        }
        let text = if !e.summary.is_empty() {
            format!("{}: {}", e.title, e.summary)
        } else {
            e.title.clone()
        };
        strategy_notes.push(format!("기억된 전략 — {text}"));
    }
    for s in &ctx.strategy {
        let t = s.trim();
        if !t.is_empty() {
            strategy_notes.push(format!("앱 설정 전략 — {t}"));
        }
    }
    for n in ctx.news.iter().take(3) {
        if !n.trim().is_empty() {
            strategy_notes.push(format!("뉴스 — {}", n.trim()));
        }
    }

    if match decision {
        Decision::Buy => true,
        Decision::Sell => true,
        Decision::Hold => false,
    } && !strategy_notes
        .iter()
        .any(|s| s.contains("손절") || s.contains("비중") || s.contains("분할"))
    {
        warnings.push("손절가·분할 매수 규칙을 함께 정해 두면 좋습니다".into());
    }

    Judgement {
        decision,
        score: norm,
        confidence,
        reasons,
        strategy_notes,
        warnings,
    }
}

impl Judgement {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("decision", Json::Str(self.decision.as_str().into()));
        o.set("decision_ko", Json::Str(self.decision.ko().into()));
        o.set("score", Json::Num(self.score));
        o.set("confidence", Json::Num(self.confidence));
        o.set(
            "reasons",
            Json::Arr(self.reasons.iter().map(|s| Json::Str(s.clone())).collect()),
        );
        o.set(
            "strategy_notes",
            Json::Arr(
                self.strategy_notes
                    .iter()
                    .map(|s| Json::Str(s.clone()))
                    .collect(),
            ),
        );
        o.set(
            "warnings",
            Json::Arr(self.warnings.iter().map(|s| Json::Str(s.clone())).collect()),
        );
        o.set("disclaimer", Json::Str(DISCLAIMER.into()));
        o
    }

    pub fn format_text(&self, ctx: &StockContext) -> String {
        let name = if ctx.name.is_empty() {
            ctx.symbol.clone()
        } else {
            format!("{} ({})", ctx.name, ctx.symbol)
        };
        let mut s = format!("{name} 판단: {} / 신뢰도 {:.0}%\n", self.decision.ko(), self.confidence * 100.0);
        s.push_str(&format!("점수 {:+.2} (양수=매수 우위)\n", self.score));
        if !self.reasons.is_empty() {
            s.push_str("\n근거\n");
            for r in &self.reasons {
                s.push_str(&format!("· {r}\n"));
            }
        }
        if !self.strategy_notes.is_empty() {
            s.push_str("\n함께 볼 것\n");
            for r in &self.strategy_notes {
                s.push_str(&format!("· {r}\n"));
            }
        }
        if !self.warnings.is_empty() {
            s.push_str("\n주의\n");
            for r in &self.warnings {
                s.push_str(&format!("· {r}\n"));
            }
        }
        s.push('\n');
        s.push_str(DISCLAIMER);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bull() -> StockContext {
        StockContext {
            symbol: "005930".into(),
            name: "삼성전자".into(),
            price: 82000.0,
            change_pct: 2.5,
            volume_ratio: 1.8,
            rsi14: Some(58.0),
            ma5: Some(81000.0),
            ma20: Some(78000.0),
            ma60: Some(74000.0),
            macd_hist: Some(320.0),
            foreign_net: Some(5.0e9),
            ..Default::default()
        }
    }

    fn bear() -> StockContext {
        StockContext {
            symbol: "035720".into(),
            name: "카카오".into(),
            price: 38000.0,
            change_pct: -3.0,
            volume_ratio: 1.7,
            rsi14: Some(78.0),
            ma5: Some(40000.0),
            ma20: Some(43000.0),
            macd_hist: Some(-280.0),
            foreign_net: Some(-3.0e9),
            ..Default::default()
        }
    }

    #[test]
    fn uptrend_is_buy() {
        let j = judge(&bull(), &[]);
        assert_eq!(j.decision, Decision::Buy, "{:?} {:?}", j.score, j.reasons);
        assert!(j.confidence > 0.5);
        assert!(j.reasons.iter().any(|r| r.contains("20일선")));
        let t = j.format_text(&bull());
        assert!(t.contains("매수 검토"));
        assert!(t.contains("투자 자문이 아닙니다"));
    }

    #[test]
    fn downtrend_overbought_is_sell() {
        let j = judge(&bear(), &[]);
        assert_eq!(j.decision, Decision::Sell, "{:?} {:?}", j.score, j.reasons);
        assert!(j.reasons.iter().any(|r| r.contains("과매수")));
    }

    #[test]
    fn missing_indicators_hold_with_warning() {
        let ctx = StockContext {
            symbol: "X".into(),
            price: 1000.0,
            volume_ratio: 1.0,
            ..Default::default()
        };
        let j = judge(&ctx, &[]);
        assert_eq!(j.decision, Decision::Hold);
        assert!(!j.warnings.is_empty());
    }

    #[test]
    fn memory_strategy_is_included() {
        let e = Entry {
            title: "내 매매 원칙".into(),
            summary: "거래량 2배 이상일 때만 분할 매수, -5% 손절".into(),
            ..Default::default()
        };
        let j = judge(&bull(), &[(e, 1.2)]);
        assert!(j.strategy_notes.iter().any(|s| s.contains("분할 매수")));
    }

    #[test]
    fn json_roundtrip() {
        let j = judge(&bull(), &[]);
        let s = j.to_json().dumps();
        let v = Json::parse(&s).unwrap();
        assert_eq!(v.get("decision").unwrap().as_str(), Some("BUY"));
        assert!(v.get("disclaimer").unwrap().as_str().unwrap().len() > 10);
    }
}
