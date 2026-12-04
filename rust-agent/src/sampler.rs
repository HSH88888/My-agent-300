//! 샘플링: temperature / top-k / top-p. 결정론적 RNG로 재현 가능.

use crate::rng::Rng;

#[derive(Debug, Clone, Copy)]
pub struct GenParams {
    pub max_new: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub repetition_penalty: f32,
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams {
            // 작은 모델은 답이 길어지면 같은 말을 되풀이하거나 문장 중간에서 끊긴다.
            // 200토큰 + 낮은 온도 + 강한 반복 패널티가 한국어 두세 문단을 끝까지 잇는다.
            max_new: 200,
            temperature: 0.28,
            top_k: 20,
            top_p: 0.85,
            seed: 0xC0FFEE,
            repetition_penalty: 1.22,
        }
    }
}

/// 반복 패널티를 볼 최근 생성 토큰 수. 이보다 오래된 토큰은 다시 나와도 자연스럽다.
pub const REP_PENALTY_WINDOW: usize = 48;

/// 최근 생성 토큰들에 반복 패널티를 적용한다(로짓을 제자리에서 바꾼다).
///
/// 값이 양수인 로짓은 나누고, 음수인 로짓은 곱한다 — 같은 토큰이 다시 나올 확률을 낮춘다.
/// 같은 토큰이 창 안에 여러 번 있어도 한 번만 적용한다(과도한 억제 방지).
pub fn apply_repetition_penalty(logits: &mut [f32], recent: &[u32], penalty: f32) {
    if !(penalty > 0.0) || (penalty - 1.0).abs() < f32::EPSILON || recent.is_empty() {
        return;
    }
    let n = recent.len().min(REP_PENALTY_WINDOW);
    let window = &recent[recent.len() - n..];
    for (k, &t) in window.iter().enumerate() {
        let i = t as usize;
        if i >= logits.len() || window[..k].contains(&t) {
            continue;
        }
        logits[i] = if logits[i] > 0.0 {
            logits[i] / penalty
        } else {
            logits[i] * penalty
        };
    }
}

/// 로짓을 온도/탑k/탑p로 확률분포로 바꾸고 하나를 뽑는다.
pub fn sample(logits: &[f32], p: &GenParams, rng: &mut Rng) -> u32 {
    let n = logits.len();
    if n == 0 {
        return 0;
    }
    let temp = if p.temperature <= 0.0 { 1.0 } else { p.temperature };

    // top-k 후보 선택
    let k = if p.top_k == 0 || p.top_k >= n { n } else { p.top_k };
    let mut idx: Vec<usize> = (0..n).collect();
    if k < n {
        idx.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        idx.truncate(k);
    }

    // softmax (온도 적용, 안정화)
    let maxl = idx
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = idx
        .iter()
        .map(|&i| (i, ((logits[i] - maxl) / temp).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, v)| *v).sum();
    if !(sum > 0.0) {
        return idx[0] as u32;
    }
    for e in probs.iter_mut() {
        e.1 /= sum;
    }

    // top-p (nucleus): 확률 내림차순으로 누적
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_p = p.top_p.clamp(0.0, 1.0);
    let mut kept = Vec::new();
    let mut acc = 0f32;
    for (i, pr) in probs.iter() {
        kept.push((*i, *pr));
        acc += *pr;
        if acc >= top_p && !kept.is_empty() {
            break;
        }
    }
    let sum2: f32 = kept.iter().map(|(_, v)| *v).sum();
    if !(sum2 > 0.0) {
        return kept[0].0 as u32;
    }
    let r = rng.next_f32() * sum2;
    let mut c = 0f32;
    for (i, pr) in kept.iter() {
        c += *pr;
        if r <= c {
            return *i as u32;
        }
    }
    kept.last().map(|(i, _)| *i as u32).unwrap_or(0)
}

/// greedy (테스트/디버그용)
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_one_is_greedy() {
        let logits = vec![0.1f32, 5.0, 0.2, -1.0];
        let p = GenParams {
            top_k: 1,
            temperature: 1.0,
            ..Default::default()
        };
        let mut rng = Rng::new(1);
        for _ in 0..20 {
            assert_eq!(sample(&logits, &p, &mut rng), 1);
        }
        assert_eq!(argmax(&logits), 1);
    }

    #[test]
    fn distribution_respects_low_temperature() {
        let logits = vec![3.0f32, 2.9, 0.0];
        let p = GenParams {
            temperature: 0.01,
            top_k: 0,
            top_p: 1.0,
            ..Default::default()
        };
        let mut rng = Rng::new(9);
        let mut counts = [0usize; 3];
        for _ in 0..200 {
            counts[sample(&logits, &p, &mut rng) as usize] += 1;
        }
        assert!(counts[0] > 190, "{counts:?}");
    }

    #[test]
    fn top_p_restricts_support() {
        let logits = vec![5.0f32, 0.0, 0.0, 0.0];
        let p = GenParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
            ..Default::default()
        };
        let mut rng = Rng::new(3);
        for _ in 0..50 {
            assert_eq!(sample(&logits, &p, &mut rng), 0);
        }
    }

    #[test]
    fn repetition_penalty_lowers_recent_tokens_once() {
        let mut logits = vec![4.0f32, 2.0, -1.0, 0.5];
        // 1번 토큰이 창 안에 두 번 있어도 한 번만 나눈다.
        apply_repetition_penalty(&mut logits, &[1, 1, 2], 1.2);
        assert!((logits[1] - 2.0 / 1.2).abs() < 1e-6, "{logits:?}");
        // 음수 로짓은 곱해서 더 작게(덜 선호) 만든다.
        assert!((logits[2] - (-1.2)).abs() < 1e-6, "{logits:?}");
        // 창에 없는 토큰은 그대로
        assert!((logits[0] - 4.0).abs() < 1e-6);
        assert!((logits[3] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn repetition_penalty_uses_only_the_recent_window() {
        // 창(48)보다 오래된 7번은 잊고, 창 안의 0번만 깎는다.
        let mut logits = vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let recent: Vec<u32> = std::iter::once(7)
            .chain(std::iter::repeat(0).take(REP_PENALTY_WINDOW))
            .collect();
        apply_repetition_penalty(&mut logits, &recent, 2.0);
        assert!((logits[0] - 0.5).abs() < 1e-6, "{logits:?}");
        assert!((logits[7] - 1.0).abs() < 1e-6, "창 밖은 그대로: {logits:?}");
    }

    #[test]
    fn defaults_are_tuned_for_small_models() {
        let p = GenParams::default();
        assert_eq!(p.max_new, 200);
        assert!((p.temperature - 0.28).abs() < 1e-6);
        assert_eq!(p.top_k, 20);
        assert!((p.top_p - 0.85).abs() < 1e-6);
        assert!((p.repetition_penalty - 1.22).abs() < 1e-6);
    }

    #[test]
    fn deterministic_with_seed() {
        let logits = vec![1.0f32, 1.0, 1.0, 1.0];
        let p = GenParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            ..Default::default()
        };
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        let sa: Vec<u32> = (0..50).map(|_| sample(&logits, &p, &mut a)).collect();
        let sb: Vec<u32> = (0..50).map(|_| sample(&logits, &p, &mut b)).collect();
        assert_eq!(sa, sb);
    }
}
