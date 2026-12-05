package com.hsh.myagent300;

import java.util.Locale;

/**
 * `[스스로 성장]` 주기·백오프·알림 문구 정책 (순수 자바, 단위 테스트 대상).
 *
 * <p>서비스({@link SelfGrowService})가 화면·안드로이드 API 없이도 같은 규칙을 쓰도록
 * 계산만 따로 둔다. 기본 주기는 5분이고, 실패(429·네트워크·차단 등)가 이어지면
 * 2배씩 늘려 최대 1시간까지 물러난다. 성공하면 곧바로 기본 주기로 돌아온다.
 */
public final class SelfGrowPolicy {

    /** 설정에서 고를 수 있는 주기(분). */
    public static final int[] PERIODS_MIN = {3, 5, 15, 30};
    public static final int DEFAULT_PERIOD_MIN = 5;

    /** 실패가 이어질 때 두 배로 미루는 최대 횟수(5분 → 80분이 아니라 1시간 상한). */
    static final int MAX_DOUBLINGS = 4;
    /** 아무리 오래 실패해도 한 시간에 한 번은 다시 시도한다. */
    static final long MAX_BACKOFF_MS = 60L * 60L * 1000L;

    private SelfGrowPolicy() {
    }

    public static int normalizePeriod(int minutes) {
        for (int p : PERIODS_MIN) {
            if (p == minutes) {
                return p;
            }
        }
        return DEFAULT_PERIOD_MIN;
    }

    public static long periodMs(int minutes) {
        return normalizePeriod(minutes) * 60_000L;
    }

    /** 다음 시도까지 기다릴 시간. 실패 0회면 기본 주기, 이어지면 지수 백오프. */
    public static long nextDelayMs(int periodMin, int consecutiveFailures) {
        long base = periodMs(periodMin);
        int doublings = Math.max(0, Math.min(consecutiveFailures, MAX_DOUBLINGS));
        long delay = base << doublings;
        return Math.min(delay, MAX_BACKOFF_MS);
    }

    /** "5분" / "30분" */
    public static String periodLabel(int minutes) {
        return normalizePeriod(minutes) + "분";
    }

    /** "3분 / 5분 / 15분 / 30분" */
    public static String periodListLabel() {
        StringBuilder sb = new StringBuilder();
        for (int p : PERIODS_MIN) {
            if (sb.length() > 0) {
                sb.append(" / ");
            }
            sb.append(periodLabel(p));
        }
        return sb.toString();
    }

    /**
     * 알림·상태줄 문구.
     *
     * <p>예: {@code 🌱 스스로 성장 중 · 기억 12건 · LoRA 96스텝 (loss 0.412) · 방금: 양자컴퓨터}
     * LoRA 학습이 아직 없으면(모델 없음) 스텝·loss 자리를 빼고 기억만 보여 준다.
     */
    public static String notificationText(long memories, long adapterSteps, double loss,
                                          String lastTopic, boolean duplicate) {
        StringBuilder sb = new StringBuilder("🌱 스스로 성장 중");
        sb.append(" · 기억 ").append(Math.max(0, memories)).append("건");
        if (adapterSteps > 0) {
            sb.append(" · LoRA ").append(adapterSteps).append("스텝");
            if (loss > 0 && !Double.isNaN(loss)) {
                sb.append(" (loss ").append(String.format(Locale.KOREA, "%.3f", loss)).append(")");
            }
        }
        String topic = lastTopic == null ? "" : lastTopic.trim();
        sb.append(" · 방금: ").append(topic.isEmpty() ? "—" : topic);
        if (duplicate) {
            sb.append(" (이미 아는 주제)");
        }
        return sb.toString();
    }

    /** 실패 상태 문구. 다음 시도를 분 단위로 알려 준다. */
    public static String failureText(String reason, int consecutiveFailures, int periodMin) {
        String r = reason == null ? "" : reason.replace('\n', ' ').trim();
        if (r.length() > 80) {
            r = r.substring(0, 80) + "…";
        }
        long waitMin = Math.max(1, nextDelayMs(periodMin, consecutiveFailures) / 60_000L);
        return "⚠ 스스로 성장 대기 · " + (r.isEmpty() ? "오류" : r) + " · " + waitMin + "분 뒤 다시";
    }
}
