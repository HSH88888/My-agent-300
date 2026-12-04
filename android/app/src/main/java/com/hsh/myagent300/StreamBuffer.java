package com.hsh.myagent300;

import java.util.Locale;

/**
 * 스트리밍 응답 조각을 이어 붙이고, 생성된 토큰 수와 초당 토큰 속도(tok/s)를 잰다.
 *
 * <p>엔진(JNI)은 완성된 UTF-8 조각만 {@code onToken} 으로 넘기므로 여기서는 그대로 붙이면 된다.
 * {@code onToken} 은 작업 스레드에서, 화면 갱신은 메인 스레드에서 일어나므로 두 쪽이 같은
 * 버퍼를 동시에 만지지 않도록 메서드를 동기화한다.
 *
 * <p>속도는 첫 토큰이 도착한 순간부터 지금까지 걸린 시간으로 잰다(프롬프트 처리·모델 로드
 * 시간은 빼고 생성 속도만 보이도록). 토큰이 하나뿐이면 잴 구간이 없으므로 스트리밍을
 * 시작한 순간부터 잰다. 시간은 {@link Clock} 으로 주입할 수 있어 단위 테스트에서 가짜 시계를 쓴다.
 */
public final class StreamBuffer {

    /** 경과 시간 측정용 시계(단위: 밀리초). 단위 테스트에서 가짜 시계를 넣는다. */
    public interface Clock {
        long nowMillis();
    }

    private final Clock clock;
    private final StringBuilder text = new StringBuilder();
    private int tokens;
    private long startedAt;
    private long firstTokenAt;
    private boolean hasFirstToken;

    public StreamBuffer() {
        this(null);
    }

    public StreamBuffer(Clock clock) {
        this.clock = clock != null ? clock : System::currentTimeMillis;
        this.startedAt = this.clock.nowMillis();
    }

    /** 스트리밍 시작(질문을 엔진에 넘기는 순간)을 다시 표시한다. */
    public synchronized void start() {
        this.startedAt = clock.nowMillis();
        this.firstTokenAt = 0L;
        this.hasFirstToken = false;
    }

    /** 조각을 붙이고 토큰 수를 하나 올린다. 빈 조각은 무시한다. */
    public synchronized void append(String chunk) {
        if (chunk == null || chunk.isEmpty()) {
            return;
        }
        if (!hasFirstToken) {
            hasFirstToken = true;
            firstTokenAt = clock.nowMillis();
        }
        text.append(chunk);
        tokens++;
    }

    public synchronized String text() {
        return text.toString();
    }

    public synchronized int count() {
        return tokens;
    }

    public synchronized boolean isEmpty() {
        return text.length() == 0;
    }

    /**
     * 지금까지의 초당 토큰 수. 토큰이 없으면 0.
     *
     * <p>토큰이 2개 이상이면 첫 토큰 이후 구간으로, 1개면 스트리밍 시작 이후 구간으로 잰다.
     */
    public synchronized double tokensPerSecond() {
        if (tokens <= 0) {
            return 0.0;
        }
        long from = tokens > 1 && hasFirstToken ? firstTokenAt : startedAt;
        long elapsedMs = clock.nowMillis() - from;
        if (elapsedMs <= 0L) {
            return 0.0;
        }
        return tokens / (elapsedMs / 1000.0);
    }

    /** 생성 중 상태줄. 예: {@code 답변 생성 중… (14토큰 · 6.2 tok/s)} (토큰이 없으면 속도 생략) */
    public synchronized String progressLabel() {
        if (tokens <= 0) {
            return "답변 생성 중…";
        }
        return progress(tokens, tokensPerSecond());
    }

    /** 생성 완료 후 메타 줄. 예: {@code 14토큰 · 6.2 tok/s} */
    public synchronized String summary() {
        return summary(tokens, tokensPerSecond());
    }

    /** 상태줄 문구. 예: {@code 답변 생성 중… (14토큰 · 6.2 tok/s)} */
    public static String progress(int tokens, double tokensPerSecond) {
        return "답변 생성 중… (" + tokens + "토큰 · " + rate(tokensPerSecond) + " tok/s)";
    }

    /** 생성 완료 메타. 예: {@code 14토큰 · 6.2 tok/s} */
    public static String summary(int tokens, double tokensPerSecond) {
        return tokens + "토큰 · " + rate(tokensPerSecond) + " tok/s";
    }

    /** 소수 한 자리 속도 문자열(로캘과 무관하게 점 소수점). 아주 큰 값은 정수로 줄인다. */
    public static String rate(double tokensPerSecond) {
        if (tokensPerSecond <= 0.0 || Double.isNaN(tokensPerSecond) || Double.isInfinite(tokensPerSecond)) {
            return "0.0";
        }
        if (tokensPerSecond >= 1000.0) {
            return String.format(Locale.US, "%.0f", tokensPerSecond);
        }
        return String.format(Locale.US, "%.1f", tokensPerSecond);
    }
}
