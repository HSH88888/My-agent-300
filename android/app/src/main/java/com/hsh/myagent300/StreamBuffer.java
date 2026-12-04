package com.hsh.myagent300;

/**
 * 스트리밍 응답 조각을 이어 붙이고 생성된 토큰 수를 센다.
 *
 * <p>엔진(JNI)은 완성된 UTF-8 조각만 {@code onToken} 으로 넘기므로 여기서는 그대로 붙이면 된다.
 * {@code onToken} 은 작업 스레드에서, 화면 갱신은 메인 스레드에서 일어나므로 두 쪽이 같은
 * 버퍼를 동시에 만지지 않도록 메서드를 동기화한다.
 */
public final class StreamBuffer {

    private final StringBuilder text = new StringBuilder();
    private int tokens;

    /** 조각을 붙이고 토큰 수를 하나 올린다. 빈 조각은 무시한다. */
    public synchronized void append(String chunk) {
        if (chunk == null || chunk.isEmpty()) {
            return;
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

    /** 상태줄 문구. 예: {@code 답변 생성 중… (12토큰)} */
    public static String progress(int tokens) {
        return "답변 생성 중… (" + tokens + "토큰)";
    }
}
