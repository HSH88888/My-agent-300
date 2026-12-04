package com.hsh.myagent300;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/** 스트리밍 말풍선 누적·토큰 수·tok/s 속도·상태줄 문구 검증. */
public class StreamBufferTest {

    /** 테스트용 가짜 시계(밀리초). */
    private static final class FakeClock implements StreamBuffer.Clock {
        private long now;

        FakeClock(long start) {
            this.now = start;
        }

        @Override
        public long nowMillis() {
            return now;
        }

        void advance(long ms) {
            now += ms;
        }
    }

    @Test
    public void chunksAccumulateInOrder() {
        StreamBuffer b = new StreamBuffer(new FakeClock(0));
        b.append("안녕");
        b.append("하세요");
        b.append(", 반가워요");
        assertEquals("안녕하세요, 반가워요", b.text());
        assertEquals(3, b.count());
        assertFalse(b.isEmpty());
    }

    @Test
    public void emptyChunksAreIgnored() {
        StreamBuffer b = new StreamBuffer(new FakeClock(0));
        b.append(null);
        b.append("");
        assertTrue(b.isEmpty());
        assertEquals(0, b.count());
        assertEquals("", b.text());
        assertEquals(0.0, b.tokensPerSecond(), 0.0001);
    }

    @Test
    public void progressBeforeFirstTokenHasNoSpeed() {
        StreamBuffer b = new StreamBuffer(new FakeClock(1000));
        assertEquals("답변 생성 중…", b.progressLabel());
    }

    @Test
    public void speedIsMeasuredFromFirstToken() {
        FakeClock clock = new FakeClock(0);
        StreamBuffer b = new StreamBuffer(clock);
        // 프롬프트 처리에 500ms 걸린 뒤 첫 토큰이 오고, 그 뒤 100ms마다 한 토큰씩 총 10개
        clock.advance(500);
        for (int i = 0; i < 10; i++) {
            b.append("토");
            if (i < 9) {
                clock.advance(100);
            }
        }
        // 첫 토큰(500ms) ~ 마지막 토큰(1400ms) = 900ms 에 10토큰 → 11.1 tok/s
        assertEquals(11.1, b.tokensPerSecond(), 0.05);
        assertEquals("답변 생성 중… (10토큰 · 11.1 tok/s)", b.progressLabel());
        assertEquals("10토큰 · 11.1 tok/s", b.summary());
    }

    @Test
    public void promptTimeIsNotCountedInSpeed() {
        FakeClock clock = new FakeClock(0);
        StreamBuffer b = new StreamBuffer(clock);
        clock.advance(3000); // 프롬프트·모델 준비 3초
        b.append("가");
        for (int i = 0; i < 4; i++) {
            clock.advance(100);
            b.append("나");
        }
        // 5토큰을 400ms 에 → 12.5 tok/s (3초 준비 시간은 빠진다)
        assertEquals(12.5, b.tokensPerSecond(), 0.05);
    }

    @Test
    public void singleTokenUsesTimeSinceStreamStart() {
        FakeClock clock = new FakeClock(5000);
        StreamBuffer b = new StreamBuffer(clock);
        clock.advance(400);
        b.append("가");
        assertEquals(2.5, b.tokensPerSecond(), 0.0001);
        assertEquals("1토큰 · 2.5 tok/s", b.summary());
    }

    @Test
    public void zeroElapsedTimeDoesNotDivideByZero() {
        FakeClock clock = new FakeClock(42);
        StreamBuffer b = new StreamBuffer(clock);
        b.append("가");
        assertEquals(0.0, b.tokensPerSecond(), 0.0001);
        assertEquals("1토큰 · 0.0 tok/s", b.summary());
    }

    @Test
    public void startResetsFirstTokenTime() {
        FakeClock clock = new FakeClock(0);
        StreamBuffer b = new StreamBuffer(clock);
        b.append("가");
        clock.advance(1000);
        b.start();
        clock.advance(100);
        b.append("나");
        clock.advance(100);
        b.append("다");
        // 새 스트리밍의 첫 토큰(1100) ~ 지금(1200) = 100ms 에 3토큰 → 30 tok/s
        // (start() 는 속도 기준 시각만 다시 잡고 누적 토큰 수는 그대로 둔다)
        assertEquals(3, b.count());
        assertEquals(30.0, b.tokensPerSecond(), 0.05);
    }

    @Test
    public void staticFormattersRoundToOneDecimal() {
        assertEquals("답변 생성 중… (14토큰 · 6.2 tok/s)", StreamBuffer.progress(14, 6.24));
        assertEquals("답변 생성 중… (37토큰 · 8.9 tok/s)", StreamBuffer.progress(37, 8.92));
        assertEquals("14토큰 · 6.2 tok/s", StreamBuffer.summary(14, 6.24));
        assertEquals("0.0", StreamBuffer.rate(0.0));
        assertEquals("0.0", StreamBuffer.rate(-3.0));
        assertEquals("0.0", StreamBuffer.rate(Double.NaN));
        assertEquals("1235", StreamBuffer.rate(1234.5));
    }

    @Test
    public void utf8CharactersSurvivePiecewiseAppend() {
        // 엔진이 한글 음절 단위로 조각을 보내도 그대로 이어져야 한다
        StreamBuffer b = new StreamBuffer(new FakeClock(0));
        for (String s : new String[] {"마", "이 ", "에이전", "트 300"}) {
            b.append(s);
        }
        assertEquals("마이 에이전트 300", b.text());
        assertEquals(4, b.count());
    }
}
