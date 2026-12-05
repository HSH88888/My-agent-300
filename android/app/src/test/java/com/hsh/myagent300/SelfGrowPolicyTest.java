package com.hsh.myagent300;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/** 스스로 성장 주기·백오프·알림 문구 (순수 로직). */
public class SelfGrowPolicyTest {

    @Test
    public void periodDefaultsAndNormalization() {
        assertEquals(5, SelfGrowPolicy.DEFAULT_PERIOD_MIN);
        assertEquals(5, SelfGrowPolicy.normalizePeriod(5));
        assertEquals(3, SelfGrowPolicy.normalizePeriod(3));
        assertEquals(30, SelfGrowPolicy.normalizePeriod(30));
        // 목록에 없는 값은 기본 5분으로
        assertEquals(5, SelfGrowPolicy.normalizePeriod(7));
        assertEquals(5, SelfGrowPolicy.normalizePeriod(0));
        assertEquals(5 * 60_000L, SelfGrowPolicy.periodMs(5));
        assertEquals("3분 / 5분 / 15분 / 30분", SelfGrowPolicy.periodListLabel());
        assertEquals("15분", SelfGrowPolicy.periodLabel(15));
    }

    @Test
    public void failuresBackOffExponentiallyUpToAnHour() {
        assertEquals(5 * 60_000L, SelfGrowPolicy.nextDelayMs(5, 0));
        assertEquals(10 * 60_000L, SelfGrowPolicy.nextDelayMs(5, 1));
        assertEquals(20 * 60_000L, SelfGrowPolicy.nextDelayMs(5, 2));
        assertEquals(40 * 60_000L, SelfGrowPolicy.nextDelayMs(5, 3));
        // 상한 1시간
        assertEquals(60 * 60_000L, SelfGrowPolicy.nextDelayMs(5, 4));
        assertEquals(60 * 60_000L, SelfGrowPolicy.nextDelayMs(5, 99));
        // 3분 주기 → 48분까지는 그대로 2배
        assertEquals(48 * 60_000L, SelfGrowPolicy.nextDelayMs(3, 4));
    }

    @Test
    public void notificationShowsMemoryLoraLossAndTopic() {
        String s = SelfGrowPolicy.notificationText(12, 96, 0.4124, "양자컴퓨터", false);
        assertTrue(s, s.startsWith("🌱 스스로 성장 중"));
        assertTrue(s, s.contains("기억 12건"));
        assertTrue(s, s.contains("LoRA 96스텝"));
        assertTrue(s, s.contains("loss 0.412"));
        assertTrue(s, s.contains("방금: 양자컴퓨터"));
        assertFalse(s, s.contains("이미 아는 주제"));
    }

    @Test
    public void notificationWithoutModelOrTopic() {
        String s = SelfGrowPolicy.notificationText(3, 0, 0.0, "", false);
        assertTrue(s, s.contains("기억 3건"));
        assertFalse("모델이 없으면 LoRA 자리를 비운다: " + s, s.contains("LoRA"));
        assertTrue(s, s.contains("방금: —"));
        // 중복 주제는 표시를 남긴다
        String d = SelfGrowPolicy.notificationText(3, 0, 0.0, "광합성", true);
        assertTrue(d, d.contains("이미 아는 주제"));
    }

    @Test
    public void failureTextShowsNextWait() {
        String f = SelfGrowPolicy.failureText("HTTP 429 Too Many Requests", 1, 5);
        assertTrue(f, f.startsWith("⚠ 스스로 성장 대기"));
        assertTrue(f, f.contains("10분 뒤 다시"));
        String longReason = "x".repeat(200);
        String g = SelfGrowPolicy.failureText(longReason, 0, 5);
        assertTrue(g, g.contains("…"));
        assertTrue("이유는 80자로 줄인다: " + g.length(), g.length() < 140);
    }
}
