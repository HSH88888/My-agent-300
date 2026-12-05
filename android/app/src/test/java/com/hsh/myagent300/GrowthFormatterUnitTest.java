package com.hsh.myagent300;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.util.HashMap;
import java.util.Map;

public class GrowthFormatterUnitTest {

    private Map<String, Object> sample() {
        Map<String, Object> g = new HashMap<>();
        g.put("initial_memories", 0.0);
        g.put("initial_bytes", 0.0);
        g.put("current_memories", 12.0);
        g.put("current_bytes", 4096.0);
        g.put("naver_learned_count", 9.0);
        g.put("device_facts_count", 2.0);
        g.put("self_corrections", 1.0);
        java.util.List<Object> hist = new java.util.ArrayList<>();
        Map<String, Object> p1 = new HashMap<>();
        p1.put("ts", 1764774000.0);
        p1.put("memories", 0.0);
        p1.put("bytes", 0.0);
        Map<String, Object> p2 = new HashMap<>();
        p2.put("ts", 1764777600.0);
        p2.put("memories", 12.0);
        p2.put("bytes", 4096.0);
        p2.put("naver", 9.0);
        hist.add(p1);
        hist.add(p2);
        g.put("history", hist);
        return g;
    }

    @Test
    public void humanBytes() {
        assertEquals("0B", GrowthFormatter.humanBytes(0));
        assertEquals("512B", GrowthFormatter.humanBytes(512));
        assertEquals("1.0KB", GrowthFormatter.humanBytes(1024));
        assertEquals("1.5KB", GrowthFormatter.humanBytes(1536));
        assertEquals("2.0MB", GrowthFormatter.humanBytes(2 * 1024 * 1024));
    }

    @Test
    public void deltasAndSummary() {
        assertEquals("+12건", GrowthFormatter.deltaCount(12, 0));
        assertEquals("0건", GrowthFormatter.deltaCount(5, 5));
        String s = GrowthFormatter.summary(sample());
        assertTrue(s, s.contains("0건 → 12건 (+12건)"));
        assertTrue(s, s.contains("0B → 4.0KB"));
    }

    @Test
    public void dashboardShowsGrowth() {
        String d = GrowthFormatter.dashboard(sample());
        assertTrue(d, d.contains("처음"));
        assertTrue(d, d.contains("지금"));
        assertTrue(d, d.contains("네이버 학습 9건"));
        assertTrue(d, d.contains("교정 1건"));
    }

    @Test
    public void dashboardShowsAdapterTraining() {
        Map<String, Object> g = sample();
        g.put("adapter_steps", 12.0);
        g.put("adapter_bytes", 2.5 * 1024 * 1024);
        g.put("adapter_last_loss", 1.234);
        g.put("adapter_rank", 4.0);
        g.put("adapter_trained_tokens", 36.0);
        g.put("profile_summary", "이름: 귀요미 · 규칙 1개");
        String d = GrowthFormatter.dashboard(g);
        assertTrue(d, d.contains("가중치 어댑터"));
        assertTrue(d, d.contains("12스텝"));
        assertTrue(d, d.contains("loss 1.234"));
        assertTrue(d, d.contains("rank 4"));
        assertTrue(d, d.contains("이름: 귀요미"));
        // 학습 전에는 0스텝 안내가 보인다
        assertTrue(GrowthFormatter.dashboard(sample()).contains("아직 학습 전"));
    }

    @Test
    public void dashboardWarnsWhenAdapterNeedsReset() {
        // v1.0.6: 폭주 어댑터면 설정의 [어댑터 초기화] 를 권한다.
        Map<String, Object> g = sample();
        g.put("adapter_steps", 96.0);
        g.put("adapter_bytes", 2.4 * 1024 * 1024);
        g.put("adapter_max_b", 2.4);
        g.put("adapter_needs_reset", true);
        String d = GrowthFormatter.dashboard(g);
        assertTrue(d, d.contains("어댑터 가중치가 비정상"));
        assertTrue(d, d.contains("LoRA 어댑터 초기화"));
        // 정상 범위면 경고가 없다.
        g.put("adapter_needs_reset", false);
        assertFalse(GrowthFormatter.dashboard(g).contains("비정상"));
    }

    @Test
    public void dashboardWithoutData() {
        String d = GrowthFormatter.dashboard(new HashMap<>());
        assertTrue(d.contains("성장 데이터가 없어요"));
    }

    @Test
    public void timelineNewestFirst() {
        String t = GrowthFormatter.timeline(sample(), 5);
        int first = t.indexOf("기억 12건");
        int second = t.indexOf("기억 0건");
        assertTrue("최신 기록이 먼저 나와야 한다: " + t, first >= 0 && second > first);
    }

    @Test
    public void emptyTimeline() {
        assertTrue(GrowthFormatter.timeline(new HashMap<>(), 5).contains("기록이 없어요"));
    }

    // ------------------------------------------- 실시간 학습 로그(1.0.5)

    private Map<String, Object> growLogSample() {
        Map<String, Object> g = new HashMap<>();
        g.put("count", 2.0);
        g.put("pending", 1.0);
        g.put("adapter_steps", 96.0);
        java.util.List<Object> items = new java.util.ArrayList<>();
        Map<String, Object> e = new HashMap<>();
        e.put("ts", 1764890000.0);
        e.put("query", "양자컴퓨터");
        e.put("title", "양자컴퓨터 - 위키백과");
        e.put("status", "learned");
        e.put("source", "chain");
        e.put("new_memories", 1.0);
        e.put("adapter_step_delta", 16.0);
        e.put("loss_before", 3.12);
        e.put("loss_after", 2.98);
        Map<String, Object> e2 = new HashMap<>();
        e2.put("ts", 1764889000.0);
        e2.put("query", "광합성");
        e2.put("status", "duplicate");
        e2.put("source", "seed");
        e2.put("new_memories", 0.0);
        e2.put("adapter_step_delta", 0.0);
        e2.put("note", "이미 아는 주제");
        items.add(e);
        items.add(e2);
        g.put("items", items);
        java.util.List<Object> pending = new java.util.ArrayList<>();
        pending.add("금리와 채권 관계");
        g.put("pending_topics", pending);
        return g;
    }

    @Test
    public void selfGrowLogShowsStepsLossAndSource() {
        String t = GrowthFormatter.selfGrowLog(growLogSample(), 10);
        assertTrue(t, t.contains("총 2걸음"));
        assertTrue(t, t.contains("LoRA 96스텝"));
        assertTrue(t, t.contains("🌱 양자컴퓨터"));
        assertTrue(t, t.contains("새 기억 +1"));
        assertTrue(t, t.contains("LoRA +16스텝"));
        assertTrue(t, t.contains("loss 3.120→2.980"));
        assertTrue(t, t.contains("근거 꼬리물기"));
        assertTrue(t, t.contains("양자컴퓨터 - 위키백과"));
        // 중복 주제도 남긴다
        assertTrue(t, t.contains("이미 앎"));
    }

    @Test
    public void selfGrowLogLimitsAndPending() {
        String one = GrowthFormatter.selfGrowLog(growLogSample(), 1);
        assertTrue(one, one.contains("양자컴퓨터"));
        assertFalse(one, one.contains("광합성"));
        assertEquals("대기 중인 질문: 금리와 채권 관계", GrowthFormatter.pendingTopics(growLogSample()));
        assertTrue(GrowthFormatter.selfGrowLog(new HashMap<>(), 5).contains("학습 로그가 없어요"));
    }

    @Test
    public void labelsAreHumanReadable() {
        assertEquals("미해결 질문", GrowthFormatter.sourceLabel("pending"));
        assertEquals("꼬리물기", GrowthFormatter.sourceLabel("chain"));
        assertEquals("기본 주제", GrowthFormatter.sourceLabel("seed"));
        assertEquals("배움", GrowthFormatter.statusLabel("learned"));
        assertEquals("이미 앎", GrowthFormatter.statusLabel("duplicate"));
        assertEquals("실패", GrowthFormatter.statusLabel("error"));
    }
}
