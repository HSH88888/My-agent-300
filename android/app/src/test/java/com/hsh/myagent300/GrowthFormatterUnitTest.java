package com.hsh.myagent300;

import static org.junit.Assert.assertEquals;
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
}
