package com.hsh.myagent300;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.nio.charset.StandardCharsets;

public class NaverClientTest {

    @Test
    public void encodesKoreanQuery() {
        assertEquals("%EC%84%9C%EC%9A%B8%20%EB%82%A0%EC%94%A8", NaverClient.urlEncode("서울 날씨"));
        assertEquals("abc-_.~", NaverClient.urlEncode("abc-_.~"));
        assertEquals("a%2Fb%3Fc", NaverClient.urlEncode("a/b?c"));
    }

    @Test
    public void buildsSearchUrl() {
        String u = NaverClient.searchUrl("업비트 수수료");
        assertTrue(u.startsWith("https://search.naver.com/search.naver?"));
        assertTrue(u.contains("query=%EC%97%85%EB%B9%84%ED%8A%B8%20%EC%88%98%EC%88%98%EB%A3%8C"));
    }

    @Test
    public void charsetFromHeader() {
        assertEquals("utf-8", NaverClient.charsetOf("text/html; charset=UTF-8", "x".getBytes(StandardCharsets.UTF_8)));
        assertEquals("euc-kr", NaverClient.charsetOf("text/html;charset=EUC-KR", new byte[0]));
    }

    @Test
    public void charsetFromMetaTag() {
        String html = "<html><head><meta charset=\"utf-8\"></head></html>";
        assertEquals("utf-8", NaverClient.charsetOf(null, html.getBytes(StandardCharsets.ISO_8859_1)));
    }

    @Test
    public void charsetDefaultsToUtf8() {
        assertEquals("UTF-8", NaverClient.charsetOf(null, new byte[]{1, 2, 3}));
    }

    @Test
    public void readCappedStopsAtLimit() throws Exception {
        byte[] data = new byte[100];
        java.io.InputStream in = new java.io.ByteArrayInputStream(data);
        byte[] out = NaverClient.readCapped(in, 10);
        assertEquals(10, out.length);
    }

    @Test
    public void offlineFallbackMentionsCounts() {
        String r = OfflineAgent.reply("안녕", "{\"current_memories\":3,\"naver_learned_count\":2}");
        assertTrue(r.contains("안녕하세요"));
        assertTrue(r.contains("기억 3건"));
        assertTrue(r.contains("네이버 학습 2건"));
    }

    @Test
    public void engineReportsUnavailableOnJvm() {
        // JVM 단위 테스트에는 arm64 .so 가 없으므로 네이티브는 사용 불가여야 한다
        assertFalse(AgentEngine.isNativeAvailable());
        assertEquals("offline-java", AgentEngine.version());
        AgentEngine e = new AgentEngine();
        assertFalse(e.open("/tmp/does-not-exist"));
        assertNull(e.chat("안녕"));
    }
}
