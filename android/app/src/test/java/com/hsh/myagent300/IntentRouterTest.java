package com.hsh.myagent300;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

public class IntentRouterTest {

    @Test
    public void naverLearnIsDetected() {
        IntentRouter.Route r = IntentRouter.route("네이버에서 부산 날씨 검색해서 기억해 둬");
        assertEquals(IntentRouter.Kind.LEARN_NAVER, r.kind);
        assertEquals("부산 날씨", r.query);
    }

    @Test
    public void internetPhraseAlsoLearns() {
        IntentRouter.Route r = IntentRouter.route("인터넷에서 업비트 수수료 찾아봐");
        assertEquals(IntentRouter.Kind.LEARN_NAVER, r.kind);
        assertEquals("업비트 수수료", r.query);
    }

    @Test
    public void listAndGrowthAndForget() {
        assertEquals(IntentRouter.Kind.LIST, IntentRouter.route("기억 목록 보여줘").kind);
        assertEquals(IntentRouter.Kind.GROWTH, IntentRouter.route("얼마나 컸어?").kind);
        IntentRouter.Route f = IntentRouter.route("기억에서 m-1234-2 지워줘");
        assertEquals(IntentRouter.Kind.FORGET, f.kind);
        assertEquals("m-1234-2", f.id);
    }

    @Test
    public void plainQuestionIsChat() {
        assertEquals(IntentRouter.Kind.CHAT, IntentRouter.route("오늘 뭐 하지").kind);
        assertEquals(IntentRouter.Kind.CHAT, IntentRouter.route("기억이란 무엇인가").kind);
    }

    @Test
    public void stockCommandIsDetected() {
        IntentRouter.Route r = IntentRouter.route("삼성전자 005930 주가 판단해 가격=82000 rsi=55");
        assertEquals(IntentRouter.Kind.STOCK, r.kind);
        String json = IntentRouter.stockJsonFromText("삼성전자 005930 판단 price=82000 rsi=55 ma20=78000");
        assertTrue(json.contains("\"symbol\":\"005930\""));
        assertTrue(json.contains("\"price\":82000"));
        assertTrue(json.contains("\"rsi14\":55"));
        assertTrue(json.contains("\"ma20\":78000"));
        assertTrue(json.contains("stock.judge"));
    }

    @Test
    public void queryExtractionKeepsMeaning() {
        assertEquals("고양이 사료", IntentRouter.extractQuery("네이버에 고양이 사료 검색해줘"));
        assertEquals("서울 날씨", IntentRouter.extractQuery("서울 날씨 네이버 검색"));
        assertFalse(IntentRouter.extractQuery("네이버에서 검색").isEmpty());
    }

    @Test
    public void queryExtractionDropsSpacedRequestWords() {
        // v1.0.4: "검색해 줘" 가 띄어 써 있어도 "주식 줘" 로 잘리지 않는다
        assertEquals("주식", IntentRouter.extractQuery("네이버에서 주식 검색해 줘"));
        assertEquals("주식", IntentRouter.extractQuery("네이버에서 주식 검색해 주세요"));
        IntentRouter.Route r = IntentRouter.route("네이버에서 주식 검색해 줘");
        assertEquals(IntentRouter.Kind.LEARN_NAVER, r.kind);
        assertEquals("주식", r.query);
        assertEquals("비트코인 시세", IntentRouter.extractQuery("네이버에서 비트코인 시세 찾아 줘"));
    }

    @Test
    public void stockCommandNeedsTickerOrPrice() {
        assertFalse(IntentRouter.route("주식 판단이 어려워").kind == IntentRouter.Kind.STOCK);
    }
}
