package com.hsh.myagent300;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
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
    public void knowledgeQuestionsRouteToLookup() {
        IntentRouter.Route r = IntentRouter.route("미라클이라는 단어의 뜻을 아냐?");
        assertEquals(IntentRouter.Kind.LEARN_NAVER, r.kind);
        assertEquals("미라클", r.query);
        assertEquals("광합성", IntentRouter.knowledgeQuery("광합성이 뭐야?"));
        assertEquals("세종대왕", IntentRouter.knowledgeQuery("세종대왕이 누구야"));
        assertEquals("커피", IntentRouter.knowledgeQuery("커피 알려줘"));
        // 자기 자신·맥락 없는 질문은 대화로 남는다
        assertNull(IntentRouter.knowledgeQuery("너 누구야"));
        assertNull(IntentRouter.knowledgeQuery("이게 뭐야"));
        assertEquals(IntentRouter.Kind.CHAT, IntentRouter.route("이게 뭐야").kind);
        // 기존 명시적 명령은 그대로
        assertEquals(IntentRouter.Kind.LEARN_NAVER,
                IntentRouter.route("네이버에서 부산 날씨 검색해서 기억해 둬").kind);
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

    // ------------------------------------------------- 스스로 성장(1.0.5)

    @Test
    public void selfGrowPhrasesDoNotFallIntoGrowthStatus() {
        assertEquals(IntentRouter.Kind.SELF_GROW, IntentRouter.route("웹에서 검색해서 공부해").kind);
        assertEquals(IntentRouter.Kind.SELF_GROW, IntentRouter.route("스스로 공부해 봐").kind);
        assertEquals(IntentRouter.Kind.SELF_GROW, IntentRouter.route("웹에서 검색할 순 없니").kind);
        assertTrue(IntentRouter.isSelfGrowCommand("스스로 공부해 봐"));
        assertTrue(IntentRouter.isSelfGrowCommand("웹에서 검색할 순 없니"));
        assertFalse(IntentRouter.isSelfGrowCommand("얼마나 성장했어"));
    }

    @Test
    public void selfGrowWithTopicLearnsThatTopic() {
        IntentRouter.Route r = IntentRouter.route("네이버에서 양자컴퓨터 공부해");
        assertEquals(IntentRouter.Kind.LEARN_NAVER, r.kind);
        assertEquals("양자컴퓨터", r.query);
        assertEquals("", IntentRouter.selfGrowQuery("웹에서 검색해서 공부해"));
        // 기존 extractQuery 는 빈 검색어일 때 원문을 돌려준다(호환 유지)
        assertFalse(IntentRouter.extractQuery("네이버에서 검색").isEmpty());
        assertEquals("비트코인 시세", IntentRouter.selfGrowQuery("네이버에서 비트코인 시세 검색해 줘"));
    }

    @Test
    public void growthStatusStaysGrowth() {
        assertEquals(IntentRouter.Kind.GROWTH, IntentRouter.route("성장 현황").kind);
        assertEquals(IntentRouter.Kind.GROWTH, IntentRouter.route("얼마나 성장했어").kind);
        assertEquals(IntentRouter.Kind.GROWTH, IntentRouter.route("얼마나 컸어?").kind);
    }

    // ------------------------------------------------- 검색 + 기억(1.0.6)

    @Test
    public void searchAndRememberWithoutNaverRoutesToLearn() {
        // "네이버" 없이 "OO에 대해서 검색하고 기억해줘" 라고 해도 네이버 학습이다.
        IntentRouter.Route r = IntentRouter.route("인지에 대해서 검색하고 기억해줘");
        assertEquals(IntentRouter.Kind.LEARN_NAVER, r.kind);
        assertEquals("인지", r.query);
        assertEquals("인지", IntentRouter.selfGrowQuery("인지에 대해서 검색하고 기억해줘"));

        IntentRouter.Route r2 = IntentRouter.route("광합성 검색해서 기억해");
        assertEquals(IntentRouter.Kind.LEARN_NAVER, r2.kind);
        assertEquals("광합성", r2.query);

        IntentRouter.Route r3 = IntentRouter.route("업비트 수수료 찾아서 기억해");
        assertEquals(IntentRouter.Kind.LEARN_NAVER, r3.kind);
        assertEquals("업비트 수수료", r3.query);

        // "이란" 조사도 뗀다.
        assertEquals("광합성", IntentRouter.selfGrowQuery("광합성이란 검색해서 기억해"));

        // 기억 안에서 찾는 요청·일반 질문은 그대로 남는다(기존 동작 유지).
        assertEquals(IntentRouter.Kind.LIST, IntentRouter.route("기억 목록 보여줘").kind);
        assertEquals(IntentRouter.Kind.CHAT, IntentRouter.route("기억에서 찾아줘").kind);
        assertEquals(IntentRouter.Kind.CHAT, IntentRouter.route("너 누구야").kind);
    }
}
