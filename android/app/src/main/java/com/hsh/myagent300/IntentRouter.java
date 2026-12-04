package com.hsh.myagent300;

/**
 * 사용자 문장 → 앱 동작 결정 (순수 자바 로직, 단위 테스트 대상).
 *
 * <p>러스트 엔진의 {@code tools::detect_intent} 와 같은 규칙을 자바에서 먼저 판단해,
 * "네이버에서 검색해서 기억해 둬" 같은 요청이면 앱이 먼저 {@link NaverClient} 로 HTML 을
 * 받아 엔진에 넘긴다(안드로이드의 TLS 스택 사용). 나머지는 엔진에 그대로 전달한다.
 */
public final class IntentRouter {

    public enum Kind {
        LEARN_NAVER,
        GROWTH,
        LIST,
        FORGET,
        STOCK,
        CHAT
    }

    public static final class Route {
        public final Kind kind;
        public final String query;
        public final String id;

        Route(Kind kind, String query, String id) {
            this.kind = kind;
            this.query = query;
            this.id = id;
        }

        public boolean isLearn() {
            return kind == Kind.LEARN_NAVER;
        }

        @Override
        public String toString() {
            return kind + "(" + query + (id.isEmpty() ? "" : ", " + id) + ")";
        }
    }

    private static final String[] SEARCH_WORDS = {
        "검색", "찾아", "알아봐", "조사", "서치"
    };

    private static final String[] STRIP_WORDS = {
        "검색해서 기억해 둬", "검색해서 기억해줘", "검색해서 기억해", "검색해서 알려줘",
        "검색해서", "찾아서 기억해 둬", "찾아서 기억해줘", "찾아서 기억해", "찾아서",
        "네이버에서", "네이버에", "네이버로", "네이버", "인터넷에서", "인터넷으로", "인터넷",
        "검색해 주세요", "검색해 줘", "검색해 둬", "검색해줘", "검색해", "검색",
        "찾아 주세요", "찾아 줘", "찾아봐 줘", "찾아봐",
        "알아봐 주세요", "알아봐 줘", "알아봐줘", "알아봐",
        "조사해 주세요", "조사해", "조사",
        "기억해 둬", "기억해줘", "기억해", "학습해", "저장해",
        "좀", "다시", "빨리"
    };

    /** 검색어 끝에 남기 쉬운 군더더기(후행 조사/어미) — 낱말 단위로 걷어 낸다. */
    private static final String[] TAIL_WORDS = {
        "줘", "줘요", "주세요", "해줘", "해", "해요", "좀", "제발", "부탁해", "알려줘", "알려줘요"
    };

    private IntentRouter() {
    }

    public static Route route(String text) {
        String t = text == null ? "" : text.trim();
        String low = t.toLowerCase();

        if (isStockCommand(low)) {
            return new Route(Kind.STOCK, t, "");
        }

        boolean web = low.contains("네이버") || low.contains("naver") || low.contains("인터넷");
        boolean search = false;
        for (String w : SEARCH_WORDS) {
            if (low.contains(w)) {
                search = true;
                break;
            }
        }
        if (web && (search || low.contains("기억해") || low.contains("학습"))
                && !low.contains("기억 목록")) {
            return new Route(Kind.LEARN_NAVER, extractQuery(t), "");
        }
        if (low.contains("기억") && (low.contains("목록") || low.contains("보여")
                || low.contains("리스트") || low.contains("뭐뭐"))) {
            return new Route(Kind.LIST, "", "");
        }
        if ((low.contains("지워") || low.contains("삭제") || low.contains("잊어"))
                && (low.contains("기억") || low.contains("memory"))) {
            return new Route(Kind.FORGET, "", extractId(t));
        }
        if (low.contains("성장") || low.contains("얼마나 컸") || low.contains("얼마나 늘")
                || low.contains("기억 몇") || low.contains("용량")) {
            return new Route(Kind.GROWTH, "", "");
        }
        return new Route(Kind.CHAT, "", "");
    }

    /** "네이버에서 부산 날씨 검색해서 기억해 둬" → "부산 날씨"
     *  "네이버에서 주식 검색해 줘" → "주식" ("주식 줘" 로 잘리지 않게) */
    public static String extractQuery(String text) {
        if (text == null) {
            return "";
        }
        String s = text;
        for (String w : STRIP_WORDS) {
            s = s.replace(w, " ");
        }
        s = s.replaceAll("\\s+", " ").trim();
        s = s.replaceAll("^[,?!.]+|[,?!.]+$", "").trim();
        String[] parts = s.isEmpty() ? new String[0] : s.split("\\s+");
        int end = parts.length;
        while (end > 0) {
            boolean tail = false;
            for (String w : TAIL_WORDS) {
                if (parts[end - 1].equals(w)) {
                    tail = true;
                    break;
                }
            }
            if (!tail) {
                break;
            }
            end--;
        }
        if (end == 0) {
            return text.trim();
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < end; i++) {
            if (i > 0) {
                sb.append(' ');
            }
            sb.append(parts[i]);
        }
        return sb.toString();
    }

    /** "기억에서 m-123-4 지워줘" → "m-123-4" */
    public static String extractId(String text) {
        if (text == null) {
            return "";
        }
        for (String w : text.split("\\s+")) {
            if (w.contains("-") && w.matches(".*\\d.*")) {
                return w.replaceAll("^[^A-Za-z0-9-]+|[^A-Za-z0-9-]+$", "");
            }
        }
        return "";
    }

    /** "판단 005930 가격=82000 rsi=55" 처럼 주식 판단을 요청하는지 */
    public static boolean isStockCommand(String low) {
        boolean has = low.contains("매수") || low.contains("매도") || low.contains("주가")
                || low.contains("종목") || low.contains("주식 판단") || low.contains("stock")
                || low.contains("판단해");
        boolean ticker = low.matches(".*\\b\\d{6}\\b.*") || low.contains("가격=") || low.contains("price=");
        return has && ticker;
    }

    /**
     * 간단한 key=value 문장을 주식 판단 JSON 으로 바꾼다.
     * 예: "판단 005930 가격=82000 등락=2.5 rsi=55 ma20=78000"
     */
    public static String stockJsonFromText(String text) {
        StringBuilder sb = new StringBuilder("{");
        sb.append("\"tool\":\"stock.judge\"");
        String symbol = "";
        if (text != null) {
            java.util.regex.Matcher m = java.util.regex.Pattern.compile("\\b(\\d{6})\\b").matcher(text);
            if (m.find()) {
                symbol = m.group(1);
            }
        }
        sb.append(",\"symbol\":").append(JsonUtil.quote(symbol));
        if (text != null) {
            java.util.regex.Matcher kv = java.util.regex.Pattern
                    .compile("([A-Za-z_][A-Za-z0-9_]*)\\s*=\\s*(-?[0-9]+(?:\\.[0-9]+)?)").matcher(text);
            while (kv.find()) {
                String key = kv.group(1);
                String value = kv.group(2);
                if ("가격".equals(key) || "price".equals(key)) {
                    sb.append(",\"price\":").append(value);
                } else if ("등락".equals(key) || "change_pct".equals(key)) {
                    sb.append(",\"change_pct\":").append(value);
                } else if ("rsi".equals(key) || "rsi14".equals(key)) {
                    sb.append(",\"rsi14\":").append(value);
                } else if ("ma5".equals(key) || "ma20".equals(key) || "ma60".equals(key)
                        || "macd_hist".equals(key) || "volume_ratio".equals(key)) {
                    sb.append(",\"").append(key).append("\":").append(value);
                }
            }
        }
        sb.append('}');
        return sb.toString();
    }
}
