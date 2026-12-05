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
        /** "웹에서 검색해서 공부해" — 주제가 없으면 앱이 [스스로 성장] 을 켜고 안내한다. */
        SELF_GROW,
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
        "검색해서 공부해", "검색해서 공부하자", "찾아서 공부해",
        // v1.0.6: "OO 검색하고 기억해줘" · "OO 찾고 기억해" (네이버 없이)
        "검색하고 기억해 둬", "검색하고 기억해줘", "검색하고 기억해", "검색하고 알려줘",
        "찾고 기억해 둬", "찾고 기억해줘", "찾고 기억해",
        "검색해서", "찾아서 기억해 둬", "찾아서 기억해줘", "찾아서 기억해", "찾아서",
        "네이버에서", "네이버에", "네이버로", "네이버", "인터넷에서", "인터넷으로", "인터넷",
        "웹에서", "웹으로", "웹 검색", "웹",
        "검색해 주세요", "검색해 줘", "검색해 둬", "검색해줘", "검색해", "검색",
        "찾아 주세요", "찾아 줘", "찾아봐 줘", "찾아봐",
        "알아봐 주세요", "알아봐 줘", "알아봐줘", "알아봐",
        "조사해 주세요", "조사해", "조사",
        "할 순 없니", "할 수 없니", "순 없니", "수 없니", "할 순 없어", "할 수 없어",
        "공부해 봐", "공부해봐", "공부하자", "공부해", "공부",
        "학습해 봐", "학습해봐", "학습해", "배워 봐", "배워봐", "배워", "배우자",
        "스스로", "혼자", "알아서", "해 봐",
        "기억해 둬", "기억해줘", "기억해", "저장해",
        // "인지에 대해서 검색하고 기억해줘" → "인지" (조사 제거)
        "에 대해서", "에대해서", "대해서", "에 대해", "에대해", "대해",
        "좀", "다시", "빨리"
    };

    /** 검색어 끝에 남기 쉬운 군더더기(후행 조사/어미) — 낱말 단위로 걷어 낸다. */
    private static final String[] TAIL_WORDS = {
        "줘", "줘요", "주세요", "해줘", "해", "해요", "좀", "제발", "부탁해", "알려줘", "알려줘요",
        "봐", "봐요", "보자"
    };

    private IntentRouter() {
    }

    public static Route route(String text) {
        String t = text == null ? "" : text.trim();
        String low = t.toLowerCase();

        if (isStockCommand(low)) {
            return new Route(Kind.STOCK, t, "");
        }

        boolean web = low.contains("네이버") || low.contains("naver") || low.contains("인터넷")
                || low.contains("웹에서") || low.contains("웹 검색");
        boolean search = false;
        for (String w : SEARCH_WORDS) {
            if (low.contains(w)) {
                search = true;
                break;
            }
        }
        // "웹에서 검색해서 공부해" · "스스로 공부해 봐" — 공부 의도는 성장 현황보다 먼저 본다.
        if (isSelfGrowCommand(low)) {
            String q = selfGrowQuery(t);
            return q.isEmpty() ? new Route(Kind.SELF_GROW, "", "")
                    : new Route(Kind.LEARN_NAVER, q, "");
        }
        if (web && (search || low.contains("기억해") || low.contains("학습"))
                && !low.contains("기억 목록")) {
            String q = extractQuery(t);
            return q.isEmpty() ? new Route(Kind.SELF_GROW, "", "")
                    : new Route(Kind.LEARN_NAVER, q, "");
        }
        // v1.0.6: "네이버에서" 없이 "OO에 대해서 검색하고 기억해줘" 라고만 해도 네이버 학습이다.
        boolean remember = low.contains("기억해") || low.contains("기억 하") || low.contains("기억하")
                || low.contains("학습") || low.contains("저장해");
        boolean memoryLookup = low.contains("기억에서") || low.contains("기억 중")
                || low.contains("기억 목록") || low.contains("기억목록");
        if (search && remember && !memoryLookup
                && !low.contains("는지") && !low.contains("나요")) {
            String q = selfGrowQuery(t);
            return q.isEmpty() ? new Route(Kind.SELF_GROW, "", "")
                    : new Route(Kind.LEARN_NAVER, q, "");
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
        // 명시적 명령이 아닌 자연어 지식 질문("OO 뜻이 뭐야", "OO 누구야", "OO 알려줘")
        // → 앱이 네이버 HTML 을 받아 학습·답변한다(모델이 지어내지 않게).
        String know = knowledgeQuery(t);
        if (know != null) {
            return new Route(Kind.LEARN_NAVER, know, "");
        }
        return new Route(Kind.CHAT, "", "");
    }

    /** 지식 질문 판별에 쓰는 단어(러스트 {@code tools::knowledge_query} 와 같은 규칙). */
    private static final String[] NOT_KNOWLEDGE = {
        "검색", "찾아", "기억", "목록", "성장", "지워", "삭제", "잊어", "새 대화", "주식",
        "판단", "용량", "매수", "매도", "학습", "저장", "알림", "예약", "일정"
    };

    private static final String[] QUESTION_WORDS = {
        "뜻", "의미", "뭐야", "뭐지", "뭐예요", "뭐에요", "무엇인가요", "무엇이야", "무슨",
        "누구야", "누구지", "누구인가요", "누구세요", "알려줘", "알려 주세요", "알려주세요",
        "가르쳐줘", "가르쳐 주세요", "설명해줘", "설명해 주세요"
    };

    private static final String[] QUESTION_DROP = {
        "이라는 단어의 뜻을 아냐", "이라는 단어의 뜻", "라는 단어의 뜻", "이라는 단어", "라는 단어",
        "단어의 뜻", "단어 뜻", "의 뜻", "뜻이 뭐야", "뜻은 뭐야", "뜻이 뭐지", "의미가 뭐야",
        "의미는", "뜻", "의미", "무엇인가요", "무엇이야", "뭐예요", "뭐에요", "뭐야", "뭐지",
        "누구인가요", "누구세요", "누구야", "누구지", "알려 주세요", "알려주세요", "알려줘",
        "가르쳐 주세요", "가르쳐줘", "설명해 주세요", "설명해줘", "무슨", "대해서", "에 대해",
        "아냐", "아세요", "혹시", "좀"
    };

    private static final String[] QUESTION_STOP = {
        "이거", "그거", "저거", "이게", "그게", "저게", "이건", "그건", "저건", "단어", "말",
        "것", "거", "나", "너", "당신", "정말", "진짜", "좀"
    };

    private static final String[] PARTICLES = {
        "이라는", "라는", "이란", "란", "에서는", "에서", "에게", "으로", "로", "은", "는", "이",
        "가", "을", "를", "의", "에", "도", "만"
    };

    /**
     * 지식 질문이면 검색어만, 아니면 {@code null}.
     *
     * <p>예: "미라클이라는 단어의 뜻을 아냐?" → "미라클", "세종대왕이 누구야" → "세종대왕".
     * 기억·검색 같은 명시적 명령과 자기 자신에 대한 질문("너 누구야")은 대화로 남긴다.
     */
    public static String knowledgeQuery(String text) {
        if (text == null) {
            return null;
        }
        String t = text.trim();
        if (t.isEmpty()) {
            return null;
        }
        String low = t.toLowerCase();
        for (String k : NOT_KNOWLEDGE) {
            if (low.contains(k)) {
                return null;
            }
        }
        if ((low.contains("너") || low.contains("당신"))
                && (low.contains("누구") || low.contains("뭐") || low.contains("무엇"))) {
            return null;
        }
        boolean looksLikeQuestion = false;
        for (String k : QUESTION_WORDS) {
            if (low.contains(k)) {
                looksLikeQuestion = true;
                break;
            }
        }
        if (!looksLikeQuestion) {
            return null;
        }
        String s = t;
        for (String d : QUESTION_DROP) {
            s = s.replace(d, " ");
        }
        java.util.List<String> words = new java.util.ArrayList<>();
        for (String w : s.trim().split("\\s+")) {
            String x = w.replaceAll("^[?.!,~'\"」』]+|[?.!,~'\"」』]+$", "").trim();
            if (!x.isEmpty()) {
                words.add(x);
            }
        }
        if (!words.isEmpty()) {
            int last = words.size() - 1;
            words.set(last, trimParticle(words.get(last)));
        }
        java.util.List<String> keep = new java.util.ArrayList<>();
        for (String w : words) {
            if (!w.isEmpty() && !java.util.Arrays.asList(QUESTION_STOP).contains(w)) {
                keep.add(w);
            }
        }
        return keep.isEmpty() ? null : String.join(" ", keep);
    }

    /** "세종대왕이" → "세종대왕", "미라클이라는" → "미라클". 한 글자만 남으면 그대로 둔다. */
    private static String trimParticle(String word) {
        for (String p : PARTICLES) {
            if (word.endsWith(p) && word.length() - p.length() >= 2) {
                return word.substring(0, word.length() - p.length());
            }
        }
        return word;
    }

    /** "네이버에서 부산 날씨 검색해서 기억해 둬" → "부산 날씨"
     *  "네이버에서 주식 검색해 줘" → "주식" ("주식 줘" 로 잘리지 않게) */
    public static String extractQuery(String text) {
        if (text == null) {
            return "";
        }
        String s = stripQueryWords(text);
        return s.isEmpty() ? text.trim() : s;
    }

    /**
     * 스스로 성장 주제 — 같은 규칙으로 걷어 내되 남는 게 없으면 빈 문자열.
     * ("웹에서 검색해서 공부해" → "" → 앱이 [스스로 성장] 안내·켜기로 간다)
     */
    public static String selfGrowQuery(String text) {
        return text == null ? "" : stripQueryWords(text);
    }

    private static String stripQueryWords(String text) {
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
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < end; i++) {
            String w = parts[i];
            if (i == end - 1) {
                // 마지막 낱말의 조사("광합성이란" → "광합성", "인지에" → "인지")를 뗀다.
                w = trimParticle(w);
                if (w.endsWith("이란") && w.length() >= 3) {
                    w = w.substring(0, w.length() - 2);
                }
            }
            if (i > 0) {
                sb.append(' ');
            }
            sb.append(w);
        }
        return sb.toString().trim();
    }

    /** 스스로 공부하라는 요청인가 — 러스트 {@code tools::is_self_grow_command} 와 같은 규칙. */
    public static boolean isSelfGrowCommand(String low) {
        if (low == null) {
            return false;
        }
        boolean learn = low.contains("공부") || low.contains("학습") || low.contains("배워")
                || low.contains("배우");
        boolean search = low.contains("검색") || low.contains("찾아") || low.contains("알아봐")
                || low.contains("조사");
        boolean webPlace = low.contains("네이버") || low.contains("naver") || low.contains("인터넷")
                || low.contains("웹");
        if (learn && (search || webPlace)) {
            return true;
        }
        if (learn && (low.contains("스스로") || low.contains("혼자") || low.contains("알아서"))) {
            return true;
        }
        return webPlace && search
                && (low.contains("없니") || low.contains("없어") || low.contains("못하")
                || low.contains("못 해") || low.contains("못해") || low.contains("안 되")
                || low.contains("안되"));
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
