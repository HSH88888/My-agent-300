package com.hsh.myagent300;

import java.util.Map;

/**
 * 네이티브 엔진이 없을 때(예: x86 에뮬레이터, .so 미포함 빌드) 쓰는 규칙 기반 응답.
 * 오프라인 기억 요약과 안내만 제공하고, 지어내지 않는다.
 */
public final class OfflineAgent {

    private OfflineAgent() {
    }

    public static String reply(String userText, String growthJson) {
        Map<String, Object> g = JsonUtil.parseObject(growthJson == null ? "{}" : growthJson);
        long cMem = JsonUtil.num(g, "current_memories", 0);
        long naver = JsonUtil.num(g, "naver_learned_count", 0);
        String low = userText == null ? "" : userText.toLowerCase();
        StringBuilder sb = new StringBuilder();
        if (low.contains("안녕") || low.contains("반가")) {
            sb.append("안녕하세요, 마이 에이전트 300이에요.\n");
        }
        sb.append("지금 기억 ").append(cMem).append("건(네이버 학습 ").append(naver).append("건)을 갖고 있어요.\n");
        sb.append("· \"네이버에서 OO 검색해서 기억해 둬\" → 학습\n");
        sb.append("· \"기억 목록 보여줘\" → 저장된 지식 확인\n");
        sb.append("· \"얼마나 컸어?\" → 성장 현황\n");
        sb.append("\n이 빌드에서는 순수 러스트 엔진(.so)을 읽지 못해 규칙 응답으로 답합니다. "
                + "arm64 기기용 APK 에는 엔진이 들어 있어요.");
        return sb.toString();
    }
}
