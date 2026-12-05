package com.hsh.myagent300;

import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * 성장 대시보드 표시 로직 (순수 자바, 단위 테스트 대상).
 *
 * <p>엔진의 {@code MemoryStore::growth_json} 이 주는 값을 그대로 읽어
 * "처음 → 지금" 비교, 증가분, 지식 DB 용량, 타임라인을 만든다.
 */
public final class GrowthFormatter {

    private GrowthFormatter() {
    }

    /** 1024 기준. 0 이면 "0KB". */
    public static String humanBytes(long bytes) {
        if (bytes < 1024) {
            return bytes + "B";
        }
        double kb = bytes / 1024.0;
        if (kb < 1024) {
            return String.format(Locale.KOREA, "%.1fKB", kb);
        }
        double mb = kb / 1024.0;
        if (mb < 1024) {
            return String.format(Locale.KOREA, "%.1fMB", mb);
        }
        return String.format(Locale.KOREA, "%.2fGB", mb / 1024.0);
    }

    public static String signed(long v) {
        return v > 0 ? "+" + v : String.valueOf(v);
    }

    /** "+3건" / "0건" */
    public static String deltaCount(long now, long initial) {
        long d = now - initial;
        return d > 0 ? "+" + d + "건" : (d == 0 ? "0건" : d + "건");
    }

    /** "처음 0건 → 지금 12건 (+12건)" 형태의 한 줄 요약 */
    public static String summary(Map<String, Object> g) {
        long iMem = JsonUtil.num(g, "initial_memories", 0);
        long cMem = JsonUtil.num(g, "current_memories", 0);
        long iB = JsonUtil.num(g, "initial_bytes", 0);
        long cB = JsonUtil.num(g, "current_bytes", 0);
        return "기억 " + iMem + "건 → " + cMem + "건 (" + deltaCount(cMem, iMem) + ") · "
                + humanBytes(iB) + " → " + humanBytes(cB) + " (" + humanBytes(cB - iB) + " 증가)";
    }

    /** 성장 카드 본문 (여러 줄). 데이터가 없으면 안내 문구. */
    public static String dashboard(Map<String, Object> g) {
        if (g == null || g.isEmpty()) {
            return "아직 성장 데이터가 없어요. 엔진이 열리면 자동으로 기록됩니다.";
        }
        long iMem = JsonUtil.num(g, "initial_memories", 0);
        long cMem = JsonUtil.num(g, "current_memories", 0);
        long iB = JsonUtil.num(g, "initial_bytes", 0);
        long cB = JsonUtil.num(g, "current_bytes", 0);
        long naver = JsonUtil.num(g, "naver_learned_count", 0);
        long device = JsonUtil.num(g, "device_facts_count", 0);
        long corr = JsonUtil.num(g, "self_corrections", 0);

        StringBuilder sb = new StringBuilder();
        sb.append("🌱 처음\n");
        sb.append("  기억 ").append(iMem).append("건 · ").append(humanBytes(iB)).append('\n');
        sb.append("📈 지금\n");
        sb.append("  기억 ").append(cMem).append("건 (").append(deltaCount(cMem, iMem)).append(")");
        sb.append(" · 지식 DB ").append(humanBytes(cB));
        sb.append(" (").append(humanBytes(cB - iB)).append(" 증가)\n");
        sb.append("🧠 쌓인 지식\n");
        sb.append("  네이버 학습 ").append(naver).append("건 · 폰 정보 ").append(device)
                .append("건 · 교정 ").append(corr).append("건\n");
        // 가중치 자기 개선(LoRA 어댑터) 현황 — 학습 전에는 0스텝으로 보인다.
        long steps = JsonUtil.num(g, "adapter_steps", 0);
        long aBytes = JsonUtil.num(g, "adapter_bytes", 0);
        double loss = JsonUtil.dbl(g, "adapter_last_loss", 0.0);
        long rank = JsonUtil.num(g, "adapter_rank", 0);
        long tokens = JsonUtil.num(g, "adapter_trained_tokens", 0);
        sb.append("🔧 가중치 어댑터(LoRA)\n");
        if (steps > 0 || aBytes > 0) {
            sb.append("  학습 ").append(steps).append("스텝 · 최근 loss ")
                    .append(String.format(Locale.KOREA, "%.3f", loss));
            sb.append(" · 파일 ").append(humanBytes(aBytes));
            sb.append("\n  rank ").append(rank).append(" · 학습 토큰 ").append(tokens).append("개\n");
        } else {
            sb.append("  아직 학습 전이에요. 이름·규칙을 가르치면 자동으로 쌓입니다.\n");
        }
        // v1.0.6: 폭주 진단 — 설정의 [어댑터 초기화] 를 권한다.
        if (JsonUtil.bool(g, "adapter_needs_reset", false)) {
            sb.append("  ⚠ 어댑터 가중치가 비정상으로 커졌어요. 설정 › 🧹 LoRA 어댑터 초기화를 눌러 주세요.\n");
        }
        String prof = JsonUtil.str(g, "profile_summary", "");
        if (!prof.isEmpty()) {
            sb.append("👤 프로필\n  ").append(prof).append('\n');
        }
        return sb.toString();
    }

    /** 성장 타임라인 (최근 max 개, 최신 위). */
    public static String timeline(Map<String, Object> g, int max) {
        List<Map<String, Object>> hist = JsonUtil.list(g, "history");
        if (hist.isEmpty()) {
            return "아직 기록이 없어요.";
        }
        StringBuilder sb = new StringBuilder();
        int shown = 0;
        for (int i = hist.size() - 1; i >= 0 && shown < max; i--, shown++) {
            Map<String, Object> p = hist.get(i);
            long ts = JsonUtil.num(p, "ts", 0);
            sb.append("· ").append(timeOf(ts))
                    .append("  기억 ").append(JsonUtil.num(p, "memories", 0)).append("건")
                    .append(" · ").append(humanBytes(JsonUtil.num(p, "bytes", 0)));
            long nv = JsonUtil.num(p, "naver", 0);
            long dv = JsonUtil.num(p, "device", 0);
            long cf = JsonUtil.num(p, "corrections", 0);
            if (nv + dv + cf > 0) {
                sb.append(" (네이버 ").append(nv).append(" / 폰 ").append(dv)
                        .append(" / 교정 ").append(cf).append(")");
            }
            sb.append('\n');
        }
        return sb.toString();
    }

    public static String timeOf(long unixSeconds) {
        if (unixSeconds <= 0) {
            return "-";
        }
        SimpleDateFormat f = new SimpleDateFormat("MM/dd HH:mm", Locale.KOREA);
        return f.format(new Date(unixSeconds * 1000L));
    }

    // ------------------------------------------------------------ 실시간 학습 로그(1.0.5)

    /** 주제를 고른 이유(러스트 grow_log.source) — 사람이 읽는 말로. */
    public static String sourceLabel(String source) {
        if (source == null) {
            return "";
        }
        switch (source) {
            case "pending":
                return "미해결 질문";
            case "chain":
                return "꼬리물기";
            case "seed":
                return "기본 주제";
            case "seed-cycle":
                return "기본 주제(순환)";
            case "manual":
                return "직접 지정";
            default:
                return source;
        }
    }

    /** 학습 상태 표시. */
    public static String statusLabel(String status) {
        if (status == null) {
            return "";
        }
        switch (status) {
            case "learned":
                return "배움";
            case "duplicate":
                return "이미 앎";
            case "error":
                return "실패";
            default:
                return status;
        }
    }

    public static String statusMark(String status) {
        if ("learned".equals(status)) {
            return "🌱";
        }
        if ("duplicate".equals(status)) {
            return "↔";
        }
        return "⚠";
    }

    /**
     * 성장 탭의 `실시간 학습 로그` — `grow.log` JSON 을 시간순(최신 위)으로 펼친다.
     *
     * <p>한 줄 예: {@code · 12/05 08:41  🌱 양자컴퓨터 · 새 기억 +1 · LoRA +16스텝 (loss 3.120→2.980)}
     * 그 다음 줄에 근거(미해결 질문/꼬리물기/기본 주제)와 문서 제목을 보여 준다.
     */
    public static String selfGrowLog(Map<String, Object> g, int max) {
        if (g == null || g.isEmpty()) {
            return "아직 학습 로그가 없어요. [스스로 성장] 을 켜면 주기마다 쌓입니다.";
        }
        List<Map<String, Object>> items = JsonUtil.list(g, "items");
        StringBuilder sb = new StringBuilder();
        long total = JsonUtil.num(g, "count", 0);
        long pending = JsonUtil.num(g, "pending", 0);
        long steps = JsonUtil.num(g, "adapter_steps", 0);
        sb.append("총 ").append(total).append("걸음 · LoRA ").append(steps).append("스텝");
        if (pending > 0) {
            sb.append(" · 대기 질문 ").append(pending).append("건");
        }
        sb.append('\n');
        if (items.isEmpty()) {
            sb.append("아직 학습 로그가 없어요. [스스로 성장] 을 켜면 주기마다 쌓입니다.");
            return sb.toString();
        }
        int shown = 0;
        for (Map<String, Object> e : items) {
            if (shown >= max) {
                break;
            }
            shown++;
            String status = JsonUtil.str(e, "status", "");
            String query = JsonUtil.str(e, "query", "");
            long newMem = JsonUtil.num(e, "new_memories", 0);
            long delta = JsonUtil.num(e, "adapter_step_delta", 0);
            double lossBefore = JsonUtil.dbl(e, "loss_before", 0.0);
            double lossAfter = JsonUtil.dbl(e, "loss_after", 0.0);
            String note = JsonUtil.str(e, "note", "");
            String title = JsonUtil.str(e, "title", "");
            String source = JsonUtil.str(e, "source", "");

            sb.append("· ").append(timeOf(JsonUtil.num(e, "ts", 0)))
                    .append("  ").append(statusMark(status)).append(" ").append(query)
                    .append(" — ").append(statusLabel(status));
            if (newMem > 0) {
                sb.append(" · 새 기억 +").append(newMem);
            }
            if (delta > 0) {
                sb.append(" · LoRA +").append(delta).append("스텝");
                if (lossBefore > 0 && lossAfter > 0) {
                    sb.append(" (loss ")
                            .append(String.format(Locale.KOREA, "%.3f", lossBefore))
                            .append("→")
                            .append(String.format(Locale.KOREA, "%.3f", lossAfter))
                            .append(")");
                }
            }
            sb.append('\n');
            String src = sourceLabel(source);
            if (!src.isEmpty() || !title.isEmpty()) {
                sb.append("    ");
                if (!src.isEmpty()) {
                    sb.append("근거 ").append(src);
                }
                if (!title.isEmpty()) {
                    if (!src.isEmpty()) {
                        sb.append(" · ");
                    }
                    sb.append(title);
                }
                sb.append('\n');
            }
            if (!note.isEmpty() && !"learned".equals(status)) {
                sb.append("    ").append(note).append('\n');
            }
        }
        return sb.toString();
    }

    /** 다음 학습 대기 주제 한 줄 — 성장 탭 하단 안내. */
    public static String pendingTopics(Map<String, Object> g) {
        List<Object> list = JsonUtil.listRaw(g, "pending_topics");
        if (list == null || list.isEmpty()) {
            return "";
        }
        StringBuilder sb = new StringBuilder("대기 중인 질문: ");
        int n = 0;
        for (Object o : list) {
            if (n >= 3) {
                sb.append(" …");
                break;
            }
            if (n > 0) {
                sb.append(", ");
            }
            sb.append(String.valueOf(o));
            n++;
        }
        return sb.toString();
    }
}
