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
}
