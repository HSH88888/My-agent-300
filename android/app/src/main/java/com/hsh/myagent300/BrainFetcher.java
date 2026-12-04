package com.hsh.myagent300;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * 기본 뇌(`.rma300`) 조각 다운로드의 **얇은 전송 계층**.
 *
 * <p>역할 분담 — 판단은 전부 러스트({@code rma300::brain}, JNI {@link AgentEngine})가 한다.
 * <ul>
 *   <li>러스트: 어떤 조각을 몇 개 받을지(계획 JSON), 조각 병합, SHA-256·크기·{@code RMA300} 헤더
 *       검증, 모델 자동 연결</li>
 *   <li>이 클래스: TLS 가 있는 {@link HttpURLConnection} 으로 **바이트만** 받아 파일로 저장.
 *       302 리다이렉트 추적, 이어받기(Range), 404 로 조각 끝 판정, 진행률 표시</li>
 * </ul>
 *
 * <p>실패·취소 시 조각 파일(`*.dl`)은 지우지 않는다 → 같은 버튼을 다시 누르면 이어받는다.
 * 합치기까지 성공하면 러스트가 조각을 정리한다.
 */
public final class BrainFetcher {

    /** 화면 갱신용 콜백(백그라운드 스레드에서 불린다). */
    public interface Listener {
        /** 진행 상태 한 줄 (예: "2/5 조각 받는 중 · 88.0MB / 269.0MB (33%)") */
        void onState(String text);

        /** 러스트가 병합·검증·모델 연결까지 끝낸 결과 JSON */
        void onDone(String finishJson);

        /** 오류. resumable 이면 다시 누를 때 이어받는다. */
        void onError(String message, boolean resumable);
    }

    /** 취소 여부 확인 */
    public interface Control {
        boolean canceled();
    }

    /** 조각 진행 콜백 */
    public interface Chunk {
        void onBytes(long partDone, long partTotal);
    }

    /** 조각 하나 */
    public static final class Part {
        public final int index;
        public final String url;
        public final long expectedSize;
        public final String file;

        Part(int index, String url, long expectedSize, String file) {
            this.index = index;
            this.url = url;
            this.expectedSize = expectedSize;
            this.file = file;
        }
    }

    /** 러스트가 만든 계획(JSON)을 자바에서 읽기 쉽게 옮긴 것. */
    public static final class Plan {
        public final String target;
        public final String expectedSha256;
        public final long expectedSize;
        public final long totalExpected;
        public final boolean isDefault;
        public final List<Part> parts;
        /** `.part01` 하나만 알 때: 번호 앞부분(예: "https://…/m.rma300.part") */
        public final String probeBase;
        public final int probeStart;
        public final int probeWidth;
        public final int probeMax;
        public final String partNameTemplate;

        private Plan(String target, String expectedSha256, long expectedSize, long totalExpected,
                     boolean isDefault, List<Part> parts, String probeBase, int probeStart,
                     int probeWidth, int probeMax, String partNameTemplate) {
            this.target = target;
            this.expectedSha256 = expectedSha256;
            this.expectedSize = expectedSize;
            this.totalExpected = totalExpected;
            this.isDefault = isDefault;
            this.parts = parts;
            this.probeBase = probeBase;
            this.probeStart = probeStart;
            this.probeWidth = probeWidth;
            this.probeMax = probeMax;
            this.partNameTemplate = partNameTemplate;
        }

        public boolean usesProbe() {
            return parts.isEmpty() && probeBase != null && !probeBase.isEmpty();
        }

        /** 템플릿 모드에서 index 번째 조각 주소 */
        public String urlFor(int index) {
            return probeBase + String.format(Locale.ROOT, "%0" + probeWidth + "d", index);
        }

        /** 템플릿 모드에서 index 번째 조각 저장 이름 */
        public String fileFor(int index) {
            return partNameTemplate.replace("{index}",
                    String.format(Locale.ROOT, "%0" + probeWidth + "d", index));
        }

        /** 러스트 계획 JSON → Plan. 실패하면 IOException(사용자에게 보여 줄 한국어 메시지). */
        public static Plan fromJson(String json) throws IOException {
            Map<String, Object> m = JsonUtil.parseObject(json == null ? "" : json);
            if (!JsonUtil.bool(m, "ok", false)) {
                throw new IOException(JsonUtil.str(m, "error", "다운로드 계획을 세우지 못했어요"));
            }
            List<Part> parts = new ArrayList<>();
            for (Map<String, Object> p : JsonUtil.list(m, "parts")) {
                parts.add(new Part(
                        (int) JsonUtil.num(p, "index", parts.size() + 1),
                        JsonUtil.str(p, "url", ""),
                        JsonUtil.num(p, "expected_size", 0),
                        JsonUtil.str(p, "file", "")));
            }
            String base = "";
            int start = 1;
            int width = 2;
            int max = 64;
            @SuppressWarnings("unchecked")
            Map<String, Object> prober = (Map<String, Object>) m.get("prober");
            if (prober != null) {
                base = JsonUtil.str(prober, "base", "");
                start = (int) JsonUtil.num(prober, "start", 1);
                width = (int) JsonUtil.num(prober, "width", 2);
                max = (int) JsonUtil.num(prober, "max", 64);
            }
            return new Plan(
                    JsonUtil.str(m, "target", "model.rma300"),
                    JsonUtil.str(m, "expected_sha256", ""),
                    JsonUtil.num(m, "expected_size", 0),
                    JsonUtil.num(m, "total_expected", 0),
                    JsonUtil.bool(m, "is_default", false),
                    parts, base, start, Math.max(1, width), Math.max(1, max),
                    JsonUtil.str(m, "part_name_template", "{index}.dl"));
        }
    }

    private final AgentEngine engine;
    private final File dir;
    private volatile boolean canceled;

    public BrainFetcher(AgentEngine engine, File dir) {
        this.engine = engine;
        this.dir = dir;
    }

    /** 취소 — 조각 파일은 남겨 두므로 다시 시작하면 이어받는다. */
    public void cancel() {
        canceled = true;
    }

    public boolean isCanceled() {
        return canceled;
    }

    /**
     * 입력(빈 값=기본 뇌 / `.rma300` URL / `.partNN` URL / 여러 줄·쉼표 목록)을 받아
     * 계획 → 조각 다운로드 → 러스트 병합·검증·모델 연결까지 수행한다. **블로킹**(IO 스레드에서 호출).
     */
    public void run(String input, Listener l) {
        Plan plan;
        try {
            String planJson = engine.brainPlan(input == null ? "" : input);
            if (planJson == null) {
                l.onError("러스트 엔진을 불러오지 못해 다운로드 계획을 세울 수 없어요.", false);
                return;
            }
            plan = Plan.fromJson(planJson);
        } catch (Exception e) {
            l.onError("주소를 확인해 주세요: " + e.getMessage(), false);
            return;
        }

        List<String> files = new ArrayList<>();
        long total = plan.totalExpected;
        long done = 0;
        try {
            if (plan.usesProbe()) {
                int index = plan.probeStart;
                int got = 0;
                while (got < plan.probeMax) {
                    if (canceled) {
                        l.onError("취소했어요. 다시 누르면 이어받아요.", true);
                        return;
                    }
                    String url = plan.urlFor(index);
                    String file = plan.fileFor(index);
                    File dst = new File(dir, file);
                    try {
                        long n = fetchOne(url, dst, 0, done, total, got + 1, 0, l);
                        done += n;
                        files.add(file);
                        got++;
                        index++;
                    } catch (HttpStatus e) {
                        // 404 = 조각이 더 없다 → 여기까지가 전부
                        if (e.code == 404 || e.code == 403 || e.code == 410) {
                            break;
                        }
                        throw e;
                    }
                }
                if (files.isEmpty()) {
                    l.onError("조각을 찾지 못했어요 (404). 주소를 확인해 주세요.", false);
                    return;
                }
            } else {
                int n = plan.parts.size();
                for (int k = 0; k < n; k++) {
                    if (canceled) {
                        l.onError("취소했어요. 다시 누르면 이어받아요.", true);
                        return;
                    }
                    Part p = plan.parts.get(k);
                    long size = fetchOne(p.url, new File(dir, p.file), p.expectedSize,
                            done, total, k + 1, n, l);
                    done += size;
                    files.add(p.file);
                }
            }
        } catch (Canceled e) {
            l.onError("취소했어요. 다시 누르면 이어받아요.", true);
            return;
        } catch (Exception e) {
            l.onError("받는 중 문제가 생겼어요: " + e.getMessage()
                    + " — 다시 누르면 이어받아요.", true);
            return;
        }

        // 러스트: 병합 + SHA-256/크기/헤더 검증 + 모델 자동 연결
        l.onState("합치는 중… (" + files.size() + "조각 · " + GrowthFormatter.humanBytes(done)
                + (total > 0 ? " / " + GrowthFormatter.humanBytes(total) : "") + ")");
        String spec = finishSpec(plan, files);
        String out;
        try {
            out = engine.brainFinish(spec);
        } catch (Throwable t) {
            l.onError("합치는 중 문제가 생겼어요: " + t, true);
            return;
        }
        if (out == null) {
            l.onError("러스트 엔진이 응답하지 않아 합치지 못했어요.", true);
            return;
        }
        Map<String, Object> res = JsonUtil.parseObject(out);
        if (!JsonUtil.bool(res, "ok", false)) {
            l.onError("검증에 실패했어요: " + JsonUtil.str(res, "error", "알 수 없는 오류")
                    + " — 다시 누르면 이어받아요.", true);
            return;
        }
        l.onDone(out);
    }

    /** 조각 하나 받기. 이미 다 받은 조각(기대 크기와 같음)은 건너뛴다. */
    private long fetchOne(String url, File dst, long expectedSize, long doneBefore, long total,
                          int partNo, int partCount, Listener l) throws IOException {
        if (expectedSize > 0 && dst.isFile() && dst.length() == expectedSize) {
            l.onState(progressText(partNo, partCount, doneBefore + expectedSize, total) + " (이미 받음)");
            return expectedSize;
        }
        final long base = doneBefore;
        long size = downloadPart(url, dst, (partDone, partTotal) ->
                        l.onState(progressText(partNo, partCount, base + partDone, total)),
                () -> canceled);
        if (expectedSize > 0 && size != expectedSize) {
            throw new IOException(partNo + "번째 조각 크기가 " + size + "바이트(" + expectedSize + " 기대)");
        }
        return size;
    }

    private String finishSpec(Plan plan, List<String> files) {
        StringBuilder sb = new StringBuilder();
        sb.append("{\"dir\":").append(JsonUtil.quote(dir.getAbsolutePath()))
                .append(",\"target\":").append(JsonUtil.quote(plan.target))
                .append(",\"expected_sha256\":").append(JsonUtil.quote(plan.expectedSha256))
                .append(",\"expected_size\":").append(plan.expectedSize)
                .append(",\"files\":[");
        for (int i = 0; i < files.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(JsonUtil.quote(files.get(i)));
        }
        sb.append("]}");
        return sb.toString();
    }

    // ------------------------------------------------------------ 전송(테스트 대상)

    /** HTTP 오류(404 등)를 구분하기 위한 예외 */
    public static final class HttpStatus extends IOException {
        public final int code;

        HttpStatus(int code) {
            super("HTTP " + code);
            this.code = code;
        }
    }

    /** 사용자가 취소함 */
    public static final class Canceled extends IOException {
        Canceled() {
            super("취소");
        }
    }

    /**
     * 한 조각을 받아 {@code dst} 에 저장하고, 저장된 조각 크기를 돌려준다.
     *
     * <p>이미 받은 바이트가 있으면 {@code Range: bytes=N-} 로 이어받고(206), 서버가 무시하면
     * 처음부터 다시 받는다(200). 302 리다이렉트는 최대 6번 따라간다(GitHub Releases).
     */
    static long downloadPart(String url, File dst, Chunk cb, Control control) throws IOException {
        File parent = dst.getParentFile();
        if (parent != null && !parent.isDirectory() && !parent.mkdirs()) {
            throw new IOException("저장 폴더를 만들 수 없어요: " + parent);
        }
        for (int attempt = 0; attempt < 2; attempt++) {
            long have = dst.isFile() ? dst.length() : 0;
            HttpURLConnection conn = open(url, have);
            try {
                int code = conn.getResponseCode();
                if (code == 416 && attempt == 0) {
                    // 이어받기 위치가 서버 범위를 벗어남 → 처음부터
                    dst.delete();
                    continue;
                }
                if (code >= 400) {
                    throw new HttpStatus(code);
                }
                boolean append = have > 0 && code == 206;
                long startAt = append ? have : 0;
                long len = conn.getContentLengthLong();
                long partTotal = len > 0 ? startAt + len : -1;
                try (InputStream in = conn.getInputStream();
                     FileOutputStream os = new FileOutputStream(dst, append)) {
                    byte[] buf = new byte[64 * 1024];
                    long done = startAt;
                    int n;
                    while ((n = in.read(buf)) > 0) {
                        if (control != null && control.canceled()) {
                            os.flush();
                            throw new Canceled();
                        }
                        os.write(buf, 0, n);
                        done += n;
                        if (cb != null) {
                            cb.onBytes(done, partTotal);
                        }
                    }
                    os.flush();
                    return done;
                }
            } finally {
                conn.disconnect();
            }
        }
        throw new IOException("이어받기에 실패했어요");
    }

    /**
     * 리다이렉트를 직접 따라가며 연결을 연다. {@code autoFollowRedirects} 는 302 응답에서
     * 스트림이 닫히는 기기가 있어 직접 처리한다. {@code resumeFrom > 0} 이면 Range 헤더를 붙인다.
     */
    static HttpURLConnection open(String url, long resumeFrom) throws IOException {
        String current = url;
        for (int hop = 0; hop < 6; hop++) {
            HttpURLConnection c = (HttpURLConnection) new URL(current).openConnection();
            c.setInstanceFollowRedirects(false);
            c.setConnectTimeout(15000);
            c.setReadTimeout(30000);
            c.setRequestProperty("User-Agent", NaverClient.USER_AGENT);
            c.setRequestProperty("Accept", "*/*");
            if (resumeFrom > 0) {
                c.setRequestProperty("Range", "bytes=" + resumeFrom + "-");
            }
            int code = c.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String location = c.getHeaderField("Location");
                c.disconnect();
                if (location == null) {
                    throw new IOException("이동 주소(Location)가 없어요");
                }
                current = new URL(new URL(current), location).toString();
                continue;
            }
            return c;
        }
        throw new IOException("리다이렉트가 너무 많아요");
    }

    /** "2/5 조각 받는 중 · 88.0MB / 269.0MB (33%)" — 진행률 표시용 */
    static String progressText(int partNo, int partCount, long done, long total) {
        StringBuilder sb = new StringBuilder();
        if (partCount > 0) {
            sb.append(partNo).append('/').append(partCount).append(" 조각 받는 중");
        } else {
            sb.append(partNo).append("번째 조각 받는 중");
        }
        sb.append(" · ").append(GrowthFormatter.humanBytes(done));
        if (total > 0) {
            sb.append(" / ").append(GrowthFormatter.humanBytes(total));
            int pct = (int) Math.min(100, done * 100 / total);
            sb.append(" (").append(pct).append("%)");
        }
        return sb.toString();
    }
}
