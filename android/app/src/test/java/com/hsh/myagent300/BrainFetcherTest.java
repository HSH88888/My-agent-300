package com.hsh.myagent300;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * 안드로이드 쪽은 **전송만** 한다 — 그 전송이 리다이렉트·이어받기·404 판정을 제대로 하는지 검사한다.
 * 계획·병합·SHA-256 검증은 러스트(`src/brain.rs`)의 `cargo test` 가 맡는다.
 *
 * <p>단위 테스트 컴파일 경로에는 JDK 의 {@code com.sun.net.httpserver} 가 없으므로(android.jar 로
 * 컴파일), 필요한 만큼만 {@link ServerSocket} 으로 초소형 HTTP 서버를 직접 만든다.
 */
public class BrainFetcherTest {

    private TinyServer server;
    private File dir;

    @Before
    public void setUp() throws Exception {
        dir = Files.createTempDirectory("brainfetcher").toFile();
        server = new TinyServer();
    }

    @After
    public void tearDown() {
        if (server != null) {
            server.close();
        }
        deleteTree(dir);
    }

    private static void deleteTree(File f) {
        File[] kids = f.listFiles();
        if (kids != null) {
            for (File k : kids) {
                deleteTree(k);
            }
        }
        f.delete();
    }

    private static byte[] bytes(int n, int seed) {
        byte[] b = new byte[n];
        for (int i = 0; i < n; i++) {
            b[i] = (byte) ((i * 31 + seed) & 0xff);
        }
        return b;
    }

    // ------------------------------------------------------------ 전송 규칙

    @Test
    public void progressText_shows_part_number_and_total() {
        long mb = 1024L * 1024L;
        String s = BrainFetcher.progressText(2, 5, 88 * mb, 269 * mb);
        assertTrue(s, s.startsWith("2/5 조각 받는 중"));
        assertTrue(s, s.contains("88.0MB"));
        assertTrue(s, s.contains("269.0MB"));
        assertTrue(s, s.contains("(32%)"));

        // 전체 크기를 모를 때(주소만 있는 경우)는 번호와 받은 양만
        String t = BrainFetcher.progressText(3, 0, 5 * mb, 0);
        assertTrue(t, t.startsWith("3번째 조각 받는 중"));
        assertFalse(t, t.contains("/"));

        // 100% 를 넘지 않는다(서버가 크기를 잘못 알려 준 경우)
        String u = BrainFetcher.progressText(1, 1, 10 * mb, 5 * mb);
        assertTrue(u, u.contains("(100%)"));
    }

    @Test
    public void plan_parses_rust_json_fields() throws Exception {
        String json = "{\"ok\":true,\"is_default\":true,"
                + "\"target\":\"qwen2.5-0.5b-instruct-q4.rma300\","
                + "\"expected_sha256\":\"53a670d36b613ad722002dfaa6ce67a4ab20154061f2f2a173d54d32764bac11\","
                + "\"expected_size\":281927107,\"total_expected\":281927107,"
                + "\"part_name_template\":\"qwen2.5-0.5b-instruct-q4.rma300.part{index}.dl\","
                + "\"part_width\":2,\"prober\":null,"
                + "\"parts\":[{\"index\":1,\"url\":\"https://h/m.part01\",\"expected_size\":67108864,"
                + "\"file\":\"qwen2.5-0.5b-instruct-q4.rma300.part01.dl\"}]}";
        BrainFetcher.Plan p = BrainFetcher.Plan.fromJson(json);
        assertTrue(p.isDefault);
        assertEquals("qwen2.5-0.5b-instruct-q4.rma300", p.target);
        assertEquals(281927107L, p.totalExpected);
        assertEquals(1, p.parts.size());
        assertEquals("https://h/m.part01", p.parts.get(0).url);
        assertEquals(67108864L, p.parts.get(0).expectedSize);
        assertFalse(p.usesProbe());
    }

    @Test
    public void plan_error_json_becomes_IOException_with_message() {
        try {
            BrainFetcher.Plan.fromJson("{\"ok\":false,\"error\":\"http(s) 주소만 받을 수 있습니다\"}");
            fail("예외가 나야 한다");
        } catch (IOException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("http(s)"));
        }
    }

    @Test
    public void plan_prober_makes_zero_padded_urls_and_names() throws Exception {
        String json = "{\"ok\":true,\"is_default\":false,\"target\":\"m.rma300\","
                + "\"expected_sha256\":\"\",\"expected_size\":0,\"total_expected\":0,"
                + "\"part_name_template\":\"m.rma300.part{index}.dl\",\"part_width\":2,"
                + "\"prober\":{\"base\":\"https://h/d/m.rma300.part\",\"start\":1,\"width\":2,\"max\":64},"
                + "\"parts\":[]}";
        BrainFetcher.Plan p = BrainFetcher.Plan.fromJson(json);
        assertTrue(p.usesProbe());
        assertEquals("https://h/d/m.rma300.part03", p.urlFor(3));
        assertEquals("https://h/d/m.rma300.part12", p.urlFor(12));
        assertEquals("m.rma300.part07.dl", p.fileFor(7));
    }

    // ------------------------------------------------------------ 실제 전송

    @Test
    public void download_part_follows_302_and_writes_bytes() throws Exception {
        final byte[] data = bytes(300 * 1024, 1);
        server.route("/part01", h -> {
            Resp r = new Resp(302, new byte[0]);
            r.headers.put("Location", server.base() + "/real/part01");
            return r;
        });
        server.route("/real/part01", h -> new Resp(200, data));

        File dst = new File(dir, "m.rma300.part01.dl");
        AtomicLong last = new AtomicLong();
        long n = BrainFetcher.downloadPart(server.base() + "/part01", dst,
                (done, total) -> last.set(done), () -> false);
        assertEquals(data.length, n);
        assertArrayEquals(data, Files.readAllBytes(dst.toPath()));
        assertEquals(data.length, last.get());
    }

    @Test
    public void download_part_resumes_with_range_header() throws Exception {
        final byte[] data = bytes(100 * 1024, 7);
        final AtomicReference<String> rangeSeen = new AtomicReference<>();
        final AtomicInteger calls = new AtomicInteger();
        server.route("/m.part02", h -> {
            calls.incrementAndGet();
            String range = h.get("range");
            rangeSeen.set(range);
            Resp r = new Resp(range == null ? 200 : 206, slice(data, range));
            if (range != null) {
                int start = rangeStart(range);
                r.headers.put("Content-Range",
                        "bytes " + start + "-" + (data.length - 1) + "/" + data.length);
            }
            return r;
        });

        File dst = new File(dir, "m.rma300.part02.dl");
        // 앞 4096 바이트만 받아 둔 상태
        Files.write(dst.toPath(), Arrays.copyOf(data, 4096));

        long n = BrainFetcher.downloadPart(server.base() + "/m.part02", dst, null, () -> false);
        assertEquals(data.length, n);
        assertEquals(1, calls.get());
        assertEquals("bytes=4096-", rangeSeen.get());
        assertArrayEquals(data, Files.readAllBytes(dst.toPath()));
    }

    @Test
    public void download_part_restarts_when_server_ignores_range() throws Exception {
        final byte[] data = bytes(20 * 1024, 3);
        server.route("/m.part03", h -> new Resp(200, data));
        File dst = new File(dir, "m.rma300.part03.dl");
        Files.write(dst.toPath(), bytes(5000, 99)); // 잘못된 앞부분
        long n = BrainFetcher.downloadPart(server.base() + "/m.part03", dst, null, () -> false);
        assertEquals(data.length, n);
        assertArrayEquals(data, Files.readAllBytes(dst.toPath()));
    }

    @Test
    public void download_part_reports_404_so_probe_can_stop() {
        server.route("/m.part09", h -> new Resp(404, new byte[0]));
        File dst = new File(dir, "m.rma300.part09.dl");
        try {
            BrainFetcher.downloadPart(server.base() + "/m.part09", dst, null, () -> false);
            fail("404 는 예외여야 한다");
        } catch (BrainFetcher.HttpStatus e) {
            assertEquals(404, e.code);
        } catch (IOException e) {
            fail("HttpStatus 여야 한다: " + e);
        }
        assertFalse(dst.exists());
    }

    @Test
    public void cancel_keeps_partial_file_for_resume() throws Exception {
        final byte[] data = bytes(2 * 1024 * 1024, 5);
        server.route("/big.part01", h -> new Resp(200, data));
        File dst = new File(dir, "big.rma300.part01.dl");
        try {
            BrainFetcher.downloadPart(server.base() + "/big.part01", dst, null, () -> true);
            fail("취소되면 Canceled");
        } catch (BrainFetcher.Canceled expected) {
            assertNotNull(expected);
        }
        assertTrue("받다 만 조각은 이어받기 위해 남긴다", dst.isFile());
    }

    @Test
    public void redirect_without_location_is_an_error() {
        server.route("/noloc", h -> new Resp(302, new byte[0]));
        try {
            BrainFetcher.downloadPart(server.base() + "/noloc", new File(dir, "x.dl"), null, () -> false);
            fail("Location 이 없으면 예외");
        } catch (IOException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("Location"));
        }
    }

    @Test
    public void probe_style_downloads_stop_at_first_missing_part() throws Exception {
        // .part01, .part02 는 있고 .part03 은 404 → 두 조각만 받고 멈춘다
        server.route("/p.part01", h -> new Resp(200, bytes(1000, 1)));
        server.route("/p.part02", h -> new Resp(200, bytes(1000, 2)));
        server.route("/p.part03", h -> new Resp(404, new byte[0]));
        int got = 0;
        for (int i = 1; i <= 5; i++) {
            File dst = new File(dir, "p.rma300.part0" + i + ".dl");
            try {
                BrainFetcher.downloadPart(server.base() + "/p.part0" + i, dst, null, () -> false);
                got++;
            } catch (BrainFetcher.HttpStatus e) {
                if (e.code == 404) {
                    break;
                }
                throw e;
            }
        }
        assertEquals(2, got);
    }

    // ------------------------------------------------------------ 도우미

    private static int rangeStart(String range) {
        return Integer.parseInt(range.substring("bytes=".length(), range.indexOf('-')));
    }

    private static byte[] slice(byte[] data, String range) {
        if (range == null) {
            return data;
        }
        int start = rangeStart(range);
        return Arrays.copyOfRange(data, start, data.length);
    }

    /** 상태 코드·본문·헤더만 돌려 주는 초소형 응답 */
    static final class Resp {
        final int code;
        final byte[] body;
        final Map<String, String> headers = new LinkedHashMap<>();

        Resp(int code, byte[] body) {
            this.code = code;
            this.body = body;
        }
    }

    interface Route {
        Resp respond(Map<String, String> headers) throws IOException;
    }

    /**
     * 테스트용 HTTP/1.1 서버 — 요청 한 줄(경로)과 헤더만 읽고 응답을 쓴 뒤 연결을 닫는다.
     * (리다이렉트·Range·404 를 흉내 내는 데 필요한 최소한)
     */
    static final class TinyServer {
        private final ServerSocket socket;
        private final Map<String, Route> routes = new HashMap<>();
        private volatile boolean running = true;

        TinyServer() throws IOException {
            socket = new ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"));
            Thread t = new Thread(this::loop, "tiny-http");
            t.setDaemon(true);
            t.start();
        }

        String base() {
            return "http://127.0.0.1:" + socket.getLocalPort();
        }

        void route(String path, Route r) {
            routes.put(path, r);
        }

        void close() {
            running = false;
            try {
                socket.close();
            } catch (IOException ignored) {
                // 이미 닫힘
            }
        }

        private void loop() {
            while (running && !socket.isClosed()) {
                try (Socket s = socket.accept()) {
                    BufferedReader in = new BufferedReader(
                            new InputStreamReader(s.getInputStream(), StandardCharsets.ISO_8859_1));
                    String requestLine = in.readLine();
                    if (requestLine == null) {
                        continue;
                    }
                    String[] parts = requestLine.split(" ");
                    String path = parts.length > 1 ? parts[1] : "/";
                    Map<String, String> headers = new HashMap<>();
                    String line;
                    while ((line = in.readLine()) != null && !line.isEmpty()) {
                        int i = line.indexOf(':');
                        if (i > 0) {
                            headers.put(line.substring(0, i).trim().toLowerCase(Locale.ROOT),
                                    line.substring(i + 1).trim());
                        }
                    }
                    Route r = routes.get(path);
                    Resp resp = r == null ? new Resp(404, new byte[0]) : r.respond(headers);
                    write(s, resp);
                } catch (IOException e) {
                    // accept/read 실패(닫힘 포함) → 루프 종료 조건은 while 에서 판단
                    if (!running) {
                        return;
                    }
                }
            }
        }

        private static void write(Socket s, Resp resp) throws IOException {
            OutputStream out = s.getOutputStream();
            StringBuilder head = new StringBuilder();
            head.append("HTTP/1.1 ").append(resp.code).append(' ')
                    .append(resp.code == 200 ? "OK" : resp.code == 206 ? "Partial Content"
                            : resp.code == 302 ? "Found" : resp.code == 404 ? "Not Found" : "Status")
                    .append("\r\n");
            head.append("Connection: close\r\n");
            head.append("Content-Length: ").append(resp.body.length).append("\r\n");
            for (Map.Entry<String, String> e : resp.headers.entrySet()) {
                head.append(e.getKey()).append(": ").append(e.getValue()).append("\r\n");
            }
            head.append("\r\n");
            out.write(head.toString().getBytes(StandardCharsets.ISO_8859_1));
            out.write(resp.body);
            out.flush();
        }
    }
}
