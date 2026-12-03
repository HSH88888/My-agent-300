package com.hsh.myagent300;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.zip.GZIPInputStream;

/**
 * 네이버 검색 HTML 수집기 — 안드로이드 표준 {@link HttpURLConnection} 만 사용한다(SDK 추가 없음).
 *
 * <p>역할 분담: TLS/HTTP 는 OS(자바)가 처리하고, HTML 파싱·사실 추출·영구 저장은 순수 러스트
 * 엔진이 한다({@code AgentEngine.learnHtml}). 이렇게 하면 PC(순수 std + curl 래퍼)와
 * 안드로이드가 같은 추출 파이프라인을 공유한다.
 */
public final class NaverClient {

    public static final String USER_AGENT =
            "Mozilla/5.0 (Linux; Android 14; My-agent-300) AppleWebKit/537.36 "
                    + "(KHTML, like Gecko) Chrome/124.0 Safari/537.36";

    /** HTML 최대 크기 (엔진 쪽 상한과 동일하게 2MB) */
    public static final int MAX_BYTES = 2 * 1024 * 1024;

    private NaverClient() {
    }

    public static String searchUrl(String query) {
        return "https://search.naver.com/search.naver?where=nexearch&ie=utf8&query=" + urlEncode(query);
    }

    public static String fetchNaver(String query) throws IOException {
        return fetch(searchUrl(query));
    }

    public static String fetch(String url) throws IOException {
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection) new URL(url).openConnection();
            c.setRequestMethod("GET");
            c.setConnectTimeout(10000);
            c.setReadTimeout(20000);
            c.setInstanceFollowRedirects(true);
            c.setRequestProperty("User-Agent", USER_AGENT);
            c.setRequestProperty("Accept", "text/html,application/xhtml+xml");
            c.setRequestProperty("Accept-Language", "ko,en;q=0.8");
            c.setRequestProperty("Accept-Encoding", "gzip");
            int code = c.getResponseCode();
            InputStream in = code >= 400 ? c.getErrorStream() : c.getInputStream();
            if (in == null) {
                throw new IOException("HTTP " + code + " (빈 응답)");
            }
            String enc = c.getContentEncoding();
            if (enc != null && enc.toLowerCase().contains("gzip")) {
                in = new GZIPInputStream(in);
            }
            byte[] body = readCapped(in, MAX_BYTES);
            if (code >= 400) {
                throw new IOException("HTTP " + code);
            }
            return new String(body, charsetOf(c.getContentType(), body));
        } finally {
            if (c != null) {
                c.disconnect();
            }
        }
    }

    static byte[] readCapped(InputStream in, int max) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream(64 * 1024);
        byte[] buf = new byte[16 * 1024];
        int total = 0;
        int n;
        while ((n = in.read(buf)) > 0) {
            int keep = Math.min(n, max - total);
            if (keep > 0) {
                out.write(buf, 0, keep);
                total += keep;
            }
            if (total >= max) {
                break;
            }
        }
        return out.toByteArray();
    }

    /** Content-Type 의 charset, 없으면 meta 태그, 그래도 없으면 UTF-8 (네이버는 UTF-8). */
    static String charsetOf(String contentType, byte[] body) {
        if (contentType != null) {
            String lower = contentType.toLowerCase();
            int p = lower.indexOf("charset=");
            if (p >= 0) {
                String v = valueAfter(lower, p + 8);
                if (!v.isEmpty()) {
                    return v;
                }
            }
        }
        try {
            String head = new String(body, 0, Math.min(body.length, 2048), "ISO-8859-1").toLowerCase();
            int p = head.indexOf("charset=");
            if (p >= 0) {
                String v = valueAfter(head, p + 8);
                if (!v.isEmpty()) {
                    return v;
                }
            }
        } catch (Exception ignored) {
            // 바이트가 짧거나 깨져도 UTF-8 로 진행
        }
        return "UTF-8";
    }

    /** "charset=" 뒤의 charset 이름만 뽑는다 (앞쪽 따옴표/공백 무시). */
    private static String valueAfter(String s, int from) {
        StringBuilder sb = new StringBuilder();
        for (int i = from; i < s.length(); i++) {
            char c = s.charAt(i);
            boolean delim = c == '"' || c == '\'' || c == '>' || c == '/' || c == ';'
                    || Character.isWhitespace(c);
            if (delim) {
                if (sb.length() > 0) {
                    break;
                }
                continue;
            }
            sb.append(c);
        }
        return sb.toString().trim();
    }

    /** 퍼센트 인코딩 (러스트 {@code naver_learn::url_encode} 와 같은 규칙) */
    public static String urlEncode(String s) {
        StringBuilder sb = new StringBuilder();
        for (byte b : s.getBytes(java.nio.charset.StandardCharsets.UTF_8)) {
            int c = b & 0xff;
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
                    || c == '-' || c == '_' || c == '.' || c == '~') {
                sb.append((char) c);
            } else {
                sb.append('%').append(String.format("%02X", c));
            }
        }
        return sb.toString();
    }
}
