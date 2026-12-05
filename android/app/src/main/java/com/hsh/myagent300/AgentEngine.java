package com.hsh.myagent300;

/**
 * 순수 러스트 엔진(rma300)의 JNI 바인딩.
 *
 * <p>엔진은 arm64-v8a {@code librma_agent.so} 로 들어 있고, 모든 호출은 UTF-8 JSON 문자열을
 * 돌려준다. 네이티브 라이브러리가 없는 환경(예: JVM 단위 테스트)에서는 {@link #isNativeAvailable()}
 * 이 false 이고 호출은 null 을 돌려주므로, 상위 UI 는 규칙 기반 대화로 대체한다.
 */
public final class AgentEngine {

    private static final boolean LOADED;
    private static final String LOAD_ERROR;

    static {
        boolean ok = false;
        String err = "";
        try {
            System.loadLibrary("rma_agent");
            ok = true;
        } catch (Throwable t) {
            err = t.toString();
        }
        LOADED = ok;
        LOAD_ERROR = err;
    }

    private long handle;

    public static boolean isNativeAvailable() {
        return LOADED;
    }

    public static String loadError() {
        return LOAD_ERROR;
    }

    /** 엔진 버전. 네이티브가 없으면 "offline-java". */
    public static String version() {
        if (!LOADED) {
            return "offline-java";
        }
        try {
            return nativeVersion();
        } catch (Throwable t) {
            return "offline-java";
        }
    }

    /** 저장소 디렉터리를 열어 엔진 인스턴스를 만든다. */
    public synchronized boolean open(String dir) {
        if (!LOADED) {
            return false;
        }
        close();
        handle = nativeOpen(dir);
        return handle != 0;
    }

    public synchronized boolean isOpen() {
        return handle != 0;
    }

    public synchronized void close() {
        if (handle != 0 && LOADED) {
            try {
                nativeClose(handle);
            } catch (Throwable ignored) {
                // 이미 닫혔거나 네이티브 오류 — 상태만 초기화
            }
            handle = 0;
        }
    }

    /** 대화 → {"ok":true,"reply":"...","used_model":false,...} (없으면 null) */
    public synchronized String chat(String message) {
        if (handle == 0) {
            return null;
        }
        return nativeChat(handle, message);
    }

    /**
     * 토큰 조각 콜백. {@code onToken} 은 네이티브 추론 스레드(작업 스레드)에서 호출된다.
     * 화면을 건드리려면 반드시 메인 핸들러로 넘겨야 한다.
     */
    public interface TokenListener {
        void onToken(String chunk);
    }

    /**
     * 대화를 스트리밍으로 받는다. 토큰이 나올 때마다 {@code listener.onToken(chunk)} 이 불리고,
     * 반환값은 {@link #chat(String)} 과 같은 최종 JSON 이다.
     */
    public synchronized String chatStream(String message, TokenListener listener) {
        if (handle == 0) {
            return null;
        }
        return nativeChatStream(handle, message, listener);
    }

    /** JSON 도구 호출 (tools.rs 디스패처) */
    public synchronized String dispatch(String json) {
        if (handle == 0) {
            return null;
        }
        return nativeDispatch(handle, json);
    }

    /** 이미 받아 온 HTML 을 학습(안드로이드 HttpURLConnection 경로) */
    public synchronized String learnHtml(String query, String url, String html) {
        if (handle == 0) {
            return null;
        }
        return nativeLearnHtml(handle, query, url, html);
    }

    /**
     * 대화 이력만 비운다(영구 기억·프로필은 그대로). `[새 대화]` 버튼이 쓴다.
     *
     * @return {"ok":true,"cleared":N} 또는 null(엔진 미연결)
     */
    public synchronized String resetHistory() {
        if (handle == 0) {
            return null;
        }
        return nativeResetHistory(handle);
    }

    public synchronized String growth() {
        return handle == 0 ? null : nativeGrowth(handle);
    }

    /**
     * LoRA 어댑터를 초기화한다(학습된 `adapter.rmalora` → `adapter.rmalora.bak`).
     * 답이 같은 말로 도배되거나 뉴스 말머리를 학습해 이상해졌을 때 설정 화면에서 쓴다.
     *
     * @return {"ok":true,"removed":true,"reply":"…"} 또는 null(엔진 미연결)
     */
    public synchronized String resetAdapter() {
        if (handle == 0) {
            return null;
        }
        return nativeResetAdapter(handle);
    }

    /**
     * 다음에 스스로 공부할 주제.
     *
     * @return {"ok":true,"topic":"…","source":"pending|chain|seed|seed-cycle"} 또는 null
     */
    public synchronized String selfGrowTopic() {
        return handle == 0 ? null : nativeSelfGrowTopic(handle);
    }

    /**
     * 스스로 성장 한 걸음 — 네이버 HTML 을 기억에 저장하고 LoRA 어댑터를 1~2스텝 학습한다.
     *
     * @return {"ok":true,"status":"learned|duplicate","new_memories":1,"adapter_steps":N,…} 또는 null
     */
    public synchronized String selfGrowStep(String query, String url, String html, String source) {
        return handle == 0 ? null : nativeSelfGrowStep(handle, query, url, html, source);
    }

    /** 실시간 학습 로그(성장 타임라인) — 최신부터 limit 개. */
    public synchronized String growLog(int limit) {
        return handle == 0 ? null : nativeGrowLog(handle, limit);
    }

    public synchronized String memoryList(int limit) {
        return handle == 0 ? null : nativeMemoryList(handle, limit);
    }

    public synchronized String memoryForget(String id) {
        return handle == 0 ? null : nativeMemoryForget(handle, id);
    }

    public synchronized String feedback(String original, String correction) {
        return handle == 0 ? null : nativeFeedback(handle, original, correction);
    }

    public synchronized String deviceFacts(String factsJson) {
        return handle == 0 ? null : nativeDeviceFacts(handle, factsJson);
    }

    /** 다른 앱(주식/업비트 자동매매 등)에서 넘긴 컨텍스트로 BUY/HOLD/SELL 판단 */
    public synchronized String stockJudge(String ctxJson) {
        return handle == 0 ? null : nativeStockJudge(handle, ctxJson);
    }

    /** 0 = 성공 */
    public synchronized int loadModel(String path) {
        return handle == 0 ? -1 : nativeLoadModel(handle, path);
    }

    // ------------------------------------------------------------ 기본 뇌(모델) 다운로드

    /**
     * 입력(반 값=기본 뇌 / `.rma300` URL / `.partNN` URL / 여러 줄·쉼표 목록) → 조각 다운로드
     * 계획 JSON. 계획·검증 규칙은 러스트({@code brain})가 정한다. 네이티브가 없으니 null.
     */
    public static String brainPlan(String input) {
        if (!LOADED) {
            return null;
        }
        try {
            return nativeBrainPlan(input == null ? "" : input);
        } catch (Throwable t) {
            return null;
        }
    }

    /**
     * 받아 둔 조각들을 합치고 SHA-256·크기·`RMA300` 헤더를 검증한 뒤 모델로 자동 연결한다.
     *
     * @param spec {"dir":…,"target":…,"expected_sha256":…,"expected_size":N,"files":[…]} JSON
     * @return {"ok":true,"path":…,"size":…,"sha256":…,"model_loaded":true} JSON
     */
    public synchronized String brainFinish(String spec) {
        return handle == 0 ? null : nativeBrainFinish(handle, spec);
    }

    /** 이미 받은 `.rma300` 파일을 같은 기준으로 검증(크기·SHA-256·헤더). */
    public synchronized String brainVerify(String path, String expectedSha256, long expectedSize) {
        return handle == 0 ? null : nativeBrainVerify(path, expectedSha256, expectedSize);
    }

    // ------------------------------------------------------------ native

    private static native String nativeVersion();

    private static native long nativeOpen(String dir);

    private static native void nativeClose(long handle);

    private static native String nativeChat(long handle, String message);

    private native String nativeChatStream(long handle, String message, Object callback);

    private static native String nativeDispatch(long handle, String json);

    private static native String nativeLearnHtml(long handle, String query, String url, String html);

    private static native String nativeResetHistory(long handle);

    private static native String nativeResetAdapter(long handle);

    private static native String nativeGrowth(long handle);

    private static native String nativeSelfGrowTopic(long handle);

    private static native String nativeSelfGrowStep(long handle, String query, String url, String html,
                                                    String source);

    private static native String nativeGrowLog(long handle, int limit);

    private static native String nativeMemoryList(long handle, int limit);

    private static native String nativeMemoryForget(long handle, String id);

    private static native String nativeFeedback(long handle, String original, String correction);

    private static native String nativeDeviceFacts(long handle, String factsJson);

    private static native String nativeStockJudge(long handle, String ctxJson);

    private static native String nativeBrainPlan(String input);

    private native String nativeBrainFinish(long handle, String spec);

    private native String nativeBrainVerify(String path, String expectedSha256, long expectedSize);

    private static native int nativeLoadModel(long handle, String path);
}
