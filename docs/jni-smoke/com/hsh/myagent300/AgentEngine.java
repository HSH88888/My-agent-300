package com.hsh.myagent300;

/**
 * 호스트 JVM JNI 스모크 — 안드로이드 없이 librma300.so 의 JNI 경계만 확인한다.
 *
 * <p>심볼 이름은 `Java_com_hsh_myagent300_AgentEngine_*` 이므로 클래스 이름을 같게 둔다.
 *
 * <pre>
 * javac -d out com/hsh/myagent300/AgentEngine.java
 * java -Djava.library.path=/path/to/rust-agent/target/release -cp out com.hsh.myagent300.AgentEngine /tmp/dir
 * </pre>
 */
public final class AgentEngine {

    static {
        System.loadLibrary("rma300");
    }

    private static native String nativeVersion();

    private static native long nativeOpen(String dir);

    private static native void nativeClose(long handle);

    private static native String nativeChat(long handle, String message);

    private static native String nativeDispatch(long handle, String json);

    private static native String nativeGrowth(long handle);

    private static native int nativeLoadModel(long handle, String path);

    private static native String nativeResetAdapter(long handle);

    public static void main(String[] args) {
        System.out.println("version = " + nativeVersion());
        String dir = args.length > 0 ? args[0] : System.getProperty("java.io.tmpdir") + "/rma-jni-smoke";
        new java.io.File(dir).mkdirs();
        long h = nativeOpen(dir);
        System.out.println("open = " + h);
        if (h == 0) {
            return;
        }
        if (args.length > 1) {
            System.out.println("loadModel = " + nativeLoadModel(h, args[1]));
        }
        // 1) 새 검색 명령 인식 — 네이버 없이 "OO에 대해서 검색하고 기억해줘"
        System.out.println("chat(인지…) = " + nativeChat(h, "인지에 대해서 검색하고 기억해줘"));
        // 2) 어댑터 초기화 버튼이 부르는 JNI
        System.out.println("resetAdapter = " + nativeResetAdapter(h));
        System.out.println("growth = " + nativeGrowth(h));
        nativeClose(h);
    }
}
