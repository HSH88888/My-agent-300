package com.hsh.myagent300;

import android.content.Context;

import java.io.File;

/**
 * 프로세스 공용 엔진 인스턴스.
 *
 * <p>기억 저장소는 파일(knowledge.jsonl)이므로 한 프로세스에서 두 액티비티가 서로 다른
 * 인스턴스를 열면 메모리 인덱스가 어긋날 수 있다. 그래서 대화 화면(MainActivity)과
 * 외부 앱 브리지(BridgeActivity)가 같은 인스턴스를 공유한다.
 */
public final class EngineHolder {

    private static AgentEngine engine;

    private EngineHolder() {
    }

    public static synchronized AgentEngine get(Context c) {
        if (engine == null) {
            engine = new AgentEngine();
            engine.open(new File(c.getFilesDir(), "agent").getAbsolutePath());
            String model = ModelStore.activePath(c);
            if (!model.isEmpty()) {
                engine.loadModel(model);
            }
        }
        return engine;
    }

    /** 모델을 (재)연결한다. 0 = 성공 */
    public static synchronized int loadModel(Context c, String path) {
        AgentEngine e = get(c);
        int rc = e.loadModel(path);
        if (rc == 0) {
            Prefs.setModelPath(c, path);
        }
        return rc;
    }

    public static synchronized void reset() {
        if (engine != null) {
            engine.close();
            engine = null;
        }
    }
}
