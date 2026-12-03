package com.hsh.myagent300;

import android.content.Context;
import android.content.SharedPreferences;

/** 앱 설정 저장소. */
public final class Prefs {

    private static final String FILE = "myagent300";
    private static final String KEY_MODEL_PATH = "model_path";
    private static final String KEY_BRIDGE = "bridge_enabled";
    private static final String KEY_LAST_GROWTH = "last_growth";

    private Prefs() {
    }

    private static SharedPreferences p(Context c) {
        return c.getSharedPreferences(FILE, Context.MODE_PRIVATE);
    }

    public static String modelPath(Context c) {
        return p(c).getString(KEY_MODEL_PATH, "");
    }

    public static void setModelPath(Context c, String path) {
        p(c).edit().putString(KEY_MODEL_PATH, path).apply();
    }

    /** 외부 앱 연동 허용 여부 (기본 켜짐). 끄면 BridgeActivity 가 요청을 거부한다. */
    public static boolean bridgeEnabled(Context c) {
        return p(c).getBoolean(KEY_BRIDGE, true);
    }

    public static void setBridgeEnabled(Context c, boolean on) {
        p(c).edit().putBoolean(KEY_BRIDGE, on).apply();
    }

    public static String lastGrowth(Context c) {
        return p(c).getString(KEY_LAST_GROWTH, "{}");
    }

    public static void setLastGrowth(Context c, String json) {
        p(c).edit().putString(KEY_LAST_GROWTH, json).apply();
    }
}
