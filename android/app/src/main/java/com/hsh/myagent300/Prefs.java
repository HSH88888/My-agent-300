package com.hsh.myagent300;

import android.content.Context;
import android.content.SharedPreferences;

/** 앱 설정 저장소. */
public final class Prefs {

    private static final String FILE = "myagent300";
    private static final String KEY_MODEL_PATH = "model_path";
    private static final String KEY_BRIDGE = "bridge_enabled";
    private static final String KEY_LAST_GROWTH = "last_growth";
    private static final String KEY_SELF_GROW = "self_grow_enabled";
    private static final String KEY_SELF_GROW_PERIOD = "self_grow_period";
    private static final String KEY_SELF_GROW_STATUS = "self_grow_status";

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

    // ------------------------------------------------------------ 스스로 성장

    /** [스스로 성장] 켜짐 여부. 서비스가 재시작되어도 이 값을 따른다. */
    public static boolean selfGrowEnabled(Context c) {
        return p(c).getBoolean(KEY_SELF_GROW, false);
    }

    public static void setSelfGrowEnabled(Context c, boolean on) {
        p(c).edit().putBoolean(KEY_SELF_GROW, on).apply();
    }

    /** 학습 주기(분) — 3 / 5 / 15 / 30, 기본 5. */
    public static int selfGrowPeriod(Context c) {
        return SelfGrowPolicy.normalizePeriod(
                p(c).getInt(KEY_SELF_GROW_PERIOD, SelfGrowPolicy.DEFAULT_PERIOD_MIN));
    }

    public static void setSelfGrowPeriod(Context c, int minutes) {
        p(c).edit().putInt(KEY_SELF_GROW_PERIOD, SelfGrowPolicy.normalizePeriod(minutes)).apply();
    }

    /** 마지막 상태줄(알림과 같은 문구). 앱을 다시 열어도 보인다. */
    public static String selfGrowStatus(Context c) {
        return p(c).getString(KEY_SELF_GROW_STATUS, "");
    }

    public static void setSelfGrowStatus(Context c, String text) {
        p(c).edit().putString(KEY_SELF_GROW_STATUS, text).apply();
    }
}
