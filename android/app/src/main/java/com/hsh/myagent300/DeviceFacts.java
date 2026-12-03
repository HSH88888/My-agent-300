package com.hsh.myagent300;

import android.content.Context;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.os.Build;
import android.util.DisplayMetrics;
import android.view.WindowManager;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

/**
 * 폰 로컬 정보 스냅샷. 사용자가 "폰 정보 갱신"을 누를 때만 수집해 엔진(영구 기억)에 저장한다.
 * 수집 항목: 기기/제조사/모델, OS 버전·SDK, 화면, 언어/시간대, 설치 앱 수와 목록(상위 20개).
 */
public final class DeviceFacts {

    private DeviceFacts() {
    }

    public static String collectJson(Context ctx) {
        List<String> facts = new ArrayList<>();
        safeAdd(facts, "기기", Build.MANUFACTURER + " " + Build.MODEL);
        safeAdd(facts, "브랜드", Build.BRAND);
        safeAdd(facts, "OS", "Android " + Build.VERSION.RELEASE + " (SDK " + Build.VERSION.SDK_INT + ")");
        safeAdd(facts, "보드/하드웨어", Build.DEVICE + " / " + Build.HARDWARE);
        try {
            DisplayMetrics dm = new DisplayMetrics();
            WindowManager wm = (WindowManager) ctx.getSystemService(Context.WINDOW_SERVICE);
            if (wm != null) {
                wm.getDefaultDisplay().getMetrics(dm);
                safeAdd(facts, "화면", dm.widthPixels + "x" + dm.heightPixels + " (" + dm.densityDpi + "dpi)");
            }
        } catch (Throwable ignored) {
            // 화면 정보는 없어도 된다
        }
        safeAdd(facts, "언어/시간대", Locale.getDefault().toLanguageTag() + " / "
                + java.util.TimeZone.getDefault().getID());

        List<String> apps = installedApps(ctx);
        safeAdd(facts, "설치 앱 수", String.valueOf(apps.size()));
        if (!apps.isEmpty()) {
            List<String> head = apps.size() > 20 ? apps.subList(0, 20) : apps;
            safeAdd(facts, "설치 앱", String.join(", ", head) + (apps.size() > 20 ? " …" : ""));
        }
        safeAdd(facts, "기록 시각", GrowthFormatter.timeOf(System.currentTimeMillis() / 1000L));

        StringBuilder sb = new StringBuilder("{\"tool\":\"device_facts\",\"title\":\"폰 정보 스냅샷\",\"facts\":[");
        for (int i = 0; i < facts.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(JsonUtil.quote(facts.get(i)));
        }
        sb.append("]}");
        return sb.toString();
    }

    static void safeAdd(List<String> facts, String k, String v) {
        if (v == null) {
            return;
        }
        String t = v.trim();
        if (t.isEmpty() || "null null".equals(t)) {
            return;
        }
        facts.add(k + ": " + t);
    }

    @SuppressWarnings("deprecation")
    static List<String> installedApps(Context ctx) {
        List<String> out = new ArrayList<>();
        try {
            PackageManager pm = ctx.getPackageManager();
            List<ApplicationInfo> infos = pm.getInstalledApplications(0);
            for (ApplicationInfo ai : infos) {
                try {
                    CharSequence label = pm.getApplicationLabel(ai);
                    String name = label == null ? ai.packageName : label.toString();
                    if (ai.packageName != null && ai.packageName.equals(ctx.getPackageName())) {
                        continue;
                    }
                    out.add(name.trim());
                } catch (Throwable ignored) {
                    // 개별 앱 라벨 실패는 건너뜀
                }
            }
            Collections.sort(out, String.CASE_INSENSITIVE_ORDER);
        } catch (Throwable ignored) {
            // 권한이 없으면 앱 목록 없이 나머지만 저장한다
        }
        return out;
    }
}
