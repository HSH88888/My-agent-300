package com.hsh.myagent300;

import android.content.ContentResolver;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * `.rma300` 모델 파일 관리 — APK 에 모델을 넣지 않고, 기기 저장소에서 선택하거나 URL 로 받아 연결한다.
 * 모델이 없어도 앱은 기억/규칙 기반으로 동작한다.
 */
public final class ModelStore {

    /** 모델 파일 상한 — 1.5B Q4(872MB)도 복사·저장할 수 있게 2GB(러스트 brain::MAX_BRAIN_BYTES 와 같다). */
    public static final long MAX_MODEL_BYTES = 2L * 1024 * 1024 * 1024;

    private ModelStore() {
    }

    public static File modelsDir(Context c) {
        File d = new File(c.getFilesDir(), "models");
        if (!d.exists() && !d.mkdirs()) {
            // 이미 다른 스레드가 만들었을 수 있다
            return d;
        }
        return d;
    }

    public static List<File> list(Context c) {
        File[] fs = modelsDir(c).listFiles((dir, name) -> name.endsWith(".rma300"));
        List<File> out = new ArrayList<>();
        if (fs != null) {
            Arrays.sort(fs, (a, b) -> Long.compare(b.length(), a.length()));
            out.addAll(Arrays.asList(fs));
        }
        return out;
    }

    public static String activePath(Context c) {
        String p = Prefs.modelPath(c);
        if (!p.isEmpty() && new File(p).isFile()) {
            return p;
        }
        List<File> ms = list(c);
        return ms.isEmpty() ? "" : ms.get(0).getAbsolutePath();
    }

    /** SAF 로 고른 파일을 앱 저장소로 복사. */
    public static File importUri(Context c, Uri uri) throws IOException {
        ContentResolver cr = c.getContentResolver();
        String name = queryName(cr, uri);
        if (name == null || !name.endsWith(".rma300")) {
            name = "model.rma300";
        }
        File out = unique(modelsDir(c), name);
        InputStream in = cr.openInputStream(uri);
        if (in == null) {
            throw new IOException("파일을 열 수 없습니다");
        }
        try (OutputStream os = new FileOutputStream(out)) {
            copyCapped(in, os);
        } finally {
            in.close();
        }
        Prefs.setModelPath(c, out.getAbsolutePath());
        return out;
    }

    /** URL 에서 .rma300 내려받기 (진행률 콜백). */
    public interface Progress {
        void onProgress(long done, long total);
    }

    /**
     * 받다 만 조각들(`*.dl`)의 개수와 크기. 재시도·이어받기 UI 에 쓴다.
     * (계획·병합·검증은 러스트 `brain` 모듈, 전송은 {@link BrainFetcher}) */
    public static long[] partialInfo(Context c) {
        File[] fs = modelsDir(c).listFiles((dir, name) -> name.endsWith(".dl"));
        if (fs == null || fs.length == 0) {
            return new long[]{0, 0};
        }
        long bytes = 0;
        for (File f : fs) {
            bytes += f.length();
        }
        return new long[]{fs.length, bytes};
    }

    public static void delete(Context c, File f) {
        if (f != null && f.isFile() && f.delete()) {
            if (f.getAbsolutePath().equals(Prefs.modelPath(c))) {
                Prefs.setModelPath(c, "");
            }
        }
    }

    public static String humanSize(long bytes) {
        return GrowthFormatter.humanBytes(bytes);
    }

    private static File unique(File dir, String name) {
        File f = new File(dir, name);
        if (!f.exists()) {
            return f;
        }
        String base = name.endsWith(".rma300") ? name.substring(0, name.length() - 7) : name;
        for (int i = 2; i < 100; i++) {
            File cand = new File(dir, base + "-" + i + ".rma300");
            if (!cand.exists()) {
                return cand;
            }
        }
        return new File(dir, base + "-" + System.currentTimeMillis() + ".rma300");
    }

    private static String queryName(ContentResolver cr, Uri uri) {
        try (Cursor cur = cr.query(uri, null, null, null, null)) {
            if (cur != null && cur.moveToFirst()) {
                int idx = cur.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) {
                    return cur.getString(idx);
                }
            }
        } catch (Throwable ignored) {
            // 이름을 못 얻으면 기본 이름 사용
        }
        String last = uri.getLastPathSegment();
        return last == null ? null : last.replaceAll(".*/", "");
    }

    private static void copyCapped(InputStream in, OutputStream os) throws IOException {
        byte[] buf = new byte[64 * 1024];
        long total = 0;
        int n;
        while ((n = in.read(buf)) > 0) {
            total += n;
            if (total > MAX_MODEL_BYTES) {
                throw new IOException("모델 파일이 너무 큽니다(2GB 초과)");
            }
            os.write(buf, 0, n);
        }
    }
}
