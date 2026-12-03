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
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * `.rma300` 모델 파일 관리 — APK 에 모델을 넣지 않고, 기기 저장소에서 선택하거나 URL 로 받아 연결한다.
 * 모델이 없어도 앱은 기억/규칙 기반으로 동작한다.
 */
public final class ModelStore {

    public static final long MAX_MODEL_BYTES = 500L * 1024 * 1024;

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

    public static File download(Context c, String url, Progress progress) throws IOException {
        File target = unique(modelsDir(c), "model.rma300");
        File part = new File(target.getParentFile(), target.getName() + ".part");
        HttpURLConnection conn = (HttpURLConnection) new URL(url).openConnection();
        try {
            conn.setConnectTimeout(15000);
            conn.setReadTimeout(30000);
            conn.setInstanceFollowRedirects(true);
            conn.setRequestProperty("User-Agent", NaverClient.USER_AGENT);
            int code = conn.getResponseCode();
            if (code >= 400) {
                throw new IOException("HTTP " + code);
            }
            long total = conn.getContentLengthLong();
            try (InputStream in = conn.getInputStream();
                 OutputStream os = new FileOutputStream(part)) {
                byte[] buf = new byte[64 * 1024];
                long done = 0;
                int n;
                while ((n = in.read(buf)) > 0) {
                    os.write(buf, 0, n);
                    done += n;
                    if (done > MAX_MODEL_BYTES) {
                        throw new IOException("모델 파일이 너무 큽니다(500MB 초과)");
                    }
                    if (progress != null) {
                        progress.onProgress(done, total);
                    }
                }
            }
        } finally {
            conn.disconnect();
        }
        if (!part.renameTo(target)) {
            throw new IOException("파일 저장 실패");
        }
        Prefs.setModelPath(c, target.getAbsolutePath());
        return target;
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
                throw new IOException("모델 파일이 너무 큽니다(500MB 초과)");
            }
            os.write(buf, 0, n);
        }
    }
}
