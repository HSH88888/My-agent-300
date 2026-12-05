package com.hsh.myagent300;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.os.PowerManager;

import java.util.Map;

/**
 * `[스스로 성장]` 24시간 포그라운드 서비스.
 *
 * <p>화면이 꺼져 있어도 깨어나(부분 WakeLock) 주기마다:
 * <ol>
 *   <li>러스트 엔진에서 다음 학습 주제를 받고({@link AgentEngine#selfGrowTopic()} — 미해결 질문 →
 *       기억 꼬리물기 → 기본 씨앗)</li>
 *   <li>네이버 검색 HTML 을 받아({@link NaverClient}) 엔진에 넘기고({@link AgentEngine#selfGrowStep})</li>
 *   <li>기억 저장 + LoRA 어댑터 온라인 학습 결과(스텝·loss)를 알림에 반영한다.</li>
 * </ol>
 *
 * <p>기본 주기 5분(설정 3/5/15/30분). 429·차단·네트워크 오류가 나면 성공할 때까지
 * 지수 백오프하고, 성공하면 곧바로 기본 주기로 돌아온다({@link SelfGrowPolicy}).
 *
 * <p>엔진은 {@link EngineHolder} 의 프로세스 공용 인스턴스를 쓴다(화면과 같은 기억 DB).
 */
public class SelfGrowService extends Service {

    public static final String ACTION_START = "com.hsh.myagent300.SELF_GROW_START";
    public static final String ACTION_STOP = "com.hsh.myagent300.SELF_GROW_STOP";
    /** 화면이 상태줄·학습 로그를 새로 고치게 하는 내부 방송. */
    public static final String ACTION_STATE = "com.hsh.myagent300.SELF_GROW_STATE";

    private static final String CHANNEL_ID = "self_grow";
    private static final int NOTIFICATION_ID = 3001;

    private HandlerThread thread;
    private Handler worker;
    private PowerManager.WakeLock wakeLock;
    private volatile boolean running;
    /** 연속 실패 횟수 — 성공하면 0 으로 돌아간다. */
    private int failures;

    // ------------------------------------------------------------ 켜기/끄기

    /** [스스로 성장] 켜기 — 알림 권한은 화면(MainActivity)이 먼저 확인한다. */
    public static void start(Context c) {
        Prefs.setSelfGrowEnabled(c, true);
        Intent i = new Intent(c, SelfGrowService.class);
        i.setAction(ACTION_START);
        if (Build.VERSION.SDK_INT >= 26) {
            c.startForegroundService(i);
        } else {
            c.startService(i);
        }
    }

    /** [스스로 성장] 끄기 — 진행 중인 걸음이 끝나면 스스로 멈춘다. */
    public static void stop(Context c) {
        Prefs.setSelfGrowEnabled(c, false);
        try {
            Intent i = new Intent(c, SelfGrowService.class);
            i.setAction(ACTION_STOP);
            c.startService(i);
        } catch (Throwable ignored) {
            // 서비스가 이미 없으면 설정값만 꺼진 상태로 충분하다.
        }
    }

    public static boolean isOn(Context c) {
        return Prefs.selfGrowEnabled(c);
    }

    // ------------------------------------------------------------ 생명주기

    @Override
    public void onCreate() {
        super.onCreate();
        createChannel();
        thread = new HandlerThread("self-grow");
        thread.start();
        worker = new Handler(thread.getLooper());
        PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
        if (pm != null) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "myagent300:selfgrow");
            wakeLock.setReferenceCounted(false);
        }
        running = true;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? null : intent.getAction();
        if (ACTION_STOP.equals(action)) {
            Prefs.setSelfGrowEnabled(this, false);
            publishState("스스로 성장을 껐어요");
            stopLoop();
            stopSelf();
            return START_NOT_STICKY;
        }
        // 앱이 다시 켜졌거나 시스템이 서비스를 되살렸을 때 — 설정값이 꺼져 있으면 바로 끝낸다.
        if (!Prefs.selfGrowEnabled(this)) {
            stopSelf();
            return START_NOT_STICKY;
        }
        // 한 번 꺼졌다 다시 켜진 경우에도 루프가 돌도록 상태를 되살린다.
        running = true;
        startForegroundCompat(SelfGrowPolicy.notificationText(
                lastMemories(), lastAdapterSteps(), lastLoss(), "", false));
        schedule(0);
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        running = false;
        stopLoop();
        releaseLock();
        if (thread != null) {
            thread.quitSafely();
        }
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private void stopLoop() {
        running = false;
        if (worker != null) {
            worker.removeCallbacksAndMessages(null);
        }
        releaseLock();
    }

    // ------------------------------------------------------------ 학습 한 걸음

    private final Runnable step = new Runnable() {
        @Override
        public void run() {
            if (!running) {
                return;
            }
            if (!Prefs.selfGrowEnabled(SelfGrowService.this)) {
                stopSelf();
                return;
            }
            String lastTopic = "";
            try {
                acquireLock();
                AgentEngine engine = EngineHolder.get(SelfGrowService.this);
                if (!engine.isOpen()) {
                    throw new IllegalStateException("엔진이 열려 있지 않아요");
                }
                Map<String, Object> t = JsonUtil.parseObject(engine.selfGrowTopic());
                String query = JsonUtil.str(t, "topic", "");
                String source = JsonUtil.str(t, "source", "seed");
                if (query.isEmpty()) {
                    throw new IllegalStateException("학습 주제를 고르지 못했어요");
                }
                lastTopic = query;
                publishState("🔎 찾는 중: " + query);
                updateNotification(SelfGrowPolicy.notificationText(
                        lastMemories(), lastAdapterSteps(), lastLoss(), query, false) + " · 찾는 중");

                String url = NaverClient.searchUrl(query);
                String html = NaverClient.fetch(url);
                Map<String, Object> r = JsonUtil.parseObject(engine.selfGrowStep(query, url, html, source));
                if (!JsonUtil.bool(r, "ok", false)) {
                    throw new IllegalStateException(JsonUtil.str(r, "error", "학습하지 못했어요"));
                }
                boolean duplicate = "duplicate".equals(JsonUtil.str(r, "status", ""));
                failures = 0;
                String g = engine.growth();
                if (g != null) {
                    Prefs.setLastGrowth(SelfGrowService.this, g);
                }
                String text = SelfGrowPolicy.notificationText(
                        lastMemories(), lastAdapterSteps(), lastLoss(), query, duplicate);
                updateNotification(text);
                publishState(text);
            } catch (Throwable e) {
                failures++;
                String msg = e.getMessage() == null ? e.toString() : e.getMessage();
                String text = SelfGrowPolicy.failureText(msg, failures, Prefs.selfGrowPeriod(SelfGrowService.this));
                updateNotification(text);
                publishState(text);
            } finally {
                releaseLock();
            }
            if (running && Prefs.selfGrowEnabled(SelfGrowService.this)) {
                schedule(SelfGrowPolicy.nextDelayMs(
                        Prefs.selfGrowPeriod(SelfGrowService.this), failures));
            }
        }
    };

    private void schedule(long delayMs) {
        if (worker == null) {
            return;
        }
        worker.removeCallbacks(step);
        worker.postDelayed(step, Math.max(0, delayMs));
    }

    // ------------------------------------------------------------ 상태·알림

    private long lastMemories() {
        return JsonUtil.num(JsonUtil.parseObject(Prefs.lastGrowth(this)), "current_memories", 0);
    }

    private long lastAdapterSteps() {
        return JsonUtil.num(JsonUtil.parseObject(Prefs.lastGrowth(this)), "adapter_steps", 0);
    }

    private double lastLoss() {
        return JsonUtil.dbl(JsonUtil.parseObject(Prefs.lastGrowth(this)), "adapter_last_loss", 0.0);
    }

    private void publishState(String text) {
        Prefs.setSelfGrowStatus(this, text);
        Intent i = new Intent(ACTION_STATE);
        i.setPackage(getPackageName());
        sendBroadcast(i);
    }

    private void createChannel() {
        if (Build.VERSION.SDK_INT < 26) {
            return;
        }
        NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (nm == null) {
            return;
        }
        NotificationChannel ch = new NotificationChannel(
                CHANNEL_ID, "스스로 성장", NotificationManager.IMPORTANCE_LOW);
        ch.setDescription("스스로 공부하며 기억과 LoRA 어댑터를 학습하는 상태");
        ch.setShowBadge(false);
        nm.createNotificationChannel(ch);
    }

    private Notification buildNotification(String text) {
        Intent open = new Intent(this, MainActivity.class);
        open.setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        int flags = PendingIntent.FLAG_UPDATE_CURRENT;
        if (Build.VERSION.SDK_INT >= 23) {
            flags |= PendingIntent.FLAG_IMMUTABLE;
        }
        PendingIntent pi = PendingIntent.getActivity(this, 0, open, flags);

        Notification.Builder b = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, CHANNEL_ID)
                : new Notification.Builder(this);
        b.setSmallIcon(R.drawable.ic_grow)
                .setContentTitle("스스로 성장")
                .setContentText(text)
                .setStyle(new Notification.BigTextStyle().bigText(text))
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setShowWhen(false)
                .setContentIntent(pi);

        // 알림에서 바로 끄기
        Intent stop = new Intent(this, SelfGrowService.class);
        stop.setAction(ACTION_STOP);
        int sflags = PendingIntent.FLAG_UPDATE_CURRENT;
        if (Build.VERSION.SDK_INT >= 23) {
            sflags |= PendingIntent.FLAG_IMMUTABLE;
        }
        PendingIntent stopPi = PendingIntent.getService(this, 1, stop, sflags);
        b.addAction(new Notification.Action.Builder(
                android.R.drawable.ic_menu_close_clear_cancel, "끄기", stopPi).build());
        return b.build();
    }

    private void startForegroundCompat(String text) {
        Notification n = buildNotification(text);
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIFICATION_ID, n, android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        } else {
            startForeground(NOTIFICATION_ID, n);
        }
    }

    private void updateNotification(String text) {
        NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (nm != null) {
            nm.notify(NOTIFICATION_ID, buildNotification(text));
        }
    }

    // ------------------------------------------------------------ WakeLock

    private void acquireLock() {
        if (wakeLock != null && !wakeLock.isHeld()) {
            // 한 걸음은 길어도 몇 분 — 10분 뒤 자동 해제되어 배터리를 지킨다.
            wakeLock.acquire(10 * 60 * 1000L);
        }
    }

    private void releaseLock() {
        if (wakeLock != null && wakeLock.isHeld()) {
            wakeLock.release();
        }
    }
}
