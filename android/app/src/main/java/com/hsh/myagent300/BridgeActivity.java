package com.hsh.myagent300;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;

import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * 다른 앱(예: Auto-trading, Stock, Upbit-auto-trading-)이 마이 에이전트 300 에 질의하는 창구.
 *
 * <h3>보안 경계</h3>
 * <ul>
 *   <li>매니페스트에서 이 액티비티에 <code>com.hsh.myagent300.permission.BRIDGE</code> 를 걸어 두어,
 *       그 권한을 선언한 앱만 호출할 수 있다(평문 권한이므로 설치 시 사용자가 승인).</li>
 *   <li>설정의 "다른 앱의 요청 허용" 스위치가 꺼져 있으면 모든 요청을 거부한다.</li>
 *   <li>ASK/LEARN 은 사용자 확인 대화상자를 거친 뒤에만 실행한다(호출 앱 이름 표시).
 *       GROWTH/STOCK 은 개인정보를 새로 만들지 않는 조회성 응답이라 바로 돌려준다.</li>
 *   <li>주식 판단 결과는 참고 의견이며 투자 책임은 사용자에게 있다는 문구를 항상 포함한다.</li>
 * </ul>
 *
 * <h3>사용 예 (다른 앱 쪽)</h3>
 * <pre>
 * Intent i = new Intent("com.hsh.myagent300.ACTION_ASK");
 * i.setClassName("com.hsh.myagent300", "com.hsh.myagent300.BridgeActivity");
 * i.putExtra("query", "삼성전자 판단해줘");
 * startActivityForResult(i, 100);
 * // onActivityResult: data.getStringExtra("result")  → JSON
 * </pre>
 */
public class BridgeActivity extends Activity {

    public static final String ACTION_ASK = "com.hsh.myagent300.ACTION_ASK";
    public static final String ACTION_LEARN = "com.hsh.myagent300.ACTION_LEARN";
    public static final String ACTION_GROWTH = "com.hsh.myagent300.ACTION_GROWTH";
    public static final String ACTION_STOCK = "com.hsh.myagent300.ACTION_STOCK";

    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());
    private boolean finished;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        Intent in = getIntent();
        String action = in == null ? null : in.getAction();
        String caller = callerName();

        if (!Prefs.bridgeEnabled(this)) {
            finishWith(false, "{\"ok\":false,\"error\":\"bridge_disabled\",\"message\":\"사용자가 외부 앱 연동을 껐습니다\"}");
            return;
        }
        if (action == null) {
            finishWith(false, "{\"ok\":false,\"error\":\"no_action\"}");
            return;
        }
        AgentEngine engine = EngineHolder.get(this);
        if (!engine.isOpen()) {
            finishWith(false, "{\"ok\":false,\"error\":\"engine_not_open\"}");
            return;
        }

        switch (action) {
            case ACTION_GROWTH:
                io.execute(() -> {
                    String g = engine.growth();
                    finishWith(true, g == null ? "{\"ok\":false}" : g);
                });
                return;
            case ACTION_STOCK:
                runStock(engine, in.getStringExtra("ctx"));
                return;
            case ACTION_ASK:
                confirmThen(caller, in.getStringExtra("query"), "대화 요청", () -> {
                    String q = in.getStringExtra("query");
                    io.execute(() -> finishWith(true, askJson(engine, q)));
                });
                return;
            case ACTION_LEARN:
                confirmThen(caller, in.getStringExtra("query"), "학습 요청", () -> {
                    String q = in.getStringExtra("query");
                    String html = in.getStringExtra("html");
                    io.execute(() -> finishWith(true, learnJson(engine, q, html)));
                });
                return;
            default:
                finishWith(false, "{\"ok\":false,\"error\":\"unknown_action\"}");
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        io.shutdownNow();
    }

    private String callerName() {
        try {
            android.content.pm.ActivityInfo ai = getCallingActivity() == null ? null
                    : getPackageManager().getActivityInfo(getCallingActivity(), 0);
            if (ai != null) {
                return ai.packageName;
            }
        } catch (Throwable ignored) {
            // 호출 앱을 알 수 없으면 표시만 생략
        }
        return "알 수 없는 앱";
    }

    private void confirmThen(String caller, String query, String what, Runnable onAllow) {
        if (query == null || query.trim().isEmpty()) {
            finishWith(false, "{\"ok\":false,\"error\":\"empty_query\"}");
            return;
        }
        try {
            new AlertDialog.Builder(this)
                    .setTitle("외부 앱 요청")
                    .setMessage(caller + " 에서 " + what + " 이 왔습니다.\n\n\"" + query + "\"\n\n허용할까요?")
                    .setPositiveButton("허용", (d, w) -> onAllow.run())
                    .setNegativeButton("거부", (d, w) -> finishWith(false,
                            "{\"ok\":false,\"error\":\"denied_by_user\"}"))
                    .setOnCancelListener(d -> finishWith(false, "{\"ok\":false,\"error\":\"denied_by_user\"}"))
                    .show();
        } catch (Throwable t) {
            finishWith(false, "{\"ok\":false,\"error\":\"no_ui\"}");
        }
    }

    private String askJson(AgentEngine engine, String query) {
        String js = engine.chat(query);
        if (js == null) {
            return "{\"ok\":false,\"error\":\"engine_error\"}";
        }
        Map<String, Object> m = JsonUtil.parseObject(js);
        String reply = JsonUtil.str(m, "reply", "");
        StringBuilder sb = new StringBuilder("{\"ok\":true");
        sb.append(",\"reply\":").append(JsonUtil.quote(reply));
        sb.append(",\"used_model\":").append(JsonUtil.bool(m, "used_model", false));
        sb.append(",\"intent\":").append(JsonUtil.quote(JsonUtil.str(m, "intent", "")));
        sb.append('}');
        return sb.toString();
    }

    private String learnJson(AgentEngine engine, String query, String html) {
        if (query == null || query.trim().isEmpty()) {
            return "{\"ok\":false,\"error\":\"empty_query\"}";
        }
        String page = html;
        String url = "android://" + callerName();
        if (page == null || page.trim().isEmpty()) {
            try {
                url = NaverClient.searchUrl(query);
                page = NaverClient.fetch(url);
            } catch (Exception e) {
                return "{\"ok\":false,\"error\":\"fetch_failed\",\"message\":"
                        + JsonUtil.quote(String.valueOf(e.getMessage())) + "}";
            }
        }
        String js = engine.learnHtml(query, url, page);
        return js == null ? "{\"ok\":false,\"error\":\"engine_error\"}" : js;
    }

    private void runStock(AgentEngine engine, String ctx) {
        if (ctx == null || ctx.trim().isEmpty()) {
            finishWith(false, "{\"ok\":false,\"error\":\"empty_ctx\"}");
            return;
        }
        io.execute(() -> {
            String js = engine.stockJudge(ctx);
            finishWith(true, js == null ? "{\"ok\":false,\"error\":\"engine_error\"}" : js);
        });
    }

    private void finishWith(boolean ok, String result) {
        if (finished) {
            return;
        }
        finished = true;
        ui.post(() -> {
            Intent out = new Intent();
            out.putExtra("result", result);
            if (ok) {
                Map<String, Object> m = JsonUtil.parseObject(result);
                out.putExtra("reply", JsonUtil.str(m, "reply", JsonUtil.str(m, "text", "")));
            }
            setResult(ok ? RESULT_OK : RESULT_CANCELED, out);
            finish();
        });
    }
}
