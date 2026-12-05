package com.hsh.myagent300;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.Settings;
import android.speech.RecognizerIntent;
import android.text.InputType;
import android.text.method.ScrollingMovementMethod;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * 마이 에이전트 300 — 로컬 대화 / 성장 대시보드 / 기억 / 설정.
 *
 * <p>모든 추론·기억 저장은 순수 러스트 엔진(JNI)이 하고, 이 액티비티는 화면과
 * 네이버 HTML 수집(안드로이드 HttpURLConnection)만 담당한다. 모델이 없으면 기억·규칙 모드로 동작한다.
 */
public class MainActivity extends Activity {

    private static final int REQ_PICK_MODEL = 1001;
    private static final int REQ_SPEECH = 1002;
    private static final int REQ_NOTIFICATIONS = 1003;
    private static final int C_BG = Color.parseColor("#101418");
    private static final int C_CARD = Color.parseColor("#1B2229");
    private static final int C_ME = Color.parseColor("#2D4A6B");
    private static final int C_AI = Color.parseColor("#263238");
    private static final int C_ACCENT = Color.parseColor("#4FC3F7");
    private static final int C_DIM = Color.parseColor("#9AA5AD");

    private AgentEngine engine;
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());

    private TextView status;
    private LinearLayout chatList;
    private ScrollView chatScroll;
    private EditText input;
    private TextView growthDash;
    private TextView growthTimeline;
    /** 성장 탭의 "실시간 학습 로그" (grow_log.jsonl). */
    private TextView growLogText;
    /** 화면 위 [스스로 성장] 토글(대화 탭·성장 탭). */
    private final List<Button> growToggles = new ArrayList<>();
    /** 설정의 주기 선택 버튼 3/5/15/30분. */
    private final List<Button> periodButtons = new ArrayList<>();
    /** 서비스가 보내는 상태 방송을 받아 화면을 새로 고친다. */
    private BroadcastReceiver growReceiver;
    private boolean growReceiverOn;
    private TextView memoryText;
    private TextView modelStatus;
    /** 설정 화면의 어댑터 초기화 안내줄. */
    private TextView adapterNote;
    private TextView engineInfo;
    private TextView dlStatus;
    private Button brainBtn;
    /** 뇌 선택 버튼(1.5B/0.5B) — 받는 동안 같이 비활성화한다. */
    private final List<Button> brainSelectors = new ArrayList<>();
    private Button urlBtn;
    private Button cancelBtn;
    private Button micBtn;
    /** 음성 인식 창이 떠 있는 동안 true — 버튼을 두 번 눌러 창이 겹치지 않게 한다. */
    private boolean listening;
    /**
     * 직전 응답의 토큰·속도 메타(예: {@code 14토큰 · 6.2 tok/s}). 상태줄 앞에 붙여
     * 모델 크기·기억 수와 함께 보이게 한다. 스트리밍이 아닌 응답이면 빈 문자열.
     */
    private volatile String lastTurnMeta = "";
    /** 진행 중인 다운로드(없으면 null). 러스트가 계획·병합·검증을 맡고 이 객체는 전송만 한다. */
    private BrainFetcher fetcher;
    private LinearLayout tabBar;
    private View[] tabs = new View[4];

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        engine = EngineHolder.get(this);
        setContentView(buildRoot());
        showTab(0);
        loadChatHistory();
        refreshStatusAsync();
        refreshGrowthAsync();
        refreshGrowLogAsync();
        updateGrowToggle();
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (!growReceiverOn) {
            growReceiver = new BroadcastReceiver() {
                @Override
                public void onReceive(Context context, Intent intent) {
                    updateGrowToggle();
                    refreshStatusAsync();
                    refreshGrowthAsync();
                    refreshGrowLogAsync();
                }
            };
            IntentFilter f = new IntentFilter(SelfGrowService.ACTION_STATE);
            if (Build.VERSION.SDK_INT >= 33) {
                registerReceiver(growReceiver, f, Context.RECEIVER_NOT_EXPORTED);
            } else {
                registerReceiver(growReceiver, f);
            }
            growReceiverOn = true;
        }
        updateGrowToggle();
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (growReceiverOn && growReceiver != null) {
            try {
                unregisterReceiver(growReceiver);
            } catch (Throwable ignored) {
                // 이미 해제됨
            }
            growReceiverOn = false;
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        io.shutdownNow();
        // 엔진은 프로세스 공용(EngineHolder)이므로 여기서 닫지 않는다.
    }

    // ------------------------------------------------------------ UI 구성

    private View buildRoot() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(C_BG);
        root.setFitsSystemWindows(true);

        TextView title = new TextView(this);
        title.setText("🦀 마이 에이전트 300");
        title.setTextColor(Color.WHITE);
        title.setTextSize(19);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setPadding(dp(16), dp(14), dp(16), dp(2));
        root.addView(title);

        status = new TextView(this);
        status.setTextColor(C_DIM);
        status.setTextSize(11);
        status.setPadding(dp(16), 0, dp(16), dp(8));
        status.setText("엔진 준비 중…");
        root.addView(status);

        tabBar = new LinearLayout(this);
        tabBar.setOrientation(LinearLayout.HORIZONTAL);
        tabBar.setPadding(dp(8), 0, dp(8), dp(6));
        String[] names = {"대화", "성장", "기억", "설정"};
        for (int i = 0; i < names.length; i++) {
            Button b = new Button(this);
            b.setText(names[i]);
            b.setTextSize(13);
            b.setAllCaps(false);
            final int idx = i;
            b.setOnClickListener(v -> showTab(idx));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0,
                    ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
            lp.setMargins(dp(2), 0, dp(2), 0);
            tabBar.addView(b, lp);
            tabs[i] = b;
        }
        root.addView(tabBar);

        FrameLayout content = new FrameLayout(this);
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f);
        root.addView(content, clp);

        View chat = buildChat();
        View growth = buildGrowth();
        View memory = buildMemory();
        View settings = buildSettings();
        content.addView(chat);
        content.addView(growth);
        content.addView(memory);
        content.addView(settings);
        tabs[0].setTag(chat);
        tabs[1].setTag(growth);
        tabs[2].setTag(memory);
        tabs[3].setTag(settings);
        return root;
    }

    private void showTab(int idx) {
        for (int i = 0; i < tabs.length; i++) {
            View v = (View) tabs[i].getTag();
            if (v != null) {
                v.setVisibility(i == idx ? View.VISIBLE : View.GONE);
            }
            tabs[i].setAlpha(i == idx ? 1f : 0.6f);
        }
        if (idx == 1) {
            refreshGrowthAsync();
            refreshGrowLogAsync();
        } else if (idx == 2) {
            refreshMemoryAsync();
        }
    }

    private View buildChat() {
        LinearLayout v = new LinearLayout(this);
        v.setOrientation(LinearLayout.VERTICAL);

        // 대화 화면 상단 바 — 지금 대화를 비우고 새로 시작한다(기억은 유지).
        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);
        top.setPadding(dp(12), 0, dp(8), 0);

        TextView chatHead = new TextView(this);
        chatHead.setText("대화");
        chatHead.setTextColor(C_ACCENT);
        chatHead.setTextSize(12);
        chatHead.setTypeface(Typeface.DEFAULT_BOLD);
        top.addView(chatHead, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        Button newChat = new Button(this);
        newChat.setText("새 대화");
        newChat.setAllCaps(false);
        newChat.setTextSize(12);
        newChat.setContentDescription("대화 목록을 비우고 새 대화 시작(영구 기억은 유지)");
        newChat.setOnClickListener(x -> resetConversation());

        // [스스로 성장] — 24시간 백그라운드 학습(포그라운드 서비스)을 켜고 끈다.
        LinearLayout.LayoutParams glp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        glp.setMargins(0, 0, dp(6), 0);
        top.addView(createGrowToggle(), glp);
        top.addView(newChat);
        v.addView(top, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        chatScroll = new ScrollView(this);
        chatList = new LinearLayout(this);
        chatList.setOrientation(LinearLayout.VERTICAL);
        chatList.setPadding(dp(10), dp(4), dp(10), dp(8));
        chatScroll.addView(chatList);
        v.addView(chatScroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(dp(8), dp(4), dp(8), dp(10));

        input = new EditText(this);
        input.setHint("예: 네이버에서 부산 날씨 검색해서 기억해 둬");
        input.setTextColor(Color.WHITE);
        input.setHintTextColor(C_DIM);
        input.setTextSize(14);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        input.setMaxLines(4);
        LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        row.addView(input, ilp);

        // 음성 입력 — 외부 라이브러리 없이 표준 RecognizerIntent 로 기기의 음성 인식 앱을 부른다.
        micBtn = new Button(this);
        micBtn.setText("🎤");
        micBtn.setAllCaps(false);
        micBtn.setContentDescription("음성으로 입력");
        micBtn.setOnClickListener(x -> startVoiceInput());
        LinearLayout.LayoutParams mlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        mlp.setMargins(dp(6), 0, 0, 0);
        row.addView(micBtn, mlp);

        Button send = new Button(this);
        send.setText("전송");
        send.setAllCaps(false);
        send.setOnClickListener(x -> {
            String t = input.getText().toString().trim();
            if (!t.isEmpty()) {
                input.setText("");
                send(t);
            }
        });
        row.addView(send);
        v.addView(row);
        return v;
    }

    private View buildGrowth() {
        ScrollView sc = new ScrollView(this);
        LinearLayout v = new LinearLayout(this);
        v.setOrientation(LinearLayout.VERTICAL);
        v.setPadding(dp(14), dp(6), dp(14), dp(16));

        TextView head = new TextView(this);
        head.setText("성장 대시보드");
        head.setTextColor(Color.WHITE);
        head.setTextSize(16);
        head.setTypeface(Typeface.DEFAULT_BOLD);
        v.addView(head);

        // 성장 탭에서도 바로 켜고 끌 수 있게 같은 토글을 둔다.
        v.addView(createGrowToggle(), new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        growthDash = card();
        growthDash.setText("불러오는 중…");
        v.addView(growthDash);

        Button facts = new Button(this);
        facts.setText("📱 폰 정보 갱신해서 저장");
        facts.setAllCaps(false);
        facts.setOnClickListener(x -> saveDeviceFacts());
        v.addView(facts);

        TextView th = new TextView(this);
        th.setText("성장 타임라인");
        th.setTextColor(C_ACCENT);
        th.setTextSize(13);
        th.setPadding(0, dp(12), 0, dp(4));
        v.addView(th);

        growthTimeline = card();
        growthTimeline.setText("—");
        v.addView(growthTimeline);

        TextView lh = new TextView(this);
        lh.setText("실시간 학습 로그");
        lh.setTextColor(C_ACCENT);
        lh.setTextSize(13);
        lh.setPadding(0, dp(12), 0, dp(4));
        v.addView(lh);

        growLogText = card();
        growLogText.setText("불러오는 중…");
        v.addView(growLogText);

        Button reloadLog = new Button(this);
        reloadLog.setText("학습 로그 새로고침");
        reloadLog.setAllCaps(false);
        reloadLog.setOnClickListener(x -> refreshGrowLogAsync());
        v.addView(reloadLog);

        TextView note = new TextView(this);
        note.setText("기억은 모두 이 기기 안(knowledge.jsonl)에만 저장됩니다. "
                + "인터넷이 없어도 검색·답변에 쓰입니다.");
        note.setTextColor(C_DIM);
        note.setTextSize(11);
        note.setPadding(0, dp(10), 0, 0);
        v.addView(note);

        sc.addView(v);
        return sc;
    }

    private View buildMemory() {
        ScrollView sc = new ScrollView(this);
        LinearLayout v = new LinearLayout(this);
        v.setOrientation(LinearLayout.VERTICAL);
        v.setPadding(dp(14), dp(6), dp(14), dp(16));

        TextView head = new TextView(this);
        head.setText("기억 (오프라인 지식)");
        head.setTextColor(Color.WHITE);
        head.setTextSize(16);
        head.setTypeface(Typeface.DEFAULT_BOLD);
        v.addView(head);

        memoryText = card();
        memoryText.setText("불러오는 중…");
        v.addView(memoryText);

        Button reload = new Button(this);
        reload.setText("새로고침");
        reload.setAllCaps(false);
        reload.setOnClickListener(x -> refreshMemoryAsync());
        v.addView(reload);

        TextView ch = new TextView(this);
        ch.setText("교정 (자기 개선)");
        ch.setTextColor(C_ACCENT);
        ch.setTextSize(13);
        ch.setPadding(0, dp(12), 0, dp(4));
        v.addView(ch);

        EditText orig = new EditText(this);
        orig.setHint("원래 답/표현");
        orig.setTextColor(Color.WHITE);
        orig.setHintTextColor(C_DIM);
        v.addView(orig);

        EditText corr = new EditText(this);
        corr.setHint("이렇게 이해해 주세요");
        corr.setTextColor(Color.WHITE);
        corr.setHintTextColor(C_DIM);
        v.addView(corr);

        Button fb = new Button(this);
        fb.setText("교정 저장");
        fb.setAllCaps(false);
        fb.setOnClickListener(x -> {
            String o = orig.getText().toString().trim();
            String c = corr.getText().toString().trim();
            if (o.isEmpty() || c.isEmpty()) {
                Toast.makeText(this, "두 칸을 모두 채워 주세요", Toast.LENGTH_SHORT).show();
                return;
            }
            io.execute(() -> {
                String js = engine.feedback(o, c);
                ui.post(() -> {
                    Toast.makeText(this, js != null && js.contains("\"ok\":true")
                            ? "교정을 기억했어요" : "교정 저장 실패", Toast.LENGTH_SHORT).show();
                    orig.setText("");
                    corr.setText("");
                    refreshGrowthAsync();
                });
            });
        });
        v.addView(fb);

        TextView del = new TextView(this);
        del.setText("삭제는 대화창에 \"기억에서 <id> 지워줘\" 라고 입력하세요.");
        del.setTextColor(C_DIM);
        del.setTextSize(11);
        del.setPadding(0, dp(8), 0, 0);
        v.addView(del);

        sc.addView(v);
        return sc;
    }

    private View buildSettings() {
        ScrollView sc = new ScrollView(this);
        LinearLayout v = new LinearLayout(this);
        v.setOrientation(LinearLayout.VERTICAL);
        v.setPadding(dp(14), dp(6), dp(14), dp(16));

        TextView head = new TextView(this);
        head.setText("설정");
        head.setTextColor(Color.WHITE);
        head.setTextSize(16);
        head.setTypeface(Typeface.DEFAULT_BOLD);
        v.addView(head);

        modelStatus = card();
        modelStatus.setText("모델 확인 중…");
        v.addView(modelStatus);

        brainBtn = new Button(this);
        brainBtn.setText("🧠 Qwen2.5-1.5B 뇌(832MB) 바로 받기");
        brainBtn.setAllCaps(false);
        brainBtn.setOnClickListener(x -> startBrainFetch(""));
        v.addView(brainBtn);

        TextView brainNote = new TextView(this);
        brainNote.setTextColor(C_DIM);
        brainNote.setTextSize(11);
        brainNote.setPadding(dp(4), 0, dp(4), dp(4));
        brainNote.setText("v1.0.4 14조각(1.5B)을 순서대로 받아 하나로 합치고, SHA-256(e61f90…2121)과 "
                + "RMA300 헤더를 확인한 뒤 자동으로 연결해요. 다시 누르면 이미 받은 조각은 건너뜁니다.\n"
                + "아래 [경량]으로 0.5B(269MB, v1.0.0)를 받을 수도 있어요.");
        v.addView(brainNote);

        // 뇌 선택 — 고성능(1.5B) / 경량(0.5B)
        LinearLayout brainRow = new LinearLayout(this);
        brainRow.setOrientation(LinearLayout.HORIZONTAL);
        Button pickHeavy = new Button(this);
        pickHeavy.setText("1.5B (고성능)");
        pickHeavy.setAllCaps(false);
        pickHeavy.setOnClickListener(x -> startBrainFetch("1.5b"));
        brainSelectors.add(pickHeavy);
        brainRow.addView(pickHeavy, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Button pickLight = new Button(this);
        pickLight.setText("0.5B (경량)");
        pickLight.setAllCaps(false);
        pickLight.setOnClickListener(x -> startBrainFetch("0.5b"));
        brainSelectors.add(pickLight);
        brainRow.addView(pickLight, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        v.addView(brainRow);

        Button pick = new Button(this);
        pick.setText("📂 기기에서 .rma300 선택");
        pick.setAllCaps(false);
        pick.setOnClickListener(x -> {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("*/*");
            try {
                startActivityForResult(i, REQ_PICK_MODEL);
            } catch (Throwable t) {
                Toast.makeText(this, "파일 선택기를 열 수 없어요", Toast.LENGTH_SHORT).show();
            }
        });
        v.addView(pick);

        final EditText url = new EditText(this);
        url.setHint("모델 URL — .rma300 하나 또는 .part01 (여러 개면 줄바꿈·쉼표)");
        url.setTextColor(Color.WHITE);
        url.setHintTextColor(C_DIM);
        url.setInputType(InputType.TYPE_TEXT_VARIATION_URI | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        url.setMaxLines(4);
        v.addView(url);

        urlBtn = new Button(this);
        urlBtn.setText("⬇ URL에서 내려받기");
        urlBtn.setAllCaps(false);
        urlBtn.setOnClickListener(x -> startBrainFetch(url.getText().toString().trim()));
        v.addView(urlBtn);

        cancelBtn = new Button(this);
        cancelBtn.setText("■ 받기 취소");
        cancelBtn.setAllCaps(false);
        cancelBtn.setEnabled(false);
        cancelBtn.setOnClickListener(x -> {
            if (fetcher != null) {
                fetcher.cancel();
                cancelBtn.setEnabled(false);
                dlStatus.setText("취소하는 중… (받은 조각은 남겨 두어요)");
            }
        });
        v.addView(cancelBtn);

        dlStatus = new TextView(this);
        dlStatus.setTextColor(C_DIM);
        dlStatus.setTextSize(11);
        dlStatus.setPadding(dp(4), dp(4), dp(4), dp(8));
        dlStatus.setText("아직 받지 않았어요.");
        v.addView(dlStatus);

        Button reload = new Button(this);
        reload.setText("현재 모델 다시 읽기");
        reload.setAllCaps(false);
        reload.setOnClickListener(x -> loadActiveModel());
        v.addView(reload);

        // LoRA 어댑터 초기화 — 1.0.5 의 `[포토] A2 A2 A2` 폭주 뒤처리
        Button resetAdapter = new Button(this);
        resetAdapter.setText("🧹 LoRA 어댑터 초기화 (답이 이상할 때)");
        resetAdapter.setAllCaps(false);
        resetAdapter.setOnClickListener(x -> confirmResetAdapter());
        v.addView(resetAdapter);

        adapterNote = new TextView(this);
        adapterNote.setTextColor(C_DIM);
        adapterNote.setTextSize(11);
        adapterNote.setPadding(dp(4), 0, dp(4), dp(4));
        adapterNote.setText("스스로 성장이 학습한 가중치(adapter.rmalora)를 지우고 본체 모델만으로 답하게 해요. "
                + "기억·대화는 그대로이고, 학습 기록은 adapter.rmalora.bak 으로 남깁니다.");
        v.addView(adapterNote);

        // ---------------------------------------------------------- 스스로 성장
        TextView gh = new TextView(this);
        gh.setText("스스로 성장 (24시간)");
        gh.setTextColor(C_ACCENT);
        gh.setTextSize(13);
        gh.setPadding(0, dp(14), 0, dp(2));
        v.addView(gh);

        TextView growNote = card();
        growNote.setTextSize(11);
        growNote.setText("켜면 화면을 꺼도 포그라운드 서비스가 주기마다 네이버에서 주제를 찾아\n"
                + "· 기억(knowledge.jsonl)에 저장하고\n"
                + "· LoRA 어댑터를 그 글에 1~2스텝 학습합니다.\n"
                + "주제는 ①최근에 답 못 한 질문 → ②기억에서 이어진 꼬리물기 → ③기본 주제 순으로 고릅니다.\n"
                + "429·차단·오류가 나면 자동으로 간격을 늘렸다가(최대 1시간) 성공하면 돌아갑니다.");
        v.addView(growNote);

        // 주기 선택 — 3 / 5 / 15 / 30분 (기본 5분)
        TextView ph = new TextView(this);
        ph.setText("학습 주기 · " + SelfGrowPolicy.periodListLabel());
        ph.setTextColor(Color.WHITE);
        ph.setTextSize(12);
        ph.setPadding(dp(4), dp(6), dp(4), dp(2));
        v.addView(ph);

        LinearLayout periodRow = new LinearLayout(this);
        periodRow.setOrientation(LinearLayout.HORIZONTAL);
        for (int p : SelfGrowPolicy.PERIODS_MIN) {
            Button b = new Button(this);
            b.setText(SelfGrowPolicy.periodLabel(p));
            b.setAllCaps(false);
            b.setTextSize(12);
            final int minutes = p;
            b.setOnClickListener(x -> {
                Prefs.setSelfGrowPeriod(this, minutes);
                updatePeriodButtons();
                Toast.makeText(this, "학습 주기를 " + SelfGrowPolicy.periodLabel(minutes)
                        + "로 바꿨어요", Toast.LENGTH_SHORT).show();
                // 켜져 있으면 서비스를 다시 띄워 새 주기로 재예약한다.
                if (SelfGrowService.isOn(this)) {
                    SelfGrowService.start(this);
                }
            });
            periodButtons.add(b);
            periodRow.addView(b, new LinearLayout.LayoutParams(0,
                    ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        }
        v.addView(periodRow);
        updatePeriodButtons();

        Button batt = new Button(this);
        batt.setText("🔋 배터리 최적화 해제 (24시간 유지)");
        batt.setAllCaps(false);
        batt.setOnClickListener(x -> requestIgnoreBatteryOptimizations());
        v.addView(batt);

        TextView bh = new TextView(this);
        bh.setText("외부 앱 연동");
        bh.setTextColor(C_ACCENT);
        bh.setTextSize(13);
        bh.setPadding(0, dp(14), 0, dp(2));
        v.addView(bh);

        Switch sw = new Switch(this);
        sw.setText("다른 앱의 요청 허용 (Auto-trading / Stock 등)");
        sw.setTextColor(Color.WHITE);
        sw.setChecked(Prefs.bridgeEnabled(this));
        sw.setOnCheckedChangeListener((b, checked) -> Prefs.setBridgeEnabled(this, checked));
        v.addView(sw);

        TextView bridgeHow = card();
        bridgeHow.setTextSize(11);
        bridgeHow.setText("연동 방법 (다른 앱 → 이 앱)\n"
                + "1) 권한 선언: <uses-permission android:name=\"com.hsh.myagent300.permission.BRIDGE\"/>\n"
                + "2) 요청:\n"
                + "   Intent i = new Intent(\"com.hsh.myagent300.ACTION_ASK\");\n"
                + "   i.setClassName(\"com.hsh.myagent300\", \"com.hsh.myagent300.BridgeActivity\");\n"
                + "   i.putExtra(\"query\", \"삼성전자 판단해줘\");\n"
                + "   startActivityForResult(i, 1);   // 결과 extra \"result\" (JSON)\n"
                + "3) 지원 액션: ACTION_ASK / ACTION_LEARN / ACTION_GROWTH / ACTION_STOCK\n"
                + "4) 주의: 이 앱의 확인 대화상자에서 허용해야 실제로 처리됩니다. "
                + "민감한 정보(계좌·보유 수량)는 보내지 마세요.");
        v.addView(bridgeHow);

        engineInfo = card();
        engineInfo.setTextSize(11);
        engineInfo.setText("엔진 정보 확인 중…");
        v.addView(engineInfo);

        sc.addView(v);
        return sc;
    }

    private TextView card() {
        TextView t = new TextView(this);
        t.setTextColor(Color.WHITE);
        t.setTextSize(13);
        t.setPadding(dp(12), dp(10), dp(12), dp(10));
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(C_CARD);
        gd.setCornerRadius(dp(10));
        t.setBackground(gd);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, dp(6), 0, dp(6));
        t.setLayoutParams(lp);
        t.setMovementMethod(new ScrollingMovementMethod());
        return t;
    }

    private int dp(int v) {
        return (int) (v * getResources().getDisplayMetrics().density);
    }

    // ------------------------------------------------------------ 동작

    private void send(String text) {
        addBubble(text, true);
        lastTurnMeta = "";
        status.setText("답변 준비 중…");
        // AI 말풍선을 먼저 만들고, 토큰이 나오는 대로 여기에 이어 붙인다.
        final TextView aiBubble = addBubbleView("…", false);
        scrollChatToBottom();
        IntentRouter.Route route = IntentRouter.route(text);
        io.execute(() -> {
            String reply;
            final StringBuilder metaOut = new StringBuilder();
            try {
                if (!engine.isOpen()) {
                    reply = OfflineAgent.reply(text, engine.growth());
                } else if (route.isLearn()) {
                    reply = learnViaNaver(route.query, text);
                } else if (route.kind == IntentRouter.Kind.SELF_GROW) {
                    // "웹에서 검색해서 공부해" — 엔진이 안내문을 주고, 앱은 [스스로 성장] 을 켠다.
                    reply = replyText(engine.chat(text));
                    ui.post(() -> {
                        ensureNotificationPermission();
                        if (!SelfGrowService.isOn(this)) {
                            SelfGrowService.start(this);
                        }
                        updateGrowToggle();
                        refreshGrowLogAsync();
                    });
                } else if (route.kind == IntentRouter.Kind.STOCK) {
                    reply = stockReply(IntentRouter.stockJsonFromText(text));
                } else {
                    reply = streamChat(text, aiBubble, metaOut);
                }
            } catch (Throwable t) {
                reply = "처리 중 문제가 생겼어요: " + t;
            }
            final String r = (reply == null || reply.isEmpty()) ? "…" : reply;
            final String meta = metaOut.toString();
            final String metaText = metaLineText(meta);
            ui.post(() -> {
                // 최종 답으로 한 번 더 맞춘다(조각과 완성본이 다를 수 있음: trim 등)
                aiBubble.setText(r);
                // 완료된 AI 말풍선 아래에는 항상 회색 메타 줄을 남긴다.
                // (모델 없이 기억 모드로 답했거나 학습/성장 안내일 때도 모델·기억 수는 보인다)
                lastTurnMeta = meta;
                addMetaLine(metaText);
                appendChatLine("AI\t" + r.replace('\n', ' ') + "\t" + metaText);
                scrollChatToBottom();
                refreshStatusAsync();
                refreshGrowthAsync();
            });
        });
    }

    /**
     * 엔진 스트리밍 대화. 토큰 조각은 작업 스레드에서 오므로 메인 스레드로 넘겨 붙인다.
     *
     * @return 최종 답(문자열) 또는 오류 문구
     */
    private String streamChat(String text, TextView bubble, StringBuilder metaOut) {
        final StreamBuffer buf = new StreamBuffer();
        buf.start();
        String js = engine.chatStream(text, new AgentEngine.TokenListener() {
            @Override
            public void onToken(String chunk) {
                buf.append(chunk);
                final String partial = buf.text();
                ui.post(() -> {
                    bubble.setText(partial);
                    // 생성 중: "답변 생성 중… (14토큰 · 6.2 tok/s)"
                    status.setText(buf.progressLabel());
                    scrollChatToBottom();
                });
            }
        });
        if (js == null) {
            return "엔진이 열려 있지 않아요.";
        }
        if (buf.count() > 0) {
            // 생성 완료 후: "14토큰 · 6.2 tok/s" (말풍선 아래 메타 줄·상태줄에 쓴다)
            // 실제 모델이 생성한 경우에만 토큰·속도를 센다. 기억/규칙 모드의 한 조각짜리
            // 응답을 "1토큰" 으로 표시하면 잘못된 수치가 된다.
            boolean usedModel = JsonUtil.bool(JsonUtil.parseObject(js), "used_model", false);
            if (usedModel) {
                metaOut.append(buf.summary());
            }
        }
        String reply = replyText(js);
        return (reply == null || reply.isEmpty()) ? buf.text() : reply;
    }

    /**
     * 기기의 음성 인식 앱을 띄운다(외부 라이브러리 없이 표준 RecognizerIntent, 한국어 우선).
     * 결과는 {@link #onActivityResult} 의 {@link #REQ_SPEECH} 에서 입력칸에 넣는다.
     */
    private void startVoiceInput() {
        if (listening) {
            Toast.makeText(this, "음성 인식이 이미 떠 있어요", Toast.LENGTH_SHORT).show();
            return;
        }
        Intent i = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
        i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
        i.putExtra(RecognizerIntent.EXTRA_LANGUAGE, "ko-KR");
        i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "ko-KR");
        i.putExtra(RecognizerIntent.EXTRA_ONLY_RETURN_LANGUAGE_PREFERENCE, false);
        i.putExtra(RecognizerIntent.EXTRA_PROMPT, "말씀하세요 (한국어)");
        try {
            listening = true;
            startActivityForResult(i, REQ_SPEECH);
        } catch (ActivityNotFoundException e) {
            listening = false;
            noSpeechApp();
        } catch (Throwable t) {
            listening = false;
            noSpeechApp();
        }
    }

    /** 음성 인식 앱이 없는 기기 — 조용히 실패하지 않고 무엇을 하면 되는지 알린다. */
    private void noSpeechApp() {
        String msg = "음성 인식을 쓸 수 없어요 — Play 스토어에서 \"Google 음성 인식\"(또는 기기 음성 인식)을 설치하고 "
                + "설정 › 앱 › 기본 앱 › 음성 인식 앱으로 지정해 주세요";
        status.setText("🎤 " + msg);
        Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
    }

    private void scrollChatToBottom() {
        ui.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
    }

    /** 네이버 검색 → HTML → 러스트 엔진 학습·영구 저장 */
    private String learnViaNaver(String query, String originalText) {
        if (query == null || query.isEmpty()) {
            return "무엇을 검색해서 기억할까요? 예: \"네이버에서 부산 날씨 검색해서 기억해 둬\"";
        }
        // 1) 이미 기억에 있는 내용이면 인터넷을 쓰지 않는다(단어 뜻·상식 질문).
        String ctx = engine.dispatch("{\"tool\":\"memory.context\",\"q\":"
                + JsonUtil.quote(query) + "}");
        Map<String, Object> cm = JsonUtil.parseObject(ctx == null ? "" : ctx);
        String found = JsonUtil.str(cm, "context", "");
        if (found.contains("[기억]")) {
            String stick = replyText(engine.chat(originalText));
            if (stick != null && !stick.trim().isEmpty() && !stick.startsWith("{")) {
                return stick;
            }
        }
        String url = NaverClient.searchUrl(query);
        try {
            String html = NaverClient.fetch(url);
            String js = engine.learnHtml(query, url, html);
            String reply = replyText(js);
            if (reply == null || reply.contains("\"ok\":false") || reply.startsWith("{")) {
                return "가져온 페이지에서 사실을 추출하지 못했어요.";
            }
            return reply;
        } catch (Exception e) {
            String fallback = replyText(engine.chat(originalText));
            return "네이버에서 가져오지 못했어요 (" + e.getMessage() + ").\n"
                    + (fallback == null ? OfflineAgent.reply(originalText, engine.growth()) : fallback);
        }
    }

    private String stockReply(String ctxJson) {
        String js = engine.stockJudge(ctxJson);
        if (js == null) {
            return "엔진이 열려 있지 않아 판단할 수 없어요.";
        }
        Map<String, Object> m = JsonUtil.parseObject(js);
        String text = JsonUtil.str(m, "text", "");
        return text.isEmpty() ? js : text;
    }

    /** 엔진 JSON 에서 사용자에게 보여 줄 문자열만 뽑는다. */
    static String replyText(String json) {
        if (json == null) {
            return null;
        }
        if (!json.trim().startsWith("{")) {
            return json;
        }
        Map<String, Object> m = JsonUtil.parseObject(json);
        String reply = JsonUtil.str(m, "reply", "");
        if (!reply.isEmpty()) {
            return reply;
        }
        String text = JsonUtil.str(m, "text", "");
        if (!text.isEmpty()) {
            return text;
        }
        if (!JsonUtil.bool(m, "ok", true)) {
            return "오류: " + JsonUtil.str(m, "error", "알 수 없음");
        }
        return json;
    }

    /** AI 말풍선 아래 작은 회색 줄에 넣을 전체 문구. 속도가 없어도 모델·기억 수는 남긴다. */
    private String metaLineText(String speed) {
        String model = ModelStore.activePath(this);
        String modelPart;
        if (model.isEmpty()) {
            modelPart = "모델 없음(기억 모드)";
        } else {
            File f = new File(model);
            modelPart = f.getName() + " " + ModelStore.humanSize(f.length());
        }
        Map<String, Object> g = JsonUtil.parseObject(Prefs.lastGrowth(this));
        long mem = JsonUtil.num(g, "current_memories", 0);
        long adapterSteps = JsonUtil.num(g, "adapter_steps", 0);
        StringBuilder sb = new StringBuilder();
        if (speed != null && !speed.isEmpty()) {
            sb.append(speed).append(" · ");
        }
        sb.append(modelPart).append(" · 기억 ").append(mem).append("건");
        if (adapterSteps > 0) {
            sb.append(" · 어댑터 ").append(adapterSteps).append("스텝");
        }
        return sb.toString();
    }

    /** 완성된 AI 말풍선 아래 작은 회색 메타 줄. */
    private void addMetaLine(String text) {
        if (text == null || text.isEmpty()) {
            return;
        }
        TextView t = new TextView(this);
        t.setText(text);
        t.setTextColor(C_DIM);
        t.setTextSize(10);
        t.setVisibility(View.VISIBLE);
        t.setPadding(dp(14), 0, dp(12), dp(4));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.gravity = Gravity.START;
        lp.setMargins(0, 0, dp(48), dp(3));
        chatList.addView(t, lp);
    }

    private void addBubble(String text, boolean me) {
        addBubbleView(text, me);
        appendChatLine((me ? "나" : "AI") + "\t" + text.replace('\n', ' '));
        scrollChatToBottom();
    }

    /** 말풍선만 만든다(로그·스크롤 없이). 스트리밍 말풍선을 먼저 띄울 때 쓴다. */
    /**
     * [새 대화] — 러스트 대화 이력을 비우고 화면 말풍선을 모두 지운다.
     * 영구 기억(knowledge.jsonl)·프로필은 건드리지 않으며, 지금까지의 대화 로그는
     * chat.log.old 로 옮겨 남긴다(지우지 않는다).
     */
    private void resetConversation() {
        io.execute(() -> {
            String js = engine.resetHistory();
            Map<String, Object> m = JsonUtil.parseObject(js == null ? "" : js);
            long cleared = JsonUtil.num(m, "cleared", 0);
            File log = chatFile();
            if (log.isFile() && log.length() > 0) {
                File old = new File(getFilesDir(), "chat.log.old");
                if (old.exists() && !old.delete()) {
                    // 지우지 못해도 새 기록은 새 파일로 쌓인다.
                }
                if (!log.renameTo(old)) {
                    log.delete();
                }
            }
            ui.post(() -> {
                chatList.removeAllViews();
                lastTurnMeta = "";
                addBubble("새 대화를 시작했어요. 기억 " + JsonUtil.num(
                        JsonUtil.parseObject(Prefs.lastGrowth(this)), "current_memories", 0)
                        + "건은 그대로예요. 무엇이든 물어보세요.", false);
                status.setText(js == null ? "엔진이 열려 있지 않아 화면만 비웠어요"
                        : "새 대화 · 이전 대화 " + cleared + "줄 비움");
                scrollChatToBottom();
            });
        });
    }

    private TextView addBubbleView(String text, boolean me) {
        TextView t = new TextView(this);
        t.setText(text);
        t.setTextColor(Color.WHITE);
        t.setTextSize(14);
        t.setPadding(dp(12), dp(9), dp(12), dp(9));
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(me ? C_ME : C_AI);
        gd.setCornerRadius(dp(12));
        t.setBackground(gd);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.gravity = me ? Gravity.END : Gravity.START;
        lp.setMargins(me ? dp(48) : 0, dp(3), me ? 0 : dp(48), dp(3));
        chatList.addView(t, lp);
        return t;
    }

    private File chatFile() {
        return new File(getFilesDir(), "chat.log");
    }

    private void appendChatLine(String line) {
        try (FileOutputStream os = new FileOutputStream(chatFile(), true)) {
            os.write((System.currentTimeMillis() / 1000 + "\t" + line + "\n").getBytes(StandardCharsets.UTF_8));
        } catch (Throwable ignored) {
            // 로그 저장 실패는 대화 기능에 영향 없음
        }
    }

    private void loadChatHistory() {
        File f = chatFile();
        if (!f.isFile()) {
            addBubble("안녕하세요! 로컬 비서 마이 에이전트 300이에요.\n"
                    + "\"네이버에서 부산 날씨 검색해서 기억해 둬\" 처럼 말해 보세요.\n"
                    + "성장 탭에서 얼마나 자랐는지 볼 수 있어요.", false);
            return;
        }
        try (BufferedReader r = new BufferedReader(new FileReader(f))) {
            java.util.List<String> lines = new java.util.ArrayList<>();
            String l;
            while ((l = r.readLine()) != null) {
                lines.add(l);
            }
            int from = Math.max(0, lines.size() - 20);
            for (int i = from; i < lines.size(); i++) {
                String[] parts = lines.get(i).split("\t", 4);
                if (parts.length >= 3) {
                    addBubbleSilent(parts[2], "나".equals(parts[1]));
                    // 저장된 메타 줄도 되살린다(예전 기록은 3칸이라 없을 수 있다)
                    if (parts.length >= 4 && !parts[3].isEmpty()) {
                        addMetaLine(parts[3]);
                    }
                }
            }
        } catch (Throwable ignored) {
            // 기록을 못 읽으면 새 대화로 시작
        }
    }

    private void addBubbleSilent(String text, boolean me) {
        TextView t = new TextView(this);
        t.setText(text.replace('\n', ' '));
        t.setTextColor(Color.WHITE);
        t.setTextSize(14);
        t.setPadding(dp(12), dp(9), dp(12), dp(9));
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(me ? C_ME : C_AI);
        gd.setCornerRadius(dp(12));
        t.setBackground(gd);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.gravity = me ? Gravity.END : Gravity.START;
        lp.setMargins(me ? dp(48) : 0, dp(3), me ? 0 : dp(48), dp(3));
        chatList.addView(t, lp);
    }

    private void refreshStatusAsync() {
        io.execute(() -> {
            String g = engine.growth();
            Map<String, Object> m = JsonUtil.parseObject(g == null ? Prefs.lastGrowth(this) : g);
            if (g != null) {
                Prefs.setLastGrowth(this, g);
            }
            long mem = JsonUtil.num(m, "current_memories", 0);
            String model = ModelStore.activePath(this);
            String modelLine = model.isEmpty() ? "모델 없음(기억 모드)"
                    : "모델 " + new File(model).getName() + " · " + ModelStore.humanSize(new File(model).length());
            String meta = lastTurnMeta;
            String line = (meta.isEmpty() ? "" : meta + " · ")
                    + modelLine + " · 기억 " + mem + "건 · 엔진 " + AgentEngine.version();
            String growState = Prefs.selfGrowStatus(this);
            if (Prefs.selfGrowEnabled(this) && !growState.isEmpty()) {
                line = line + "\n" + growState;
            }
            final String s = line;
            ui.post(() -> {
                status.setText(s);
                updateModelCard();
            });
        });
    }

    private void refreshGrowthAsync() {
        io.execute(() -> {
            String g = engine.growth();
            Map<String, Object> m = JsonUtil.parseObject(g == null ? Prefs.lastGrowth(this) : g);
            if (g != null) {
                Prefs.setLastGrowth(this, g);
            }
            final String dash = GrowthFormatter.dashboard(m);
            final String tl = GrowthFormatter.timeline(m, 8);
            ui.post(() -> {
                growthDash.setText(dash);
                growthTimeline.setText(tl);
            });
        });
    }

    // ------------------------------------------------------------ 스스로 성장

    /** 성장 탭의 실시간 학습 로그(grow_log.jsonl)를 읽어 보여 준다. */
    private void refreshGrowLogAsync() {
        io.execute(() -> {
            String js = engine.growLog(25);
            final String text;
            if (js == null) {
                text = "엔진이 열려 있지 않아 학습 로그를 읽을 수 없어요.";
            } else {
                Map<String, Object> m = JsonUtil.parseObject(js);
                StringBuilder sb = new StringBuilder(GrowthFormatter.selfGrowLog(m, 25));
                String pending = GrowthFormatter.pendingTopics(m);
                if (!pending.isEmpty()) {
                    sb.append('\n').append(pending);
                }
                String state = Prefs.selfGrowStatus(this);
                if (Prefs.selfGrowEnabled(this) && !state.isEmpty()) {
                    sb.append('\n').append(state);
                }
                text = sb.toString();
            }
            ui.post(() -> {
                if (growLogText != null) {
                    growLogText.setText(text);
                }
            });
        });
    }

    /** [스스로 성장] 켜기/끄기. */
    private void toggleSelfGrow() {
        if (SelfGrowService.isOn(this)) {
            SelfGrowService.stop(this);
            Prefs.setSelfGrowStatus(this, "스스로 성장을 껐어요");
            Toast.makeText(this, "스스로 성장을 껐어요", Toast.LENGTH_SHORT).show();
        } else {
            ensureNotificationPermission();
            SelfGrowService.start(this);
            Toast.makeText(this, "스스로 성장을 켰어요 · " + SelfGrowPolicy.periodLabel(Prefs.selfGrowPeriod(this))
                    + "마다 학습", Toast.LENGTH_SHORT).show();
        }
        updateGrowToggle();
        refreshStatusAsync();
        refreshGrowLogAsync();
    }

    private void updateGrowToggle() {
        boolean on = SelfGrowService.isOn(this);
        for (Button b : growToggles) {
            b.setText(on ? "[스스로 성장 ON]" : "[스스로 성장 OFF]");
            b.setTextColor(on ? C_ACCENT : C_DIM);
        }
    }

    /** [스스로 성장] 토글 버튼 하나를 만든다(대화 탭·성장 탭 공용). */
    private Button createGrowToggle() {
        Button b = new Button(this);
        b.setAllCaps(false);
        b.setTextSize(12);
        b.setContentDescription("스스로 성장(주기마다 네이버 검색 학습) 켜기/끄기");
        b.setOnClickListener(x -> toggleSelfGrow());
        growToggles.add(b);
        boolean on = SelfGrowService.isOn(this);
        b.setText(on ? "[스스로 성장 ON]" : "[스스로 성장 OFF]");
        b.setTextColor(on ? C_ACCENT : C_DIM);
        return b;
    }

    private void updatePeriodButtons() {
        int cur = Prefs.selfGrowPeriod(this);
        for (Button b : periodButtons) {
            boolean on = String.valueOf(cur).equals(
                    b.getText().toString().replace("분", "").trim());
            b.setTextColor(on ? C_ACCENT : C_DIM);
            b.setTypeface(on ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
        }
    }

    /** Android 13+ 알림 권한 — 포그라운드 알림이 보이도록 켜져 있을 때 요청한다. */
    private void ensureNotificationPermission() {
        if (Build.VERSION.SDK_INT >= 33
                && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{android.Manifest.permission.POST_NOTIFICATIONS},
                    REQ_NOTIFICATIONS);
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_NOTIFICATIONS) {
            boolean granted = grantResults.length > 0
                    && grantResults[0] == PackageManager.PERMISSION_GRANTED;
            status.setText(granted
                    ? "알림 권한 허용 · 스스로 성장 상태가 알림바에 보입니다"
                    : "알림 권한이 없어도 학습은 계속되지만, 상태는 앱 안에서만 보입니다");
        }
    }

    /**
     * LoRA 어댑터 초기화 확인 — 학습된 가중치를 지우고 본체 모델만으로 답하게 한다.
     *
     * <p>1.0.5 에서 학습률이 너무 세 뉴스 말머리(`[포토] A2 …`)를 그대로 굳혀
     * "??" 에도 같은 답만 나오던 폰을 위한 뒤처리 버튼이다.
     */
    private void confirmResetAdapter() {
        new AlertDialog.Builder(this)
                .setTitle("LoRA 어댑터 초기화")
                .setMessage("학습된 가중치(adapter.rmalora)를 지우고 본체 모델만으로 답하게 합니다.\n\n"
                        + "· 기억·대화·프로필은 그대로입니다.\n"
                        + "· 학습 기록은 adapter.rmalora.bak 으로 남깁니다.\n"
                        + "· 이후 [스스로 성장] 을 켜면 새 설정(안전한 학습률)으로 다시 쌓입니다.")
                .setPositiveButton("초기화", (d, w) -> {
                    io.execute(() -> {
                        String js = engine.resetAdapter();
                        ui.post(() -> {
                            boolean ok = js != null && js.contains("\"ok\":true");
                            Toast.makeText(this,
                                    ok ? "어댑터를 초기화했어요. 이제 본체 모델 그대로 답합니다."
                                            : "초기화하지 못했어요(엔진 미연결 또는 저장 오류)",
                                    Toast.LENGTH_LONG).show();
                            refreshGrowthAsync();
                            refreshStatusAsync();
                        });
                    });
                })
                .setNegativeButton("취소", null)
                .show();
    }

    /** 배터리 최적화 예외 요청 — 화면이 꺼져도 포그라운드 서비스가 살아 있게 한다. */
    private void requestIgnoreBatteryOptimizations() {
        PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
        if (pm != null && pm.isIgnoringBatteryOptimizations(getPackageName())) {
            Toast.makeText(this, "이미 배터리 최적화가 해제되어 있어요", Toast.LENGTH_SHORT).show();
            return;
        }
        try {
            Intent i = new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS);
            i.setData(Uri.parse("package:" + getPackageName()));
            startActivity(i);
        } catch (Throwable t) {
            try {
                startActivity(new Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS));
            } catch (Throwable t2) {
                Toast.makeText(this, "배터리 설정을 열 수 없어요 — 설정 › 배터리에서 직접 해제해 주세요",
                        Toast.LENGTH_LONG).show();
            }
        }
    }

    private void refreshMemoryAsync() {
        io.execute(() -> {
            String js = engine.memoryList(30);
            final String text;
            if (js == null) {
                text = "엔진이 열려 있지 않아 기억 목록을 읽을 수 없어요.";
            } else {
                Map<String, Object> m = JsonUtil.parseObject(js);
                List<Map<String, Object>> items = JsonUtil.list(m, "items");
                StringBuilder sb = new StringBuilder();
                sb.append("총 ").append(JsonUtil.num(m, "count", 0)).append("건\n\n");
                if (items.isEmpty()) {
                    sb.append("아직 기억이 없어요.\n\"네이버에서 OO 검색해서 기억해 둬\"로 학습시킬 수 있어요.");
                }
                for (Map<String, Object> e : items) {
                    String kind = JsonUtil.str(e, "kind", "");
                    String title = JsonUtil.str(e, "title", "");
                    String summary = JsonUtil.str(e, "summary", "");
                    String id = JsonUtil.str(e, "id", "");
                    sb.append("· [").append(kind).append("] ");
                    sb.append(title.isEmpty() ? JsonUtil.str(e, "query", "") : title);
                    sb.append('\n');
                    if (!summary.isEmpty()) {
                        sb.append("   ").append(summary).append('\n');
                    }
                    sb.append("   id ").append(id).append('\n');
                }
                text = sb.toString();
            }
            ui.post(() -> memoryText.setText(text));
        });
    }

    private void updateModelCard() {
        if (modelStatus == null) {
            return;
        }
        StringBuilder sb = new StringBuilder();
        String path = ModelStore.activePath(this);
        if (path.isEmpty()) {
            sb.append("연결된 모델이 없어요.\n");
            sb.append("· .rma300 파일을 골라 오거나 URL로 받아 연결하세요.\n");
            sb.append("· 모델 없이도 기억·규칙 기반 대화가 됩니다.\n");
        } else {
            File f = new File(path);
            sb.append("사용 중: ").append(f.getName()).append(" (")
                    .append(ModelStore.humanSize(f.length())).append(")\n");
            sb.append("경로: ").append(path).append('\n');
        }
        List<File> all = ModelStore.list(this);
        if (all.size() > 1) {
            sb.append("\n저장된 모델 ").append(all.size()).append("개\n");
            for (File f : all) {
                sb.append("· ").append(f.getName()).append(" (")
                        .append(ModelStore.humanSize(f.length())).append(")\n");
            }
        }
        long[] partial = ModelStore.partialInfo(this);
        if (partial[0] > 0) {
            sb.append("\n받다 만 조각 ").append(partial[0]).append("개 (").append(ModelStore.humanSize(partial[1]))
                    .append(") — 같은 버튼을 다시 누르면 이어받아요\n");
        }
        modelStatus.setText(sb.toString());
        if (engineInfo != null) {
            engineInfo.setText("엔진: 순수 러스트 rma300 " + AgentEngine.version() + "\n"
                    + "네이티브 사용 가능: " + AgentEngine.isNativeAvailable()
                    + (AgentEngine.isNativeAvailable() ? "" : "\n(" + AgentEngine.loadError() + ")")
                    + "\nABI: arm64-v8a · 저장소: " + new File(getFilesDir(), "agent").getAbsolutePath());
        }
    }

    private void loadActiveModel() {
        String path = ModelStore.activePath(this);
        if (path.isEmpty()) {
            Toast.makeText(this, "먼저 모델 파일을 연결하세요", Toast.LENGTH_SHORT).show();
            return;
        }
        io.execute(() -> {
            int rc = engine.loadModel(path);
            ui.post(() -> {
                Toast.makeText(this, rc == 0 ? "모델을 읽었어요" : "모델을 읽지 못했어요 (" + rc + ")",
                        Toast.LENGTH_SHORT).show();
                refreshStatusAsync();
                updateModelCard();
            });
        });
    }

    private void saveDeviceFacts() {
        io.execute(() -> {
            String json = DeviceFacts.collectJson(this);
            String js = engine.deviceFacts(json);
            ui.post(() -> {
                boolean ok = js != null && js.contains("\"ok\":true");
                Toast.makeText(this, ok ? "폰 정보를 저장했어요" : "저장 실패(엔진 미연결)",
                        Toast.LENGTH_SHORT).show();
                refreshGrowthAsync();
            });
        });
    }

    /**
     * 기본 뇌/URL 다운로드 시작. input 이 비면 5조각 기본 뇌(269MB)를 원클릭으로 받는다.
     * 계획·병합·SHA-256 검증·모델 연결은 순수 러스트 엔진(JNI)이 한다.
     */
    private void startBrainFetch(String input) {
        if (fetcher != null) {
            Toast.makeText(this, "아직 받는 중이에요", Toast.LENGTH_SHORT).show();
            return;
        }
        // 이미 받아 둔 뇌가 있으면 872MB 를 다시 받지 않고 바로 전환한다.
        String want = expectedBrainName(input);
        if (!want.isEmpty()) {
            for (File f : ModelStore.list(this)) {
                if (f.getName().equals(want)) {
                    activateExistingBrain(f);
                    return;
                }
            }
        }
        if (!AgentEngine.isNativeAvailable()) {
            Toast.makeText(this, "러스트 엔진(.so)을 불러오지 못해 다운로드를 시작할 수 없어요",
                    Toast.LENGTH_LONG).show();
            return;
        }
        final BrainFetcher job = new BrainFetcher(engine, ModelStore.modelsDir(this));
        fetcher = job;
        brainBtn.setEnabled(false);
        for (Button b : brainSelectors) {
            b.setEnabled(false);
        }
        urlBtn.setEnabled(false);
        cancelBtn.setEnabled(true);
        dlStatus.setText(input.isEmpty() ? "기본 뇌 다운로드 준비 중…"
                : (input.equals("0.5b") ? "경량(0.5B) 뇌 다운로드 준비 중…" : "1.5B 뇌 다운로드 준비 중…"));
        io.execute(() -> job.run(input, new BrainFetcher.Listener() {
            @Override
            public void onState(String text) {
                ui.post(() -> dlStatus.setText(text));
            }

            @Override
            public void onDone(String finishJson) {
                ui.post(() -> finishBrainFetch(job, finishJson));
            }

            @Override
            public void onError(String message, boolean resumable) {
                ui.post(() -> failBrainFetch(job, message));
            }
        }));
    }

    /** 프리셋 입력("1.5b"/"0.5b") → 이미 받아 둔 합친 파일 이름. 기타 URL 입력이면 "". */
    private static String expectedBrainName(String input) {
        if (input == null) {
            return "";
        }
        String k = input.trim().toLowerCase();
        if (k.equals("0.5b") || k.equals("경량") || k.equals("light") || k.equals("0.5")) {
            return "qwen2.5-0.5b-instruct-q4.rma300";
        }
        if (k.isEmpty() || k.equals("1.5b") || k.equals("15b") || k.equals("1.5")
                || k.equals("고성능") || k.equals("기본") || k.equals("default")) {
            return "qwen2.5-1.5b-instruct-q4.rma300";
        }
        return "";
    }

    /** 이미 받은 뇌 파일을 활성 모델로 바꿔 연결한다(다운로드 없이 전환). */
    private void activateExistingBrain(File f) {
        Prefs.setModelPath(this, f.getAbsolutePath());
        dlStatus.setText("이미 받은 " + f.getName() + " (" + ModelStore.humanSize(f.length())
                + ") 로 전환하는 중…");
        io.execute(() -> {
            int rc = EngineHolder.loadModel(this, f.getAbsolutePath());
            ui.post(() -> {
                dlStatus.setText(rc == 0
                        ? "전환 완료 · " + f.getName() + " (" + ModelStore.humanSize(f.length()) + ")"
                        : "파일은 있지만 로드에 실패했어요 (" + rc + ")");
                Toast.makeText(this, rc == 0 ? "뇌를 바꿨어요: " + f.getName() : "모델 로드 실패",
                        Toast.LENGTH_SHORT).show();
                refreshStatusAsync();
                updateModelCard();
            });
        });
    }

    private void finishBrainFetch(BrainFetcher job, String finishJson) {
        if (fetcher == job) {
            fetcher = null;
        }
        brainBtn.setEnabled(true);
        for (Button b : brainSelectors) {
            b.setEnabled(true);
        }
        urlBtn.setEnabled(true);
        cancelBtn.setEnabled(false);
        Map<String, Object> m = JsonUtil.parseObject(finishJson);
        String path = JsonUtil.str(m, "path", "");
        long size = JsonUtil.num(m, "size", 0);
        String sha = JsonUtil.str(m, "sha256", "");
        boolean loaded = JsonUtil.bool(m, "model_loaded", false);
        if (!path.isEmpty()) {
            Prefs.setModelPath(this, path);
        }
        dlStatus.setText("완료 · " + (path.isEmpty() ? "" : new File(path).getName())
                + " (" + ModelStore.humanSize(size) + ")\nSHA-256 " + sha
                + (loaded ? "\n모델 연결됨 (지금부터 뇌를 씁니다)" : "\n파일은 받았지만 모델 로드는 실패했어요"));
        Toast.makeText(this, loaded ? "뇌 파일을 받아 연결했어요" : "파일은 받았지만 로드에 실패했어요",
                Toast.LENGTH_LONG).show();
        refreshStatusAsync();
        updateModelCard();
    }

    private void failBrainFetch(BrainFetcher job, String message) {
        if (fetcher == job) {
            fetcher = null;
        }
        brainBtn.setEnabled(true);
        for (Button b : brainSelectors) {
            b.setEnabled(true);
        }
        urlBtn.setEnabled(true);
        cancelBtn.setEnabled(false);
        dlStatus.setText("⚠ " + message);
        Toast.makeText(this, message, Toast.LENGTH_LONG).show();
        updateModelCard();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_SPEECH) {
            listening = false;
            if (resultCode == RESULT_OK && data != null) {
                // 인식된 문장을 입력칸에 넣고 커서를 끝으로 — 사용자가 확인 후 전송한다.
                ArrayList<String> results =
                        data.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS);
                String said = "";
                if (results != null) {
                    for (String s : results) {
                        if (s != null && !s.trim().isEmpty()) {
                            said = s.trim();
                            break;
                        }
                    }
                }
                if (said.isEmpty()) {
                    status.setText("🎤 음성을 알아듣지 못했어요 — 다시 한 번 눌러 말씀해 주세요");
                } else {
                    String before = input.getText().toString();
                    String merged = before.trim().isEmpty() ? said : before.trim() + " " + said;
                    input.setText(merged);
                    input.setSelection(merged.length());
                    input.requestFocus();
                    status.setText("🎤 \"" + said + "\" — 확인하고 전송을 눌러 주세요");
                }
            } else {
                status.setText("🎤 음성 입력을 취소했어요");
            }
            return;
        }
        if (requestCode == REQ_PICK_MODEL && resultCode == RESULT_OK && data != null) {
            Uri uri = data.getData();
            if (uri == null) {
                return;
            }
            Toast.makeText(this, "모델을 복사하는 중…", Toast.LENGTH_SHORT).show();
            io.execute(() -> {
                try {
                    File f = ModelStore.importUri(this, uri);
                    int rc = EngineHolder.loadModel(this, f.getAbsolutePath());
                    ui.post(() -> {
                        Toast.makeText(this, rc == 0 ? "모델 연결 완료: " + f.getName()
                                : "복사했지만 로드 실패", Toast.LENGTH_SHORT).show();
                        refreshStatusAsync();
                        updateModelCard();
                    });
                } catch (Exception e) {
                    ui.post(() -> Toast.makeText(this, "가져오기 실패: " + e.getMessage(),
                            Toast.LENGTH_LONG).show());
                }
            });
        }
    }
}
