# 🦀 My-agent-300

**외부 GGUF 런타임(llama.cpp 등)도, 외부 크레이트도 없이** 순수 러스트(`std` only, 의존성 0개)로
0.5B~1.5B급 오픈 모델을 돌리는 온디바이스 에이전트입니다.

- `rust-agent/` — `.rma300` 포맷 로더 + Decoder-only 트랜스포머(RoPE / RMSNorm / GQA / KV-Cache /
  SwiGLU / INT4·INT8·FP32) + 바이트레벨 BPE + 샘플러 + 영구 기억/자기개선 + 네이버 학습 +
  도구 디스패처 + 주식 판단 서포트 + C ABI/JNI
- `scripts/convert_qwen_to_rma.py` — `Qwen/Qwen2.5-1.5B-Instruct` → `.rma300`(INT4, **872MB**, 14조각) /
  `Qwen/Qwen2.5-0.5B-Instruct` → `.rma300`(INT4, **282MB**, 5조각)
- `android/` — arm64-v8a JNI `.so` 를 붙인 최소 안드로이드 앱(대화 / 성장 대시보드 / 기억 / 설정,
  외부 앱 연동 브리지). APK **1.9MB** (모델 파일은 APK 에 넣지 않음)

```
사용자 ──▶ Android 앱 ──(JNI)──▶ 순수 러스트 엔진 ──▶ .rma300 (Q4, 872MB = 1.5B / 282MB = 0.5B)
                │                       │
                │ HttpURLConnection     ├─ knowledge.jsonl (영구 기억)
                └──▶ 네이버 검색 HTML ──▶├─ feedback.jsonl  (교정/자기개선)
                                        └─ growth.json     (성장 타임라인)
```

---

## 1. 빠른 시작

```bash
# 빌드 & 테스트 (외부 크레이트 0개, 오프라인 빌드 가능)
cd rust-agent
cargo test                 # 120개 테스트
cargo build --release      # agent-cli + librma300.{so,a}

# 모델 변환 (약 282MB .rma300 생성, torch/safetensors 불필요 — numpy 만 사용)
cd ..
python3 scripts/convert_qwen_to_rma.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --out models/qwen2.5-0.5b-instruct-q4.rma300

# 추론
rust-agent/target/release/agent-cli gen models/qwen2.5-0.5b-instruct-q4.rma300 "The capital of France is" --max 10 --temp 0
```

실측(2코어 컨테이너, 릴리스 빌드):

| 입력 | 출력 | 시간 |
|------|------|------|
| `The capital of France is` (greedy) | `Paris. It was founded by the French army in` | 10토큰 / 10초 (v1.0.1) |
| ChatML 한국어 자기소개 요청 | `안녕하십니까! 당신은 어떤 정보나 경험을 갖추고 있을까요? …` | 40토큰 / 40초 (v1.0.1) |

v1.0.2에서 멀티코어 `matvec` + 내적 커널 개선 후 (같은 2코어 컨테이너, `examples/bench_gen.rs`):

| 스레드 | prefill | 생성 | 비고 |
|--------|---------|------|------|
| 1 (병렬화 끔) | 191.5 ms/tok | 193.8 ms/tok | 분기 제거한 순차 커널 |
| 2 (이 컨테이너 코어 수) | 115.9 ms/tok | **112.3 ms/tok** | 1.73배 |
| 4 (2코어에 강제) | 132.8 ms/tok | 138.4 ms/tok | 과다 구독은 손해 |

> v1.0.1 원본 코드 575 ms/tok → v1.0.2 **112 ms/tok** (약 **5.1배**). 폰은 코어가 6~8개라
> `available_parallelism` 상한(6)까지 더 빨라지고, 생성 중에도 화면에 토큰이 실시간으로 보입니다.

---

## 2. `.rma300` 포맷 (리틀 엔디언)

```
magic[8]  "RMA300\0\1"
u32       version = 1
u8        dtype_default   (0=F32, 1=INT8, 2=Q4)
u32       n_layers, hidden, n_heads, n_kv_heads, head_dim, ffn_hidden, vocab_size, max_seq
f32       rope_theta, norm_eps
u32       bos_id, eos_id, im_start_id, im_end_id
u32       name_len + name
---
u32 n_vocab + [u32 len + bytes] * n_vocab          # 원시 바이트 토큰 (GPT-2 byte↔unicode 표기를 푼 상태)
u32 n_merges + [u32 llen + lb + u32 rlen + rb] * n_merges
---
u32 n_tensors
반복: u32 name_len + name, u8 dtype, u8 rank, u32 dims[rank], u64 nbytes, data
```

가중치 이름은 HF 규약을 그대로 씁니다(`model.embed_tokens.weight`,
`model.layers.N.self_attn.q_proj.weight`, `model.layers.N.input_layernorm.weight`,
`model.norm.weight`, 선택적 `lm_head.weight`). `q_proj/k_proj/v_proj.bias`(Qwen2 계열)가 있으면 함께 저장합니다.

### 양자화 (Q4_0 유사, 자체 블록)

| 코드 | 표현 | 블록(32 가중치)당 | 비고 |
|------|------|-------------------|------|
| 0 | F32 | 128B | RMSNorm 등 1D |
| 1 | INT8 | 4B 스케일 + 32B | 대칭 |
| 2 | Q4 | 2B f16 스케일 + 16B 니블 | **약 4.5bit/weight** |

- `d = max_abs/32개 블록 / 7.0`, `q = clamp(round(x/d) + 8, 0, 15)`, `x̂ = d·(q−8)`
- 니블 배치는 GGML Q4_0 와 동일(`qs[i]` 하위=q[i], 상위=q[i+16])
- 0.5B(≈494M 파라미터) → **281.9MB** (`100MB` GitHub 파일 제한 이하지만, 모델은 커밋하지 않고 `.gitignore` 처리)

### 대화 형식

Qwen2.5-Instruct 와 같은 ChatML: `<|im_start|>system … <|im_end|>\n<|im_start|>user … <|im_end|>\n<|im_start|>assistant\n`.
시스템 프롬프트에는 검색된 `[기억]` 과 `[교정/학습]` 블록이 자동 주입됩니다.

---

## 3. 모델 변환기 (`scripts/convert_qwen_to_rma.py`)

```bash
# 1) HF 에서 자동 다운로드 후 변환
python3 scripts/convert_qwen_to_rma.py --model Qwen/Qwen2.5-0.5B-Instruct --out models/model.rma300

# 2) 이미 받아 둔 디렉터리
python3 scripts/convert_qwen_to_rma.py --model-dir ./Qwen2.5-0.5B-Instruct --out models/model.rma300

# 3) 네트워크 없이 E2E 검증용 초소형 픽스처(+numpy 기준 로짓)
python3 scripts/convert_qwen_to_rma.py --synthetic rust-agent/tests/fixtures/tiny.rma300 \
        --reference rust-agent/tests/fixtures/tiny_ref.json
```

- torch / safetensors 패키지 없이 **safetensors 헤더를 직접 파싱**(bf16→f32)하고, 행 단위 스트리밍 양자화로
  메모리를 적게 씁니다(수백 MB 파일도 처리).
- **512MB 파일 제한 환경 대응**: `model.safetensors.part00`, `.part01`, … 로 나눠 두면 자동으로 이어 읽습니다
  (`PartsReader`). 988MB 원본을 3조각으로 받아 변환한 실적이 있습니다.
- 토크나이저는 `tokenizer.json` 의 BPE vocab/merges + added_tokens 를 바이트로 변환해 넣습니다.

### 검증 (변환기 ↔ 엔진 교차검증)

`scripts/convert_qwen_to_rma.py --synthetic` 이 만드는 초소형 모델(2층, hidden 32, GQA 4/2, 260토큰)로
**numpy 기준 구현**과 러스트 엔진의 로짓을 비교합니다 (`rust-agent/tests/e2e_model.rs`).

- 토큰 일치, 로짓 `max |diff| < 5e-3`, argmax 일치 → 포맷/양자화/RoPE/RMSNorm/GQA/SwiGLU/attention/lm_head
  전체 경로가 서로 다른 구현에서 동일한 값을 냅니다.

---

## 4. 순수 `std` 에서 HTTPS 를 다루는 방법 (네이버 학습)

`std` 에는 TLS 가 없습니다. 이 엔진은 **세 경로**를 모두 제공하고, 받은 HTML 은 동일한 추출 파이프라인을 탑니다.

1. **`http://`** — `std::net::TcpStream` 으로 직접 요청/응답 파싱
   (`Content-Length`, `Transfer-Encoding: chunked` 지원). 테스트: 로컬 소켓 서버로 실제 왕복 검증.
2. **`https://` (PC/서버)** — 플랫폼 TLS 래퍼(CLI)에 위임.
   기본값 `curl -sS -L --max-time N -A <UA> URL`, 없으면 `wget`. 다른 도구를 쓰려면:

   ```bash
   RMA_HTTPS_CMD="mytls fetch" rust-agent/target/release/agent-cli learn ./data "부산 날씨"
   ```

3. **안드로이드** — 자바 `HttpURLConnection` 이 TLS 를 처리하고 HTML 을 `AgentEngine.learnHtml()` 로 넘깁니다.
   (Rust 안에 TLS 를 넣지 않아도 되고, OS 신뢰 저장소·프록시 설정을 그대로 씁니다.)

```bash
# CLI 로 네이버 학습 → 영구 기억 저장
rust-agent/target/release/agent-cli learn ./data "업비트 수수료"
rust-agent/target/release/agent-cli learn-html ./data "업비트 수수료" page.html --url https://…
```

추출 파이프라인은 ① script/style/주석 제거 → ② 태그를 공백/줄바꿈으로 → ③ 엔티티 디코드 →
④ 문장 분리 → ⑤ 질의 관련도(토큰 겹침 + 바이그램 Dice)·문장 길이로 순위 → ⑥ 중복 제거 순입니다.
메뉴/링크 줄(15자 미만)은 본문 문장이 있으면 버립니다.

> 네이버는 자동 요청을 보안 절차 페이지로 막는 경우가 있습니다(특히 데이터센터 IP).
> 이때 엔진은 그 페이지를 학습하지 않고 `네이버가 이 네트워크의 자동 검색을 차단했습니다…` 오류를 돌려줍니다.
> 휴대폰 회선(앱 사용 시)이나 다른 회선에서는 정상 동작하며, 막히면 검색 결과 HTML 을 직접 넘기면 됩니다.
> 실제 검증: 위키백과 문서를 `learn-html` 로 학습해 본문 문장 5개가 기억에 저장되고,
> 같은 주제 질의에서 `[기억]` 블록이 프롬프트에 주입되는 것을 확인했습니다.

---

## 5. 오프라인 영구 기억 · 자기 개선 · 성장

| 파일 | 내용 |
|------|------|
| `knowledge.jsonl` | 한 줄 = 한 기억(`id, ts, kind(naver/device/user/…), query, title, url, summary, facts[], tags[]`) |
| `feedback.jsonl` | 사용자 교정 기록(자기 개선 로그) |
| `profile.json` | 대화에서 배운 에이전트 이름·사용자 호칭·규칙(`agent_name`, `user_callname`, `style_rules[]`, `notes[]`) |
| `adapter.rmalora` | 순수 러스트 LoRA 출력 어댑터(rank-4 `A`·`B`, 스텝 수·최근 loss). 없으면 본체만으로 동작 |
| `growth.json` | 첫 실행 시점의 기준치 + 성장 타임라인 |
| `grow_log.jsonl` | **`[스스로 성장]` 학습 로그** — 언제·무슨 검색어를·어떤 근거로 골랐고·무엇을 기억했고·LoRA 스텝/loss 가 어떻게 변했는지 한 줄씩 |
| `pending.jsonl` | 아직 답하지 못한 질문(다음 학습 1순위) |

- **검색**: BM25(토큰) + 문자 바이그램 Dice 유사도 혼합. 한국어는 형태소 분석기 없이 음절 바이그램으로
  색인해 조사 변화에 강합니다. **네트워크 없이** 동작.
- **프롬프트 주입**: 관련 기억과 교정 lessons 를 시스템 프롬프트에 넣어 답변 근거로 씁니다.
- **자기 개선**: `agent-cli feedback ./data "보고서" "리포트"` → 이후 `[교정/학습]` 블록에 반영.
- **성장 통계** (`growth_json`): `initial_bytes`, `current_bytes`, `total_memories`,
  `naver_learned_count`, `self_corrections`, `device_facts_count`, `growth_history[]`(타임스탬프),
  `adapter_steps`, `adapter_bytes`, `adapter_last_loss`, `adapter_rank`, `adapter_trained_tokens`, `profile_summary`.

```bash
agent-cli chat    ./data --model models/model.rma300   # 대화 REPL
agent-cli ask     ./data "부산 날씨 어때?"
agent-cli memory  ./data list | search "업비트" | forget naver-…-3
agent-cli growth  ./data
agent-cli feedback ./data "보고서" "리포트"
agent-cli device-facts ./data "Pixel 7|Android 14|앱 120개"
agent-cli serve   ./data --model models/model.rma300 --port 8787   # 로컬 JSON API
```

---

## 6. 도구 디스패처 & 주식 판단 서포트 (`tools.rs`, `stock_support.rs`)

모든 기능은 JSON 한 줄로 호출합니다(CLI/HTTP/C ABI/JNI 공용).

```json
{"tool":"chat","message":"안녕"}
{"tool":"learn_naver","query":"부산 날씨"}
{"tool":"learn_html","query":"부산 날씨","url":"https://…","html":"<html>…"}
{"tool":"memory.list","limit":20}
{"tool":"memory.search","q":"업비트","limit":5}
{"tool":"memory.forget","id":"naver-…-3"}
{"tool":"feedback","original":"보고서","correction":"리포트"}
{"tool":"growth"}
{"tool":"device_facts","facts":["Pixel 7","Android 14"]}
{"tool":"stock.judge","symbol":"005930","name":"삼성전자","price":82000,"change_pct":2.5,
 "volume_ratio":1.8,"rsi14":55,"ma5":81000,"ma20":78000,"macd_hist":300}
```

### 주식 판단 (`stock.judge`)

- 입력: 종목/시세 + 선택 지표(RSI14, MA5/20/60, MACD 히스토그램, 거래량비, 외국인 수급, 52주 고저)
- 출력: `BUY / HOLD / SELL`, 점수(-1..1), 신뢰도, **근거 문장**, 기억된 전략·뉴스 결합, 주의사항
- 규칙 기반(설명 가능)이며, 기억에 저장된 사용자의 매매 원칙(예: "거래량 2배일 때만 분할 매수, -5% 손절")을
  `strategy_notes` 로 함께 제시합니다.
- 항상 `disclaimer`("투자 자문이 아닙니다, 최종 책임은 사용자") 를 포함합니다.

```bash
agent-cli stock ./data '{"tool":"stock.judge","symbol":"005930","price":82000,"rsi14":55,"ma20":78000}'
```

---

## 7. Android 앱 (`android/`)

```bash
cd android
# 1) arm64 JNI .so 빌드 (Rust staticlib → cdylib)
ANDROID_NDK_HOME=/path/to/ndk ./build-native.sh
# 2) 테스트 & APK
./gradlew testDebugUnitTest
./gradlew assembleDebug
# 결과: app/build/outputs/apk/debug/app-debug.apk  (약 1.9MB)
```

- 의존성: **AndroidX/Kotlin 없음**(표준 Java + `com.android.application` 만) → APK 슬림, 빌드 빠름.
- `app/src/main/jniLibs/arm64-v8a/librma_agent.so` 는 Rust `cdylib`(JNI 함수 포함)입니다.
  JNI 셰임은 C 가 아니라 **러스트(`src/ffi.rs` 의 `jni` 모듈)** 에 있어 NDK C 컴파일러 없이도 `.so` 를 만들 수 있습니다.
- NDK 에 `clang` 이 없는 부분 설치 환경에서는 `tools/lld-linker.py`(rust-lld 래퍼)로 링크합니다.

### 런처 아이콘 (벡터 XML 만, PNG 없음)

2026-12-05 에 보여 드린 시안(러스트 오렌지 안테나 · 시안 테두리 로봇)의 기하를 그대로 옮겼습니다.

- `res/drawable/ic_launcher_background.xml` — 딥 슬레이트 `#0E131B` 바탕에 은은한 서킷 링 2겹(`#1C2A3E` 36dp, `#162232` 31dp).
- `res/drawable/ic_launcher_foreground.xml` — 108×108 viewport, 중심에서 최대 32.7dp 라 **66dp 안전 영역(반지름 33) 안**에 딱 맞습니다.
  - 머리: 둥근 사각형 46.5×41dp(`#1E293B` + 시안 `#38BDF8` 2.4dp 테두리)·모서리 반지름 11.2dp / 귀 패드 5.6×16.7dp(`#38BDF8`)
  - 바이저: 35.3×18.6dp(`#0B111C` + 시안-민트 `#22D3EE` 70% 테두리 1.1dp), 눈 2개 6.0×8.4dp(`#22D3EE`), 입/상태 바 16.7×2.8dp(`#F97316`)
  - 목 받침 20.5×5.2dp(`#334155`), 안테나 스템(`#94A3B8`) + 노드 지름 8.4dp(`#F97316`, 원형 마스크에 잘리지 않게 **cy 25.5** 로 내림)
- `res/mipmap-anydpi-v26/ic_launcher.xml`·`ic_launcher_round.xml` — `<adaptive-icon>` 으로 배경/전경 레이어 연결
  (`AndroidManifest.xml` 의 `android:icon`·`android:roundIcon`). minSdk 26 이라 밀도별 PNG 는 두지 않습니다.
- 실제 APK 안의 컴파일된 pathData 를 다시 그려 확인했습니다(배경 3 path · 전경 10 path, 색·기하 일치).

### 릴리즈 서명

`app/build.gradle.kts` 의 `signingConfigs.release` 가 `app/myagent300.jks`(store/key 모두 `myagent300`)를 씁니다.
키 파일은 `.gitignore` 의 `android/app/*.jks` 로 제외되어 저장소에는 없습니다 — **키를 잃으면 같은 앱으로 업데이트할 수 없으니 따로 보관**하세요.

```bash
./gradlew assembleRelease
# 결과: app/build/outputs/apk/release/app-release.apk  (v2 서명, 약 1.6MB)
```

> 예전에 `app-debug.apk`(디버그 키)를 설치했다면 서명이 달라 덮어 설치되지 않습니다. 기존 앱을 **삭제한 뒤** 이 APK 를 설치하세요.

### 화면

| 탭 | 기능 |
|----|------|
| **대화** | 로컬 엔진과 대화(모델 없으면 규칙/기억 모드). 입력줄 **🎤 버튼으로 말해서 입력**(기기 음성 인식, 한국어)하고, **답변 말풍선이 먼저 생기고 토큰이 나오는 대로 채워지며**, 상태줄에 `답변 생성 중… (N토큰 · X.X tok/s)` 이 표시됩니다. 완료되면 말풍선 아래에 `N토큰 · X.X tok/s · 모델 크기 · 기억 N건` 메타 줄이 남습니다. "네이버에서 OO 검색해서 기억해 둬" → 자동 학습 후 답변. 최근 20줄은 `chat.log` 에 남습니다. |
| **성장** | 처음 vs 지금(기억 수·용량·증가분), 네이버 학습/폰 정보/교정 건수, 성장 타임라인, **폰 정보 갱신**(기기·OS·화면·언어·설치 앱 목록 스냅샷) |
| **기억** | 저장된 기억 목록(종류/요약/id), 교정 입력(자기 개선) |
| **설정** | **뇌 파일 원클릭 받기**(269MB 5조각→합치기→SHA-256 검증→자동 연결) / `.rma300` 파일 선택(SAF) / URL 다운로드 / 모델 다시 읽기, **🧹 LoRA 어댑터 초기화**(답이 이상할 때 — `adapter.rmalora` 삭제·백업), 스스로 성장 주기·배터리, 외부 앱 연동 스위치와 방법 안내, 엔진 정보 |

### 음성 입력 · tok/s 표시 · 상주 워커 · NEON (v1.0.3)

**1) 음성 입력 (`🎤`)** — `MainActivity.java`, `AndroidManifest.xml`

- 입력줄의 `전송` 옆 **`🎤`** 버튼 → `RecognizerIntent.ACTION_RECOGNIZE_SPEECH`(`LANGUAGE_MODEL_FREE_FORM`, `ko-KR`)로
  기기의 음성 인식 앱을 부릅니다(외부 라이브러리 없음, RECORD_AUDIO 권한 불필요).
- 인식된 문장을 입력칸에 넣고 **커서를 끝으로** 둡니다(기존 글자가 있으면 공백으로 이어 붙임) → 확인 후 `전송`.
- 음성 인식 앱이 없는 기기(`ActivityNotFoundException`)에서는 토스트+상태줄로
  "Google 음성 인식 설치 · 기본 앱 지정" 안내를 보여 줍니다(조용히 실패하지 않음).
- Android 11+ 패키지 가시성 대응: 매니페스트 `<queries>` 에 `android.speech.action.RECOGNIZE_SPEECH`,
  `android.speech.RecognitionService` 를 선언했습니다.

**2) 초당 토큰 속도 (`tok/s`)** — `StreamBuffer.java`

- 생성 중: `답변 생성 중… (14토큰 · 6.2 tok/s)`, 완료 후: `14토큰 · 6.2 tok/s`.
- 속도는 **첫 토큰이 온 뒤부터** 잰다(프롬프트 처리·모델 로드 시간 제외). 토큰이 1개뿐이면 스트리밍 시작부터 잰다.
- 시계(`StreamBuffer.Clock`)를 주입할 수 있어 가짜 시계로 **단위 검증**합니다(`StreamBufferTest` 10개).
- 완료 후 AI 말풍선 아래 작은 회색 메타 줄과 상태줄 앞에 `N토큰 · X.X tok/s · 모델 파일(크기) · 기억 N건` 를 남깁니다.

**3) 상주 워커 스레드 풀** — `rust-agent/src/model.rs`

- 예전에는 `Model::matvec` 마다 `std::thread::scope` 로 스레드를 **만들고 없앴습니다**(토큰 하나에 수십 번 → 생성/해제 비용 누적).
- 이제 프로세스당 한 번만 워커를 띄워 두고 `Condvar` 로 재웁니다. 일감은 행 구간이고 워커가 커서를 나눠 가져가므로
  (work-stealing), 계산되는 행과 순서는 예전과 같아 **결과는 비트 단위로 동일**합니다.
- 워커는 256KB 스택, 최대 6개. 하나도 못 띄우면 조용히 순차 경로로 대체합니다.
- 늦게 깬 워커가 **이전 일감의 포인터로 새 일감 구간을 잡는 경쟁**을 epoch 로 막았고,
  `resident_pool_reuse_stays_bit_identical`(2/3/4/6스레드 × 40회 반복) 테스트로 검증합니다.

**4) aarch64 NEON SIMD** — `rust-agent/src/quant.rs`

- `#[cfg(target_arch = "aarch64")]` 에서 `std::arch::aarch64` 인트린식만으로(외부 크레이트 0개)
  `dot_q4`·`dot_i8`·`dot_f32` 를 128-bit 벡터로 계산합니다.
- Q4: 8바이트씩 니블을 `vand`/`vshr` → `vmovl`(정수 widen) → `vcvtq_f32` 로 정확히 펼친 뒤 `vfmaq_f32` 로 누적.
- I8: `vld1_s8` → `vmovl_s8`/`vmovl_high_s16` → `vcvtq_f32_s32` → `vfmaq_f32`.
- F32: 16개씩 4개 누산기에 FMA, 마지막에 `vaddvq_f32`.
- 값이 달라질 수 있는 곳은 **f32 덧셈 순서뿐**입니다(정수 확장은 정확). 스칼라 기준 구현(`dot_q4_scalar` 등)을 남겨 두고,
  모든 플랫폼에서 도는 레인 순서 에뮬레이션 테스트 + aarch64에서 도는 `neon_matches_scalar_reference` 로 확인합니다.
- `aarch64-linux-android` 릴리스 크로스 빌드(`build-native.sh`)로 컴파일·링크하며, 생성된 코드에
  `fmla`/`ld1`/`ushll`/`scvtf` 등 NEON 명령이 실제로 들어가는 것을 확인했습니다.

### 대화 속 이름·규칙 학습 + LoRA 어댑터 (v1.0.4)

**1) 프로필 자동 학습 (`rust-agent/src/profile.rs`)**

- 대화 한 줄에서 아래 가르침을 찾아 `profile.json` 에 즉시 저장하고, 같은 내용을 기억 DB(`knowledge.jsonl`, kind `profile`/`user`)에도 남깁니다.
  - `"너의 이름은 이제부터 귀요미야"`, `"네 이름은 토리"`, `"이름을 봇으로 변경해"`, `"이제부터 귀요미야"` → `agent_name`
  - `"나를 사장님이라고 불러"` → `user_callname`, `"내 이름은 황길동"` → `user_name`
  - `"이제부터 반말로 해"`, `"다음부턴 짧게 답해"` → `style_rules[]`
  - `"내 취미는 낚시라고 기억해"` → `notes[]`
  - `"방금 틀렸어, 'dog'라고 답해"` → `feedback.jsonl` 교정 기록
- 이름 변경에는 모델 없이도 즉시 확인 응답을 돌려줍니다: `알겠어! 이제부터 내 이름은 귀요미야.`
- 추론할 때 시스템 프롬프트 **맨 앞**에 `당신의 이름은 "<agent_name>"입니다.` 와 `[사용자 규칙]`/`[사용자가 기억해 달라고 한 것]` 이 들어가므로, 이후 `"너 이름이 뭐니"` 질문에도 바뀐 이름으로 답합니다(모델이 없으면 규칙 모드가 프로필에서 바로 답합니다).
- 질문(`"네 이름은 뭐야?"`, `"이름이 뭐야"`)은 이름 변경으로 오인하지 않습니다(단위 테스트 포함).

**2) 순수 러스트 온디바이스 LoRA (`rust-agent/src/adapter.rs`)**

- `.rma300` 본체는 읽기 전용으로 두고, 마지막 은닉 상태 `h`(hidden) → `A`(rank×hidden) → `B`(vocab×rank) 출력을 `lm_head` 로짓에 더합니다: `logits += scale · B(A·h)`.
- `B` 를 0으로 시작하므로 학습 전에는 본체 출력과 **비트 단위로 같고**, 파일에는 달라진 `A`·`B` 만 남습니다(rank 4, 268MB 모델 기준 약 2.4MB).
- `Adapter::learn_pair(prompt, target)`: 실제 모델 forward 로 타깃 토큰 위치의 hidden state 와 베이스 로짓을 모은 뒤(본체 고정), cross-entropy `p − onehot` 그래디언트로 `A`·`B` 를 AdamW(그래디언트 클리핑 포함)로 갱신합니다. 스텝 수는 에폭×타깃 토큰(기본 8×최대 12)입니다.
- 이름·규칙·교정을 가르치면 `profile` 저장과 **같은 호출에서** 어댑터 학습이 돌고 `adapter.rmalora` 에 저장됩니다. `"학습해"`/`"기억해"` 는 직전 대화 쌍을 학습합니다. 응답 끝에 `🔧 가중치 어댑터 96스텝 학습 · loss 8.047 → 3.989 · 저장됨` 처럼 결과가 붙습니다.
- 성장 JSON·성장 탭에 `어댑터 학습 N스텝 · 최근 loss · 파일 크기 · rank · 학습 토큰` 이 표시됩니다.
- 실제 모델의 hidden·vocab 차원이 바뀌면(다른 `.rma300`) 기존 어댑터는 `adapter.rmalora.bak` 으로 남기고 새로 시작합니다.

**3) 네이버 검색어 파싱**

- `"네이버에서 주식 검색해 줘"` 가 `"주식 줘"` 로 잘리지 않도록 `검색해 줘`·`검색해 주세요`·`찾아 주세요` 를 먼저 지우고, 남은 후행 조사/어미(`줘`, `해`, `해요`, `좀` …)를 낱말 단위로 한 번 더 걷어 냅니다. 러스트(`tools::extract_query`)와 앱(`IntentRouter.extractQuery`) 규칙을 같게 유지했습니다.

**4) `tok/s` 메타 줄**

- 완료된 AI 말풍선 아래 메타 줄을 **항상** 남깁니다. 모델 없이 기억 모드로 답했거나 학습·성장 안내일 때도 `모델 없음(기억 모드) · 기억 N건` 이 보입니다.
- 토큰·속도는 실제 모델이 생성한 응답(`used_model:true`)에만 셉니다. 기억 모드의 한 조각 응답을 `1토큰 · 0.0 tok/s` 로 표시하던 오해를 없앴습니다.
- 메타 줄을 `chat.log` 에 함께 저장해, 앱을 다시 열어 대화 기록을 복원해도 말풍선 아래에 그대로 나타납니다.

### 스스로 성장 24시간 · 꼬리물기 · LoRA 온라인 학습 (v1.0.5)

**1) `[스스로 성장]` 24시간 포그라운드 서비스 (`android/.../SelfGrowService.java`)**

- 대화 탭·성장 탭 위의 `[스스로 성장 ON/OFF]` 토글 → 포그라운드 서비스(`dataSync`)가 주기마다:
  1) 러스트 엔진에서 **다음 학습 주제**를 받고 → 2) `NaverClient`(HttpURLConnection)로 네이버 검색 HTML 을 받아
  → 3) 엔진 `self_grow.step` 에 넘겨 **기억 저장 + LoRA 어댑터 온라인 학습**을 한 번에 합니다.
- 알림바에 현재 상태: `🌱 스스로 성장 중 · 기억 12건 · LoRA 96스텝 (loss 0.412) · 방금: 양자컴퓨터`
  (알림의 `끄기` 액션으로 바로 중지).
- 기본 주기 **5분**(설정에서 `3분 / 5분 / 15분 / 30분`), 부분 WakeLock(10분 타임아웃 갱신)으로 화면이 꺼져도 유지.
- 429·차단·네트워크 오류가 나면 **지수 백오프**(5→10→20→40→**최대 60분**)하고, 성공하면 곧바로 기본 주기로 복귀
  (`SelfGrowPolicy` — 순수 자바, 단위 테스트). 설정에 **배터리 최적화 해제** 버튼(예외 요청)도 추가.
- 앱을 다시 열면 마지막 상태(`Prefs.self_grow_status`)와 학습 로그가 그대로 보입니다. 화면은 서비스의 내부 방송
  (`SELF_GROW_STATE`)으로 상태를 새로 고칩니다.

**2) 주제 고르기 — 미해결 질문 → 꼬리물기 → 기본 씨앗 (`tools::next_self_grow_topic`)**

1. **최근에 답하지 못한 질문**(`pending.jsonl`)이 있으면 그것부터. 지식 질문이 기억에 없고 네이버 학습도 실패하면
   자동으로 대기 주제로 남습니다.
2. 없으면 **기억에서 아직 검색하지 않은 연관 낱말**(꼬리물기, `MemoryStore::unseen_keywords`) — 최근 기억 80건의
   본문에서 조사·서술어·숫자·군더더기를 걷어 내고, 여러 번 나온 낱말 → 긴 낱말 → 최근 순으로 고릅니다.
   예: `양자컴퓨터`를 배우면 → `큐비트` → `중첩` …
3. 그래도 없으면 **기본 씨앗 36개**(IT·AI·영어단어·경제·과학·상식)를 아직 안 한 것부터, 다 돌면 순환.

**3) 한 걸음 = 기억 + LoRA 1~2에폭 (`tools::self_grow_step`)**

- `naver_learn::build_entry` 로 HTML 을 정제(빈 글·차단 페이지·중복 제목/주제 제외)해 `knowledge.jsonl` 에 저장하고,
  **같은 호출에서** `adapter.learn_pair(prompt="<주제>이란 무엇인가?", target=요약)` 를 2에폭 돌려
  `adapter.rmalora` 를 갱신·저장합니다(본체 가중치는 그대로). 예: `LoRA 16스텝 · loss 8.352 → 8.169 · 저장`.
- 모든 걸음은 `grow_log.jsonl` 에 `source(pending|chain|seed|manual)`, `status(learned|duplicate|error)`,
  `new_memories`, `adapter_steps_before/after`, `loss_before/after`, `note` 로 남고, 성장 탭 **`실시간 학습 로그`** 에
  시간순으로 보입니다(`grow.log` 도구·JNI `nativeGrowLog`).
- 같은 주제·같은 문서는 `duplicate` 로 기록하고 저장·학습을 건너뜁니다.

**4) 인텐트 — "공부"가 성장 현황으로 새지 않게**

- `"웹에서 검색해서 공부해"` · `"스스로 공부해 봐"` · `"웹에서 검색할 순 없니"` → 새 `Intent::SelfGrow`
  (주제가 없으면 [스스로 성장] 안내 + 다음 주제, 앱은 서비스를 켭니다).
- `"네이버에서 양자컴퓨터 공부해"` 처럼 주제가 있으면 그 주제 학습(`Intent::NaverLearn`).
- `"성장 현황"` · `"얼마나 성장했어"` · `"얼마나 컸어?"` 는 그대로 `Growth`(테스트로 고정, 러스트·자바 같은 규칙).

### LoRA 폭주 수정 · 검색 명령 인식 (v1.0.6)

**원인 — `[포토] A2 A2 A2…` 폭주**

1. **학습률이 너무 셌습니다.** `LearnConfig::default()` 의 `lr = 0.01` 은 15만 어휘의 `B`(vocab×rank) 행을
   16스텝 만에 키워, `A2`·`[포토]` 같은 토큰의 로짓이 본체 1.5B 를 덮어썼습니다(`"??"` 에도 `A2` 만).
2. **뉴스 말머리를 그대로 학습했습니다.** `naver_learn` 이 `[포토]`, `[속보]`, `[단독]` 같은 제목 말머리를
   기억·LoRA 학습 타깃에 넣었습니다.

**수정**

- `LearnConfig::default()` — `lr 0.01 → 0.0003`, `grad_clip 5.0 → 1.0`. `self_grow_step` 의
  `train_web_text` 는 **epoch 1 · 타깃 6토큰 · lr 0.0002** 로 더 보수적으로(5분마다 돌아도 본체 보존).
- `Adapter::apply()` — 토큰마다 더하는 `scale·B(A·h)` 를 **`±1.2`(`MAX_DELTA`)로 클램프**.
  어댑터 가중치가 어떻게 폭주해도 본체 한국어 출력을 압도하지 못하는 마지막 방어선입니다.
- `Adapter::load()` — `scale ≥ 1.0` 이고 `max|B| > 0.25` 인 어댑터를 **폭주로 판정해 자동 초기화**
  (`B=0`, 원본은 `adapter.rmalora.bak`). v1.0.5 폰에 이미 남아 있는 어댑터도 읽는 즉시 무력화됩니다.
- **`adapter.reset` 도구 + JNI `nativeResetAdapter` + 설정 화면 `[🧹 LoRA 어댑터 초기화]`** — 확인 대화상자 뒤
  `adapter.rmalora` → `adapter.rmalora.bak` 으로 옮기고 `B=0` 새 어댑터로 바꿉니다(기억·대화·프로필은 그대로).
- `naver_learn::strip_news_prefixes()` — `[포토]·[사진]·[단독]·[속보]·[영상]·[종합]…` 괄호 말머리를
  **제목·사실·요약에서 제거**(저장과 LoRA 학습 타깃 모두). `"[포토] 부산 불꽃축제"` → `"부산 불꽃축제"`.
- 성장 JSON 에 `adapter_max_b` · `adapter_needs_reset` 를 추가해 폭주 여부를 숫자로 볼 수 있습니다.

**검색 명령 인식**

- `"네이버에서"` 없이 **`"OO에 대해서 검색하고 기억해줘"`** · `"OO 검색해서 기억해"` · `"OO 찾아서 기억해"` 도
  `NaverLearn` 으로 라우팅합니다(러스트 `detect_intent` · 자바 `IntentRouter` 같은 규칙).
- 조사 `에 대해서 · 대해 · 이란` 을 떼어 **핵심 검색어만** 남깁니다 — `"인지에 대해서 검색하고 기억해줘"` → `"인지"`.
- 기억 **안에서** 찾는 요청(`"기억에서 찾아줘"`)과 일반 질문은 그대로 대화로 남습니다.

**실측 (0.5B Q4, 2코어 컨테이너)**

| 확인 | 결과 |
|------|------|
| 학습 전 `안녕` | `안녕하세요! 어떻게 도와드릴까요?` |
| `[포토] A2 …` 뉴스 HTML 로 `self_grow.step` 3회(18스텝) | 3건 learned, 제목에서 `[포토]` 제거, 학습 후 `??` → `죄송합니다, 제가 잘못 이해했습니다…` (**A2 0회**) |
| 18스텝 어댑터 | `max|B| 0.0036` · 적용 로짓 변화 `max|delta| 0.023` (한계 1.2) |
| 40걸음 = **240스텝** | `max|B| 0.034` (`adapter_needs_reset=false`) · `안녕` → `안녕하세요! 어떻게 도와드릴까요?` · `오늘 기분 어때?` → `오늘은 좋은 하루 보내세요!` |
| 같은 240스텝을 **v1.0.5 설정**(lr 0.01)으로 | `max|B| 2.40` (70배) — 출력이 `마이 에이전트 300` 으로 무너짐 |
| 폭주 어댑터(`B=3.0`) 로드 | `max|B| 0.000`, `steps 0` — 자동 초기화 확인 |

### 샘플러 튜닝 · 새 대화 · 지식 질문 라우팅 · 1.5B 뇌 (v1.0.4)

- **샘플러 기본값**: `max_new 200` · `temperature 0.28` · `top_k 20` · `top_p 0.85` ·
  `repetition_penalty 1.22`. 작은 모델이 두세 줄에서 끊기거나 같은 문장을 되풀이하는 문제를 줄입니다.
  반복 패널티는 **최근 생성 48토큰**(`sampler::REP_PENALTY_WINDOW`)에만, 같은 토큰은 한 번만 적용합니다
  (`apply_repetition_penalty` — 이전에는 프롬프트까지 훑어 시스템 문장 단어를 억제했습니다).
- **새 대화**: 대화 화면 상단 `[새 대화]` → JNI `nativeResetHistory` → `Agent::reset_history()`.
  러스트 대화 이력과 화면 말풍선을 비우고, 이전 기록은 `chat.log.old` 로 옮겨 둡니다. 영구 기억·프로필은 그대로.
- **지식 질문 자동 검색**: "OO 뜻이 뭐야" · "OO가 뭐야" · "OO 누구야" · "OO 알려줘" 류는
  `Intent::Knowledge` 로 잡아, 로컬 기억에 답이 있으면 그대로 쓰고 없으면 네이버 학습 경로로 보냅니다
  (러스트 `tools::knowledge_query` ↔ 앱 `IntentRouter.knowledgeQuery` 같은 규칙 + 단위 테스트).
  "너 누구야"·"이게 뭐야"·기억/주식 같은 명령은 대화로 남습니다.
- **1.5B 뇌**: `brain.rs` 기본 뇌가 `v1.0.4` 의 `Qwen2.5-1.5B-Instruct`(14조각, 872,627,916바이트)로 바뀌었고
  (`MAX_BRAIN_BYTES` 2GB), 설정에서 `1.5B (고성능)` / `0.5B (경량)` 을 골라 받을 수 있습니다(`brain::plan_for("1.5b"/"0.5b")`).
- **조각 직접 추론**: `Model::load_parts()` 가 조각 파일들을 mmap 으로 **가상 주소에서 연속**으로 붙여
  한 파일처럼 읽습니다. 파일 크기 상한이 있거나 RAM 이 모델보다 작은 환경에서도 추론·검증이 됩니다
  (`agent-cli gen-parts`).

### 실시간 스트리밍 · 멀티코어 추론 (v1.0.2)
"생각 중…"에서 멈춘 것처럼 보이던 문제를 두 갈래로 고쳤습니다.

**1) 멀티코어** — `rust-agent/src/model.rs`

- `Model::matvec` 가 `std::thread::scope` 로 **행 구간을 나눠** 여러 코어에서 내적합니다(v1.0.3에서 상주 워커 풀로 교체 — 위 항목).
  스레드 수는 `available_parallelism()` 을 최대 `MAX_THREADS=6` 까지, 행×열이 20만 미만이거나
  행이 32개 미만이면 **1스레드로 자동 폴백**(스레드 생성 비용이 이득보다 큰 구간).
- 결과는 스레드 수와 **비트 단위로 동일**합니다(행마다 독립 계산). `tests/streaming_parallel.rs` 가 1/2/3/4/6스레드를 비교합니다.
- `quant::dot_q4`·`dot_i8` 내부 루프에서 원소마다 있던 분기·나머지 연산을 없애고 4개 누산기로 고정 길이 반복합니다.
- `Session::forward_into` 로 로짓·RMSNorm 버퍼를 **토큰마다 다시 만들지 않고 재사용**하고, 생성 루프에서도 로짓 복사본을 없앴습니다.
- `GenParams::max_new` 기본값 128 → **72**, 시스템 프롬프트도 짧게 다듬어 prefill 을 줄였습니다.

**2) 실시간 스트리밍** — `tools.rs` / `ffi.rs` / `android/`

- `tools::generate_streaming(model, prompt, params, max_seq, on_delta)` 가 토큰이 나올 때마다 텍스트 조각을 콜백으로 넘깁니다.
  기존 `generate()` 는 이 함수로 위임하므로 결과·시드는 그대로입니다.
- `tokenizer::Utf8Stream` 이 **미완성 UTF-8 바이트를 붙잡아** 두었다가 완성될 때만 내보냅니다(한글 음절이 토큰 경계에서 쪼개져도 깨지지 않음).
- JNI `nativeChatStream(handle, message, callback)` → 자바 `callback.onToken(String)` 을 호출합니다.
  `AgentEngine.chatStream(msg, TokenListener)` 로 쓰고, **기존 `chat()` 비스트리밍 API 는 그대로** 남겨 두었습니다.
- `MainActivity`: AI 말풍선을 먼저 만들고 조각마다 `ui.post` 로 이어 붙이며, 완료 시 엔진의 최종 답으로 한 번 맞춥니다.
  상태줄은 `답변 생성 중… (N토큰)` → 완료 후 모델·기억 요약으로 돌아갑니다.
- C ABI `rma_chat_stream(agent, msg, callback, user)` 도 같은 기능을 제공합니다.

### 모델 파일 넣기 (APK 에 모델을 넣지 않습니다)

1. **원클릭(권장)**: 설정 → `🧠 Qwen2.5-1.5B 뇌(832MB) 바로 받기`, 또는 `1.5B (고성능)` / `0.5B (경량)` 선택
   - `v1.0.4` 릴리스의 `.part01`~`.part14`(1.5B) 를 순서대로 받아 하나로 합치고,
     SHA-256(`e61f90fb…216b2121`)·크기(`872,627,916`바이트)·`RMA300` 헤더를 확인한 뒤 자동으로 연결합니다.
   - `0.5B (경량)` 은 `v1.0.0` 릴리스의 5조각(281,927,107바이트, `53a670d3…64bac11`)을 받습니다.
   - 이미 받아 둔 뇌가 있으면 다시 받지 않고 **바로 전환**합니다(`activateExistingBrain`).
   - 진행률은 `2/14 조각 받는 중 · 88.0MB / 832.0MB (10%)` 처럼 표시되고, 실패·취소 시 받은 조각은 남겨
     다시 누르면 이어받습니다(HTTP Range). 합치기까지 끝나면 조각 파일은 정리됩니다.
2. **기기 저장소에서 선택**: 설정 → `📂 기기에서 .rma300 선택` → 앱 `files/models/` 로 복사 후 로드
3. **URL 다운로드**: 설정 → URL 입력 → `⬇ URL에서 내려받기` — 단일 `.rma300`, `.part01` 하나(404 까지 자동 확인),
   여러 줄·쉼표로 나열한 조각 목록 모두 지원 (최대 2GB)
4. **모델이 없어도** 됩니다: 기억·규칙 기반 대화, 네이버 학습, 성장 대시보드 모두 동작합니다.

다운로드 로직은 둘로 나뉩니다 — **계획·병합·SHA-256·헤더 검증·모델 연결은 순수 러스트**(`rust-agent/src/brain.rs`,
JNI `nativeBrainPlan`/`nativeBrainFinish`/`nativeBrainVerify`), **바이트 전송만 안드로이드**(`BrainFetcher.java`:
302 리다이렉트 추적, Range 이어받기, 404 로 조각 끝 판정, 진행률).

### 외부 앱 연동 (Auto-trading / Stock / Upbit-auto-trading- 등)

`BridgeActivity` 가 공개 진입점입니다. 받는 앱은 권한을 선언해야 합니다.

```xml
<uses-permission android:name="com.hsh.myagent300.permission.BRIDGE"/>
```

```java
// 1) 질문하기
Intent i = new Intent("com.hsh.myagent300.ACTION_ASK");
i.setClassName("com.hsh.myagent300", "com.hsh.myagent300.BridgeActivity");
i.putExtra("query", "삼성전자 지금 판단 어때?");
startActivityForResult(i, 100);
// onActivityResult → data.getStringExtra("result")  (JSON: {"ok":true,"reply":"…"})

// 2) 주식 판단 (3지선다 + 근거)
Intent s = new Intent("com.hsh.myagent300.ACTION_STOCK");
s.setClassName("com.hsh.myagent300", "com.hsh.myagent300.BridgeActivity");
s.putExtra("ctx", "{\"symbol\":\"005930\",\"price\":82000,\"rsi14\":55,\"ma20\":78000}");
startActivityForResult(s, 101);
// result: {"decision":"BUY","confidence":0.74,"reasons":[…],"disclaimer":"…"}

// 3) 학습 / 4) 성장 조회
new Intent("com.hsh.myagent300.ACTION_LEARN").putExtra("query","업비트 수수료")
new Intent("com.hsh.myagent300.ACTION_GROWTH")
```

**보안 경계**

- 매니페스트에서 브리지 액티비티에 `permission.BRIDGE`(normal) 를 걸어 권한 선언 앱만 호출 가능
- 설정의 "다른 앱의 요청 허용" 스위치가 꺼져 있으면 전부 거부
- `ACTION_ASK` / `ACTION_LEARN` 은 **호출 앱 이름을 보여 주는 확인 대화상자**를 거친 뒤에만 실행
- 조회성(`ACTION_GROWTH`/`ACTION_STOCK`)은 개인정보를 새로 만들지 않아 즉시 응답
- 계좌번호·보유 수량 같은 민감 정보는 브리지로 보내지 않도록 문서화

---

## 8. C ABI

```c
#include "rma_agent.h"
RmaAgent *a = rma_agent_open("/data/agent");
char *r = rma_chat(a, "안녕");            /* UTF-8 JSON */
printf("%s\n", r); rma_string_free(r);
rma_load_model(a, "/data/model.rma300");
char *g = rma_stock_judge(a, "{\"symbol\":\"005930\",\"price\":82000}");
rma_agent_free(a);
```

스트리밍(C ABI):

```c
static void on_tok(const char *chunk, void *user) { fputs(chunk, stdout); fflush(stdout); }
char *r = rma_chat_stream(a, "오늘 기분 어때?", on_tok, NULL);  /* UTF-8 조각마다 on_tok */
rma_string_free(r);
```

`cdylib`(안드로이드/리눅스) + `staticlib`(정적 링크) 모두 생성됩니다. 모든 진입점은 `catch_unwind` 로
패닉이 FFI 경계를 넘지 않게 감쌌습니다(단, `panic=abort` 로 링크한 안드로이드 빌드에서는 프로세스 보호만).

---

## 9. 검증 현황

| 항목 | 결과 |
|------|------|
| `cargo test` | **120개 통과** (109 lib + 5 e2e + 6 스트리밍/병렬) — 포맷/양자화/토크나이저/BM25/HTTP/서버소켓/성장/주식/C ABI/로짓 교차검증 + 멀티코어·상주 풀 matvec 동일성 + 새 샘플러 기본값·반복 패널티 창 + 지식 질문 라우팅·대화 초기화 + 뇌 프리셋(1.5B/0.5B) + 조각(mmap) 로드 로짓 동일성 + 프로필 이름/규칙 학습·LoRA 어댑터 + **스스로 성장: 인텐트 분기·주제 선정(pending→chain→seed)·LoRA 스텝 증가/중복 미증가·빈 글 거부** |
| `./gradlew testDebugUnitTest` | **62개 통과** (의도 라우팅·검색어 파싱·지식 질문 라우팅·**스스로 성장 문구 라우팅**, 성장 포맷·어댑터 표시·**실시간 학습 로그**, **주기·백오프·알림 문구**, JSON, 네이버 URL/문자셋, 엔진 폴백, 뇌 전송, 스트림 버퍼 tok/s) |
| `./gradlew assembleDebug` | 성공 (versionCode 6 / 1.0.5) — 1.0.6 은 release 로 검증 |
| `./gradlew assembleRelease` | 성공, `app-release.apk` **1,855,013바이트**(versionCode **7** / **1.0.6**), `apksigner verify --verbose` **v2 서명 통과**, `lib/arm64-v8a/librma_agent.so`(**1,143,152바이트**, `nativeResetAdapter` 심볼 포함) 포함 |
| JNI 경계 (호스트 JVM, 1.0.6) | `nativeVersion=1.0.6` · `loadModel=0` · `chat("인지에 대해서 검색하고 기억해줘")→intent=learn_naver_failed(검색어 "인지" 로 라우팅됨) · **`nativeResetAdapter`→{"ok":true,"removed":false}** · `growth` 에 `adapter_max_b`/`adapter_needs_reset` (`docs/jni-smoke/`) |
| JNI 경계 (호스트 JVM, 1.0.5) | `nativeVersion=1.0.5` · `open/loadModel` · `nativeSelfGrowTopic` · `nativeSelfGrowStep`(**LoRA 16스텝**, loss 8.352→8.169, `adapter.rmalora` 4,736B 저장) · `nativeGrowLog` · `nativeGrowth` · `chat("웹에서 검색해서 공부해")→intent=self_grow` 확인 |
| 실제 모델 변환 (1.5B) | Qwen2.5-1.5B-Instruct 3,087MB bf16 → **872,627,916바이트** `.rma300` 14조각 (24.6초, 합계 SHA-256 `e61f90fb…216b2121`) |
| 실제 모델 변환 (0.5B) | Qwen2.5-0.5B-Instruct 988MB bf16 → **281,927,107바이트** `.rma300` 5조각 |
| 실제 모델 추론 (1.5B, 2코어) | 조각 14개를 합치지 않고(mmap 가상 연속) 바로 추론 — ChatML `안녕` → `안녕하세요! 어떻게 도와드릴까요?` (16토큰 28초), `미라클이라는 단어의 뜻을 아냐?` → 48토큰 47.7초에 한국어 문장 생성 |
| 실제 모델 추론 (0.5B) | 영어/한국어 ChatML 생성 정상 — 575 → **112 ms/토큰** (2코어, v1.0.2) |
| JNI 경계 (호스트 JVM) | open/chat/learnHtml/**resetHistory**/growth/memory/stock/feedback/deviceFacts 정상 + **nativeChatStream 조각 콜백** |

### 알려진 제약

- 토크나이저 전처리 분할은 GPT-2/Qwen 정규식을 **근사**한 것입니다(정규식 크레이트 없이 문자 분류). 일반 텍스트는
  동일하게 동작하지만, 특수 공백/기호 조합에서 토큰 경계가 달라질 수 있습니다.
- 추론 커널은 aarch64에서 **NEON SIMD**(`quant::dot_q4`·`dot_i8`·`dot_f32`, v1.0.3)를 씁니다. 그 밖의 아키텍처는 스칼라이고,
  멀티스레드·상주 워커 `matvec` 과 함께 스레드 수가 여전히 가장 큰 손잡이입니다. NEON 결과는 스칼라와
  f32 덧셈 순서만 달라 반올림 오차 수준입니다(실기기 실행 검증은 아직 없음).
- 안드로이드 빌드는 NDK `libunwind` 가 없는 부분 설치 환경을 위해 `panic=abort` 로 링크합니다.
- `.rma300`(1.5B 872MB / 0.5B 282MB)과 조각은 저장소에 커밋하지 않습니다(`.gitignore`). 변환 스크립트로 만들거나
  릴리스(`v1.0.4` 14조각 / `v1.0.0` 5조각)에서 받으세요.
- 8GB RAM 이하 기기에서 1.5B 는 토큰당 1초 안팎(2코어 기준)이고, 첫 응답 전 모델 로드에 수 초 걸립니다.
  빠른 응답이 필요하면 설정에서 `0.5B (경량)` 을 고르세요.
- **`[스스로 성장]` 은 제조사 배터리 최적화에 걸릴 수 있습니다.** 설정의 `배터리 최적화 해제` 를 눌러 예외로 두고,
  삼성·샤오미 같은 기기에서는 `앱 › 배터리 › 절전 안 함` 도 함께 지정하세요. 알림 권한(Android 13+)이 없으면
  학습은 계속되지만 상태가 알림바에 보이지 않습니다. 재부팅 후에는 앱을 한 번 열어 토글 상태를 확인해야 합니다.
- 꼬리물기 주제 추출은 형태소 분석기 없이 **휴리스틱**(조사·서술어·숫자 제거 + 빈도·길이)입니다. 문서가 적을 때는
  어색한 후보가 날 수 있으므로, 같은 주제가 반복되면 `duplicate` 로 남기고 다음 후보로 넘어갑니다.
- LoRA 온라인 학습은 1걸음에 2에폭(최대 8토큰×2)으로 가볍게 돌립니다. 큰 모델(1.5B)에서는 걸음당 수 초가 걸리고,
  모델이 없으면 기억만 쌓고 `모델 없음(기억만 저장)` 으로 기록합니다.
- 모델 라이선스는 원 모델(Qwen2.5-0.5B-Instruct, Apache-2.0)을 따릅니다.
