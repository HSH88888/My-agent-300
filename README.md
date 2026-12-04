# 🦀 My-agent-300

**외부 GGUF 런타임(llama.cpp 등)도, 외부 크레이트도 없이** 순수 러스트(`std` only, 의존성 0개)로
0.5B급 오픈 모델을 돌리는 온디바이스 에이전트입니다.

- `rust-agent/` — `.rma300` 포맷 로더 + Decoder-only 트랜스포머(RoPE / RMSNorm / GQA / KV-Cache /
  SwiGLU / INT4·INT8·FP32) + 바이트레벨 BPE + 샘플러 + 영구 기억/자기개선 + 네이버 학습 +
  도구 디스패처 + 주식 판단 서포트 + C ABI/JNI
- `scripts/convert_qwen_to_rma.py` — `Qwen/Qwen2.5-0.5B-Instruct` → `.rma300`(INT4, **282MB**)
- `android/` — arm64-v8a JNI `.so` 를 붙인 최소 안드로이드 앱(대화 / 성장 대시보드 / 기억 / 설정,
  외부 앱 연동 브리지). APK **1.8MB** (모델 파일은 APK 에 넣지 않음)

```
사용자 ──▶ Android 앱 ──(JNI)──▶ 순수 러스트 엔진 ──▶ .rma300 (Q4, 282MB)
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
cargo test                 # 54개 테스트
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
| `The capital of France is` (greedy) | `Paris. It was founded by the French army in` | 10토큰 / 10초 |
| ChatML 한국어 자기소개 요청 | `안녕하십니까! 당신은 어떤 정보나 경험을 갖추고 있을까요? …` | 40토큰 / 40초 |

> 약 **1초/토큰**(SIMD·멀티스레드 없는 순수 `std` 구현, 2코어). 폰(arm64)에서는 코어 성능에 따라 달라집니다.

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
| `knowledge.jsonl` | 한 줄 = 한 기억(`id, ts, kind(naver/device/…), query, title, url, summary, facts[], tags[]`) |
| `feedback.jsonl` | 사용자 교정 기록(자기 개선 로그) |
| `growth.json` | 첫 실행 시점의 기준치 + 성장 타임라인 |

- **검색**: BM25(토큰) + 문자 바이그램 Dice 유사도 혼합. 한국어는 형태소 분석기 없이 음절 바이그램으로
  색인해 조사 변화에 강합니다. **네트워크 없이** 동작.
- **프롬프트 주입**: 관련 기억과 교정 lessons 를 시스템 프롬프트에 넣어 답변 근거로 씁니다.
- **자기 개선**: `agent-cli feedback ./data "보고서" "리포트"` → 이후 `[교정/학습]` 블록에 반영.
- **성장 통계** (`growth_json`): `initial_bytes`, `current_bytes`, `total_memories`,
  `naver_learned_count`, `self_corrections`, `device_facts_count`, `growth_history[]`(타임스탬프).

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
# 결과: app/build/outputs/apk/debug/app-debug.apk  (약 1.8MB)
```

- 의존성: **AndroidX/Kotlin 없음**(표준 Java + `com.android.application` 만) → APK 슬림, 빌드 빠름.
- `app/src/main/jniLibs/arm64-v8a/librma_agent.so` 는 Rust `cdylib`(JNI 함수 포함)입니다.
  JNI 셰임은 C 가 아니라 **러스트(`src/ffi.rs` 의 `jni` 모듈)** 에 있어 NDK C 컴파일러 없이도 `.so` 를 만들 수 있습니다.
- NDK 에 `clang` 이 없는 부분 설치 환경에서는 `tools/lld-linker.py`(rust-lld 래퍼)로 링크합니다.

### 화면

| 탭 | 기능 |
|----|------|
| **대화** | 로컬 엔진과 대화(모델 없으면 규칙/기억 모드). "네이버에서 OO 검색해서 기억해 둬" → 자동 학습 후 답변. 최근 20줄은 `chat.log` 에 남습니다. |
| **성장** | 처음 vs 지금(기억 수·용량·증가분), 네이버 학습/폰 정보/교정 건수, 성장 타임라인, **폰 정보 갱신**(기기·OS·화면·언어·설치 앱 목록 스냅샷) |
| **기억** | 저장된 기억 목록(종류/요약/id), 교정 입력(자기 개선) |
| **설정** | **뇌 파일 원클릭 받기**(269MB 5조각→합치기→SHA-256 검증→자동 연결) / `.rma300` 파일 선택(SAF) / URL 다운로드 / 모델 다시 읽기, 외부 앱 연동 스위치와 방법 안내, 엔진 정보 |

### 모델 파일 넣기 (APK 에 300MB 를 넣지 않습니다)

1. **원클릭(권장)**: 설정 → `🧠 Qwen2.5-0.5B 뇌 파일(269MB) 바로 받기`
   - `v1.0.0` 릴리스의 `.part01`~`.part05` 를 순서대로 받아 하나로 합치고,
     SHA-256(`53a670d3…64bac11`)·크기(`281,927,107`바이트)·`RMA300` 헤더를 확인한 뒤 자동으로 연결합니다.
   - 진행률은 `2/5 조각 받는 중 · 88.0MB / 269.0MB (33%)` 처럼 표시되고, 실패·취소 시 받은 조각은 남겨
     다시 누르면 이어받습니다(HTTP Range). 합치기까지 끝나면 조각 파일은 정리됩니다.
2. **기기 저장소에서 선택**: 설정 → `📂 기기에서 .rma300 선택` → 앱 `files/models/` 로 복사 후 로드
3. **URL 다운로드**: 설정 → URL 입력 → `⬇ URL에서 내려받기` — 단일 `.rma300`, `.part01` 하나(404 까지 자동 확인),
   여러 줄·쉼표로 나열한 조각 목록 모두 지원 (최대 500MB)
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

`cdylib`(안드로이드/리눅스) + `staticlib`(정적 링크) 모두 생성됩니다. 모든 진입점은 `catch_unwind` 로
패닉이 FFI 경계를 넘지 않게 감쌌습니다(단, `panic=abort` 로 링크한 안드로이드 빌드에서는 프로세스 보호만).

---

## 9. 검증 현황

| 항목 | 결과 |
|------|------|
| `cargo test` | **54개 통과** (포맷/양자화/토크나이저/BM25/HTTP/서버소켓/성장/주식/C ABI/변환기↔엔진 로짓 교차검증) |
| `./gradlew testDebugUnitTest` | **25개 통과** (의도 라우팅, 성장 포맷, JSON, 네이버 URL/문자셋, 엔진 폴백) |
| `./gradlew assembleDebug` | 성공, `app-debug.apk` **1.8MB**, `lib/arm64-v8a/librma_agent.so` 포함 |
| 실제 모델 변환 | Qwen2.5-0.5B-Instruct 988MB bf16 → **281.9MB** `.rma300` (67초) |
| 실제 모델 추론 (PC) | 영어/한국어 ChatML 생성 정상 (1초/토큰) |
| JNI 경계 (호스트 JVM) | `System.loadLibrary` → open/chat/learnHtml/growth/memory/stock/feedback/deviceFacts 전부 정상, 실제 모델 로드 후 대화까지 확인 |
| 실기기 | **미검증** — 이 환경에 adb/에뮬레이터가 없어 APK 설치·실행은 확인하지 못했습니다. arm64 `.so` ELF(machine 183)와 JNI 심볼 존재는 확인. |

### 알려진 제약

- 토크나이저 전처리 분할은 GPT-2/Qwen 정규식을 **근사**한 것입니다(정규식 크레이트 없이 문자 분류). 일반 텍스트는
  동일하게 동작하지만, 특수 공백/기호 조합에서 토큰 경계가 달라질 수 있습니다.
- 추론은 SIMD·멀티스레드 없는 스칼라 구현입니다(`std` only). 속도가 필요하면 `quant::dot_q4` 가 확장 지점입니다.
- 안드로이드 빌드는 NDK `libunwind` 가 없는 부분 설치 환경을 위해 `panic=abort` 로 링크합니다.
- `.rma300`(282MB)은 저장소에 커밋하지 않습니다(`.gitignore`). 변환 스크립트로 직접 만드세요.
- 모델 라이선스는 원 모델(Qwen2.5-0.5B-Instruct, Apache-2.0)을 따릅니다.
