# 1.5B 뇌 모델 파일 복원 방법 (v1.0.4, 14조각)

업로드 환경의 파일 크기 한도 때문에 `qwen2.5-1.5b-instruct-q4.rma300`(872,627,916 바이트, 약 832MiB)을
64MiB 단위 14조각으로 나누어 올렸습니다. 아래 순서대로 내려받아 이어 붙이면 원본과 같은 한 개의 파일이 됩니다.

- 합친 결과 파일: `qwen2.5-1.5b-instruct-q4.rma300`
- 크기: **872,627,916 바이트**
- SHA-256: `e61f90fbab6ee8d7aa9e07c99446bb53ad9e8d018f3ccc924e7ffe9f216b2121`
- 형식: `.rma300` (Qwen2.5-1.5B-Instruct INT4, 매직 `RMA300\0\1`, 28층 · hidden 1536 · 12/2 heads · vocab 151936)

## 조각 목록

| 조각 | 크기(바이트) | SHA-256 |
|---|---:|---|
| `qwen2.5-1.5b-instruct-q4.rma300.part01` | 67,108,864 | `586dfc296a93ca8847bd2691789a6553f7deaa37e4d423034e211b4181981617` |
| `qwen2.5-1.5b-instruct-q4.rma300.part02` | 67,108,864 | `90411eb2e3a7d91faeab98380fcf696db4e99b8887fbe4a53d7cb36cba564073` |
| `qwen2.5-1.5b-instruct-q4.rma300.part03` | 67,108,864 | `6d4fa58dcc7c505b9894cef17aefba73e85a333ffa09de9c4ba0aa98805064b8` |
| `qwen2.5-1.5b-instruct-q4.rma300.part04` | 67,108,864 | `59d07ca4e6e65a63830edd88a3c2f5feb1267265e0a465a0c009a29689102c3e` |
| `qwen2.5-1.5b-instruct-q4.rma300.part05` | 67,108,864 | `e5faed76464d0e4abb5d9a570a1be0c67dc1dde29d83fba9ea43a67eccc320e9` |
| `qwen2.5-1.5b-instruct-q4.rma300.part06` | 67,108,864 | `66cc1748555bf443ae068b860f9969d37274b2b94c5d85fc3744831824ba70b6` |
| `qwen2.5-1.5b-instruct-q4.rma300.part07` | 67,108,864 | `0b290615103a0ca099a535b53cddf448b75ab14e408276467905b6ba8b479409` |
| `qwen2.5-1.5b-instruct-q4.rma300.part08` | 67,108,864 | `b52aa430824b4aec2b79f4b43176d815d13e75343dc3cfaeb8ce170eb26ebd58` |
| `qwen2.5-1.5b-instruct-q4.rma300.part09` | 67,108,864 | `98195a6c0aac57a05f583de4da33ea77db06dc851fa696f61ac2a6eaa4b9baf8` |
| `qwen2.5-1.5b-instruct-q4.rma300.part10` | 67,108,864 | `5359a8f1218f6e6ef8004c98b493c94e562011c47a57f95c480c60234014b806` |
| `qwen2.5-1.5b-instruct-q4.rma300.part11` | 67,108,864 | `6f2a66974d16be3ac9cddfcbc03f12f089f46ff99e61f060d4f757caed6072dc` |
| `qwen2.5-1.5b-instruct-q4.rma300.part12` | 67,108,864 | `5d10c39fba00c5cd42c008d0ddf83fb6782d11b7b73ee2cc0a7761401560f993` |
| `qwen2.5-1.5b-instruct-q4.rma300.part13` | 67,108,864 | `0bf0153f9d52fcda9ae1c32576a42b15c6292764d14a7dfb1e0deec96b6ebc80` |
| `qwen2.5-1.5b-instruct-q4.rma300.part14` | 212,684 | `97b93f66c4ed2e83e2ef61b70c222b8aa2b78c43c53f2d17a976a3e68f509549` |

합계 872,627,916 바이트. 순서대로 이어 붙여야 하며, 순서가 바뀌면 해시가 맞지 않습니다.

## 내려받기

```bash
gh release download v1.0.4 -R HSH88888/My-agent-300 -p 'qwen2.5-1.5b-instruct-q4.rma300.part*'
```
또는 브라우저에서 릴리스 페이지의 조각 14개를 각각 내려받습니다.

## 이어 붙이기

**Linux / macOS**
```bash
cat qwen2.5-1.5b-instruct-q4.rma300.part{01..14} > qwen2.5-1.5b-instruct-q4.rma300
shasum -a 256 qwen2.5-1.5b-instruct-q4.rma300   # 위 SHA-256 과 같아야 함
```

**Windows (명령 프롬프트)**
```bat
copy /b qwen2.5-1.5b-instruct-q4.rma300.part01+..._part14 qwen2.5-1.5b-instruct-q4.rma300
```
(`copy /b` 는 조각 14개를 `+` 로 모두 이어 적으면 됩니다.)

## 앱에서는 그냥 버튼

안드로이드 앱은 이 조각들을 **앱 안에서** 순서대로 받아(이어받기 지원) 하나로 합치고,
SHA-256·크기·`RMA300` 헤더를 확인한 뒤 자동으로 연결합니다. 설정 → `1.5B (고성능)` 버튼.

## 확인 (합치지 않고 바로 추론)

파일 크기 한도가 있는 환경에서는 조각을 그대로 엔진에 넘겨 추론할 수 있습니다.

```bash
cd rust-agent
./target/release/agent-cli gen-parts "<|im_start|>user\n안녕<|im_end|>\n<|im_start|>assistant\n" \
    ../models/qwen2.5-1.5b-instruct-q4.rma300.part* --max 16
```

## 라이선스

원 모델(Qwen2.5-1.5B-Instruct)의 라이선스(Apache-2.0)를 따릅니다.
