# models/

`.rma300` 모델 파일은 용량(0.5B 약 282MB / 1.5B 약 872MB) 때문에 저장소에 커밋하지 않습니다(`.gitignore`).

- **1.5B (기본 뇌, v1.0.4)**: `qwen2.5-1.5b-instruct-q4.rma300` — 14조각, 872,627,916 바이트
- **0.5B (경량, v1.0.0)**: `qwen2.5-0.5b-instruct-q4.rma300` — 5조각, 281,927,107 바이트

```bash
# 1.5B (기본 뇌) — 64MB 조각으로 바로 쓰기
python3 scripts/convert_qwen_to_rma.py --model-dir models/src/Qwen2.5-1.5B-Instruct \
    --out models/qwen2.5-1.5b-instruct-q4.rma300 --split-bytes 67108864

# 0.5B (경량)
python3 scripts/convert_qwen_to_rma.py --model Qwen/Qwen2.5-0.5B-Instruct \
    --out models/qwen2.5-0.5b-instruct-q4.rma300
```

안드로이드 앱에서는 이 파일을 기기로 옮긴 뒤 설정 → "기기에서 .rma300 선택" 으로 연결하거나,
직접 올려 둔 URL 을 입력해 앱 안에서 내려받으면 됩니다.
