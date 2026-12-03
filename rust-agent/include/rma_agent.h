/* My-agent-300 C ABI (rma300 엔진)
 *
 * 빌드: cargo build --release  → target/release/librma300.{so,a}
 * 사용: RmaAgent* a = rma_agent_open("/path/to/store");
 *      char* r = rma_chat(a, "안녕");
 *      printf("%s\n", r); rma_string_free(r);
 *      rma_agent_free(a);
 *
 * 모든 char* 반환값은 rma_string_free()로 해제해야 한다.
 * 반환은 UTF-8 JSON 문자열이며 {"ok":true,...} 또는 {"ok":false,"error":"..."}.
 */
#ifndef RMA_AGENT_H
#define RMA_AGENT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RmaAgent RmaAgent;

/* 저장소 디렉터리를 열고 에이전트를 만든다. 실패 시 NULL. */
RmaAgent *rma_agent_open(const char *dir);

/* 해제. NULL 허용. */
void rma_agent_free(RmaAgent *agent);

/* 엔진 버전 문자열 (해제 필요) */
char *rma_version(void);

/* JSON 도구 디스패치. req 예: {"tool":"chat","message":"안녕"} */
char *rma_dispatch(RmaAgent *agent, const char *json);

/* 대화 → {"ok":true,"reply":"...","used_model":bool,"memories_used":n,"intent":"..."} */
char *rma_chat(RmaAgent *agent, const char *message);

/* 이미 받은 HTML을 학습(안드로이드 HttpURLConnection 경로) */
char *rma_learn_html(RmaAgent *agent, const char *query, const char *url, const char *html);

/* 성장 통계 */
char *rma_growth(RmaAgent *agent);

/* 기억 목록/검색/삭제 */
char *rma_memory_list(RmaAgent *agent, int32_t limit);
char *rma_memory_search(RmaAgent *agent, const char *query, int32_t limit);
char *rma_memory_forget(RmaAgent *agent, const char *id);

/* 사용자 교정 기록(자기 개선) */
char *rma_feedback(RmaAgent *agent, const char *original, const char *correction);

/* 폰 정보 스냅샷: {"facts":["Pixel 7","Android 14"]} 또는 "a|b" */
char *rma_device_facts(RmaAgent *agent, const char *facts_json);

/* 주식 판단: {"symbol":"005930","price":82000,"rsi14":55,...} */
char *rma_stock_judge(RmaAgent *agent, const char *ctx_json);

/* .rma300 로드: 0=성공, 음수=실패 */
int32_t rma_load_model(RmaAgent *agent, const char *path);

/* rma_* 가 돌려준 문자열 해제 */
void rma_string_free(char *s);

#ifdef __cplusplus
}
#endif
#endif /* RMA_AGENT_H */
