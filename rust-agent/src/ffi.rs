//! C ABI (`cdylib`/`staticlib`). 안드로이드 JNI 셰임(`android/app/src/main/jni/rma_jni.c`)과
//! Kotlin/C++/Python 등 다른 앱이 이 함수들로 엔진을 쓴다.
//!
//! 규칙
//! - 돌려주는 `char*`는 반드시 `rma_string_free`로 해제한다.
//! - 모든 진입점은 `catch_unwind`로 감싸 패닉이 FFI 경계를 넘지 않게 한다.
//! - 동시 호출은 내부 `Mutex`로 직렬화된다.

use crate::json::{quote, Json};
use crate::tools::Agent;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::sync::Mutex;

pub struct RmaAgent {
    inner: Mutex<Agent>,
}

fn cstr(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .ok()
        .map(|s| s.to_string())
}

fn into_ptr(s: String) -> *mut c_char {
    match CString::new(s.replace('\0', " ")) {
        Ok(c) => c.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

fn guard<F: FnOnce() -> String>(f: F) -> *mut c_char {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(s) => into_ptr(s),
        Err(e) => {
            let msg = if let Some(s) = e.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = e.downcast_ref::<String>() {
                s.clone()
            } else {
                "panic".to_string()
            };
            into_ptr(crate::tools::err_json(&format!("panic: {msg}")))
        }
    }
}

/// 엔진 열기. 저장소 디렉터리를 만든다.
#[no_mangle]
pub extern "C" fn rma_agent_open(dir: *const c_char) -> *mut RmaAgent {
    let Some(dir) = cstr(dir) else {
        return std::ptr::null_mut();
    };
    match Agent::open(&dir) {
        Ok(a) => Box::into_raw(Box::new(RmaAgent {
            inner: Mutex::new(a),
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn rma_agent_free(a: *mut RmaAgent) {
    if !a.is_null() {
        unsafe {
            drop(Box::from_raw(a));
        }
    }
}

#[no_mangle]
pub extern "C" fn rma_version() -> *mut c_char {
    into_ptr(env!("CARGO_PKG_VERSION").to_string())
}

/// JSON 도구 호출 (tools.rs 디스패처).
#[no_mangle]
pub extern "C" fn rma_dispatch(a: *mut RmaAgent, json: *const c_char) -> *mut c_char {
    let Some(agent) = (unsafe { a.as_ref() }) else {
        return into_ptr(crate::tools::err_json("null agent"));
    };
    let Some(json) = cstr(json) else {
        return into_ptr(crate::tools::err_json("null json"));
    };
    match agent.inner.lock() {
        Ok(mut g) => into_ptr(g.dispatch(&json)),
        Err(_) => into_ptr(crate::tools::err_json("poisoned")),
    }
}

/// 대화. 응답 JSON `{"ok":true,"reply":"...","used_model":false,...}`
#[no_mangle]
pub extern "C" fn rma_chat(a: *mut RmaAgent, msg: *const c_char) -> *mut c_char {
    let Some(agent) = (unsafe { a.as_ref() }) else {
        return into_ptr(crate::tools::err_json("null agent"));
    };
    let Some(msg) = cstr(msg) else {
        return into_ptr(crate::tools::err_json("null msg"));
    };
    let res = guard(move || match agent.inner.lock() {
        Ok(mut g) => match g.chat(&msg) {
            Ok(r) => {
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                o.set("reply", Json::Str(r.text));
                o.set("used_model", Json::Bool(r.used_model));
                o.set("memories_used", Json::Num(r.memories_used as f64));
                o.set("intent", Json::Str(r.intent));
                o.dumps()
            }
            Err(e) => crate::tools::err_json(&e.to_string()),
        },
        Err(_) => crate::tools::err_json("poisoned"),
    });
    res
}

/// 스트리밍 대화(C ABI). `cb` 가 있으면 토큰 조각(UTF-8)을 호출할 때마다 넘긴다.
/// 반환은 `rma_chat` 과 같은 최종 JSON — `rma_string_free` 로 해제.
pub type RmaTokenCb = Option<unsafe extern "C" fn(chunk: *const c_char, user: *mut c_void)>;

#[no_mangle]
pub extern "C" fn rma_chat_stream(
    a: *mut RmaAgent,
    msg: *const c_char,
    cb: RmaTokenCb,
    user: *mut c_void,
) -> *mut c_char {
    let Some(agent) = (unsafe { a.as_ref() }) else {
        return into_ptr(crate::tools::err_json("null agent"));
    };
    let Some(msg) = cstr(msg) else {
        return into_ptr(crate::tools::err_json("null msg"));
    };
    guard(move || {
        let Ok(mut g) = agent.inner.lock() else {
            return crate::tools::err_json("poisoned");
        };
        let mut emit = |chunk: &str| {
            if let Some(f) = cb {
                if let Ok(c) = CString::new(chunk.replace('\0', " ")) {
                    unsafe { f(c.as_ptr(), user) };
                }
            }
        };
        match g.chat_streaming(&msg, &mut emit) {
            Ok(r) => {
                let mut o = Json::obj();
                o.set("ok", Json::Bool(true));
                o.set("reply", Json::Str(r.text));
                o.set("used_model", Json::Bool(r.used_model));
                o.set("memories_used", Json::Num(r.memories_used as f64));
                o.set("intent", Json::Str(r.intent));
                o.dumps()
            }
            Err(e) => crate::tools::err_json(&e.to_string()),
        }
    })
}

/// 안드로이드 등에서 이미 받아 온 HTML을 학습.
#[no_mangle]
pub extern "C" fn rma_learn_html(
    a: *mut RmaAgent,
    query: *const c_char,
    url: *const c_char,
    html: *const c_char,
) -> *mut c_char {
    let Some(agent) = (unsafe { a.as_ref() }) else {
        return into_ptr(crate::tools::err_json("null agent"));
    };
    let (q, u, h) = (cstr(query), cstr(url), cstr(html));
    let (Some(q), Some(u), Some(h)) = (q, u, h) else {
        return into_ptr(crate::tools::err_json("null arg"));
    };
    let req = format!(
        "{{\"tool\":\"learn_html\",\"query\":{},\"url\":{},\"html\":{}}}",
        quote(&q),
        quote(&u),
        quote(&h)
    );
    match agent.inner.lock() {
        Ok(mut g) => into_ptr(g.dispatch(&req)),
        Err(_) => into_ptr(crate::tools::err_json("poisoned")),
    }
}

#[no_mangle]
pub extern "C" fn rma_growth(a: *mut RmaAgent) -> *mut c_char {
    dispatch_simple(a, "{\"tool\":\"growth\"}")
}

#[no_mangle]
pub extern "C" fn rma_memory_list(a: *mut RmaAgent, limit: c_int) -> *mut c_char {
    let lim = if limit <= 0 { 20 } else { limit };
    dispatch_simple(a, &format!("{{\"tool\":\"memory.list\",\"limit\":{lim}}}"))
}

#[no_mangle]
pub extern "C" fn rma_memory_search(a: *mut RmaAgent, q: *const c_char, limit: c_int) -> *mut c_char {
    let Some(q) = cstr(q) else {
        return into_ptr(crate::tools::err_json("null q"));
    };
    let lim = if limit <= 0 { 5 } else { limit };
    dispatch_simple(
        a,
        &format!("{{\"tool\":\"memory.search\",\"q\":{},\"limit\":{lim}}}", quote(&q)),
    )
}

#[no_mangle]
pub extern "C" fn rma_memory_forget(a: *mut RmaAgent, id: *const c_char) -> *mut c_char {
    let Some(id) = cstr(id) else {
        return into_ptr(crate::tools::err_json("null id"));
    };
    dispatch_simple(
        a,
        &format!("{{\"tool\":\"memory.forget\",\"id\":{}}}", quote(&id)),
    )
}

#[no_mangle]
pub extern "C" fn rma_feedback(
    a: *mut RmaAgent,
    original: *const c_char,
    correction: *const c_char,
) -> *mut c_char {
    let (Some(o), Some(c)) = (cstr(original), cstr(correction)) else {
        return into_ptr(crate::tools::err_json("null arg"));
    };
    dispatch_simple(
        a,
        &format!(
            "{{\"tool\":\"feedback\",\"original\":{},\"correction\":{}}}",
            quote(&o),
            quote(&c)
        ),
    )
}

/// `facts_json` = `{"facts":[...]}` 또는 `{"facts":"a|b"}`
#[no_mangle]
pub extern "C" fn rma_device_facts(a: *mut RmaAgent, facts_json: *const c_char) -> *mut c_char {
    let Some(f) = cstr(facts_json) else {
        return into_ptr(crate::tools::err_json("null facts"));
    };
    let req = if f.trim_start().starts_with('{') {
        let mut j = match Json::parse(&f) {
            Ok(j) => j,
            Err(e) => return into_ptr(crate::tools::err_json(&format!("bad facts json: {e}"))),
        };
        if let Json::Obj(m) = &mut j {
            m.insert("tool".into(), Json::Str("device_facts".into()));
        }
        j.dumps()
    } else {
        format!(
            "{{\"tool\":\"device_facts\",\"facts\":{}}}",
            quote(&f.replace('\n', "|"))
        )
    };
    dispatch_simple(a, &req)
}

#[no_mangle]
pub extern "C" fn rma_stock_judge(a: *mut RmaAgent, ctx_json: *const c_char) -> *mut c_char {
    let Some(ctx) = cstr(ctx_json) else {
        return into_ptr(crate::tools::err_json("null ctx"));
    };
    let req = match Json::parse(&ctx) {
        Ok(mut j) => {
            if let Json::Obj(m) = &mut j {
                m.insert("tool".into(), Json::Str("stock.judge".into()));
            }
            j.dumps()
        }
        Err(e) => return into_ptr(crate::tools::err_json(&format!("bad ctx json: {e}"))),
    };
    dispatch_simple(a, &req)
}

/// 모델 로드: 0 = 성공, 그 외 = 오류. 상세는 `rma_last_error` 대신 dispatch("model.load")로.
#[no_mangle]
pub extern "C" fn rma_load_model(a: *mut RmaAgent, path: *const c_char) -> c_int {
    let Some(agent) = (unsafe { a.as_ref() }) else {
        return -1;
    };
    let Some(path) = cstr(path) else {
        return -2;
    };
    match agent.inner.lock() {
        Ok(mut g) => match g.load_model(&path) {
            Ok(_) => 0,
            Err(_) => -3,
        },
        Err(_) => -4,
    }
}

#[no_mangle]
pub extern "C" fn rma_string_free(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            drop(CString::from_raw(s));
        }
    }
}

// ---------------------------------------------------------------- 뇌 조각(다운로드 계획·병합)

/// 입력(빈 값=기본 뇌 / `.rma300` URL / `.partNN` URL / 여러 줄·쉼표 목록) → 다운로드 계획 JSON.
/// 앱은 이 JSON 대로 조각을 받아 오고, 마지막에 [`rma_brain_finish`] 로 합친다.
#[no_mangle]
pub extern "C" fn rma_brain_plan(input: *const c_char) -> *mut c_char {
    let raw = cstr(input).unwrap_or_default();
    let out = match crate::brain::plan_for(&raw) {
        Ok(p) => p.to_json(),
        Err(e) => crate::tools::err_json(&e),
    };
    into_ptr(out)
}

/// 받아 둔 조각을 합치고 SHA-256·크기·`RMA300` 헤더를 검증한 뒤 모델로 연결한다.
///
/// `spec` = `{"dir":"…/models","target":"x.rma300","expected_sha256":"…","expected_size":N,"files":["x.part01.dl",…]}`
#[no_mangle]
pub extern "C" fn rma_brain_finish(a: *mut RmaAgent, spec: *const c_char) -> *mut c_char {
    let Some(agent) = (unsafe { a.as_ref() }) else {
        return into_ptr(crate::tools::err_json("null agent"));
    };
    let spec = cstr(spec).unwrap_or_default();
    match agent.inner.lock() {
        Ok(mut g) => into_ptr(brain_finish_json(Some(&mut g), &spec)),
        Err(_) => into_ptr(crate::tools::err_json("poisoned")),
    }
}

/// 합치기·검증·모델 연결 공통 구현(JNI 와 C ABI 가 함께 쓴다).
fn brain_finish_json(agent: Option<&mut Agent>, spec: &str) -> String {
    let j = match Json::parse(spec) {
        Ok(j) => j,
        Err(e) => return crate::tools::err_json(&format!("bad spec json: {e}")),
    };
    let dir = j.str_at("dir").unwrap_or_default();
    if dir.is_empty() {
        return crate::tools::err_json("dir 가 없습니다");
    }
    let target = j
        .str_at("target")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| crate::brain::DEFAULT_BRAIN_NAME.to_string());
    let sha = j.str_at("expected_sha256").unwrap_or_default();
    let size = j.get("expected_size").and_then(|v| v.as_i64()).unwrap_or(0).max(0) as u64;
    let files: Vec<String> = j
        .get("files")
        .and_then(|v| v.as_arr())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let verified = match crate::brain::merge_parts(Path::new(&dir), &files, &target, &sha, size) {
        Ok(v) => v,
        Err(e) => return crate::tools::err_json(&e),
    };
    let mut model_loaded = false;
    if let Some(g) = agent {
        if g.load_model(&verified.path).is_ok() {
            model_loaded = true;
        }
    }
    let mut o = Json::obj();
    o.set("ok", Json::Bool(true));
    o.set("path", Json::Str(verified.path.clone()));
    o.set("size", Json::Num(verified.size as f64));
    o.set("sha256", Json::Str(verified.sha256.clone()));
    o.set("magic_ok", Json::Bool(verified.magic_ok));
    o.set("model_loaded", Json::Bool(model_loaded));
    o.dumps()
}

fn dispatch_simple(a: *mut RmaAgent, req: &str) -> *mut c_char {
    let Some(agent) = (unsafe { a.as_ref() }) else {
        return into_ptr(crate::tools::err_json("null agent"));
    };
    match agent.inner.lock() {
        Ok(mut g) => into_ptr(g.dispatch(req)),
        Err(_) => into_ptr(crate::tools::err_json("poisoned")),
    }
}

// `c_void` 참조 유지용 (헤더의 void* 와 대응)
#[allow(dead_code)]
pub type RmaOpaque = *mut c_void;

#[cfg(test)]
mod tests {
    use super::*;

    fn open_tmp(tag: &str) -> *mut RmaAgent {
        let d = std::env::temp_dir().join(format!("rma-ffi-{tag}-{}-{}", crate::now_unix(), std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let c = CString::new(d.to_str().unwrap()).unwrap();
        let a = rma_agent_open(c.as_ptr());
        assert!(!a.is_null());
        a
    }

    fn take(p: *mut c_char) -> String {
        assert!(!p.is_null());
        let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().to_string();
        rma_string_free(p);
        s
    }

    #[test]
    fn open_chat_free() {
        let a = open_tmp("chat");
        let msg = CString::new("안녕").unwrap();
        let out = take(rma_chat(a, msg.as_ptr()));
        assert!(out.contains("\"ok\":true"), "{out}");
        assert!(out.contains("reply"));
        let g = take(rma_growth(a));
        assert!(g.contains("current_memories"));
        rma_agent_free(a);
    }

    #[test]
    fn learn_html_and_search_via_c_abi() {
        let a = open_tmp("learn");
        let q = CString::new("러스트").unwrap();
        let u = CString::new("https://e.com").unwrap();
        let h = CString::new("<html><title>Rust</title><body><p>러스트는 시스템 프로그래밍 언어입니다.</p></body></html>").unwrap();
        let out = take(rma_learn_html(a, q.as_ptr(), u.as_ptr(), h.as_ptr()));
        assert!(out.contains("\"ok\":true"), "{out}");
        let l = take(rma_memory_list(a, 5));
        assert!(l.contains("\"count\":1"), "{l}");
        let f = take(rma_feedback(a, CString::new("a").unwrap().as_ptr(), CString::new("b").unwrap().as_ptr()));
        assert!(f.contains("self_corrections"));
        let s = take(rma_stock_judge(
            a,
            CString::new("{\"symbol\":\"X\",\"price\":100,\"rsi14\":20,\"ma20\":90}")
                .unwrap()
                .as_ptr(),
        ));
        assert!(s.contains("decision"), "{s}");
        rma_agent_free(a);
    }

    #[test]
    fn null_safety() {
        assert!(!rma_dispatch(std::ptr::null_mut(), std::ptr::null()).is_null());
        rma_agent_free(std::ptr::null_mut());
        rma_string_free(std::ptr::null_mut());
    }

    #[test]
    fn version_returns() {
        let v = take(rma_version());
        assert!(!v.is_empty());
    }

    #[test]
    fn brain_plan_and_finish_via_c_abi() {
        let p = take(rma_brain_plan(CString::new("").unwrap().as_ptr()));
        assert!(p.contains("\"is_default\":true"), "{p}");
        assert!(p.contains("part05"), "{p}");
        let bad = take(rma_brain_plan(CString::new("ftp://x/y").unwrap().as_ptr()));
        assert!(bad.contains("\"ok\":false"), "{bad}");

        // 조각 2개를 임시 폴더에 만들고 spec 으로 합치기·검증·모델 연결
        let dir = std::env::temp_dir().join(format!("rma300-ffi-brain-{}", crate::now_unix()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut full = Vec::new();
        full.extend_from_slice(&crate::model::MAGIC);
        full.extend_from_slice(&[0x5au8; 4096]);
        std::fs::write(dir.join("b.rma300.part01.dl"), &full[..2000]).unwrap();
        std::fs::write(dir.join("b.rma300.part02.dl"), &full[2000..]).unwrap();
        let sha = crate::brain::sha256_bytes(&full);
        let spec = format!(
            "{{\"dir\":{},\"target\":\"b.rma300\",\"expected_sha256\":\"{sha}\",\"expected_size\":{},\"files\":[\"b.rma300.part01.dl\",\"b.rma300.part02.dl\"]}}",
            quote(&dir.display().to_string()),
            full.len()
        );
        let a = open_tmp("brain-finish");
        let out = take(rma_brain_finish(a, CString::new(spec.clone()).unwrap().as_ptr()));
        // 이 조각들은 진짜 모델 포맷이 아니므로 검증은 통과하되 모델 로드는 실패한다
        assert!(out.contains("\"ok\":true"), "{out}");
        assert!(out.contains("\"magic_ok\":true"), "{out}");
        // 합치면 조각은 정리된다 — 잘못된 해시 검사는 조각을 다시 만들어 확인
        assert!(!dir.join("b.rma300.part01.dl").exists());
        std::fs::write(dir.join("b.rma300.part01.dl"), &full[..2000]).unwrap();
        std::fs::write(dir.join("b.rma300.part02.dl"), &full[2000..]).unwrap();
        let wrong = spec.replace(&sha, &"00".repeat(32));
        let out2 = take(rma_brain_finish(a, CString::new(wrong).unwrap().as_ptr()));
        assert!(out2.contains("\"ok\":false"), "{out2}");
        rma_agent_free(a);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------- JNI (안드로이드)
//
// JNI 셰임을 C로 두지 않고 러스트에서 직접 처리한다(NDK C 컴파일러 없이도 .so 빌드 가능).
// JNIEnv 는 "함수 테이블 포인터의 포인터"이고, 아래 인덱스는 jni.h 의
// `struct JNINativeInterface_` 필드 순서에서 그대로 가져온 표준 값이다.
//   NewStringUTF=167, GetStringUTFLength=168, GetStringUTFChars=169, ReleaseStringUTFChars=170
// 이 모듈은 target_os 와 무관하게 컴파일되므로 호스트 JVM 단위 테스트에서도 그대로 쓸 수 있다.
pub mod jni {
    use super::*;
    use std::ffi::{c_char, c_void};

    pub type JniEnv = *const *const usize;
    pub type JObject = *mut c_void;
    pub type JString = *mut c_void;

    const IDX_NEW_STRING_UTF: usize = 167;
    const IDX_GET_STRING_UTF_CHARS: usize = 169;
    const IDX_RELEASE_STRING_UTF_CHARS: usize = 170;
    const IDX_GET_OBJECT_CLASS: usize = 31;
    const IDX_GET_METHOD_ID: usize = 33;
    const IDX_CALL_VOID_METHOD_A: usize = 63;
    const IDX_EXCEPTION_OCCURRED: usize = 15;
    const IDX_EXCEPTION_CLEAR: usize = 17;
    const IDX_DELETE_LOCAL_REF: usize = 23;

    #[inline]
    unsafe fn fn_ptr(env: JniEnv, idx: usize) -> usize {
        let table = unsafe { *env };
        unsafe { *table.add(idx) }
    }

    pub unsafe fn get_string(env: JniEnv, s: JString) -> Option<String> {
        if s.is_null() || env.is_null() {
            return None;
        }
        let f: unsafe extern "system" fn(JniEnv, JString, *mut u8) -> *const c_char =
            unsafe { std::mem::transmute(fn_ptr(env, IDX_GET_STRING_UTF_CHARS)) };
        let p = unsafe { f(env, s, std::ptr::null_mut()) };
        if p.is_null() {
            return None;
        }
        let out = unsafe { CStr::from_ptr(p) }.to_string_lossy().to_string();
        let rel: unsafe extern "system" fn(JniEnv, JString, *const c_char) =
            unsafe { std::mem::transmute(fn_ptr(env, IDX_RELEASE_STRING_UTF_CHARS)) };
        unsafe { rel(env, s, p) };
        Some(out)
    }

    pub unsafe fn new_string(env: JniEnv, s: &str) -> JString {
        let c = CString::new(s.replace('\0', " ")).unwrap_or_default();
        let f: unsafe extern "system" fn(JniEnv, *const c_char) -> JString =
            unsafe { std::mem::transmute(fn_ptr(env, IDX_NEW_STRING_UTF)) };
        unsafe { f(env, c.as_ptr()) }
    }

    pub unsafe fn delete_local_ref(env: JniEnv, o: JObject) {
        if env.is_null() || o.is_null() {
            return;
        }
        let f: unsafe extern "system" fn(JniEnv, JObject) =
            unsafe { std::mem::transmute(fn_ptr(env, IDX_DELETE_LOCAL_REF)) };
        unsafe { f(env, o) }
    }

    /// `onToken(String)` 메서드 id. 없으면 0.
    pub unsafe fn token_method(env: JniEnv, obj: JObject) -> usize {
        if env.is_null() || obj.is_null() {
            return 0;
        }
        let get_class: unsafe extern "system" fn(JniEnv, JObject) -> JObject =
            unsafe { std::mem::transmute(fn_ptr(env, IDX_GET_OBJECT_CLASS)) };
        let cls = unsafe { get_class(env, obj) };
        if cls.is_null() {
            return 0;
        }
        let get_mid: unsafe extern "system" fn(JniEnv, JObject, *const c_char, *const c_char) -> usize =
            unsafe { std::mem::transmute(fn_ptr(env, IDX_GET_METHOD_ID)) };
        let name = CString::new("onToken").unwrap();
        let sig = CString::new("(Ljava/lang/String;)V").unwrap();
        let mid = unsafe { get_mid(env, cls, name.as_ptr(), sig.as_ptr()) };
        unsafe { delete_local_ref(env, cls) };
        if unsafe { exception_occurred(env) } {
            unsafe { exception_clear(env) };
            return 0;
        }
        mid
    }

    unsafe fn exception_occurred(env: JniEnv) -> bool {
        let f: unsafe extern "system" fn(JniEnv) -> JObject =
            unsafe { std::mem::transmute(fn_ptr(env, IDX_EXCEPTION_OCCURRED)) };
        !unsafe { f(env) }.is_null()
    }

    unsafe fn exception_clear(env: JniEnv) {
        let f: unsafe extern "system" fn(JniEnv) =
            unsafe { std::mem::transmute(fn_ptr(env, IDX_EXCEPTION_CLEAR)) };
        unsafe { f(env) }
    }

    /// 자바 콜백(`onToken`)으로 토큰 조각을 보내는 싱크. 콜백이 예외를 던지면 스스로 멈춘다.
    pub struct TokenSink {
        env: JniEnv,
        obj: JObject,
        mid: usize,
        dead: bool,
    }

    impl TokenSink {
        pub unsafe fn new(env: JniEnv, obj: JObject) -> TokenSink {
            let mid = unsafe { token_method(env, obj) };
            TokenSink {
                env,
                obj,
                mid,
                dead: mid == 0,
            }
        }

        pub fn is_dead(&self) -> bool {
            self.dead
        }

        pub fn emit(&mut self, chunk: &str) {
            if self.dead || chunk.is_empty() || self.env.is_null() || self.obj.is_null() {
                return;
            }
            unsafe {
                let js = new_string(self.env, chunk);
                if js.is_null() {
                    return;
                }
                // jvalue(8바이트 유니언) 하나를 포인터로 넘긴다 (varargs 없이 ABI 안전).
                let args: [usize; 1] = [js as usize];
                let call: unsafe extern "system" fn(JniEnv, JObject, usize, *const usize) =
                    std::mem::transmute(fn_ptr(self.env, IDX_CALL_VOID_METHOD_A));
                call(self.env, self.obj, self.mid, args.as_ptr());
                delete_local_ref(self.env, js);
                if exception_occurred(self.env) {
                    exception_clear(self.env);
                    self.dead = true;
                }
            }
        }
    }

    fn err(msg: &str) -> String {
        crate::tools::err_json(msg)
    }

    fn agent(h: i64) -> Option<&'static RmaAgent> {
        unsafe { ((h as usize) as *mut RmaAgent).as_ref() }
    }

    macro_rules! chat_guard {
        ($env:expr, $body:expr) => {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $body)) {
                Ok(s) => unsafe { new_string($env, &s) },
                Err(_) => unsafe { new_string($env, &err("jni panic")) },
            }
        };
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeVersion(
        env: JniEnv,
        _c: JObject,
    ) -> JString {
        unsafe { new_string(env, env!("CARGO_PKG_VERSION")) }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeOpen(
        env: JniEnv,
        _c: JObject,
        dir: JString,
    ) -> i64 {
        let d = match unsafe { get_string(env, dir) } {
            Some(d) => d,
            None => return 0,
        };
        match Agent::open(&d) {
            Ok(a) => Box::into_raw(Box::new(RmaAgent {
                inner: Mutex::new(a),
            })) as i64,
            Err(_) => 0,
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeClose(
        _env: JniEnv,
        _c: JObject,
        handle: i64,
    ) {
        if handle != 0 {
            unsafe { drop(Box::from_raw(handle as *mut RmaAgent)) };
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeDispatch(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        json: JString,
    ) -> JString {
        let req = unsafe { get_string(env, json) }.unwrap_or_default();
        chat_guard!(env, {
            match agent(handle).and_then(|a| a.inner.lock().ok().map(|mut g| g.dispatch(&req))) {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeChat(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        msg: JString,
    ) -> JString {
        let m = unsafe { get_string(env, msg) }.unwrap_or_default();
        chat_guard!(env, {
            let Some(a) = agent(handle) else { return err("agent not open") };
            let Ok(mut g) = a.inner.lock() else { return err("poisoned") };
            match g.chat(&m) {
                Ok(r) => {
                    let mut o = Json::obj();
                    o.set("ok", Json::Bool(true));
                    o.set("reply", Json::Str(r.text));
                    o.set("used_model", Json::Bool(r.used_model));
                    o.set("memories_used", Json::Num(r.memories_used as f64));
                    o.set("intent", Json::Str(r.intent));
                    o.dumps()
                }
                Err(e) => err(&e.to_string()),
            }
        })
    }

    /// 토큰이 나오는 대로 `callback.onToken(String chunk)` 로 보낸다.
    /// 반환은 `nativeChat` 과 같은 최종 JSON(둘 다 쓸 수 있게).
    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeChatStream(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        msg: JString,
        callback: JObject,
    ) -> JString {
        let m = unsafe { get_string(env, msg) }.unwrap_or_default();
        chat_guard!(env, {
            let Some(a) = agent(handle) else { return err("agent not open") };
            let Ok(mut g) = a.inner.lock() else { return err("poisoned") };
            let mut sink = unsafe { TokenSink::new(env, callback) };
            match g.chat_streaming(&m, &mut |chunk: &str| sink.emit(chunk)) {
                Ok(r) => {
                    let mut o = Json::obj();
                    o.set("ok", Json::Bool(true));
                    o.set("reply", Json::Str(r.text));
                    o.set("used_model", Json::Bool(r.used_model));
                    o.set("memories_used", Json::Num(r.memories_used as f64));
                    o.set("intent", Json::Str(r.intent));
                    o.dumps()
                }
                Err(e) => err(&e.to_string()),
            }
        })
    }

    /// 대화 이력만 비운다(영구 기억은 그대로). `[새 대화]` 버튼이 쓴다.
    /// 반환: `{"ok":true,"cleared":N,"reply":"…"}`
    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeResetHistory(
        env: JniEnv,
        _c: JObject,
        handle: i64,
    ) -> JString {
        chat_guard!(env, {
            let Some(a) = agent(handle) else { return err("agent not open") };
            let Ok(mut g) = a.inner.lock() else { return err("poisoned") };
            let cleared = g.reset_history();
            let mut o = Json::obj();
            o.set("ok", Json::Bool(true));
            o.set("cleared", Json::Num(cleared as f64));
            o.dumps()
        })
    }

    /// LoRA 어댑터 초기화 — 폭주한 `adapter.rmalora` 를 치우고 `B = 0` 새 어댑터로 바꾼다.
    /// 설정 화면의 [어댑터 초기화] 버튼이 쓴다. 반환: `{"ok":true,"removed":true,…}`
    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeResetAdapter(
        env: JniEnv,
        _c: JObject,
        handle: i64,
    ) -> JString {
        chat_guard!(env, {
            match agent(handle).and_then(|a| {
                a.inner.lock().ok().map(|mut g| match g.reset_adapter() {
                    Ok(o) => o.dumps(),
                    Err(e) => err(&e.to_string()),
                })
            }) {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeLearnHtml(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        query: JString,
        url: JString,
        html: JString,
    ) -> JString {
        let (q, u, h) = (
            unsafe { get_string(env, query) },
            unsafe { get_string(env, url) },
            unsafe { get_string(env, html) },
        );
        let (Some(q), Some(u), Some(h)) = (q, u, h) else {
            return unsafe { new_string(env, &err("null arg")) };
        };
        chat_guard!(env, {
            let Some(a) = agent(handle) else { return err("agent not open") };
            let Ok(mut g) = a.inner.lock() else { return err("poisoned") };
            let req = format!(
                "{{\"tool\":\"learn_html\",\"query\":{},\"url\":{},\"html\":{}}}",
                quote(&q),
                quote(&u),
                quote(&h)
            );
            g.dispatch(&req)
        })
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeGrowth(
        env: JniEnv,
        _c: JObject,
        handle: i64,
    ) -> JString {
        chat_guard!(env, {
            match agent(handle).and_then(|a| a.inner.lock().ok().map(|mut g| g.dispatch("{\"tool\":\"growth\"}"))) {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    /// 다음에 스스로 공부할 주제 — `{"ok":true,"topic":"…","source":"pending|chain|seed"}`
    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeSelfGrowTopic(
        env: JniEnv,
        _c: JObject,
        handle: i64,
    ) -> JString {
        chat_guard!(env, {
            match agent(handle)
                .and_then(|a| a.inner.lock().ok().map(|mut g| g.dispatch("{\"tool\":\"self_grow.topic\"}")))
            {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    /// 스스로 성장 한 걸음 — 네이버 HTML 을 기억에 저장하고 LoRA 어댑터를 1~2스텝 학습한다.
    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeSelfGrowStep(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        query: JString,
        url: JString,
        html: JString,
        source: JString,
    ) -> JString {
        let (q, u, h, s) = (
            unsafe { get_string(env, query) },
            unsafe { get_string(env, url) },
            unsafe { get_string(env, html) },
            unsafe { get_string(env, source) },
        );
        let (Some(q), Some(u), Some(h)) = (q, u, h) else {
            return unsafe { new_string(env, &err("null arg")) };
        };
        let s = s.unwrap_or_else(|| "manual".into());
        chat_guard!(env, {
            let req = format!(
                "{{\"tool\":\"self_grow.step\",\"query\":{},\"url\":{},\"html\":{},\"source\":{}}}",
                quote(&q),
                quote(&u),
                quote(&h),
                quote(&s)
            );
            match agent(handle).and_then(|a| a.inner.lock().ok().map(|mut g| g.dispatch(&req))) {
                Some(v) => v,
                None => err("agent not open"),
            }
        })
    }

    /// 실시간 학습 로그(성장 타임라인) — 최신부터 limit 개.
    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeGrowLog(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        limit: i32,
    ) -> JString {
        let lim = if limit <= 0 { 20 } else { limit };
        chat_guard!(env, {
            match agent(handle)
                .and_then(|a| a.inner.lock().ok().map(|mut g| g.dispatch(&format!("{{\"tool\":\"grow.log\",\"limit\":{lim}}}"))))
            {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeMemoryList(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        limit: i32,
    ) -> JString {
        let lim = if limit <= 0 { 20 } else { limit };
        chat_guard!(env, {
            match agent(handle)
                .and_then(|a| a.inner.lock().ok().map(|mut g| g.dispatch(&format!("{{\"tool\":\"memory.list\",\"limit\":{lim}}}"))))
            {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeMemoryForget(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        id: JString,
    ) -> JString {
        let id = unsafe { get_string(env, id) }.unwrap_or_default();
        chat_guard!(env, {
            match agent(handle).and_then(|a| {
                a.inner.lock().ok().map(|mut g| {
                    g.dispatch(&format!("{{\"tool\":\"memory.forget\",\"id\":{}}}", quote(&id)))
                })
            }) {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeFeedback(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        original: JString,
        correction: JString,
    ) -> JString {
        let (o, c) = (
            unsafe { get_string(env, original) },
            unsafe { get_string(env, correction) },
        );
        let (Some(o), Some(c)) = (o, c) else {
            return unsafe { new_string(env, &err("null arg")) };
        };
        chat_guard!(env, {
            match agent(handle).and_then(|a| {
                a.inner.lock().ok().map(|mut g| {
                    g.dispatch(&format!(
                        "{{\"tool\":\"feedback\",\"original\":{},\"correction\":{}}}",
                        quote(&o),
                        quote(&c)
                    ))
                })
            }) {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeDeviceFacts(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        facts_json: JString,
    ) -> JString {
        let f = unsafe { get_string(env, facts_json) }.unwrap_or_default();
        chat_guard!(env, {
            let req = if f.trim_start().starts_with('{') {
                match Json::parse(&f) {
                    Ok(mut j) => {
                        if let Json::Obj(m) = &mut j {
                            m.insert("tool".into(), Json::Str("device_facts".into()));
                        }
                        j.dumps()
                    }
                    Err(e) => return err(&format!("bad facts json: {e}")),
                }
            } else {
                format!(
                    "{{\"tool\":\"device_facts\",\"facts\":{}}}",
                    quote(&f.replace('\n', "|"))
                )
            };
            match agent(handle).and_then(|a| a.inner.lock().ok().map(|mut g| g.dispatch(&req))) {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeStockJudge(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        ctx_json: JString,
    ) -> JString {
        let ctx = unsafe { get_string(env, ctx_json) }.unwrap_or_default();
        chat_guard!(env, {
            let req = match Json::parse(&ctx) {
                Ok(mut j) => {
                    if let Json::Obj(m) = &mut j {
                        m.insert("tool".into(), Json::Str("stock.judge".into()));
                    }
                    j.dumps()
                }
                Err(e) => return err(&format!("bad ctx json: {e}")),
            };
            match agent(handle).and_then(|a| a.inner.lock().ok().map(|mut g| g.dispatch(&req))) {
                Some(s) => s,
                None => err("agent not open"),
            }
        })
    }

    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeLoadModel(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        path: JString,
    ) -> i32 {
        let p = unsafe { get_string(env, path) }.unwrap_or_default();
        let Some(a) = agent(handle) else { return -10 };
        let Ok(mut g) = a.inner.lock() else { return -11 };
        match g.load_model(&p) {
            Ok(_) => 0,
            Err(_) => -3,
        }
    }

    /// 모델 파일(조각 URL/단일 URL) → 조각 다운로드 계획 JSON. 핸들 없이도 쓸 수 있다(static).
    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeBrainPlan(
        env: JniEnv,
        _c: JObject,
        input: JString,
    ) -> JString {
        let raw = unsafe { get_string(env, input) }.unwrap_or_default();
        chat_guard!(env, {
            match crate::brain::plan_for(&raw) {
                Ok(p) => p.to_json(),
                Err(e) => err(&e),
            }
        })
    }

    /// 받아 둔 조각 → 병합·SHA-256·헤더 검증 → 모델 자동 연결. 결과 JSON.
    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeBrainFinish(
        env: JniEnv,
        _c: JObject,
        handle: i64,
        spec: JString,
    ) -> JString {
        let spec = unsafe { get_string(env, spec) }.unwrap_or_default();
        chat_guard!(env, {
            let Some(a) = agent(handle) else { return err("agent not open") };
            let Ok(mut g) = a.inner.lock() else { return err("poisoned") };
            brain_finish_json(Some(&mut g), &spec)
        })
    }

    /// 이미 받은 `.rma300` 파일도 같은 기준(SHA-256·크기·헤더)으로 검사한다.
    #[no_mangle]
    pub extern "system" fn Java_com_hsh_myagent300_AgentEngine_nativeBrainVerify(
        env: JniEnv,
        _c: JObject,
        path: JString,
        expected_sha: JString,
        expected_size: i64,
    ) -> JString {
        let p = unsafe { get_string(env, path) }.unwrap_or_default();
        let sha = unsafe { get_string(env, expected_sha) }.unwrap_or_default();
        chat_guard!(env, {
            match crate::brain::verify_file(Path::new(&p), &sha, expected_size.max(0) as u64) {
                Ok(v) => v.to_json(),
                Err(e) => err(&e),
            }
        })
    }
}
