package com.hsh.myagent300;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.util.List;
import java.util.Map;

public class JsonUtilTest {

    @Test
    public void parsesEngineReply() {
        String json = "{\"ok\":true,\"reply\":\"안녕\\n하세요\",\"used_model\":false,\"memories_used\":2}";
        Map<String, Object> m = JsonUtil.parseObject(json);
        assertTrue(JsonUtil.bool(m, "ok", false));
        assertEquals("안녕\n하세요", JsonUtil.str(m, "reply", ""));
        assertEquals(2, JsonUtil.num(m, "memories_used", 0));
    }

    @Test
    public void parsesNestedArrays() {
        String json = "{\"items\":[{\"id\":\"m-1\",\"kind\":\"naver\",\"title\":\"서울 날씨\"},"
                + "{\"id\":\"m-2\",\"kind\":\"device\"}],\"count\":2}";
        Map<String, Object> m = JsonUtil.parseObject(json);
        List<Map<String, Object>> items = JsonUtil.list(m, "items");
        assertEquals(2, items.size());
        assertEquals("m-1", JsonUtil.str(items.get(0), "id", ""));
        assertEquals("서울 날씨", JsonUtil.str(items.get(0), "title", ""));
    }

    @Test
    public void parserSurvivesTruncatedJson() {
        Map<String, Object> m = JsonUtil.parseObject("{\"ok\":true,\"reply\":\"잘린");
        assertNotNull(m);
        assertFalse(m.containsKey("nothing"));
    }

    @Test
    public void quoteEscapes() {
        assertEquals("\"a\\\"b\\nc\"", JsonUtil.quote("a\"b\nc"));
    }
}
