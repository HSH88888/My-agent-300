package com.hsh.myagent300;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/** 스트리밍 말풍선 누적·토큰 수·상태줄 문구 검증. */
public class StreamBufferTest {

    @Test
    public void chunksAccumulateInOrder() {
        StreamBuffer b = new StreamBuffer();
        b.append("안녕");
        b.append("하세요");
        b.append(", 반가워요");
        assertEquals("안녕하세요, 반가워요", b.text());
        assertEquals(3, b.count());
        assertFalse(b.isEmpty());
    }

    @Test
    public void emptyChunksAreIgnored() {
        StreamBuffer b = new StreamBuffer();
        b.append(null);
        b.append("");
        assertTrue(b.isEmpty());
        assertEquals(0, b.count());
        assertEquals("", b.text());
    }

    @Test
    public void progressLabelShowsTokenCount() {
        assertEquals("답변 생성 중… (0토큰)", StreamBuffer.progress(0));
        assertEquals("답변 생성 중… (37토큰)", StreamBuffer.progress(37));
    }

    @Test
    public void utf8CharactersSurvivePiecewiseAppend() {
        // 엔진이 한글 음절 단위로 조각을 보내도 그대로 이어져야 한다
        StreamBuffer b = new StreamBuffer();
        for (String s : new String[] {"마", "이 ", "에이전", "트 300"}) {
            b.append(s);
        }
        assertEquals("마이 에이전트 300", b.text());
        assertEquals(4, b.count());
    }
}
