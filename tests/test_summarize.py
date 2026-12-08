"""M4: summary line guardrails and fallbacks (fake model; the real one is in test_golden.py)."""

from __future__ import annotations

import pytest

from conftest import FakeLLM
from parley.llm import LLMError
from parley.summarize import clean, summarize

MSG = "## Done\nFixed the flaky login test in `tests/test_login.py`; all 42 tests pass now. Ready for review."
TRIM = "api: Fixed the flaky login test in; all 42 tests pass now."


@pytest.mark.parametrize(
    "raw, line",
    [
        ("api: Fixed the flaky login test, all tests pass.", "api: Fixed the flaky login test, all tests pass."),
        ("Fixed the flaky login test.", "api: Fixed the flaky login test."),  # prefix added
        ("API - Fixed the flaky login test.", "api: Fixed the flaky login test."),  # prefix normalized
        ('"api: Fixed the login test."', "api: Fixed the login test."),  # quotes dropped
        ("api: Fixed `login()` in tests/test_login.py.", "api: Fixed."),  # re-stripped
        ("api: Fixed it. Then I also refactored the helpers.", "api: Fixed it."),  # one sentence
        ("", None),
        ("api:", None),  # prefix only: nothing to say
        ("**api:** Renamed the page.", "api: Renamed the page."),  # markdown around the prefix
        ("api: " + " ".join(["word"] * 40), "api: " + " ".join(["word"] * 25) + "."),  # ramble capped
    ],
)
def test_clean(raw, line):
    assert clean("api", raw) == line


async def test_model_line_used():
    llm = FakeLLM(up=True, reply="api: Fixed the flaky login test; ready for review.")
    line, via, err = await summarize(llm, "api", MSG)
    assert (line, via, err) == ("api: Fixed the flaky login test; ready for review.", "model", None)
    assert "`" not in llm.calls[0] and "tests/test_login.py" not in llm.calls[0]  # model sees stripped text


async def test_model_down_falls_back_to_trim():
    line, via, err = await summarize(FakeLLM(up=False), "api", MSG)
    assert via == "trim" and isinstance(err, LLMError) and line.startswith("api: Fixed the flaky login test")


async def test_unusable_answer_falls_back_without_error():
    line, via, err = await summarize(FakeLLM(up=True, reply="`rm -rf /` https://x.io"), "api", MSG)
    assert via == "trim" and err is None


async def test_nothing_speakable_skips_model():
    llm = FakeLLM(up=True, reply="api: should not be asked.")
    line, via, _ = await summarize(llm, "api", "```\ncode only\n```")
    assert line == "" and via == "trim" and llm.calls == []


async def test_no_model_configured():
    line, via, err = await summarize(None, "api", "Tests pass.")
    assert (line, via, err) == ("api: Tests pass.", "trim", None)


async def test_llm_strips_thinking_and_marks_down():
    import httpx

    from parley.llm import MLXChat

    replies = iter([{"choices": [{"message": {"content": "<think>plan</think>\napi: Done."}}]}])

    def handler(request):
        body = request.read()
        assert b'"enable_thinking": false' in body or b'"enable_thinking":false' in body
        try:
            return httpx.Response(200, json=next(replies))
        except StopIteration:
            return httpx.Response(500)

    llm = MLXChat("http://model", "m")
    llm._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await llm.chat("s", "u") == "api: Done."
    with pytest.raises(LLMError):
        await llm.chat("s", "u")  # 500: marked down
    assert llm.down
    with pytest.raises(LLMError) as exc:
        await llm.chat("s", "u")
    assert exc.value.skipped  # not even tried while down
    await llm.close()


# --- review regressions --------------------------------------------------------------


async def test_connect_timeout_marks_server_down():
    import httpx

    from parley.llm import MLXChat

    def handler(request):
        raise httpx.ConnectTimeout("no route", request=request)

    llm = MLXChat("http://model", "m")
    llm._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError):
        await llm.chat("s", "u")
    assert llm.down
    await llm.close()


async def test_read_timeout_does_not_mark_down():
    import httpx

    from parley.llm import MLXChat

    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    llm = MLXChat("http://model", "m")
    llm._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as exc:
        await llm.chat("s", "u")
    assert not llm.down and not exc.value.skipped
    await llm.close()
