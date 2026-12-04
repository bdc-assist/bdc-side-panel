import asyncio

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from side_panel import api
from side_panel.admission import Admission
from side_panel.forms import FormStore

from .test_forms import CHUNKS
from .test_turn import FakeLLM, pairs

IDS = {"get-help", "contact-bdc", "costs", "publication-submission", "stay-connected"}
CHAT = {"values": {"cf_subject": "Login"}, "messages": [{"role": "user", "text": "shorten it"}], "summary": "S"}


def _client(monkeypatch, fetch, llm):
    monkeypatch.setattr(api, "store", FormStore("http://mcp", refresh=600, fetch=fetch))
    monkeypatch.setattr(api, "get_llm", lambda: llm)
    monkeypatch.setattr(api, "admission", Admission(0, 0))
    return TestClient(api.app)


@pytest.fixture
def llm():
    return FakeLLM({"summary": "Login loop.", "reply": "Here's a draft.", "values": pairs(cf_subject="Login loop")})


@pytest.fixture
def client(monkeypatch, llm):
    async def fetch(url):
        return CHUNKS
    return _client(monkeypatch, fetch, llm)


@pytest.fixture
def client_down(monkeypatch, llm):
    async def fetch(url):
        raise httpx.ConnectError("down")
    return _client(monkeypatch, fetch, llm)


def test_tools_lists_definitions(client):
    r = client.get("/tools")
    assert r.status_code == 200 and {f["id"] for f in r.json()["form"]} == IDS
    assert client.get("/health").json() == {"status": "ok", "forms": 5}


def test_no_forms_is_503(client_down):
    r = client_down.get("/tools")
    assert r.status_code == 503 and "doc-mcp" in r.json()["detail"]
    assert client_down.get("/health").json() == {"status": "ok", "forms": 0}
    assert client_down.post("/tools/form/get-help/open", json={}).status_code == 503


def test_open_and_chat_shapes(client):
    r = client.post("/tools/form/get-help/open",
                    json={"history": [{"role": "user", "content": "my login loops"}], "question": "Why?"})
    assert r.status_code == 200
    assert r.json() == {"summary": "Login loop.", "values": {"cf_subject": "Login loop"}, "reply": "Here's a draft.",
                        "blocked": False}
    r = client.post("/tools/form/get-help/chat", json=CHAT)
    assert r.status_code == 200 and set(r.json()) == {"values", "reply", "blocked"}


def test_unknown_form_404(client):
    assert client.post("/tools/form/nope/open", json={}).status_code == 404
    assert client.post("/tools/form/nope/chat", json=CHAT).status_code == 404


def test_chat_needs_a_last_user_message(client):
    assert client.post("/tools/form/get-help/chat", json={**CHAT, "messages": []}).status_code == 422
    last_tool = [{"role": "user", "text": "hi"}, {"role": "tool", "text": "hello"}]
    assert client.post("/tools/form/get-help/chat", json={**CHAT, "messages": last_tool}).status_code == 422
    assert client.post("/tools/form/get-help/open", json={"history": [{"role": "tool", "content": "x"}]}).status_code == 422


def test_busy_is_503(client, monkeypatch):
    full = Admission(1, 0)
    full.busy, full.avg = 1, 0.3  # a slot frees in well under a second
    monkeypatch.setattr(api, "admission", full)
    r = client.post("/tools/form/get-help/chat", json=CHAT, headers={"Origin": "http://localhost:5173"})
    assert r.status_code == 503 and r.json()["busy"] is True
    # never 0 (found by review), and a browser's script can read it
    assert r.headers["Retry-After"] == "1" and "retry-after" in r.headers["access-control-expose-headers"].lower()
    assert client.get("/tools").status_code == 200  # only the LLM turns wait for a slot


def test_llm_error_is_json_502(client, llm):
    llm.raises = openai.APIError("down", httpx.Request("POST", "http://x"), body=None)
    r = client.post("/tools/form/get-help/chat", json=CHAT)
    assert r.status_code == 502 and "APIError" in r.json()["detail"]


def test_a_failed_turn_is_json_the_browser_can_read(client, llm, monkeypatch, caplog):
    # found live: the catch-all handler ran outside CORS, so the browser saw a CORS failure, not the error
    origin = {"Origin": "http://localhost:5173"}
    llm.raises = RuntimeError("boom at http://10.0.0.5:8000/v1")
    r = client.post("/tools/form/get-help/chat", json=CHAT, headers=origin)
    # found by review: the error's own text, internal URLs and all, went to the client; now only the log has it
    assert r.status_code == 500 and "RuntimeError" in r.json()["detail"] and "10.0.0.5" not in r.text
    assert "access-control-allow-origin" in r.headers and "10.0.0.5" in caplog.text

    def no_key():
        raise openai.OpenAIError("Missing credentials")
    monkeypatch.setattr(api, "get_llm", no_key)  # the LLM isn't set up: the provider side's failure
    r = client.post("/tools/form/get-help/open", json={}, headers=origin)
    assert r.status_code == 502 and "OpenAIError" in r.json()["detail"] and "Missing" not in r.text
    assert "access-control-allow-origin" in r.headers


def test_an_error_outside_a_turn_is_json_the_browser_can_read(client, monkeypatch):
    # found by review: a 500 from outside the turns (here the form list) had no CORS header
    class Broken:
        async def forms(self):
            raise RuntimeError("store bug at http://10.0.0.5")
    monkeypatch.setattr(api, "store", Broken())
    r = TestClient(api.app, raise_server_exceptions=False).get("/tools", headers={"Origin": "http://localhost:5173"})
    assert r.status_code == 500 and "RuntimeError" in r.json()["detail"] and "10.0.0.5" not in r.text
    assert "access-control-allow-origin" in r.headers


def test_oversized_bodies_are_422(client, llm):
    # found by review: a 25 MB open body went to the LLM
    big = "A" * (api.MAX_TEXT + 1)
    many = api.MAX_ITEMS + 1
    url = "/tools/form/get-help"
    assert client.post(f"{url}/open", json={"question": big}).status_code == 422
    assert client.post(f"{url}/open", json={"history": [{"role": "user", "content": big}]}).status_code == 422
    for body in [{"messages": [{"role": "user", "text": big}]}, {"values": {str(i): "v" for i in range(many)}},
                 {"values": {"cf_subject": big}}, {"values": {"x" * (api.MAX_NAME + 1): "v"}},
                 {"edited": ["x"] * many}, {"summary": big}, {"question": big}]:
        assert client.post(f"{url}/chat", json={**CHAT, **body}).status_code == 422, list(body)
    assert llm.calls == []
    assert client.post(f"{url}/open", json={"question": "A" * api.MAX_TEXT}).status_code == 200


def test_a_long_chat_keeps_its_last_messages(client, llm):
    # a long chat is normal use: the oldest messages are left out, not the request
    many = api.MAX_ITEMS + 50
    history = [{"role": "user", "content": f"<h{i}>"} for i in range(many)]
    assert [m.content for m in api.OpenRequest(history=history).history] == [f"<h{i}>" for i in range(50, many)]
    assert client.post("/tools/form/get-help/open", json={"history": history}).status_code == 200
    assert "<h49>" not in llm.sent and "<h50>" in llm.sent and f"<h{many - 1}>" in llm.sent

    messages = [{"role": "tool" if i % 2 else "user", "text": f"<m{i}>"} for i in range(many)]
    messages[-1] = {"role": "user", "text": "LATEST"}  # the user's, still last
    kept = api.ChatRequest(messages=messages).messages
    assert len(kept) == api.MAX_ITEMS and kept[0].text == "<m50>"
    assert (kept[-1].role, kept[-1].text) == ("user", "LATEST")
    assert client.post("/tools/form/get-help/chat", json={**CHAT, "messages": messages}).status_code == 200


def test_a_client_that_hangs_up_gives_up_its_place_and_its_turn(monkeypatch):
    # found by review: a plain JSON response isn't cancelled when its client goes, so 4 gone clients still made 12
    # LLM calls one after another
    line = Admission(1, 3)
    monkeypatch.setattr(api, "admission", line)
    started = []

    class Client:
        gone = False

        async def is_disconnected(self):
            return self.gone

    async def turn():
        started.append(1)
        await asyncio.sleep(60)  # an LLM call

    async def main():
        running, waiting = Client(), Client()
        first = asyncio.create_task(api._in_turn(running, turn))
        second = asyncio.create_task(api._in_turn(waiting, turn))
        await asyncio.sleep(0.1)
        assert line.busy == 1 and len(line.line) == 1 and started == [1]
        waiting.gone = True
        assert (await second).status_code == 499 and not line.line  # left the line
        running.gone = True
        assert (await first).status_code == 499 and line.busy == 0  # its turn cancelled, its slot freed
        assert started == [1]
    asyncio.run(main())


def test_cors_allows_the_browser(client):
    r = client.options("/tools", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] in ("*", "http://localhost:5173")
