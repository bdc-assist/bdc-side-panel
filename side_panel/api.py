"""The side panel's API (bdc-assist#64, #66). Stateless: the client sends everything a turn needs.

    GET  /health                   {status, forms}: how many forms are loaded (0: none yet)
    GET  /tools                    {"form": [FormDef]}: the forms the panel can draft (forms.py)
    POST /tools/form/{id}/open     {history, question} -> {summary, values, reply, blocked}: the first draft
    POST /tools/form/{id}/chat     {values, edited, messages, summary, question} -> {values, reply, blocked}

404: no such form; 422: a malformed or oversized body; 503: no forms loaded yet, or busy ({"busy": true},
Retry-After); 502: the LLM provider failed. KG routes can sit beside the form ones later, under /tools/kg/.
"""

import asyncio
import logging
import time
from contextlib import aclosing
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import OpenAIError
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.errors import ServerErrorMiddleware

from .admission import Admission, Full
from .config import (CORS_ORIGINS, DOC_MCP_URL, FORMS_REFRESH_SECONDS, LOG_LEVEL, MAX_RUNNING_CHATS,
                     MAX_WAITING_CHATS, PORT, get_llm)
from .forms import FormStore, NoForms
from .turn import chat_turn, open_turn

logging.basicConfig(level=LOG_LEVEL, format="%(levelname)s:     %(name)s: %(message)s")
log = logging.getLogger(__name__)

store = FormStore(DOC_MCP_URL, FORMS_REFRESH_SECONDS)
admission = Admission(MAX_RUNNING_CHATS, MAX_WAITING_CHATS)


async def _as_json_error(request, exc):
    # copied from bdc-doc-mcp: a JSON detail every client can read, not a plain-text 500. Only the error's type: its
    # text can name internal URLs, so that goes to the log.
    # OpenAIError: the LLM provider unreachable, an expired or missing key, a rate limit (openai/azure/vllm).
    log.error("%s failed", request.url.path, exc_info=exc)
    status = 502 if isinstance(exc, OpenAIError) else 500
    failed = "the LLM provider failed" if status == 502 else "internal error"
    return JSONResponse(status_code=status, content={"detail": f"{failed} ({type(exc).__name__}): see the log"})


app = FastAPI(title="BDC side panel", version="0.1.0", description="Drafts BDC site forms from the chat")
# any other error, answered inside CORS: the default 500 is sent outside it, where the browser can't read it
app.add_middleware(ServerErrorMiddleware, handler=_as_json_error)
# Retry-After exposed: a browser's script can't read it otherwise
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["Retry-After"])


async def _no_forms(request, exc):
    return JSONResponse(status_code=503, content={"detail": "no forms loaded: is bdc-doc-mcp up?"})


app.add_exception_handler(OpenAIError, _as_json_error)
app.add_exception_handler(ValueError, _as_json_error)
app.add_exception_handler(NoForms, _no_forms)

# Size caps, generous, so a body can't send the LLM megabytes: a text, a name, values or edited beyond them is a
# 422; a longer history or panel chat keeps its last MAX_ITEMS messages (a long chat is normal use, not an error)
MAX_TEXT, MAX_ITEMS, MAX_NAME = 20_000, 200, 200  # characters a text; messages, values or names; characters a name
Text = Annotated[str, Field(max_length=MAX_TEXT)]
Name = Annotated[str, Field(max_length=MAX_NAME)]


class MainMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: Text


class OpenRequest(BaseModel):
    history: list[MainMessage] = []  # the main chat up to the answer that offered the form
    question: Text | None = None  # that answer's question, contextualized; None from the header's Get help

    @field_validator("history")
    @classmethod
    def _the_last_ones(cls, history):
        return history[-MAX_ITEMS:]


class PanelMessage(BaseModel):
    role: Literal["user", "tool"]
    text: Text


class ChatRequest(BaseModel):
    values: dict[Name, Text] = Field({}, max_length=MAX_ITEMS)  # no personal fields: the client keeps those
    edited: list[Name] = Field([], max_length=MAX_ITEMS)  # the fields the user set by hand
    messages: list[PanelMessage] = Field(min_length=1)  # the panel chat, ending with the user's new message
    summary: Text = ""  # from open
    question: Text | None = None

    @field_validator("messages")
    @classmethod
    def _ends_with_the_user(cls, messages):
        if messages[-1].role != "user":
            raise ValueError("the last message must be the user's")
        return messages[-MAX_ITEMS:]  # the last ones, so the user's still last


@app.get("/health")
async def health():
    try:
        forms = len(await store.forms())
    except NoForms:
        forms = 0
    return {"status": "ok", "forms": forms}


@app.get("/tools")
async def tools():
    return {"form": await store.forms()}


async def _form(form_id: str) -> dict:
    form = await store.get(form_id)
    if form is None:
        raise HTTPException(404, f"no form {form_id!r}")
    return form


async def _admitted(request: Request, turn):
    """Runs turn() once a slot is free; a 503 when every slot and place in line is taken."""
    try:
        async with aclosing(admission.wait_turn()) as places:
            async for _ in places:
                pass
    except Full:
        eta = admission.eta(admission.waiting + 1)
        return JSONResponse(status_code=503, headers={"Retry-After": str(max(1, round(eta or 30)))},
                            content={"busy": True, "detail": "busy: every slot and place in line is taken; try again shortly"})
    start = time.monotonic()
    try:
        return await turn()
    except Exception as e:  # noqa: BLE001 - logged by _as_json_error
        return await _as_json_error(request, e)  # answered here, beside the slot's release
    finally:
        admission.release(time.monotonic() - start)


async def _in_turn(request: Request, turn):
    """_admitted, given up when the client hangs up: its place in line, or its slot and LLM calls, go to the next.
    A JSON response isn't cancelled when its client goes, so that's polled for, every second."""
    task = asyncio.create_task(_admitted(request, turn))
    try:
        while not task.done():
            if await request.is_disconnected():
                task.cancel()
                await asyncio.wait({task})  # it leaves the line, or hands its slot on, as it ends
                return JSONResponse(status_code=499, content={"detail": "the client hung up"})  # nobody reads it
            await asyncio.wait({task}, timeout=1)
        return task.result()
    finally:
        task.cancel()  # this request itself cancelled (the server stopping): the turn too


@app.post("/tools/form/{form_id}/open")
async def open_form(form_id: str, req: OpenRequest, request: Request):
    form = await _form(form_id)
    history = [m.model_dump() for m in req.history]
    return await _in_turn(request, lambda: open_turn(get_llm(), form, history, req.question))


@app.post("/tools/form/{form_id}/chat")
async def chat_form(form_id: str, req: ChatRequest, request: Request):
    form = await _form(form_id)
    messages = [m.model_dump() for m in req.messages]
    return await _in_turn(request, lambda: chat_turn(get_llm(), form, req.values, req.edited, messages,
                                                     req.summary, req.question))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT)
