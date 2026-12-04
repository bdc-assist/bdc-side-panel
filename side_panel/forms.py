"""Form definitions: bdc-llm's ```form blocks, as bdc-doc-mcp's GET /chunks?doc_type=form serves them, turned
into what the panel shows and the LLM drafts.

    FormDef   = {id, title, url, fields: [FormField]}
    FormField = {name, label, kind, required, choices? (dropdowns), when? (section fields), personal? (True only)}
    when      = {field name: [choice, ...]}: shown only while every named field has one of its choices

A field's `sections` become fields right after it, each shown while that field has one of the section's choices.
"""

import asyncio
import logging
import time
from pathlib import PurePosixPath

import httpx
import yaml

from .config import LEFT_OUT_FIELDS, PERSONAL_FIELDS

log = logging.getLogger(__name__)

# the export's three type vocabularies (Freshdesk, HubSpot, the newsletter's plain HTML) -> the panel's kinds;
# a field with choices is a dropdown whatever its type, and any other type is text
KINDS = {
    "custom_paragraph": "paragraph", "PARAGRAPH": "paragraph",
    "custom_date": "date", "DATE": "date",
    "custom_number": "number",
    "custom_checkbox": "checkbox",
    "custom_dropdown": "dropdown", "default_ticket_type": "dropdown", "DROPDOWN": "dropdown",
    "custom_text": "text", "default_requester": "text", "TEXT": "text", "text": "text", "email": "text",
}


def _fields(entries: list, when: dict) -> list[dict]:
    out = []
    for e in entries:
        name = str(e["name"])
        if name in LEFT_OUT_FIELDS:
            continue
        label = str(e.get("label") or name)
        # Get Help lists its dropdown's prompt ("Select the Type of Assistance Needed") as a choice
        choices = [c for c in (str(c).strip() for c in e.get("choices") or [])
                   if c and c.casefold() != label.strip().casefold()]
        kind = "dropdown" if choices else KINDS.get(str(e.get("type")))
        if kind is None:
            log.warning("unknown field type %r of %s: drafted as text", e.get("type"), name)
            kind = "text"
        required = str(e.get("required")).strip().lower() in ("true", "yes", "on")  # YAML 1.1's true words
        field = {"name": name, "label": label, "kind": kind, "required": required}
        if choices:
            field["choices"] = choices
        if when:
            field["when"] = when
        if name in PERSONAL_FIELDS:
            field["personal"] = True
        out.append(field)
        # a section's choices as this field's value holds them (its exact choice, a checkbox's "true"), so the
        # panel and shown() can match `when` exactly
        takes = {c.casefold(): c for c in choices} | ({"true": "true"} if kind == "checkbox" else {})
        for section in e.get("sections") or []:
            picks = [str(c).strip() for c in section.get("choices") or []]
            out += _fields(section.get("fields") or [], {**when, name: [takes.get(c.casefold(), c) for c in picks]})
    return out


def to_form(content: str, metadata: dict) -> dict:
    """One form chunk -> FormDef. ValueError when the block isn't a mapping with an http(s) url and a list of
    fields."""
    # BaseLoader: every scalar as written, so a choice Yes stays "Yes" (not True) and 010 stays "010" (not 8)
    block = yaml.load(content, Loader=yaml.BaseLoader)
    url = str(block.get("url") or "").strip() if isinstance(block, dict) else ""
    # the url becomes the panel's link: javascript: and the like never get there
    if not url.lower().startswith(("http://", "https://")) or not isinstance(block.get("fields"), list):
        raise ValueError("expected a mapping with an http(s) url and a list of fields")
    source = PurePosixPath(metadata["source"].split("#")[0])
    return {"id": source.stem, "title": metadata.get("title") or source.stem, "url": url,
            "fields": _fields(block["fields"], {})}


def _source(chunk: dict) -> str:
    return str((chunk.get("metadata") or {}).get("source"))


def to_forms(chunks: list[dict]) -> list[dict]:
    """/chunks' [{content, metadata}] -> FormDefs. A block that doesn't parse is logged and skipped. Ids by page
    name, in source order (so the same form keeps the plain one whatever order doc-mcp lists them in): a name
    already taken is <folder>-<name>, then -2, -3 ... while that's taken too."""
    forms = []
    for chunk in sorted(chunks, key=_source):  # stable: a page's forms keep doc-mcp's order
        try:
            form = to_form(chunk["content"], chunk["metadata"])
        except Exception as e:
            log.warning("form %s skipped: %s: %s", _source(chunk), type(e).__name__, e)
            continue
        taken = {f["id"] for f in forms}
        if form["id"] in taken:
            folder = PurePosixPath(_source(chunk)).parent.name  # "" for a page at the root: no leading "-"
            form["id"] = base = f"{folder}-{form['id']}" if folder else form["id"]
            n = 2
            while form["id"] in taken:
                form["id"], n = f"{base}-{n}", n + 1
        forms.append(form)
    return forms


class NoForms(Exception):
    """No form list yet: bdc-doc-mcp hasn't answered since startup."""


async def _fetch_chunks(url: str) -> list[dict]:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(f"{url}/chunks", params={"doc_type": "form"})
        resp.raise_for_status()
        return resp.json()


RETRY_SECONDS = 30  # after a failed fetch or an empty list, before the next try


class FormStore:
    """The forms, fetched from bdc-doc-mcp (url) when first needed and again once older than `refresh` seconds.
    One fetch at a time. Only the first load waits for it; later ones run in the background while the last list
    is served, so a hung doc-mcp holds up no request once there's a list. A failed fetch keeps the last list, and
    is tried again RETRY_SECONDS later at most, as is an empty list; an empty list never replaces one; with no
    list yet, NoForms."""

    def __init__(self, url: str, refresh: float, fetch=None):
        self.url, self.refresh, self.fetch = url, refresh, fetch or _fetch_chunks
        self._forms: list[dict] | None = None
        self._next = 0.0  # when to fetch again
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None  # the background refresh

    async def _refresh(self):
        async with self._lock:
            if time.monotonic() < self._next:  # fetched while this one waited for the lock
                return
            try:
                forms = to_forms(await self.fetch(self.url))
                if forms or not self._forms:
                    self._forms = forms
                else:  # doc-mcp's DB reset, or mid-ingest
                    log.warning("forms from %s: none listed, the last %d kept", self.url, len(self._forms))
                # none yet: doc-mcp may be mid-ingest, so soon again
                self._next = time.monotonic() + (self.refresh if self._forms else min(RETRY_SECONDS, self.refresh))
            except Exception as e:
                log.warning("forms not refreshed from %s: %s: %s", self.url, type(e).__name__, e)
                self._next = time.monotonic() + min(RETRY_SECONDS, self.refresh)

    async def forms(self) -> list[dict]:
        if time.monotonic() >= self._next:
            if self._forms is None:
                await self._refresh()
            elif self._task is None or self._task.done():
                self._task = asyncio.create_task(self._refresh())
        if self._forms is None:
            raise NoForms
        return self._forms

    async def get(self, form_id: str) -> dict | None:
        return next((f for f in await self.forms() if f["id"] == form_id), None)
