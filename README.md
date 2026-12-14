# bdc-side-panel

The backend of BDC Assist's side panel (bdc-assist#64, #66): it drafts the BDC website's forms (Get Help, Contact
BDC, cloud credits, publication submission, newsletter) from the chat, and refines the draft by chatting in the
panel. The user checks the draft and opens the real form with the values as URL parameters, where they submit it.

BDC-specific on purpose. bdc-assist, bdc-doc-mcp and bdc-doc-builder stay general purpose and are specialized only
by their config; everything BDC-specific about the panel lives here. Nothing here imports them: what it reuses
(the LLM setup, admission control, JSON error handlers) is copied in.

Later the same service will carry the panel's knowledge-graph tools, beside the form routes under `/tools/kg/`.

![bdc-side-panel workflow](docs/workflow.png)

The endpoints, who calls them, and one panel turn, drawn like bdc-assist's workflow pictures (by hand, from
[docs/workflow.md](docs/workflow.md)'s mermaid, which says how to redraw it). Arrows go from caller to callee;
green boxes are other services.
- **The forms** come from bdc-doc-mcp, fetched again every 10 minutes. `open` and `chat` look their form up there
  too, and wait for a free slot (503 when busy) before the turn starts.
- **input_guardrail** screens, beside the draft, the user's latest panel message with the summary, question and
  values sent with it; on open, the question, when there is one.
- **draft** is the one structured-output LLM call (pastel red).
- **gate** ends the turn when the message was blocked or the provider's content filter refused a call.
- **check** is the server's checks on what the LLM wrote.
- **output_guardrail** rejects a draft that has no place in a help request.
- A blocked or rejected turn changes nothing: canned reply, values unchanged.

## Run

```sh
uv sync
cp .env.example .env   # then fill in the LLM settings (bdc-assist's names and values work as they are)
uv run python -m side_panel.api   # on SIDE_PANEL_PORT, default 8012
```

It needs bdc-doc-mcp (`DOC_MCP_URL`, default `http://127.0.0.1:8001`) with the `form` doc type ingested
(bdc-doc-builder's `fence: form` row over bdc-llm). Tests: `uv run pytest`.

## Container image

CI builds `ghcr.io/bdc-assist/bdc-side-panel:sha-<commit>` on every push to `main` (`.github/workflows/ci.yml`).
It runs `uvicorn side_panel.api:app` on `0.0.0.0:$PORT` (default `8000`; `SIDE_PANEL_PORT` is for local runs) as
UID `10001`; health: `GET /health`. A merge whose PR title is `feat:`, `fix:` or breaking (`!`) is also released:
tag `vX.Y.Z`, a GitHub Release, image tags `X.Y.Z` / `X.Y` on the same digest, and the Helm chart in `chart/`
(on the bdc-assist/ci `common` chart) as `oci://ghcr.io/bdc-assist/charts/bdc-side-panel`. Environments live
in the private `bdc-assist/deploy` repo. The browser calls this API (the client's `sidePanelUrl`), so
`CORS_ORIGINS` lists the client's origin unless both share one host.

```sh
docker run -p 8012:8000 --env-file .env -e DOC_MCP_URL=http://doc-mcp:8000 <image>
```

## Stub: no services

To try the web client's side panel without bdc-doc-mcp or a model, run the stub: the real API on port 8013, with
the forms from `tests/fixtures/forms.json` and a scripted LLM (its docstring says what it writes, and its `block`
and `reject` keywords).

```sh
uv run python tests/_stub_server.py
```

In bdc-assist-client, `VITE_SIDE_PANEL_URL=http://127.0.0.1:8013 npm run dev`. With bdc-assist's own stub
(`VITE_API_URL=http://127.0.0.1:8011`), its `get_help` keyword offers the Get Help form.

## Where the forms come from

bdc-llm's pages carry each form as a ```` ```form ```` YAML block. bdc-doc-builder ingests each block as a `form`
document, and bdc-doc-mcp's `GET /chunks?doc_type=form` lists them. This service fetches that list when first
needed and again every `FORMS_REFRESH_SECONDS` (600), one fetch at a time. Only the first load waits for it;
later fetches run in the background while the last list is served, so a hung doc-mcp holds up no request once
there's a list. A failed fetch keeps the last list and is tried again 30 s later at most, and so is an empty list;
an empty list never replaces one; a block that doesn't parse, or whose `url` isn't http(s), is logged and skipped.
So a form edited in bdc-llm reaches the panel after the next ingest, with no code change.

Each block becomes a definition (`side_panel/forms.py`):

```
FormDef   = {id, title, url, fields: [FormField]}
FormField = {name, label, kind, required, choices?, when?, personal?}
kind      = text | paragraph | date | number | checkbox | dropdown
when      = {field name: [choice, ...]}   # shown only while every named field has one of these values
```

- **id** is the page's file name (`get-help`), and **title** is the page title. When forms share a page name, the
  first by source path keeps it, the next gets its folder (`news-join`), and any more `-2`, `-3`.
- **Sections become fields.** A field's `sections` become fields right after it, each with a `when`. A `when`
  holds the values as the panel does: the field's exact choice, or `true` for a checkbox.
- **Field types map to kinds.** The export uses three type vocabularies (Freshdesk, HubSpot and plain HTML), all
  mapped to `kind`; an unknown type is text, with a warning in the log.
- **Values stay as written:** a choice `Yes` stays `Yes` and `010` stays `010` (no YAML booleans or numbers);
  choices are trimmed.
- **Placeholder choices are dropped:** a dropdown choice that only repeats its label.

### Personal and left-out fields (`side_panel/config.py`)

- **Personal fields** (`PERSONAL_FIELDS`; a placeholder, the name and email fields, until the real list is
  defined):
  - The panel shows them, the user fills them in by hand, and they go in the form link.
  - Their values never reach the LLM, nor do their names; it only gets their labels, as fields the user fills in.
  - Anything the LLM writes into them is dropped, and so are their values should a request carry them.
- **Left-out fields** (`LEFT_OUT_FIELDS`) are never in `/tools`: the user completes them on the real form.
  - The export already leaves most of these out on purpose, for example Get Help's consent box.
  - The list holds the one consent box the export does carry: the Costs form's terms agreement.

## When the chat offers a form

bdc-assist's `form_offer` step decides which answer gets a form's card, one at most; the web client shows it and
sends back the forms it was offered. This service lists the forms and drafts the one the user opens.

![When the chat offers a form](docs/form_offer.png)

Pastel red: an LLM call, with the prompt it uses. A refused question never gets there, and a rejected answer drops
the offer. Drawn by hand from [docs/form_offer.md](docs/form_offer.md)'s mermaid, which says how to redraw it.

## API

| Route | Body | Returns |
|---|---|---|
| `GET /health` | | `{status, forms}`: how many forms are loaded |
| `GET /tools` | | `{"form": [FormDef]}` |
| `POST /tools/form/{id}/open` | `{history: [{role: user\|assistant, content}], question}` | `{summary, values, reply, blocked}` |
| `POST /tools/form/{id}/chat` | `{values, edited, messages: [{role: user\|tool, text}], summary, question}` | `{values, reply, blocked}` |

- **`open`** drafts the form from the main chat (`history`, up to the answer that offered the form) and that
  answer's contextualized `question` (`null` from the header's Get help button). It also returns a `summary` of
  the main chat.
- **`chat`** takes over from there:
  - The client sends `summary` and `question` back each turn, never the main chat. The panel chat is its own
    conversation.
  - `messages` is the panel chat, ending with the user's new message.
  - `edited` lists the fields the user set by hand; the LLM is asked to leave them alone.
- **`values`** is `{name: value}` without personal fields, in both directions.
- **Stateless:** the client holds everything between turns.
- **Size caps,** generous: 20 000 characters a text (a message, a value, `summary`, `question`), 200 characters a
  field name, and 200 `values` or `edited` names. Beyond them, 422. A longer `history` or `messages` isn't an
  error: only its last 200 are used (in `messages`, the user's latest stays last).

Each turn drafts with one structured-output LLM call, with no tools (`side_panel/turn.py`, prompts in
`side_panel/prompts.yaml`). The server then checks what the LLM wrote:
- unknown and personal fields are dropped
- a dropdown value must be one of its choices (any case)
- a date must be `YYYY-MM-DD`, and a number plain decimal digits (`5000`, `-12.5`)
- a checkbox must be `true` or blank (`false`, `no` and `0` untick it)
- a value that doesn't fit its field keeps the old one
- fields the form wouldn't show for the new values are cleared

The request's own `values` go through the same checks first, and one that doesn't fit its field is dropped. So for
values that fit, a blocked turn changes nothing.

Guardrails, adapted from bdc-assist's BDC config (two more LLM calls at most, plain yes/no prompts: bdc-assist's
Decision-1 option isn't copied):
- **Input:** what's new in a turn is screened against BDC's usage policies, beside the drafting call, so it adds
  no wait. Questions about BDC and vague requests for help ("I need help") pass.
  - On chat: the user's latest message, with the `summary`, `question` and `values` the client sends back with
    it (the API is open, so the client could have written any of them). Earlier messages aren't screened again:
    each was screened as the latest, and the client keeps blocked exchanges in `messages`, so they'd block every
    later turn.
  - On open: `question` only. `history` went through bdc-assist's input guardrail, and it keeps the questions
    bdc-assist refused, which would block the form. An open with no question (the header's Get help) isn't
    screened.
- **Output:** every draft and revision is checked for what has no place in a help request (harmful or explicit
  content, poems, recipes, code, the helper's instructions) before it's returned. This adds one LLM round trip.
- A verdict in quotes, markdown or after `Answer:` is read as its yes or no. On input only yes blocks; on output
  anything but yes rejects.
- Neither sees a personal field.

Errors:
- **`blocked: true`:** the input screen blocked the turn, the output check rejected the draft, or the
  provider's content filter refused a call. The values are unchanged (on open: none) and the reply is canned.
- **404:** no such form.
- **422:** a malformed body, or one over the size caps.
- **503:** no forms loaded yet, or busy (`{"busy": true}` with `Retry-After`, at least 1 s and readable from a
  browser; `MAX_RUNNING_CHATS` / `MAX_WAITING_CHATS`). A client that hangs up gives up its place in line, or its
  turn and that turn's LLM calls (checked every second).
- **502:** the LLM provider failed; **500:** anything else. The `detail` names only the error's type. The error
  itself, which can name internal URLs, goes to the server's log.

## Settings

See `.env.example`:
- `DOC_MCP_URL`, `FORMS_REFRESH_SECONDS`
- the LLM: bdc-assist's `COMPLETION_*`, `OPENAI_API_KEY`, `AZURE_*`
- `CORS_ORIGINS`, `MAX_RUNNING_CHATS`, `MAX_WAITING_CHATS`, `LOG_LEVEL`
- `SIDE_PANEL_PORT`: the port, default 8012 (bdc-assist runs on 8010, bdc-doc-mcp on 8001). On another port,
  tell the others: the web client by `VITE_SIDE_PANEL_URL`, and bdc-assist by `SIDE_PANEL_URL` (its
  `demo_services` scripts read this `.env` and do both for what they start).
