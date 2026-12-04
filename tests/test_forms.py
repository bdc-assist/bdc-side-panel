import asyncio
import json
from pathlib import Path

import httpx
import pytest

from side_panel.forms import FormStore, NoForms, to_forms

CHUNKS = json.loads((Path(__file__).parent / "fixtures" / "forms.json").read_text(encoding="utf-8"))
FORMS = {f["id"]: f for f in to_forms(CHUNKS)}


def field(form, name):
    return next(f for f in FORMS[form]["fields"] if f["name"] == name)


def test_five_forms_by_page():
    assert set(FORMS) == {"get-help", "contact-bdc", "costs", "publication-submission", "stay-connected"}
    assert FORMS["get-help"]["title"] == "Get Help"
    assert FORMS["get-help"]["url"] == "https://biodatacatalyst.nhlbi.nih.gov/help/get-help/"


def test_sections_follow_their_field_with_when():
    names = [f["name"] for f in FORMS["get-help"]["fields"]]
    assert names[names.index("ticket_type") + 1] == "cf_paper_title_or_working_title"
    assert field("get-help", "cf_journal_name")["when"] == {"ticket_type": ["Publishing Research"]}
    assert "when" not in field("get-help", "cf_subject")
    assert "sections" not in field("get-help", "ticket_type")


def test_placeholder_choice_dropped():
    choices = field("get-help", "ticket_type")["choices"]
    assert choices[0] == "Exploring/Accessing BDC-hosted Data" and len(choices) == 12


def test_every_export_type_has_a_kind(caplog):
    kinds = {f["kind"] for form in FORMS.values() for f in form["fields"]}
    assert kinds <= {"text", "paragraph", "date", "number", "checkbox", "dropdown"}
    assert field("costs", "cf_cloud_credits_estimated_need")["kind"] == "number"
    assert field("costs", "cf_cloud_credits_support_during_course_from_bdc")["kind"] == "checkbox"
    assert field("get-help", "cf_expected_date_of_publication_if_known")["kind"] == "date"
    assert field("contact-bdc", "select_type_of_contact")["kind"] == "dropdown"
    assert field("get-help", "cf_submitted_description")["kind"] == "paragraph"
    assert field("get-help", "cf_subject")["kind"] == "text" and field("get-help", "cf_subject")["required"] is True
    to_forms(CHUNKS)
    assert "unknown field type" not in caplog.text  # every type the five forms use today is known


def test_unknown_type_is_text_with_a_warning(caplog):
    [form] = to_forms([{"content": "url: https://a/\nfields:\n  - {name: x, label: X, type: custom_slider}",
                        "metadata": {"source": "a.md#form", "title": "A"}}])
    assert form["fields"] == [{"name": "x", "label": "X", "kind": "text", "required": False}]
    assert "custom_slider" in caplog.text


def test_consent_box_left_out_other_checkboxes_kept():
    names = {f["name"] for f in FORMS["costs"]["fields"]}
    assert "cf_by_submitting_this_form_i_agree_to_the_terms_and_conditions_of_this_offering" not in names
    assert "cf_cloud_credits_certify_insufficient_funding" in names


def test_personal_fields_flagged():
    assert field("get-help", "requester")["personal"] is True
    assert field("stay-connected", "email")["personal"] is True
    assert "personal" not in field("get-help", "cf_subject")


def test_a_bad_block_is_skipped_not_fatal(caplog):
    forms = to_forms([{"content": "url: [", "metadata": {"source": "x.md#form", "title": "X"}}, *CHUNKS])
    assert len(forms) == 5 and "x.md#form" in caplog.text


def test_clashing_ids_get_their_folder():
    a = {"content": "url: https://a/\nfields: []", "metadata": {"source": "help/join.md#form", "title": "A"}}
    b = {"content": "url: https://b/\nfields: []", "metadata": {"source": "news/join.md#form", "title": "B"}}
    assert [f["id"] for f in to_forms([a, b])] == ["join", "news-join"]


def test_every_clash_gets_an_id_of_its_own_whatever_the_order():
    # found by review: three forms on one page shared an id, and a page at the root got "-p"
    def chunk(source, url):
        return {"content": f"url: {url}\nfields: []", "metadata": {"source": source}}
    chunks = [chunk("p.md#form", "https://4/"), chunk("a/p.md#form", "https://1/"), chunk("a/p.md#form", "https://2/"),
              chunk("a/p.md#form", "https://3/"), chunk("p.md#form", "https://5/")]
    ids = {f["url"]: f["id"] for f in to_forms(chunks)}
    assert ids == {"https://1/": "p", "https://2/": "a-p", "https://3/": "a-p-2", "https://4/": "p-2",
                   "https://5/": "p-3"}
    # in any order, the root page's forms come after a/p.md's (by source): "p" stays with a/p.md
    assert {f["id"] for f in to_forms(chunks[::-1]) if f["url"] in ("https://4/", "https://5/")} == {"p-2", "p-3"}


def test_a_chunk_without_metadata_is_skipped_not_fatal(caplog):
    # found by review: it raised inside the except and failed the whole refresh
    forms = to_forms([*CHUNKS, {"content": "url: https://x/\nfields: []", "metadata": None}])
    assert len(forms) == 5 and "skipped" in caplog.text


def test_yaml_scalars_stay_as_written():
    # latent, found by review: Yes became "True", 010 became "8", a checkbox's section never showed and
    # required: 'false' was read as true
    from side_panel.turn import check

    [form] = to_forms([{"content": "url: https://x/\nfields:\n"
                        " - {name: d, label: D, type: custom_dropdown, choices: [Yes, No, 010, 'Trail ']}\n"
                        " - name: c\n   type: custom_checkbox\n   sections:\n"
                        "    - choices: [True]\n      fields: [{name: cs, type: custom_text}]\n"
                        " - {name: r, type: custom_text, required: 'false'}\n"
                        " - {name: q, type: custom_text, required: yes}",
                        "metadata": {"source": "x.md#form"}}])
    d, _, cs, r, q = form["fields"]
    assert d["choices"] == ["Yes", "No", "010", "Trail"]
    assert cs["when"] == {"c": ["true"]} and check(form, {}, {"c": "true", "cs": "x"}) == {"c": "true", "cs": "x"}
    assert r["required"] is False and q["required"] is True


def test_a_url_that_isnt_http_is_skipped(caplog):
    # the url becomes the panel's link
    bad = [{"content": f"url: '{u}'\nfields: []", "metadata": {"source": f"{n}.md#form"}}
           for n, u in enumerate(["javascript:alert(1)", "data:text/html,x", "//evil/", " "])]
    assert to_forms(bad) == [] and "0.md#form skipped" in caplog.text
    assert to_forms([{"content": "url: ' HTTPS://a/ '\nfields: []", "metadata": {"source": "a.md"}}])[0]["url"] \
        == "HTTPS://a/"


def test_store_recovers_and_keeps_last_good():
    calls = []

    async def fetch(url):
        calls.append(url)
        if len(calls) in (1, 3):
            raise httpx.ConnectError("down")
        return CHUNKS

    async def main():
        store = FormStore("http://mcp", refresh=0, fetch=fetch)
        with pytest.raises(NoForms):
            await store.forms()  # down, nothing yet
        assert len(await store.forms()) == 5  # up: loaded without a restart
        assert len(await store.forms()) == 5  # served while the refresh runs in the background
        await store._task  # the refresh fails: last good kept
        assert len(calls) == 3 and len(await store.forms()) == 5
        assert (await store.get("costs"))["id"] == "costs"
        assert await store.get("nope") is None
    asyncio.run(main())
    assert calls[0] == "http://mcp"


def test_a_failed_fetch_waits_before_trying_again(monkeypatch):
    # a hung or down doc-mcp would otherwise cost every request its timeout (and bdc-assist's offer its 3 s)
    from types import SimpleNamespace

    from side_panel import forms as forms_module

    now, calls = [1000.0], []
    monkeypatch.setattr(forms_module, "time", SimpleNamespace(monotonic=lambda: now[0]))

    async def fetch(url):
        calls.append(url)
        if len(calls) == 1:
            raise httpx.ConnectError("down")
        return CHUNKS

    store = FormStore("http://mcp", refresh=600, fetch=fetch)
    with pytest.raises(NoForms):
        asyncio.run(store.forms())
    with pytest.raises(NoForms):
        asyncio.run(store.forms())  # within the wait: not tried again
    assert len(calls) == 1
    now[0] += forms_module.RETRY_SECONDS
    assert len(asyncio.run(store.forms())) == 5 and len(calls) == 2


def test_an_empty_list_doesnt_replace_the_forms():
    # doc-mcp answering [] (its DB reset, or mid-ingest) would empty the panel until the next refresh
    results = [CHUNKS, []]

    async def fetch(url):
        return results.pop(0)

    async def main():
        store = FormStore("http://mcp", refresh=0, fetch=fetch)
        assert len(await store.forms()) == 5
        await store.forms()
        await store._task  # the refresh got []
        assert not results and len(await store.forms()) == 5
    asyncio.run(main())


def test_an_empty_first_list_is_tried_again_soon(monkeypatch):
    # found by review: an empty first list (doc-mcp mid-ingest) was kept for the whole refresh interval
    from types import SimpleNamespace

    from side_panel import forms as forms_module

    now = [1000.0]
    monkeypatch.setattr(forms_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    results = [[], CHUNKS]

    async def fetch(url):
        return results.pop(0)

    async def main():
        store = FormStore("http://mcp", refresh=600, fetch=fetch)
        assert await store.forms() == []
        now[0] += forms_module.RETRY_SECONDS
        await store.forms()
        await store._task
        assert len(await store.forms()) == 5
    asyncio.run(main())


def test_one_fetch_at_a_time_and_only_the_first_load_waits(monkeypatch):
    # found by review: 20 requests at once fetched 20 times, and with a list loaded each one still waited out a hung
    # doc-mcp's 10 s timeout, longer than bdc-assist's form_offer waits for GET /tools (3 s)
    from types import SimpleNamespace

    from side_panel import forms as forms_module

    now, calls = [1000.0], []
    monkeypatch.setattr(forms_module, "time", SimpleNamespace(monotonic=lambda: now[0]))

    async def fetch(url):
        calls.append(url)
        await asyncio.sleep(0.05 if len(calls) == 1 else 3600)  # then doc-mcp hangs
        return CHUNKS

    async def main():
        store = FormStore("http://mcp", refresh=600, fetch=fetch)
        lists = await asyncio.wait_for(asyncio.gather(*[store.forms() for _ in range(20)]), 1)
        assert len(calls) == 1 and all(len(f) == 5 for f in lists)
        now[0] += 600
        lists = await asyncio.wait_for(asyncio.gather(*[store.forms() for _ in range(20)]), 1)
        await asyncio.sleep(0.01)
        assert len(calls) == 2 and all(len(f) == 5 for f in lists)  # one refresh, in the background
        store._task.cancel()
    asyncio.run(main())


def test_store_waits_out_its_refresh_interval():
    calls = []

    async def fetch(url):
        calls.append(url)
        return CHUNKS

    store = FormStore("http://mcp", refresh=600, fetch=fetch)
    asyncio.run(store.forms())
    asyncio.run(store.forms())
    assert len(calls) == 1
