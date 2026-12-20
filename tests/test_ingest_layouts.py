"""Preference and feedback records, and the Alpaca, ShareGPT and OpenAI layouts (SPEC §5, I13–I14)."""

import json

import pytest

from llmframework.census import count_tokens
from llmframework.ingest import Source, convert, read_records, record_kind, record_text
from llmframework.manifest import verify_manifest

USER = {"role": "user", "content": "what is two plus two?"}
REPLY = {"role": "assistant", "content": "four"}


def ingest(tmp_path, rows, name="data.jsonl", **source):
    """Convert one file; returns (record contents, {locator: reason})."""
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    path = raw / name
    if isinstance(rows, str):
        path.write_text(rows, encoding="utf-8")
    elif name.endswith(".jsonl"):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    else:
        path.write_text(json.dumps(rows), encoding="utf-8")
    out = tmp_path / f"out-{name}"
    report = convert([Source(path, license="CC-BY-4.0", **source)], out)
    verify_manifest(report.manifest, out)
    records = [{key: value for key, value in record.items() if key not in ("id", "source")}
               for record in read_records(report.manifest, out)]  # fmt: skip
    return records, {r.locator: r.reason for r in report.rejections}


# ------------------------------------------------------------------ the canonical fields


def test_a_preference_is_a_prompt_with_a_chosen_and_a_rejected_reply(tmp_path):
    """I14"""
    records, rejections = ingest(tmp_path, [{"messages": [USER], "chosen": "four", "rejected": "five"}])
    assert records == [{"messages": [USER], "chosen": "four", "rejected": "five"}] and rejections == {}
    assert record_kind(records[0]) == "preference"
    assert record_text(records[0]) == "what is two plus two?\nfour\nfive"


def test_feedback_is_a_conversation_with_a_verdict(tmp_path):
    """I14"""
    records, rejections = ingest(tmp_path, [{"messages": [USER, REPLY], "label": True},
                                            {"messages": [USER, REPLY], "label": False}])  # fmt: skip
    assert [record["label"] for record in records] == [True, False] and rejections == {}
    assert record_kind(records[0]) == "feedback"


def test_record_kinds():
    assert record_kind({"text": "a"}) == "text"
    assert record_kind({"messages": [USER, REPLY]}) == "conversation"


@pytest.mark.parametrize(
    "row, reason",
    [
        ({"messages": [USER], "chosen": "four"}, "missing_field"),  # half a preference
        ({"messages": [USER], "chosen": "four", "rejected": ""}, "missing_field"),
        ({"messages": [USER], "chosen": "four", "rejected": 5}, "missing_field"),
        ({"messages": [USER, REPLY], "label": "yes"}, "missing_field"),  # a verdict is true or false
        ({"messages": [USER], "chosen": "four", "rejected": "five", "label": True}, "ambiguous_record"),
    ],
)
def test_a_half_stated_preference_is_rejected_not_read_as_a_conversation(tmp_path, row, reason):
    """I14: dropping the extra field would train on something the data does not say."""
    records, rejections = ingest(tmp_path, [row])
    assert records == [] and rejections == {None: reason}


def test_a_mapping_names_the_preference_fields_and_ignores_the_rest(tmp_path):
    """I5: with a mapping, only the fields it names are read."""
    row = {"dialogue": [USER], "better": "four", "worse": "five", "label": "unrelated"}
    records, _ = ingest(tmp_path, [row], mapping={"messages": "dialogue", "chosen": "better", "rejected": "worse"})
    assert records == [{"messages": [USER], "chosen": "four", "rejected": "five"}]
    records, _ = ingest(tmp_path, [row], name="plain.jsonl", mapping={"messages": "dialogue"})
    assert records == [{"messages": [USER]}]


def test_a_null_field_is_a_field_that_is_not_there(tmp_path):
    records, _ = ingest(tmp_path, [{"messages": [USER, REPLY], "chosen": None, "rejected": None, "label": None}])
    assert records == [{"messages": [USER, REPLY]}]


def test_the_token_census_counts_both_replies_of_a_preference(tmp_path):
    out = tmp_path / "out"
    raw = tmp_path / "pairs.jsonl"
    raw.write_text(json.dumps({"messages": [USER], "chosen": "four", "rejected": "five or six"}) + "\n", encoding="utf-8")
    manifest = convert([Source(raw, license="CC-BY-4.0")], out).manifest
    census = count_tokens(manifest, out, count=lambda text: len(text.split()), tokenizer_sha256="0" * 64)
    assert sum(census.tokens.values()) == len("what is two plus two? four five or six".split())


# ------------------------------------------------------------------ Alpaca


def test_alpaca_rows_become_conversations(tmp_path):
    """I13"""
    rows = [
        {"instruction": "Add.", "input": "2 + 2", "output": "4"},
        {"instruction": "Say hello.", "input": "", "output": "hello", "system": "Be brief.",
         "history": [["Hi", "Hello."], ["How are you?", "Well."]]},
    ]  # fmt: skip
    records, rejections = ingest(tmp_path, rows, name="alpaca.json", format="alpaca")
    assert rejections == {}
    assert records[0] == {"messages": [{"role": "user", "content": "Add.\n2 + 2"}, {"role": "assistant", "content": "4"}]}
    assert [m["role"] for m in records[1]["messages"]] == ["system", "user", "assistant", "user", "assistant", "user", "assistant"]
    assert records[1]["messages"][-2:] == [{"role": "user", "content": "Say hello."}, {"role": "assistant", "content": "hello"}]


def test_alpaca_preferences_and_feedback(tmp_path):
    """I13, I14"""
    rows = [
        {"instruction": "Add 2 and 2.", "chosen": "4", "rejected": "5"},
        {"instruction": "Add 2 and 3.", "output": ["5", "6"]},  # the older layout: [better, worse]
        {"instruction": "Add 2 and 4.", "output": "6", "label": True},
    ]
    records, rejections = ingest(tmp_path, rows, format="alpaca")
    assert rejections == {}
    assert [record_kind(record) for record in records] == ["preference", "preference", "feedback"]
    assert records[0] == {"messages": [{"role": "user", "content": "Add 2 and 2."}], "chosen": "4", "rejected": "5"}
    assert (records[1]["chosen"], records[1]["rejected"]) == ("5", "6")
    assert records[2]["messages"][-1] == {"role": "assistant", "content": "6"} and records[2]["label"] is True


@pytest.mark.parametrize(
    "row, reason",
    [
        ({"input": "2 + 2", "output": "4"}, "missing_field"),  # no instruction
        ({"instruction": "Add."}, "missing_field"),  # nothing to learn
        ({"instruction": "Add.", "output": "4", "history": [["only one side"]]}, "missing_field"),
        ({"instruction": "Add.", "output": "4", "chosen": "4", "rejected": "5"}, "ambiguous_record"),
        ({"instruction": "Add.", "output": ["4", "5", "6"]}, "missing_field"),
    ],
)
def test_an_alpaca_row_that_does_not_say_enough_is_rejected(tmp_path, row, reason):
    records, rejections = ingest(tmp_path, [row], format="alpaca")
    assert records == [] and rejections == {None: reason}


def test_a_mapping_renames_the_fields_of_a_layout(tmp_path):
    """I13: the other fields keep their names."""
    rows = [{"question": "Add 2 and 2.", "output": "4"}]
    records, _ = ingest(tmp_path, rows, format="alpaca", mapping={"instruction": "question"})
    assert records[0]["messages"][0]["content"] == "Add 2 and 2."


def test_an_alpaca_table_is_read_by_its_columns(tmp_path):
    """I9, I13: an empty cell is a field that is not there."""
    table = "instruction,input,output\nAdd.,2 + 2,4\nSay hello.,,hello\n"
    records, rejections = ingest(tmp_path, table, name="alpaca.csv", format="alpaca")
    assert rejections == {}
    assert [record["messages"][0]["content"] for record in records] == ["Add.\n2 + 2", "Say hello."]
    _, rejections = ingest(tmp_path, "question,answer\na,b\n", name="other.csv", format="alpaca")
    assert rejections == {None: "missing_field"}


# ------------------------------------------------------------------ ShareGPT and OpenAI


def test_sharegpt_conversations_are_read_with_their_roles_renamed(tmp_path):
    """I13"""
    rows = [
        {"conversations": [{"from": "system", "value": "Be brief."}, {"from": "human", "value": "Hi"},
                           {"from": "gpt", "value": "Hello."}]},
        {"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello."}], "system": "Be kind."},
        {"conversations": [{"from": "human", "value": "Hi"}],
         "chosen": {"from": "gpt", "value": "Hello."}, "rejected": {"from": "gpt", "value": "Go away."}},
        {"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Go away."}], "label": False},
    ]  # fmt: skip
    records, rejections = ingest(tmp_path, rows, name="sharegpt.json", format="sharegpt")
    assert rejections == {}
    assert [m["role"] for m in records[0]["messages"]] == ["system", "user", "assistant"]
    assert records[1]["messages"][0] == {"role": "system", "content": "Be kind."}
    assert (records[2]["chosen"], records[2]["rejected"]) == ("Hello.", "Go away.")
    assert [record_kind(record) for record in records] == ["conversation", "conversation", "preference", "feedback"]


@pytest.mark.parametrize(
    "row, reason",
    [
        ({"conversations": [{"from": "human", "value": "Hi"}, {"from": "function_call", "value": "{}"}]}, "unsupported_role"),
        ({"conversations": [{"role": "user", "content": "Hi"}]}, "missing_field"),  # not ShareGPT's keys
        ({"conversations": []}, "missing_field"),
        ({"messages": [USER, REPLY]}, "missing_field"),
        ({"conversations": [{"from": "human", "value": "Hi"}],
          "chosen": {"from": "human", "value": "a"}, "rejected": {"from": "gpt", "value": "b"}}, "missing_field"),
    ],
)
def test_a_sharegpt_row_that_cannot_be_read_is_rejected(tmp_path, row, reason):
    records, rejections = ingest(tmp_path, [row], format="sharegpt")
    assert records == [] and rejections == {None: reason}


def test_openai_messages_are_the_canonical_layout_without_text(tmp_path):
    """I13"""
    rows = [
        {"messages": [USER, REPLY]},
        {"messages": [USER], "chosen": {"role": "assistant", "content": "four"}, "rejected": "five"},
        {"text": "not a conversation"},
    ]
    records, rejections = ingest(tmp_path, rows, format="openai")
    assert records == [{"messages": [USER, REPLY]}, {"messages": [USER], "chosen": "four", "rejected": "five"}]
    assert rejections == {"line 3": "missing_field"}


def test_an_unknown_layout_is_an_error_before_anything_is_written(tmp_path):
    raw = tmp_path / "data.jsonl"
    raw.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown format"):
        convert([Source(raw, license="CC-BY-4.0", format="chatml")], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_layout_is_never_guessed(tmp_path):
    """I5: Alpaca's fields mean nothing until the source says the file is Alpaca."""
    records, rejections = ingest(tmp_path, [{"instruction": "Add.", "output": "4"}])
    assert records == [] and rejections == {None: "missing_mapping"}
