"""FRIDAY chat store: create, resume, title, rename, delete, and order by recency."""

import time


def test_new_chat_is_saved_and_listed(friday):
    chat = friday.new_chat()

    rows = friday.list_saved_chats()

    assert [r["id"] for r in rows] == [chat["id"]]
    assert rows[0]["title"] == "New chat"


def test_messages_survive_save_and_load(friday):
    chat = friday.new_chat()
    chat["messages"] = [
        {"role": "user", "content": "explain eigenvectors"},
        {"role": "assistant", "content": "A vector that keeps its direction."},
    ]
    chat["title"] = friday.auto_title(chat["messages"])
    friday.save_chat(chat)

    loaded = friday.load_chat(chat["id"])

    assert [m["role"] for m in loaded["messages"]] == ["user", "assistant"]
    assert loaded["title"] == "explain eigenvectors"


def test_auto_title_truncates(friday):
    title = friday.auto_title([{"role": "user", "content": "a" * 120}])

    assert len(title) == 51  # 48 + "..."


def test_rename_chat(friday):
    chat = friday.new_chat()

    out = friday.rename_chat(chat["id"], "  Linear   algebra  ")

    assert out["title"] == "Linear algebra"
    assert friday.load_chat(chat["id"])["title"] == "Linear algebra"


def test_delete_chat(friday):
    chat = friday.new_chat()

    assert friday.delete_chat(chat["id"]) is True
    assert friday.load_chat(chat["id"]) is None
    assert friday.list_saved_chats() == []


def test_chats_are_listed_newest_first(friday):
    old = friday.new_chat("older")
    time.sleep(0.01)
    new = friday.new_chat("newer")

    assert [r["id"] for r in friday.list_saved_chats()] == [new["id"], old["id"]]


def test_search_chats_finds_resumed_conversation(friday):
    chat = friday.new_chat("Linear algebra")
    chat["messages"] = [
        {"role": "user", "content": "how do eigenvalues work"},
        {"role": "assistant", "content": "They scale an eigenvector."},
    ]
    friday.save_chat(chat)

    out = friday.search_chats("eigenvalues")

    assert "eigenvalues" in out
