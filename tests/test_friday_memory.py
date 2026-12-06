"""FRIDAY memory: add, dedupe, retrieve, forget, and migrate the old bullet file."""


def test_memory_add_and_search(friday):
    friday.memory_add("User is studying linear algebra", tags=["study"])
    friday.memory_add("User prefers tea over coffee", tags=["preference"])

    hits = friday.memory_search("what do I drink")

    assert hits and "tea" in hits[0]["text"]


def test_near_duplicate_updates_instead_of_piling_up(friday):
    friday.memory_add("User prefers dark mode")
    friday.memory_add("User prefers dark mode.")

    assert len(friday.memory_all()) == 1


def test_forget_by_text(friday):
    friday.memory_add("User has a cat named Miso")

    out = friday.memory_forget("Miso")

    assert "Forgot" in out
    assert not any("Miso" in m["text"] for m in friday.memory_all())


def test_old_memory_md_is_migrated(friday):
    friday.MEMORY_FILE.write_text("# Working Memory\n- User: Sam\n- Likes maths\n", encoding="utf-8")

    items = friday.memory_all()

    assert any("Sam" in m["text"] for m in items)
    assert any("maths" in m["text"] for m in items)


def test_memory_context_is_bounded(friday):
    for i in range(40):
        body = " ".join(f"w{i}x{j}" for j in range(30))
        friday.memory_add(f"alpha{i} {body}")

    block = friday.memory_context("alpha3", budget=400)

    assert len(block) <= 400
    assert "alpha3" in block


def test_search_chats_reads_saved_json(friday):
    friday.CHATS_DIR.mkdir(parents=True)
    (friday.CHATS_DIR / "c1.json").write_text(
        '{"id":"c1","title":"Algebra","messages":['
        '{"role":"user","content":"explain eigenvalues please"},'
        '{"role":"assistant","content":"An eigenvector stays on its span."}]}',
        encoding="utf-8")

    out = friday.search_chats("eigenvalues")

    assert "Algebra" in out and "eigenvalues" in out
