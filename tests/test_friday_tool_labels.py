"""Tool results must say which file they came from, and must not lie about length.

Bugs these pin down:
  * nine PDF reads in one turn arrived as nine identical-looking 6,000-char
    blobs with no filename, so the model guessed topics from the filenames and
    invented "KBR = Key Block Registers";
  * read_file() returned the first 6,000 chars of a 40,000 char PDF, which the
    model reported as a summary of "every file".
"""


class TestLabelResult:
    def test_a_file_read_names_the_file(self, friday):
        out = friday.label_result(
            "read_file", {"path": r"C:\notes\unit 1b.pdf"}, "[p1]\nADDERS")

        assert "unit 1b.pdf" in out
        assert out.index("unit 1b.pdf") < out.index("ADDERS")

    def test_a_search_names_the_query(self, friday):
        out = friday.label_result("search_docs", {"query": "booth algorithm"}, "1. unit 1a.pdf")

        assert "booth algorithm" in out

    def test_a_command_names_the_command(self, friday):
        out = friday.label_result("run_command", {"command": "dir"}, "file.txt")

        assert "dir" in out

    def test_an_argless_tool_still_gets_a_header(self, friday):
        out = friday.label_result("body_status", {}, "battery 80%")

        assert out.startswith("[")
        assert "battery 80%" in out

    def test_the_body_is_left_byte_identical(self, friday):
        body = "[p1]\n  spaces kept\n\ttab kept"

        out = friday.label_result("read_file", {"path": "x.pdf"}, body)

        assert out.endswith(body)

    def test_a_long_path_is_not_allowed_to_eat_the_budget(self, friday):
        out = friday.label_result(
            "read_file", {"path": "C:\\" + "deep\\" * 200 + "f.pdf"}, "body")

        assert len(out.splitlines()[0]) <= 300
        assert "f.pdf" in out


class TestCondensePages:
    def _pages(self, n=20, per=2000):
        return [(i, "P%d " % i + "x" * per) for i in range(1, n + 1)]

    def test_every_page_is_represented(self, friday):
        out = friday.condense_pages(self._pages(), budget=3000)

        for i in range(1, 21):
            assert "P%d " % i in out, f"page {i} vanished"

    def test_the_output_fits_the_budget(self, friday):
        out = friday.condense_pages(self._pages(), budget=3000)

        assert len(out) <= 3600

    def test_short_material_is_returned_whole(self, friday):
        pages = [(1, "small"), (2, "also small")]

        out = friday.condense_pages(pages, budget=3000)

        assert "small" in out and "also small" in out
        assert "truncated" not in out

    def test_truncation_is_announced_with_the_real_size(self, friday):
        pages = self._pages()
        total = sum(len(t) for _, t in pages)

        out = friday.condense_pages(pages, budget=1000)

        assert "truncated" in out
        assert str(total) in out

    def test_an_empty_document_is_not_an_error(self, friday):
        assert friday.condense_pages([], budget=1000) == ""


class TestToolBudget:
    def test_the_budget_is_big_enough_to_read_a_real_document(self, friday):
        # A study PDF is tens of thousands of chars; 6,000 was never enough.
        assert friday.MAX_TOOL_CHARS >= 24000


class TestTidyPdfText:
    def test_one_token_per_line_is_joined_back_into_a_sentence(self, friday):
        raw = "A\n0\n0\n1\n1\nB\n0\n1\n0\n1\n"

        out = friday.tidy_pdf_text(raw)

        assert "A 0 0 1 1 B 0 1 0 1" in " ".join(out.split())

    def test_real_paragraphs_are_left_alone(self, friday):
        raw = ("Parallel adders are digital circuits that compute the addition of\n"
               "variable binary strings of equivalent or different size.\n")

        out = friday.tidy_pdf_text(raw)

        assert out.count("\n") <= 1

    def test_page_markers_are_preserved(self, friday):
        raw = "[p1]\nADDERS\n\n[p2]\nCircuits"

        out = friday.tidy_pdf_text(raw)

        assert "[p1]" in out and "[p2]" in out
