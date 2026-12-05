"""DATA-1/2/3: edits must not rewrite line endings, corrupt encodings, or read binaries."""


def test_lf_file_stays_lf(jarvis, tmp_path):
    p = tmp_path / "script.sh"
    p.write_bytes(b"#!/bin/sh\necho one\n")
    assert jarvis.read_text(p) == "#!/bin/sh\necho one\n"
    jarvis.write_text_preserve(p, "#!/bin/sh\necho two\n")
    assert p.read_bytes() == b"#!/bin/sh\necho two\n"


def test_crlf_file_stays_crlf(jarvis, tmp_path):
    p = tmp_path / "windows.txt"
    p.write_bytes(b"one\r\ntwo\r\n")
    assert jarvis.read_text(p) == "one\ntwo\n"
    jarvis.write_text_preserve(p, "one\nthree\n")
    assert p.read_bytes() == b"one\r\nthree\r\n"


def test_cp1252_round_trip(jarvis, tmp_path):
    p = tmp_path / "latin.txt"
    p.write_bytes(b"caf\xe9\n")
    assert jarvis.read_text(p) == "caf\xe9\n"
    jarvis.write_text_preserve(p, "caf\xe9!\n")
    assert p.read_bytes() == b"caf\xe9!\n"


def test_utf8_bom_round_trip(jarvis, tmp_path):
    p = tmp_path / "bom.txt"
    p.write_bytes(b"\xef\xbb\xbfhello\n")
    assert jarvis.read_text(p) == "hello\n"
    jarvis.write_text_preserve(p, "hello world\n")
    assert p.read_bytes() == b"\xef\xbb\xbfhello world\n"


def test_binary_detection_and_read_file(jarvis, tmp_path):
    p = tmp_path / "doc.pdf"
    p.write_bytes(b"%PDF-1.4\x00\x01\x02binary")
    assert jarvis.is_binary_file(p) is True
    out = jarvis.read_file(p)
    assert out.startswith("ERROR:") and "binary" in out


def test_replace_lines_only_changes_intended_line(jarvis, tmp_path):
    p = tmp_path / "keep.txt"
    p.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
    jarvis.state["root"] = tmp_path
    out = jarvis.replace_lines(str(p), 2, 2, "BETA")
    assert out.startswith("OK:")
    assert p.read_bytes() == b"alpha\r\nBETA\r\ngamma\r\n"
