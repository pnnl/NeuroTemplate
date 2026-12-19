"""Preserve commands, paths and partial writes when wrapping terminal output."""

import io
import subprocess
import sys

from neurotemplate.common.terminal import WIDTH, FixedWidth, wrap_line

LONG = "word " * 30


def test_a_code_span_a_path_a_rewritten_line_and_a_traceback_link_stay_whole():
    command = "`nt model train --config custom`"
    for line in wrap_line(LONG + command):
        assert command in line or "`" not in line
    path = "/" + "x" * 100
    assert path in wrap_line(f"see {path} there")
    rewritten = "\r" + LONG
    assert wrap_line(rewritten) == [rewritten]
    link = f'  File "{path}", line 12, in main'
    assert wrap_line(link) == [link]


def test_the_stream_wraps_whole_lines_and_passes_a_partial_one_at_a_flush():
    out = io.StringIO()
    stream = FixedWidth(out)
    stream.write(LONG)
    assert out.getvalue() == ""              # held until its newline
    stream.write("\nepoch 1")
    stream.flush()                           # a line rewritten in place still shows
    assert all(len(line) <= WIDTH for line in out.getvalue().splitlines())
    assert out.getvalue().endswith("\nepoch 1")


def test_a_setup_mistake_prints_the_message_without_a_traceback(tmp_path):
    done = subprocess.run([sys.executable, "-c", "from neurotemplate.cli import run; run()",
                           "model", "train", "--config", "nowhere"],
                          capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode != 0
    assert "Traceback" not in done.stderr and done.stderr.strip(), done.stderr
