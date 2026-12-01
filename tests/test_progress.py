import io
import json

import pytest

from alertgraph.progress import Progress, null_progress


class Tty(io.StringIO):
    """A StringIO that claims to be a terminal."""

    def isatty(self) -> bool:
        return True


def test_disabled_progress_writes_nothing():
    buf = io.StringIO()
    progress = Progress(enabled=False, stream=buf)
    with progress.task("work", 10) as task:
        task.update(10)
    progress.note("hello")
    assert buf.getvalue() == ""


def test_null_progress_is_disabled():
    assert null_progress().enabled is False


def test_redirected_output_is_one_line_per_task():
    buf = io.StringIO()
    progress = Progress(enabled=True, stream=buf)
    for label in ("first", "second"):
        with progress.task(label, 4) as task:
            for _ in range(4):
                task.update()
    lines = buf.getvalue().splitlines()
    assert len(lines) == 2
    assert "\r" not in buf.getvalue()
    assert lines[0].strip().startswith("first")
    assert "100%" in lines[0] and "4/4" in lines[0].replace(" ", "")


def test_terminal_output_redraws_one_line():
    buf = Tty()
    progress = Progress(enabled=True, stream=buf, min_interval=0.0)
    with progress.task("work", 3) as task:
        for _ in range(3):
            task.update()
    text = buf.getvalue()
    assert text.count("\r") > 1
    assert text.endswith("\n")
    assert text.count("\n") == 1


def test_task_without_total_shows_a_count():
    buf = io.StringIO()
    with Progress(enabled=True, stream=buf).task("reading") as task:
        task.set(45_544)
    line = buf.getvalue()
    assert "45,544" in line
    assert "%" not in line


def test_progress_never_exceeds_100_percent():
    buf = Tty()
    progress = Progress(enabled=True, stream=buf, min_interval=0.0)
    with progress.task("work", 2) as task:
        task.update(99)
    assert "100%" in buf.getvalue()
    assert "9900%" not in buf.getvalue()


def test_completion_fills_the_bar_even_if_undercounted():
    buf = io.StringIO()
    with Progress(enabled=True, stream=buf).task("work", 10) as task:
        task.update(3)
    assert "100%" in buf.getvalue()


def test_close_is_idempotent():
    buf = io.StringIO()
    task = Progress(enabled=True, stream=buf).task("work", 1)
    task.close()
    task.close()
    assert len(buf.getvalue().splitlines()) == 1


def test_iter_wraps_an_iterable():
    buf = io.StringIO()
    progress = Progress(enabled=True, stream=buf)
    assert list(progress.iter(range(5), "items")) == [0, 1, 2, 3, 4]
    assert "5/5" in buf.getvalue().replace(" ", "")


def test_a_closed_stream_does_not_raise():
    buf = io.StringIO()
    progress = Progress(enabled=True, stream=buf)
    buf.close()
    with progress.task("work", 3) as task:
        task.update(3)
    assert progress.enabled is False


def test_exception_inside_a_task_still_closes_it():
    buf = io.StringIO()
    progress = Progress(enabled=True, stream=buf)
    with pytest.raises(RuntimeError):
        with progress.task("work", 3) as task:
            task.update()
            raise RuntimeError("boom")
    assert buf.getvalue().splitlines()


# --- integration ----------------------------------------------------------
@pytest.fixture
def dataset(tmp_path):
    from tests.synthetic import chain

    records = chain(20, srcip="10.0.0.9")
    path = tmp_path / "alerts.json"
    path.write_text("\n".join(json.dumps(r) for r in records))
    return path


def test_pipeline_reports_each_phase(dataset, tmp_path):
    from alertgraph.pipeline import run, write_artifacts

    buf = io.StringIO()
    progress = Progress(enabled=True, stream=buf)
    result = run(dataset, presets=("minimal", "full"), progress=progress)
    write_artifacts(result, tmp_path / "out", make_plots=True, draw_examples=1,
                    run_name="demo", progress=progress)
    text = buf.getvalue()
    for phase in ("reading alerts", "extracting properties", "linking [minimal]",
                  "assembling [minimal]", "vectorising [minimal]", "linking [full]",
                  "rendering plots"):
        assert phase in text, f"missing phase: {phase}"


def test_pipeline_is_silent_without_progress(dataset, tmp_path, capsys):
    from alertgraph.pipeline import run, write_artifacts

    result = run(dataset, presets=("minimal",))
    write_artifacts(result, tmp_path / "out", make_plots=False, run_name="demo")
    captured = capsys.readouterr()
    assert captured.err == ""


def test_cli_quiet_suppresses_progress(dataset, tmp_path, capsys):
    from alertgraph.cli import main

    assert main(["build", str(dataset), "--out", str(tmp_path / "r"),
                 "--no-plots", "--quiet"]) == 0
    assert capsys.readouterr().err == ""
