import os
import subprocess
import sys

import pytest

from ppg2ecg.runlock import LOCK_NAME, run_lock


def test_lock_is_created_and_removed(tmp_path):
    with run_lock(tmp_path / "ck") as lock:
        assert lock.read_text() == str(os.getpid())
    assert not (tmp_path / "ck" / LOCK_NAME).exists()


def test_lock_removed_after_error(tmp_path):
    with pytest.raises(ValueError), run_lock(tmp_path):
        raise ValueError("boom")
    assert not (tmp_path / LOCK_NAME).exists()


def test_live_process_blocks_second_run(tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / LOCK_NAME).write_text(str(other.pid))
        with pytest.raises(RuntimeError, match="already running"), run_lock(tmp_path):
            pass
        assert (tmp_path / LOCK_NAME).read_text() == str(other.pid)  # untouched
    finally:
        other.kill()
        other.wait()


def test_stale_lock_is_replaced(tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (tmp_path / LOCK_NAME).write_text(str(dead.pid))
    with run_lock(tmp_path) as lock:
        assert lock.read_text() == str(os.getpid())


@pytest.mark.parametrize("content", ["", "garbage"])
def test_unreadable_lock_is_treated_as_stale(tmp_path, content):
    (tmp_path / LOCK_NAME).write_text(content)
    with run_lock(tmp_path) as lock:
        assert lock.read_text() == str(os.getpid())
