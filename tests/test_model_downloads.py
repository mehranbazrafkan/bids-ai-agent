"""Tests for model downloads: what counts as local, and the fetch job.

``is_downloaded`` reads the standard huggingface_hub cache layout -- one
``models--<org>--<name>`` folder per model, ``refs`` pointing at a
revision, ``snapshots`` holding the files, ``blobs`` holding the bytes.
A model copied in by hand must count as downloaded, and a half-fetched
download must not. ``start`` answers immediately and reports progress in
bytes; it never blocks on the fetch.
"""

import shutil
import time

import model_downloads
import pytest


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch, tmp_path):
    """The download state is module-global; every test starts idle and
    leaves nothing behind. The cache directory is pointed at a fresh
    tmp layout so no test reads or writes the real one."""
    monkeypatch.setattr(model_downloads, "_STATE", {
        "name": "", "status": "idle", "downloaded_bytes": 0,
        "total_bytes": None, "error": "", "started": 0.0, "finished": 0.0,
    })
    monkeypatch.setattr(model_downloads, "_THREAD", None)
    monkeypatch.setattr(model_downloads, "cache_dir", lambda: tmp_path / "hub")
    model_downloads._CANCEL.clear()


def _make_model(tmp_path, name="Qwen/Qwen3-1.7B", *, revision="abc123",
                files=("config.json", "model.safetensors"), incomplete=False):
    """A synthetic cache folder in the standard HF layout."""
    root = tmp_path / "hub"
    repo = root / f"models--{name.replace('/', '--')}"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(revision, encoding="utf-8")
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for filename in files:
        target = snapshot / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * 10)
    if incomplete:
        blobs = repo / "blobs"
        blobs.mkdir(parents=True)
        (blobs / "deadbeef.incomplete").write_bytes(b"partial")
    return root


# ---------------------------------------------------------------------------
# What counts as local
# ---------------------------------------------------------------------------

class TestIsDownloaded:
    def test_a_complete_cache_folder_counts(self, tmp_path):
        root = _make_model(tmp_path)
        assert model_downloads.is_downloaded("Qwen/Qwen3-1.7B", root=root)

    def test_a_missing_folder_does_not(self, tmp_path):
        assert not model_downloads.is_downloaded("Qwen/Qwen3-1.7B",
                                                 root=tmp_path)

    def test_no_refs_means_not_ready(self, tmp_path):
        root = _make_model(tmp_path)
        shutil.rmtree(root / "models--Qwen--Qwen3-1.7B" / "refs")
        assert not model_downloads.is_downloaded("Qwen/Qwen3-1.7B", root=root)

    def test_an_empty_snapshot_does_not_count(self, tmp_path):
        root = _make_model(tmp_path, files=())
        assert not model_downloads.is_downloaded("Qwen/Qwen3-1.7B", root=root)

    def test_an_interrupted_download_does_not_count(self, tmp_path):
        """A half-fetched fetch leaves ``*.incomplete`` blobs behind;
        that model is not ready to use."""
        root = _make_model(tmp_path, incomplete=True)
        assert not model_downloads.is_downloaded("Qwen/Qwen3-1.7B", root=root)

    def test_the_folder_spelling_matches_the_hub_layout(self, tmp_path):
        root = _make_model(tmp_path, name="MehranBazrafkan/gemma-3-270m-it-bids-finetuned")
        assert model_downloads.is_downloaded(
            "MehranBazrafkan/gemma-3-270m-it-bids-finetuned", root=root)

    def test_downloaded_bytes_counts_the_blobs(self, tmp_path):
        root = _make_model(tmp_path)
        blobs = (root / "models--Qwen--Qwen3-1.7B" / "blobs")
        blobs.mkdir(parents=True)
        (blobs / "aaaa").write_bytes(b"z" * 1000)
        assert model_downloads.downloaded_bytes("Qwen/Qwen3-1.7B",
                                                root=root) == 1000

    def test_downloaded_bytes_of_nothing_is_zero(self, tmp_path):
        assert model_downloads.downloaded_bytes("Qwen/Qwen3-1.7B",
                                                root=tmp_path) == 0


# ---------------------------------------------------------------------------
# The fetch job
# ---------------------------------------------------------------------------

class TestStart:
    def test_start_never_blocks_and_reports_progress(self, tmp_path, monkeypatch):
        """start() must answer before the fetch finishes: the client
        polls for progress instead of waiting out a multi-GB download."""
        root = tmp_path / "hub"
        monkeypatch.setattr(model_downloads, "total_bytes", lambda name: 40)

        def fake_fetch(name):
            time.sleep(0.2)
            blob = (root / "models--Qwen--Qwen3-1.7B" / "blobs")
            blob.mkdir(parents=True, exist_ok=True)
            (blob / "bbbb").write_bytes(b"z" * 40)

        monkeypatch.setattr(model_downloads, "snapshot_download", fake_fetch)

        state = model_downloads.start("Qwen/Qwen3-1.7B")
        # Back before the fetch's 0.2s sleep is over, already downloading.
        assert state["status"] == "downloading"

        for _ in range(100):
            if model_downloads.status()["status"] != "downloading":
                break
            time.sleep(0.02)
        final = model_downloads.status()
        assert final["status"] == "done"
        assert final["downloaded_bytes"] == 40
        assert final["total_bytes"] == 40

    def test_a_failed_fetch_reports_the_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(model_downloads, "total_bytes", lambda name: 10)

        def failing_fetch(name):
            raise OSError("network gone")

        monkeypatch.setattr(model_downloads, "snapshot_download", failing_fetch)
        model_downloads.start("Qwen/Qwen3-1.7B")
        for _ in range(100):
            if model_downloads.status()["status"] != "downloading":
                break
            time.sleep(0.02)
        final = model_downloads.status()
        assert final["status"] == "error"
        assert "network gone" in final["error"]

    def test_a_blank_name_raises(self):
        with pytest.raises(ValueError):
            model_downloads.start("")

    def test_an_already_local_model_reports_done_without_fetching(
            self, tmp_path, monkeypatch):
        root = _make_model(tmp_path)

        def must_not_fetch(name):
            raise AssertionError("nothing to fetch")

        monkeypatch.setattr(model_downloads, "snapshot_download", must_not_fetch)
        state = model_downloads.start("Qwen/Qwen3-1.7B")
        assert state["status"] == "done"

    def test_a_running_download_is_not_raced(self, tmp_path, monkeypatch):
        """One at a time: a second repo while one is fetching answers
        with the active job rather than starting a parallel one."""
        monkeypatch.setattr(model_downloads, "total_bytes", lambda name: 10)

        def slow_fetch(name):
            time.sleep(0.3)

        monkeypatch.setattr(model_downloads, "snapshot_download", slow_fetch)
        model_downloads.start("Qwen/Qwen3-1.7B")
        second = model_downloads.start("Qwen/Qwen3-0.6B")
        assert second["name"] == "Qwen/Qwen3-1.7B"
        assert second["status"] == "downloading"
        for _ in range(100):
            if model_downloads.status()["status"] != "downloading":
                break
            time.sleep(0.02)


# ---------------------------------------------------------------------------
# Cancelling the fetch
# ---------------------------------------------------------------------------

def _wait_for_state(state, timeout=3.0):
    """Poll the module until *state* is reached, or fail the test."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = model_downloads.status()["status"]
        if current == state:
            return model_downloads.status()
        time.sleep(0.02)
    raise AssertionError(
        f"download stayed in {model_downloads.status()['status']!r}, "
        f"expected {state!r}"
    )


class TestCancel:
    def test_cancel_stops_the_fetch_and_keeps_the_bytes(self, tmp_path,
                                                       monkeypatch):
        root = tmp_path / "hub"
        blobs = root / "models--Qwen--Qwen3-1.7B" / "blobs"
        blobs.mkdir(parents=True)
        (blobs / "already").write_bytes(b"z" * 32)
        monkeypatch.setattr(model_downloads, "total_bytes", lambda name: 100)

        def slow_fetch(name):
            while True:
                if model_downloads._CANCEL.is_set():
                    raise model_downloads.DownloadCancelled
                time.sleep(0.02)

        monkeypatch.setattr(model_downloads, "snapshot_download", slow_fetch)
        model_downloads.start("Qwen/Qwen3-1.7B")
        _wait_for_state("downloading")

        cancelled = model_downloads.cancel()
        assert cancelled["status"] == "cancelling"
        final = _wait_for_state("cancelled")
        assert "cancelled" in final["error"].lower()
        assert final["downloaded_bytes"] == 32

    def test_cancel_before_the_fetch_starts_still_cancels(
            self, tmp_path, monkeypatch):
        def slow_total(name):
            time.sleep(0.1)
            return 100

        def must_not_fetch(name):
            raise AssertionError("cancelled before the fetch started")

        monkeypatch.setattr(model_downloads, "total_bytes", slow_total)
        monkeypatch.setattr(model_downloads, "snapshot_download", must_not_fetch)
        model_downloads.start("Qwen/Qwen3-1.7B")
        assert model_downloads.cancel()["status"] == "cancelling"
        assert _wait_for_state("cancelled")["status"] == "cancelled"

    def test_cancelling_an_idle_or_finished_job_is_a_no_op(self):
        assert model_downloads.cancel()["status"] == "idle"
        model_downloads._publish(name="x", status="done")
        assert model_downloads.cancel()["status"] == "done"

    def test_a_new_start_clears_the_previous_cancel(self, tmp_path,
                                                    monkeypatch):
        root = tmp_path / "hub"

        def slow_fetch(name):
            while not model_downloads._CANCEL.is_set():
                time.sleep(0.02)
            raise model_downloads.DownloadCancelled

        monkeypatch.setattr(model_downloads, "total_bytes", lambda name: 10)
        monkeypatch.setattr(model_downloads, "snapshot_download", slow_fetch)
        model_downloads.start("Qwen/Qwen3-1.7B")
        _wait_for_state("downloading")
        model_downloads.cancel()
        _wait_for_state("cancelled")

        def finish(name):
            blobs = root / "models--Qwen--Qwen3-1.7B" / "blobs"
            blobs.mkdir(parents=True, exist_ok=True)
            (blobs / "bbbb").write_bytes(b"z" * 10)

        monkeypatch.setattr(model_downloads, "snapshot_download", finish)
        state = model_downloads.start("Qwen/Qwen3-1.7B")
        assert state["status"] == "downloading"
        assert _wait_for_state("done")["status"] == "done"
