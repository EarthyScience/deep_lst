from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock

import numpy as np
import pytest
import torch

from deep_lst.dataset import dataset
from deep_lst.utils.io import ExperimentPaths


@pytest.fixture
def preload_cache(tmp_path, monkeypatch):
    paths = ExperimentPaths(preload_cache_root=tmp_path)
    monkeypatch.setattr(dataset, "_load_anchor_ids", lambda *_: np.array([4, 8]))
    monkeypatch.setattr(dataset, "preload_modalities", lambda *_, **kw: {"values": torch.tensor([2.0, 3.0])})
    return lambda spatial: dataset.MultimodalDataset.preload_shared([], paths=paths, spatial=spatial)


def test_concurrent_writers_stage_separately_and_leave_a_valid_cache(tmp_path, monkeypatch, preload_cache):
    ready_to_save = Barrier(2)
    ready_to_publish = Barrier(2)
    saved = []
    write_lock = Lock()
    original_save = torch.save

    def synchronized_save(payload, path):
        ready_to_save.wait(timeout=10)
        with write_lock:
            saved.append(path)
            original_save(payload, path)
        ready_to_publish.wait(timeout=10)

    monkeypatch.setattr(dataset.torch, "save", synchronized_save)
    with ThreadPoolExecutor(max_workers=2) as writers:
        first = writers.submit(preload_cache, "tiny")
        second = writers.submit(preload_cache, "tiny")
        for writer in (first, second):
            result = writer.result(timeout=15)
            torch.testing.assert_close(result["values"], torch.tensor([2.0, 3.0]))

    assert len(set(saved)) == 2
    assert [path.parent for path in saved] == [tmp_path, tmp_path]
    assert not list(tmp_path.glob("*.tmp"))
    (final_path,) = tmp_path.glob("*.pt")
    monkeypatch.setattr(dataset, "preload_modalities", lambda *_, **kw: pytest.fail("warm cache rebuilt"))
    cached = preload_cache("tiny")
    restored = torch.load(final_path, map_location="cpu", weights_only=False)
    torch.testing.assert_close(cached["values"], restored["values"])
    torch.testing.assert_close(restored["values"], torch.tensor([2.0, 3.0]))
    np.testing.assert_array_equal(restored["anchor_ids"], [4, 8])
    assert restored["spatial"] == "tiny"
    assert cached["fingerprint"] == result["fingerprint"]
    assert "fingerprint" not in restored


def test_failed_write_cleans_its_own_staging_file(tmp_path, monkeypatch, preload_cache):
    preload_cache("completed")
    (completed,) = tmp_path.glob("*.pt")
    before = completed.read_bytes()
    other_writer = tmp_path / "other-writer.tmp"
    other_writer.write_bytes(b"other writer")

    def fail_after_writing(payload, path):
        Path(path).write_bytes(b"partial")
        raise OSError("test write failure")

    monkeypatch.setattr(dataset.torch, "save", fail_after_writing)
    with pytest.raises(OSError, match="test write failure"):
        preload_cache("failed")

    assert sorted(tmp_path.iterdir()) == sorted([completed, other_writer])
    assert completed.read_bytes() == before
    assert other_writer.read_bytes() == b"other writer"
