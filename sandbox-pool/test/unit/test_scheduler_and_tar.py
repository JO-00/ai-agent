import io
import tarfile
import pytest

from DataStructures import PoolScheduler, Task, _build_tar_bytes
from DataStructures.helpers import _sanitize_rel_path
from conftest import FakeManager, make_spec


def test_build_tar_bytes_roundtrip_and_sanitization():
    tar_data = _build_tar_bytes({"./dir/hello.txt": b"world", "a\\b.txt": b"123"})
    with tarfile.open(fileobj=io.BytesIO(tar_data), mode="r:") as tf:
        names = [m.name for m in tf.getmembers()]
        assert names == ["dir/hello.txt", "a/b.txt"]
        assert tf.extractfile("dir/hello.txt").read() == b"world"
        assert tf.extractfile("a/b.txt").read() == b"123"


def test_sanitize_rel_path_normalizes_valid_paths():
    assert _sanitize_rel_path("./foo/./bar.py") == "foo/bar.py"
    assert _sanitize_rel_path("sub\\file.txt") == "sub/file.txt"


@pytest.mark.asyncio
async def test_scheduler_rejects_unknown_profile():
    sched = PoolScheduler(FakeManager(), specs={"py": make_spec()}, max_inflight=2)
    with pytest.raises(KeyError):
        await sched.run(Task("t1", "ten", "rust", ["echo", "hi"], timeout_sec=5))
