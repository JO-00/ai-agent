import io
import tarfile
import pytest

from DataStructures import _extract_tar_bounded, _build_tar_bytes
from conftest import ArchiveContainer, make_tar_bytes


@pytest.mark.parametrize(
    "bad_key",
    [
        "../etc/passwd",
        "/abs/path.txt",
        "a/../../escape.txt",
        "..\\..\\win.txt",
        ".",
        "..",
    ],
)
def test_build_tar_rejects_traversal_keys(bad_key: str):
    with pytest.raises(ValueError):
        _build_tar_bytes({bad_key: b"x"})


def test_extract_strips_symlinks_hardlinks_and_setuid():
    raw = make_tar_bytes([
        ("sym", b"", 0o777, tarfile.SYMTYPE, "/etc/shadow"),
        ("hard", b"", 0o644, tarfile.LNKTYPE, "out/ok.txt"),
        ("setuid.bin", b"elf", 0o4755, tarfile.REGTYPE, None),
    ])
    out, truncated = _extract_tar_bounded(ArchiveContainer(raw), ("/sandbox/out",), max_bytes=4096)
    assert truncated is True
    assert out is not None

    with tarfile.open(fileobj=io.BytesIO(out), mode="r:") as tf:
        names = [m.name for m in tf.getmembers()]
        assert names == ["setuid.bin"]
        assert tf.getmembers()[0].mode & 0o7777 == 0o644


def test_extract_rejects_oversized_member_bomb():
    raw = make_tar_bytes([("bomb.bin", b"A" * 512, 0o644, tarfile.REGTYPE, None)])
    out, truncated = _extract_tar_bounded(ArchiveContainer(raw), ("/sandbox/out/bomb.bin",), max_bytes=128)
    assert out is None
    assert truncated is True
