import io
import posixpath
import tarfile
from typing import Any

class TarExtractionError(ValueError):
    pass


def _sanitize_rel_path(raw_name: str) -> str:
    # Normalize slashes and reject absolute paths or traversal segments
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/"):
        raise TarExtractionError(f"Unsafe TAR member path: {raw_name!r}")
    parts = [p for p in normalized.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise TarExtractionError(f"Unsafe TAR member path: {raw_name!r}")
    return posixpath.join(*parts)


def _extract_tar_bounded(
    raw_container: Any,
    paths: tuple[str, ...],
    max_bytes: int,
    *,
    max_members: int = 256,
    stream_overhead_bytes: int = 64 * 1024,
) -> tuple[bytes | None, bool]:
    """Extract artifacts from a Docker container via get_archive with strict size & path bounds.

    Returns (clean_tar_bytes_or_none, truncated).
    """
    if max_bytes <= 0 or not paths:
        return None, bool(paths)

    out_buf = io.BytesIO()
    total_written = 0
    member_count = 0
    truncated = False

    with tarfile.open(fileobj=out_buf, mode="w") as out_tf:
        for path in paths:
            if total_written >= max_bytes or member_count >= max_members:
                truncated = True
                break

            try:
                stream, _stat = raw_container.get_archive(path)
            except Exception:
                truncated = True
                continue

            remaining_budget = max_bytes - total_written
            # Guard the raw TAR wire stream before tarfile parses headers
            raw_cap = remaining_budget * 2 + stream_overhead_bytes
            raw_chunks = io.BytesIO()
            wire_truncated = False

            try:
                for chunk in stream:
                    if not chunk:
                        continue
                    if raw_chunks.tell() + len(chunk) > raw_cap:
                        allowed = max(0, raw_cap - raw_chunks.tell())
                        if allowed:
                            raw_chunks.write(chunk[:allowed])
                        wire_truncated = True
                        truncated = True
                        break
                    raw_chunks.write(chunk)
            finally:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    close_fn()

            raw_chunks.seek(0)

            try:
                with tarfile.open(fileobj=raw_chunks, mode="r:*") as in_tf:
                    for member in in_tf.getmembers():
                        if member_count >= max_members or total_written >= max_bytes:
                            truncated = True
                            break

                        # Block symlinks, hardlinks, FIFOs, devices, and directories
                        if not member.isfile():
                            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                                truncated = True
                            continue

                        try:
                            safe_name = _sanitize_rel_path(member.name)
                        except TarExtractionError:
                            truncated = True
                            continue

                        if member.size < 0:
                            truncated = True
                            continue

                        remaining = max_bytes - total_written
                        if member.size > remaining:
                            truncated = True
                            continue

                        src = in_tf.extractfile(member)
                        if src is None:
                            continue

                        payload = src.read(remaining + 1)
                        if len(payload) > remaining:
                            truncated = True
                            continue

                        info = tarfile.TarInfo(name=safe_name)
                        info.size = len(payload)
                        info.mode = member.mode & 0o644  # strip setuid/setgid/exec bits on extracted artifacts
                        out_tf.addfile(info, io.BytesIO(payload))

                        total_written += len(payload)
                        member_count += 1
            except (tarfile.TarError, EOFError):
                # Truncated wire stream from a tar-bomb often ends mid-header; keep valid entries already packed
                if wire_truncated:
                    truncated = True
                else:
                    truncated = True
                continue

    if total_written == 0:
        return None, truncated
    return out_buf.getvalue(), truncated


def _build_tar_bytes(blobs: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for raw_name, content in blobs.items():
            safe_name = _sanitize_rel_path(raw_name)
            info = tarfile.TarInfo(name=safe_name)
            info.size = len(content)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def _cap_bytes(data: bytes, max_bytes: int) -> tuple[bytes, bool]:
    if max_bytes <= 0:
        return b"", bool(data)
    if len(data) <= max_bytes:
        return data, False
    return data[:max_bytes], True
