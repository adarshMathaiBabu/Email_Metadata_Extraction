"""Content-addressed storage for raw ``.msg`` files and attachments."""

import hashlib
import os
from pathlib import Path


def save_blob(raw_bytes: bytes, extension: str, base_dir: Path) -> tuple[str, str]:
    """Store ``raw_bytes`` once and return ``(sha256_hash, relative_blob_path)``.

    The file lands at ``<base_dir>/sha256/<first2>/<sha256><extension>``.
    A second call with the same bytes and extension leaves the existing file
    in place. ``extension`` is ``".msg"``, ``".pdf"``, or ``""`` when the
    source has no suffix. The returned path always uses forward slashes.
    """
    payload = bytes(raw_bytes)
    digest = hashlib.sha256(payload).hexdigest()
    suffix = _normalize_extension(extension)
    relative = f"sha256/{digest[:2]}/{digest}{suffix}"
    target = Path(base_dir) / "sha256" / digest[:2] / f"{digest}{suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)

    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(target, flags)
    except FileExistsError:
        return digest, relative

    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return digest, relative


def _normalize_extension(extension: str) -> str:
    """Return a lowercase suffix with one leading dot, or ``""``."""
    cleaned = (extension or "").strip().lower().replace("\\", "").replace("/", "")
    cleaned = cleaned.lstrip(".")
    if not cleaned:
        return ""
    return f".{cleaned}"
