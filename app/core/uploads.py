from __future__ import annotations

from fastapi import HTTPException, UploadFile, status

DEFAULT_MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
_CHUNK_SIZE = 256 * 1024  # 256 KB


async def read_upload_limited(
    upload: UploadFile,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> bytes:
    """Read an UploadFile in chunks and abort immediately with 413 if it exceeds max_bytes."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = max(1, round(max_bytes / (1024 * 1024)))
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Tệp tải lên vượt quá giới hạn {limit_mb} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)

