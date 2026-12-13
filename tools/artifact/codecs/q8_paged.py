"""Q8 G32 words in complete 4 KiB pages of compact encoded rows (row_paged_g32_4k_v1).

Each row holds K signed int8 codes followed by K/32 little-endian binary16 scales.
Rows never straddle a page; page tails and rows past N are zero. There is no matrix scalar.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ..layouts import row_paged_geometry

_FORMAT = "q8_g32_fp16"


def q8_paged_rows(codes: torch.Tensor, scales: torch.Tensor, k: int) -> np.ndarray:
    """Pack grouped quantizer output into encoded rows.

    ``codes`` is int8 ``[N, groups, 32]`` and ``scales`` float16 ``[N, groups]`` with
    ``groups >= K/32``. Groups past K/32 are physical padding from a row-split quantizer
    and must be all-zero codes; they are dropped.
    """
    if k <= 0 or k % 32:
        raise ValueError("paged Q8 requires K divisible by 32")
    groups = k // 32
    if codes.dtype != torch.int8 or codes.dim() != 3 or codes.shape[2] != 32:
        raise TypeError("paged Q8 codes must be int8 [N, groups, 32]")
    rows = codes.shape[0]
    if (
        scales.dtype != torch.float16
        or tuple(scales.shape) != tuple(codes.shape[:2])
        or codes.shape[1] < groups
    ):
        raise TypeError("paged Q8 scales must be float16 [N, groups] covering K")
    codes = codes.detach().contiguous().cpu()
    scales = scales.detach().contiguous().cpu()
    if bool((codes[:, groups:] != 0).any()):
        raise ValueError("paged Q8 padding groups must hold zero codes")
    codes, scales = codes[:, :groups], scales[:, :groups].contiguous()
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("paged Q8 scales must be finite binary16 values")
    if bool(((scales == 0).unsqueeze(-1) & (codes != 0)).any()):
        raise ValueError("a zero paged Q8 scale requires only zero codes")
    code_bytes = codes.reshape(rows, k).view(torch.uint8).numpy()
    scale_bytes = (
        scales.numpy().astype("<f2", copy=False).view(np.uint8).reshape(rows, k // 16)
    )
    return np.concatenate((code_bytes, scale_bytes), axis=1)


def encode_q8_paged(
    codes: torch.Tensor, scales: torch.Tensor, shape: Sequence[int]
) -> bytes:
    g = row_paged_geometry(_FORMAT, shape)
    if codes.shape[0] != g.n:
        raise ValueError("paged Q8 codes differ from logical rows")
    rows = q8_paged_rows(codes, scales, g.k)
    pages = np.zeros((g.page_count, 4096), dtype=np.uint8)
    full, tail = divmod(g.n, g.rows_per_page)
    used = g.rows_per_page * g.row_bytes
    pages[:full, :used] = rows[: full * g.rows_per_page].reshape(full, used)
    if tail:
        pages[full, : tail * g.row_bytes] = rows[full * g.rows_per_page :].reshape(-1)
    return pages.tobytes()


def decode_q8_paged_words(
    payload: bytes | bytearray | memoryview, shape: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int8 codes ``[N, K/32, 32]`` and float16 scales ``[N, K/32]``."""
    g = row_paged_geometry(_FORMAT, shape)
    raw = memoryview(payload).cast("B")
    if len(raw) != g.payload_bytes:
        raise ValueError("paged Q8 payload size differs from geometry")
    pages = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4096)
    used = g.rows_per_page * g.row_bytes
    if np.any(pages[:, used:]):
        raise ValueError("nonzero paged Q8 page padding")
    rows = pages[:, :used].reshape(-1, g.row_bytes)
    if np.any(rows[g.n :]):
        raise ValueError("nonzero paged Q8 final-page padding")
    rows = rows[: g.n]
    codes = torch.from_numpy(rows[:, : g.k].copy().view(np.int8)).reshape(
        g.n, g.k // 32, 32
    )
    scales = torch.from_numpy(
        rows[:, g.k :].copy().view("<f2").astype(np.float16)
    ).reshape(g.n, g.k // 32)
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("paged Q8 scales must be finite binary16 values")
    return codes, scales


def dequantize_q8_paged(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """BF16 values exactly as the C++ decoder produces them: RNE(code * scale)."""
    product = codes.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)
    return product.reshape(codes.shape[0], -1).to(torch.bfloat16)
