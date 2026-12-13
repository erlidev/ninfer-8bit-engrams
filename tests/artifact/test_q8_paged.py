import struct

import pytest
import torch

from tools.artifact.codecs.q8_paged import (
    decode_q8_paged_words,
    dequantize_q8_paged,
    encode_q8_paged,
)
from tools.artifact.layouts import encoded_size, row_paged_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter
from tools.convert.quantization.groupwise import quantize_matrix


def _words(rows, groups):
    codes = ((torch.arange(rows * groups * 32) * 37) % 255 - 127).to(torch.int8)
    scales = ((torch.arange(rows * groups) % 97) + 1).to(torch.float16) / 64
    return codes.reshape(rows, groups, 32), scales.reshape(rows, groups)


@pytest.mark.parametrize("rows", [1, 23, 24, 25, 48, 49])
def test_q8_pages_and_streaming_are_chunk_independent(tmp_path, rows):
    k = 160
    codes, scales = _words(rows, k // 32)
    expected = bytearray(((rows + 23) // 24) * 4096)
    for row in range(rows):
        offset = row // 24 * 4096 + row % 24 * 170
        expected[offset : offset + 160] = codes[row].reshape(-1).view(torch.uint8).numpy().tobytes()
        expected[offset + 160 : offset + 170] = struct.pack(
            "<5e", *scales[row].float().tolist()
        )
    assert encode_q8_paged(codes, scales, (rows, k)) == expected
    assert encoded_size("row_paged_g32_4k_v1", "q8_g32_fp16", (rows, k)) == len(expected)
    for chunk in (1, 17, 24, 64):
        path = tmp_path / f"{chunk}.ninfer"
        with ArtifactWriter(
            path,
            [TensorSpec("table", (rows, k), "q8_g32_fp16", "row_paged_g32_4k_v1")],
            components={"text": {"config": {}}},
            bindings={"table": {"object": "table"}},
            max_file_bytes=12288,
        ) as writer:
            out = TensorOutput(writer, "table")
            for first in range(0, rows, chunk):
                # Row-split quantizers pad K=160 to 256 with zero groups; they are dropped.
                padded_codes = torch.zeros((min(chunk, rows - first), 8, 32), dtype=torch.int8)
                padded_scales = torch.zeros((min(chunk, rows - first), 8), dtype=torch.float16)
                padded_codes[:, :5] = codes[first : first + chunk]
                padded_scales[:, :5] = scales[first : first + chunk]
                out.write_codes(first, padded_codes, padded_scales)
        with Artifact(path) as artifact:
            raw = artifact.read_object("table")
            assert raw == expected
            c, s = decode_q8_paged_words(raw, (rows, k))
            assert torch.equal(c, codes) and torch.equal(s, scales)


def test_q8_geometry_and_invalid_words():
    g = row_paged_geometry("q8_g32_fp16", (1250028, 128))
    assert (g.row_bytes, g.rows_per_page, g.page_count) == (136, 30, 41668)
    assert g.payload_bytes == g.weight_divisor_offset == 41668 * 4096
    assert g.row_offset(30) == 4096 and g.row_offset(29) == 29 * 136
    g = row_paged_geometry("q8_g32_fp16", (2500012, 160))
    assert (g.row_bytes, g.rows_per_page) == (170, 24)
    for shape in ((2, 48), (2, 8192)):
        with pytest.raises(ValueError):
            row_paged_geometry("q8_g32_fp16", shape)
    with pytest.raises(ValueError):
        row_paged_geometry("q4_g64_fp16", (2, 128))
    codes, scales = _words(1, 4)
    payload = encode_q8_paged(codes, scales, (1, 128))
    for position, word in ((129, 0x7C), (129, 0xFE), (4095, 1)):
        bad = bytearray(payload)
        bad[position] = word
        with pytest.raises(ValueError):
            decode_q8_paged_words(bad, (1, 128))
    with pytest.raises(ValueError):
        encode_q8_paged(codes, torch.full_like(scales, float("inf")), (1, 128))
    zero = scales.clone()
    zero[0, 0] = 0
    with pytest.raises(ValueError):
        encode_q8_paged(codes, zero, (1, 128))


def test_q8_grouped_mse_round_trip_beats_nf4_scale_error():
    torch.manual_seed(0)
    weight = torch.randn(64, 128) * 0.02
    q = quantize_matrix(weight, "q8_g32_fp16", device="cpu")
    payload = encode_q8_paged(q.codes, q.scales, (64, 128))
    codes, scales = decode_q8_paged_words(payload, (64, 128))
    values = dequantize_q8_paged(codes, scales).float()
    error = (values - weight).pow(2).mean().sqrt() / weight.pow(2).mean().sqrt()
    assert error < 0.01  # Synthetic Gaussian rows measure ~0.6% RMS (NF4 G16: ~7.5%).
