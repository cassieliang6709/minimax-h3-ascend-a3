# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Shared media utilities for OpenAI-compatible image APIs.

PUT HERE:
  - Pure media helpers with no FastAPI Request / app-state / job semantics:
    size parsing, image encode/base64, layered-layer validation.

DO NOT PUT HERE:
  - ``/v1/images*`` request/engine/job helpers — those go in ``images.helpers``.

LONGEVITY:
  - This root utils file is a **temporary shared home**.
  - TODO(#5227, P1.2): tidy up / absorb into the images family (e.g. ``images/media.py``
    or equivalent) in the P1.2 image modality PR; do not treat this file as the
    long-term owner.
  - ``images.helpers`` is the longer home for endpoint-specific logic through
    P0.2/P0.3 until P1.2 further splits it.

See ``openai/README.md`` and ``images/README.md`` (utils vs helpers, no overlap).
"""

import io
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import PIL.Image
import pybase64 as base64

SUPPORTED_LAYERED_RESOLUTIONS = (640, 1024)
SUPPORTED_LAYERED_LAYERS_RANGE = range(2, 11)


def parse_size(size_str: str) -> tuple[int, int]:
    """Parse size string to width and height tuple.

    Args:
        size_str: Size in format "WIDTHxHEIGHT" (e.g., "1024x1024")

    Returns:
        Tuple of (width, height)

    Raises:
        ValueError: If size format is invalid
    """
    if not size_str or not isinstance(size_str, str):
        raise ValueError(
            f"Size must be a non-empty string in format 'WIDTHxHEIGHT' (e.g., '1024x1024'), got: {size_str}"
        )

    parts = size_str.split("x")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid size format: '{size_str}'. Expected format: 'WIDTHxHEIGHT' (e.g., '1024x1024'). "
            f"Did you mean to use 'x' as separator?"
        )

    try:
        width = int(parts[0])
        height = int(parts[1])
    except ValueError:
        raise ValueError(f"Invalid size format: '{size_str}'. Width and height must be integers.")

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid size: {width}x{height}. Width and height must be positive integers.")

    return width, height


def _png_compress_level(output_compression: int) -> int:
    return max(0, min(9, 9 - output_compression // 11))


def encode_image_base64(image: PIL.Image.Image, *, output_compression: int | None = None) -> str:
    """Encode a generated image as a base64 PNG for a Chat response."""
    compress_level = _png_compress_level(output_compression) if output_compression is not None else None
    if compress_level == 0 and image.mode in _UNCOMPRESSED_PNG_MODES and not image.info:
        return _b64encode_str(encode_png_uncompressed(image))

    # Pillow handles palette images and ancillary chunks such as tRNS and iCCP.
    save_kwargs = {} if compress_level is None else {"compress_level": compress_level}
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG", **save_kwargs)
        return _b64encode_str(buffer.getbuffer())


def prepare_image_for_output_format(image: PIL.Image.Image, format: str) -> PIL.Image.Image:
    fmt = format.lower()
    if fmt not in {"jpg", "jpeg"}:
        return image

    if image.mode == "RGB":
        return image

    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        alpha_image = image.convert("RGBA")
        flattened = PIL.Image.new("RGB", alpha_image.size, (255, 255, 255))
        flattened.paste(alpha_image, mask=alpha_image.getchannel("A"))
        return flattened

    return image.convert("RGB")


def encode_image_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> bytes | memoryview:
    """Encode a PIL image in the requested format with compression from 0 to 100."""
    image = prepare_image_for_output_format(image, format)
    pil_format = "jpeg" if format == "jpg" else format
    save_kwargs = {}
    if format in ("jpg", "jpeg", "webp"):
        save_kwargs["quality"] = output_compression
    elif format == "png":
        save_kwargs["compress_level"] = _png_compress_level(output_compression)

    if save_kwargs.get("compress_level") == 0 and image.mode in _UNCOMPRESSED_PNG_MODES:
        # Level 0 stores the image uncompressed; PIL still runs per-row
        # adaptive filtering, which cannot shrink stored data.
        return encode_png_uncompressed(image)
    with io.BytesIO() as buffer:
        image.save(buffer, format=pil_format, **save_kwargs)
        return buffer.getvalue()


def encode_image_base64_bytes_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> bytes:
    """Encode a PIL image as ASCII base64 bytes with the requested format and compression."""
    return _b64encode_bytes(encode_image_with_compression(image, format, output_compression))


def encode_image_base64_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> str:
    """Encode a PIL image as base64 with the requested format and compression."""
    return encode_image_base64_bytes_with_compression(image, format, output_compression).decode("ascii")


_MOD_ADLER = 65521
_B64_PARALLEL_THRESHOLD = 1 << 20


def _adler32_combine(adler1: int, adler2: int, len2: int) -> int:
    """Combine two Adler-32 checksums (RFC 1950) without rescanning."""
    rem = len2 % _MOD_ADLER
    sum1 = adler1 & 0xFFFF
    sum2 = (rem * sum1) % _MOD_ADLER
    sum1 = (sum1 + (adler2 & 0xFFFF) + _MOD_ADLER - 1) % _MOD_ADLER
    sum2 = (sum2 + ((adler1 >> 16) & 0xFFFF) + ((adler2 >> 16) & 0xFFFF) + _MOD_ADLER - rem) % _MOD_ADLER
    return (sum2 << 16) | sum1


def _b64encode_bytes(data: bytes | bytearray | memoryview) -> bytes:
    """Base64-encode bytes to ASCII bytes, parallelized on 3-byte boundaries for large payloads."""
    view = memoryview(data)
    size = len(view)
    if size < _B64_PARALLEL_THRESHOLD:
        return base64.b64encode(view)
    raw_step = -(-size // _PNG_THREADS)
    step = ((raw_step + 2) // 3) * 3
    slices = [view[start : min(size, start + step)] for start in range(0, size, step)]
    return b"".join(_png_pool().map(base64.b64encode, slices))


def _b64encode_str(data: bytes | bytearray | memoryview) -> str:
    """Base64-encode bytes to ASCII str, parallelized on 3-byte boundaries for large payloads."""
    return _b64encode_bytes(data).decode("ascii")


# PIL mode -> (PNG color type, channels) for 8-bit images.
_UNCOMPRESSED_PNG_MODES = {"L": (0, 1), "RGB": (2, 3), "RGBA": (6, 4)}
_STORED_BLOCK = 65535
_IDAT_CHUNK = 8 << 20
_PNG_THREADS = min(16, max(8, (os.cpu_count() or 8) // 4))
_PNG_POOL: ThreadPoolExecutor | None = None


def _png_pool() -> ThreadPoolExecutor:
    global _PNG_POOL
    if _PNG_POOL is None:
        _PNG_POOL = ThreadPoolExecutor(max_workers=_PNG_THREADS, thread_name_prefix="png-encode")
    return _PNG_POOL


def _drop_png_pool_after_fork() -> None:
    # A forked child inherits the pool but none of its threads. Once the parent
    # has started every worker, the inherited pool never runs new work.
    global _PNG_POOL
    _PNG_POOL = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_png_pool_after_fork)


def _encode_rgb_png_single_idat(image: PIL.Image.Image, stream_size: int) -> memoryview:
    width, height = image.size
    # The raw encoder zero-pads each row to this stride. Prefix a zero and
    # omit the last padding byte to obtain the PNG's filter-0 scanlines.
    padded = memoryview(image.tobytes("raw", "RGB", 3 * width + 1))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
    end = _png_chunk(b"IEND", b"")
    output = np.empty(len(head) + 12 + stream_size + len(end), dtype=np.uint8).data
    output[: len(head)] = head
    struct.pack_into(">I4s", output, len(head), stream_size, b"IDAT")
    offset = len(head) + 8
    output[offset : offset + 2] = b"\x78\x01"
    offset += 2

    for start in range(0, len(padded), _STORED_BLOCK):
        stop = min(start + _STORED_BLOCK, len(padded))
        length = stop - start
        struct.pack_into("<BHH", output, offset, stop == len(padded), length, 0xFFFF - length)
        offset += 5
        if start == 0:
            output[offset] = 0
            output[offset + 1 : offset + length] = padded[: stop - 1]
        else:
            output[offset : offset + length] = padded[start - 1 : stop - 1]
        offset += length

    struct.pack_into(">I", output, offset, zlib.adler32(padded[:-1], zlib.adler32(b"\0")))
    offset += 4
    struct.pack_into(">I", output, offset, zlib.crc32(output[len(head) + 4 : offset]))
    output[offset + 4 :] = end
    return output


def encode_png_uncompressed(image: PIL.Image.Image) -> memoryview:
    """Encode an 8-bit L/RGB/RGBA image as an uncompressed (zlib level 0) PNG.

    Every scanline uses filter type None and the zlib stream holds stored
    deflate blocks, so this decodes to exactly the pixels of ``image``. The
    common single-IDAT RGB output is written directly into its final buffer.
    """
    color_type, channels = _UNCOMPRESSED_PNG_MODES[image.mode]
    width, height = image.size
    if image.mode == "RGB" and width and height:
        scanline_bytes = height * (1 + width * channels)
        blocks = -(-scanline_bytes // _STORED_BLOCK)
        stream_size = 2 + scanline_bytes + 5 * blocks + 4
        if stream_size <= _IDAT_CHUNK:
            return _encode_rgb_png_single_idat(image, stream_size)
    backing = getattr(image, "_vllm_omni_backing", None)
    if (
        isinstance(backing, np.ndarray)
        and backing.dtype == np.uint8
        and backing.flags.c_contiguous
        and backing.shape == (height, width, channels)
    ):
        pixels = backing.reshape(height, width * channels)
    else:
        pixels = np.asarray(image, dtype=np.uint8).reshape(height, width * channels)
    row_stride = 1 + width * channels
    raw = np.empty((height, row_stride), dtype=np.uint8)
    row_step = max(1, -(-height // _PNG_THREADS))
    row_ranges = [(start, min(height, start + row_step)) for start in range(0, height, row_step)]

    def fill_and_adler(bounds: tuple[int, int]) -> int:
        start, stop = bounds
        raw[start:stop, 0] = 0
        raw[start:stop, 1:] = pixels[start:stop]
        return zlib.adler32(memoryview(raw[start:stop]))

    if row_ranges:
        adlers = list(_png_pool().map(fill_and_adler, row_ranges))
        total_adler = adlers[0]
        for (start, stop), part_adler in zip(row_ranges[1:], adlers[1:]):
            total_adler = _adler32_combine(total_adler, part_adler, (stop - start) * row_stride)
    else:
        total_adler = 1

    raw_flat = raw.reshape(-1)
    size = raw_flat.size
    blocks = max(1, -(-size // _STORED_BLOCK))
    # Align each IDAT chunk to complete stored deflate blocks so workers write
    # directly into the final PNG buffer and compute CRCs while data is cache-hot.
    blocks_per_chunk = max(1, -(-blocks // _PNG_THREADS))
    chunk_specs: list[tuple[int, int, int, bool, bool, int]] = []
    for chunk_idx in range(-(-blocks // blocks_per_chunk)):
        b0 = chunk_idx * blocks_per_chunk
        b1 = min(blocks, (chunk_idx + 1) * blocks_per_chunk)
        p0 = b0 * _STORED_BLOCK
        p1 = min(size, b1 * _STORED_BLOCK)
        is_first = chunk_idx == 0
        is_last = b1 == blocks
        payload_len = (2 if is_first else 0) + (b1 - b0) * 5 + (p1 - p0) + (4 if is_last else 0)
        chunk_specs.append((b0, b1, p0, is_first, is_last, payload_len))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
    end = _png_chunk(b"IEND", b"")
    total_idat_bytes = sum(12 + spec[5] for spec in chunk_specs)
    output = np.empty(len(head) + total_idat_bytes + len(end), dtype=np.uint8)
    output[: len(head)] = np.frombuffer(head, dtype=np.uint8)
    output[output.size - len(end) :] = np.frombuffer(end, dtype=np.uint8)
    offsets: list[int] = []
    cursor = len(head)
    for spec in chunk_specs:
        offsets.append(cursor)
        cursor += 12 + spec[5]

    idat_crc = zlib.crc32(b"IDAT")
    adler_bytes = np.frombuffer(struct.pack(">I", total_adler), dtype=np.uint8)

    def write_chunk(item: tuple[int, tuple[int, int, int, bool, bool, int]]) -> None:
        offset, (b0, b1, p0, is_first, is_last, payload_len) = item
        output[offset : offset + 8] = np.frombuffer(struct.pack(">I", payload_len) + b"IDAT", dtype=np.uint8)
        payload = output[offset + 8 : offset + 8 + payload_len]
        pos = 0
        if is_first:
            payload[0], payload[1] = 0x78, 0x01
            pos = 2
        n_full = (b1 - b0) - (1 if is_last else 0)
        if n_full > 0:
            grid = payload[pos : pos + n_full * (_STORED_BLOCK + 5)].reshape(n_full, _STORED_BLOCK + 5)
            grid[:, 0] = 0
            grid[:, 1] = _STORED_BLOCK & 0xFF
            grid[:, 2] = _STORED_BLOCK >> 8
            grid[:, 3] = (~_STORED_BLOCK) & 0xFF
            grid[:, 4] = (~_STORED_BLOCK >> 8) & 0xFF
            grid[:, 5:] = raw_flat[p0 : p0 + n_full * _STORED_BLOCK].reshape(n_full, _STORED_BLOCK)
            pos += n_full * (_STORED_BLOCK + 5)
        if is_last:
            last_start = (blocks - 1) * _STORED_BLOCK
            last_len = size - last_start
            payload[pos] = 1
            payload[pos + 1] = last_len & 0xFF
            payload[pos + 2] = last_len >> 8
            payload[pos + 3] = (~last_len) & 0xFF
            payload[pos + 4] = (~last_len >> 8) & 0xFF
            if last_len:
                payload[pos + 5 : pos + 5 + last_len] = raw_flat[last_start:]
            pos += 5 + last_len
            payload[pos : pos + 4] = adler_bytes
        crc = zlib.crc32(memoryview(payload), idat_crc) & 0xFFFFFFFF
        output[offset + 8 + payload_len : offset + 12 + payload_len] = np.frombuffer(
            struct.pack(">I", crc), dtype=np.uint8
        )

    list(_png_pool().map(write_chunk, zip(offsets, chunk_specs)))
    return output.data.cast("B")


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(tag)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def validate_layered_layers(layers: int | None) -> int | None:
    """Validate the Qwen-Image-Layered ``layers`` parameter."""
    if layers is None:
        return None
    if layers not in SUPPORTED_LAYERED_LAYERS_RANGE:
        raise ValueError(
            f"Invalid layers value {layers}. layers must be between "
            f"{SUPPORTED_LAYERED_LAYERS_RANGE.start} and "
            f"{SUPPORTED_LAYERED_LAYERS_RANGE.stop - 1} inclusive."
        )
    return layers
