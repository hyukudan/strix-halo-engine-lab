"""Streaming readers for full-vocabulary logit records.

Three little-endian formats, FP32 logits in ascending vocabulary order:

* step stream (``STRIX_BITCALC_LOGITS_OUT``): per token selection a header of six uint32
  ``magic, step, position, argmax, emitted, vocab`` followed by ``vocab`` floats. With forced
  tokens, ``emitted`` is the forced token, which is the label the row is scored against.
* teacher spool (``--teacher-logits-file``): ``TMLLOG01``, u64 vocab, u64 rows, u64 input count,
  u32 input IDs; per row u32 input, u64 position, ``vocab`` floats; footer ``TMLEOF01``, u64 rows.
  ``TMLLOG02`` inserts one u64 position per row after the input IDs. The row at
  position ``p`` is scored against input ``p + 1``. The spool-tail reader also
  verifies the entire prompt and the requested tail positions against the manifest.
* head dump (a prefill quality tool's teacher head): ``rows`` x vocab floats, no header; the prompt IDs come from the
  caller (``read_head(path, ids=..., rows=...)``). Row ``j`` is scored against prompt ID ``n - rows + j + 1``.

Readers never load a whole file and reject truncated or incomplete files.
"""
from dataclasses import dataclass
import os
import struct

import numpy as np

from .step_record import STEP_HEADER, STEP_MAGIC

SPOOL_MAGIC, SPOOL_SELECTED, SPOOL_FOOTER = b"TMLLOG01", b"TMLLOG02", b"TMLEOF01"


@dataclass
class Row:
    step: int
    position: int
    argmax: int
    label: int
    logits: np.ndarray  # float32, read-only view of the file bytes


def _exact(f, n, what):
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"truncated {what}")
    return data


class _Hashing:
    """A file whose read() also feeds every returned byte to a hasher (the digest of the bytes actually read)."""
    def __init__(self, f, hasher):
        self.f, self.h = f, hasher

    def read(self, n=-1):
        data = self.f.read(n)
        self.h.update(data)
        return data


def read_steps(path, hasher=None):
    with open(path, "rb") as raw:
        f = _Hashing(raw, hasher) if hasher is not None else raw
        while True:
            head = f.read(STEP_HEADER.size)
            if not head:
                return
            if len(head) != STEP_HEADER.size:
                raise ValueError("truncated step header")
            magic, step, position, argmax, emitted, vocab = STEP_HEADER.unpack(head)
            if magic != STEP_MAGIC:
                raise ValueError("bad step-record magic")
            if not vocab or argmax >= vocab or emitted >= vocab:
                raise ValueError("step record IDs outside vocabulary")
            logits = np.frombuffer(_exact(f, 4 * vocab, "step logits"), dtype="<f4")
            yield Row(step, position, argmax, emitted, logits)


def read_spool(path, hasher=None, *, ids=None, head_rows=None):
    with open(path, "rb") as raw:
        f = _Hashing(raw, hasher) if hasher is not None else raw
        magic = f.read(8)
        if magic != (SPOOL_SELECTED if ids is not None else SPOOL_MAGIC):
            raise ValueError("bad spool magic")
        vocab, rows, count = struct.unpack("<QQQ", _exact(f, 24, "spool header"))
        if not vocab or count < 2 or rows >= count:
            raise ValueError("inconsistent spool dimensions")
        inputs = np.frombuffer(_exact(f, 4 * count, "spool inputs"), dtype="<u4")
        if inputs.size and int(inputs.max()) >= vocab:
            raise ValueError("spool input outside vocabulary")
        selected = magic == SPOOL_SELECTED
        positions = range(rows)
        if selected:
            positions = struct.unpack(f"<{rows}Q", _exact(f, 8 * rows, "spool positions"))
            if not positions or positions[-1] >= count - 1 or any(b <= a for a, b in zip(positions, positions[1:])):
                raise ValueError("spool positions must increase and have a following token")
        if ids is not None:
            if not np.array_equal(inputs, ids):
                raise ValueError("spool prompt differs from the manifest")
            if not 2 <= head_rows <= count or positions != tuple(range(count - head_rows, count - 1)):
                raise ValueError("spool positions differ from the requested prompt tail")
        row_head = struct.Struct("<IQ")
        for r, expected in enumerate(positions):
            token, position = row_head.unpack(_exact(f, row_head.size, "spool row header"))
            if position != expected or token != int(inputs[position]):
                raise ValueError("spool row order or input mismatch")
            logits = np.frombuffer(_exact(f, 4 * vocab, "spool logits"), dtype="<f4")
            yield Row(r, position, -1, int(inputs[position + 1]), logits)
        if f.read(8) != SPOOL_FOOTER or struct.unpack("<Q", _exact(f, 8, "spool footer"))[0] != rows:
            raise ValueError("spool footer missing or wrong (incomplete file)")
        if f.read(1):
            raise ValueError("trailing bytes after spool footer")


def read_head(path, hasher=None, *, ids, rows, include_unscored=False):
    """Head dump: ``rows`` x vocab FP32 rows and nothing else, the logits of the last ``rows`` positions of a prompt
    ``ids`` (a prefill quality tool's teacher head). Row ``j`` is position ``n - rows + j`` and is scored against the
    prompt ID ``ids[n - rows + j + 1]`` (held-out text: neither arm generated it); the last row has no label in the
    prompt, so it is read (and hashed) but yielded with label -1 only when requested for validation."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    n = int(ids.size)
    if rows < 2 or rows > n:
        raise ValueError(f"head rows {rows} outside [2, prompt length {n}]")
    size = os.path.getsize(path)
    if size == 0 or size % (4 * rows):
        raise ValueError(f"head dump of {size} bytes is not {rows} x vocabulary FP32 rows")
    vocab = size // (4 * rows)
    if int(ids.min()) < 0 or int(ids.max()) >= vocab:
        raise ValueError("prompt ID outside the head dump's vocabulary")
    first = n - rows
    with open(path, "rb") as raw:
        f = _Hashing(raw, hasher) if hasher is not None else raw
        for j in range(rows - 1):
            logits = np.frombuffer(_exact(f, 4 * vocab, "head logits"), dtype="<f4")
            yield Row(j, first + j, -1, int(ids[first + j + 1]), logits)
        tail = _exact(f, 4 * vocab, "head last row")
        if include_unscored:
            yield Row(rows - 1, n - 1, -1, -1, np.frombuffer(tail, dtype="<f4"))
        if f.read(1):
            raise ValueError("trailing bytes after the head rows")


def read_spool_tail(path, hasher=None, *, ids, rows):
    return read_spool(path, hasher, ids=ids, head_rows=rows)


READERS = {"steps": read_steps, "spool": read_spool, "spool-tail": read_spool_tail, "head": read_head}


def reader(fmt):
    try:
        return READERS[fmt]
    except KeyError:
        raise ValueError(f"unknown record format {fmt!r}; expected one of {sorted(READERS)}") from None


def write_steps(path, rows):
    """Test/fixture writer: rows = iterable of (step, position, argmax, emitted, logits)."""
    with open(path, "ab") as f:
        for step, position, argmax, emitted, logits in rows:
            z = np.asarray(logits, dtype="<f4")
            f.write(STEP_HEADER.pack(STEP_MAGIC, step, position, argmax, emitted, z.size))
            f.write(z.tobytes())


def write_spool(path, inputs, rows_logits):
    """Test/fixture writer: rows_logits[r] are the logits of row r (len(inputs) - 1 rows)."""
    inputs = list(inputs)
    rows_logits = [np.asarray(z, dtype="<f4") for z in rows_logits]
    vocab = rows_logits[0].size
    with open(path, "wb") as f:
        f.write(SPOOL_MAGIC + struct.pack("<QQQ", vocab, len(rows_logits), len(inputs)))
        f.write(np.asarray(inputs, dtype="<u4").tobytes())
        for r, z in enumerate(rows_logits):
            f.write(struct.pack("<IQ", inputs[r], r) + z.tobytes())
        f.write(SPOOL_FOOTER + struct.pack("<Q", len(rows_logits)))
