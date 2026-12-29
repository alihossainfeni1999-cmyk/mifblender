"""Layered .psd files, written and looked into (2026-12-25): the UV layout as a layer over the texture, for painting in any
program that opens the format, and the check that a painted file coming back does not still show the layout.

THE FORMAT is Adobe's published one (Photoshop File Formats Specification: header, colour mode data, image resources,
layer and mask information, merged image): version 1, 8 bits a channel, RGB. Rows run top to bottom, unlike Blender's
pixels. A layer's channel is stored PackBits-compressed when its rows have few runs and raw otherwise - both are in the
first version of the format, so every reader has them.

Pure Python and numpy: no bpy, so an offline suite reads it too.
"""
import struct

import numpy as np

UV_LAYER = "UV layout"           # the name read_layers' caller looks for in a file that comes back


def _packbits(row):
    """One row of bytes, PackBits: runs of 3 or more repeated, the rest literal."""
    out, n = bytearray(), len(row)
    cut = np.flatnonzero(row[1:] != row[:-1]) + 1
    starts = np.concatenate([[0], cut]).tolist()
    ends = np.concatenate([cut, [n]]).tolist()
    data, lit = row.tobytes(), 0

    def literal(a, b):
        while a < b:
            k = min(128, b - a)
            out.append(k - 1)
            out.extend(data[a:a + k])
            a += k
    for s, e in zip(starts, ends):
        if e - s < 3:
            continue
        literal(lit, s)
        k = e - s
        while k >= 2:
            m = min(128, k)
            out.append(257 - m)
            out.append(data[s])
            k -= m
        if k:
            out.append(0)
            out.append(data[s])
        lit = e
    literal(lit, n)
    return bytes(out)


def _channel(plane):
    """(compression, bytes) of one h x w uint8 plane."""
    h, w = plane.shape
    if int((plane[:, 1:] != plane[:, :-1]).sum()) > h * 64:       # a photograph: runs would cost more than they save
        return 0, plane.tobytes()
    rows = [_packbits(r) for r in plane]
    if sum(map(len, rows)) + 2 * h >= h * w or max(map(len, rows)) > 65535:
        return 0, plane.tobytes()
    return 1, struct.pack(">%dH" % h, *map(len, rows)) + b"".join(rows)


def over(layers, w, h):
    """The layers flattened bottom to top over white, h x w x 3 uint8: what a viewer that reads no layers shows."""
    base = np.full((h, w, 3), 255.0, dtype=np.float32)
    for _name, pic, visible in layers:
        if visible:
            a = pic[:, :, 3:4].astype(np.float32) / 255.0
            base = base * (1.0 - a) + pic[:, :, :3].astype(np.float32) * a
    return np.rint(base).astype(np.uint8)


def write(path, w, h, layers):
    """layers [(name, h x w x 4 uint8 with the first row at the top, visible)], the bottom one first."""
    if not layers or not (1 <= w <= 30000 and 1 <= h <= 30000):
        raise ValueError("a .psd has 1 to 30000 pixels a side and here at least one layer")
    records, data = bytearray(), bytearray()
    for name, pic, visible in layers:
        if pic.shape != (h, w, 4) or pic.dtype != np.uint8:
            raise ValueError("layer %r is not %d x %d RGBA bytes" % (name, w, h))
        chans = [(cid,) + _channel(pic[:, :, k]) for cid, k in ((-1, 3), (0, 0), (1, 1), (2, 2))]
        records += struct.pack(">4iH", 0, 0, h, w, len(chans))
        for cid, _c, blob in chans:
            records += struct.pack(">hI", cid, len(blob) + 2)
        nm = name.encode("ascii", "replace")[:255]
        nm = bytes([len(nm)]) + nm
        nm += b"\0" * (-len(nm) % 4)
        extra = struct.pack(">II", 0, 0) + nm                      # no mask, default blending ranges
        records += b"8BIMnorm" + struct.pack(">BBBBI", 255, 0, 0 if visible else 2, 0, len(extra)) + extra
        for _cid, c, blob in chans:
            data += struct.pack(">H", c) + blob
    info = struct.pack(">h", len(layers)) + bytes(records) + bytes(data)
    info += b"\0" * (-len(info) % 4)
    section = struct.pack(">I", len(info)) + info + struct.pack(">I", 0)
    flat = over(layers, w, h)
    with open(path, "wb") as fh:
        fh.write(b"8BPS" + struct.pack(">H6xHIIHH", 1, 3, h, w, 8, 3))
        fh.write(struct.pack(">II", 0, 0))                         # colour mode data, image resources: none
        fh.write(struct.pack(">I", len(section)) + section)
        fh.write(struct.pack(">H", 0))
        for k in range(3):
            fh.write(flat[:, :, k].tobytes())


def read_layers(path):
    """{width, height, channels, bits, mode, layers [{name, visible, box}]} from the headers, no pixels; the bottom layer
    first. ValueError when it is not a .psd."""
    with open(path, "rb") as fh:
        head = fh.read(26)
        if len(head) < 26 or head[:4] != b"8BPS":
            raise ValueError("not a .psd")
        version, channels, h, w, bits, mode = struct.unpack(">H6xHIIHH", head[4:])
        if version != 1:
            raise ValueError("version %d of the format (.psb) is not read here" % version)
        for _ in range(2):
            fh.seek(struct.unpack(">I", fh.read(4))[0], 1)
        out = {"width": w, "height": h, "channels": channels, "bits": bits, "mode": mode, "layers": []}
        if struct.unpack(">I", fh.read(4))[0] == 0 or struct.unpack(">I", fh.read(4))[0] == 0:
            return out
        for _ in range(abs(struct.unpack(">h", fh.read(2))[0])):
            top, left, bottom, right, n = struct.unpack(">4iH", fh.read(18))
            fh.seek(6 * n + 8, 1)
            _op, _clip, flags, _pad, size = struct.unpack(">BBBBI", fh.read(8))
            extra = fh.read(size)
            k = 4 + struct.unpack(">I", extra[:4])[0]
            k += 4 + struct.unpack(">I", extra[k:k + 4])[0]
            name = extra[k + 1:k + 1 + extra[k]].decode("latin-1")
            out["layers"].append({"name": name, "visible": not flags & 2, "box": [left, top, right, bottom]})
        return out
