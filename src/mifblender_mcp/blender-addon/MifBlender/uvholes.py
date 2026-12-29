"""Pack UV triangles on a 1024 grid. Coordinates and placements are in UV space, margins in grid texels."""
import math
import time

import numpy as np


SIZE = 1024
ROTATIONS = (0, 90, 45, 135, 180, 270)


class _Expired(Exception):
    pass


def _check(deadline):
    if time.monotonic() >= deadline:
        raise _Expired


def _rotation(degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, s), (-s, c)))


def transform(points, placement):
    """Apply (offset, degrees, scale) to any array of UV pairs."""
    offset, degrees, scale = placement
    return np.asarray(points, dtype=np.float64) @ _rotation(degrees) * scale + offset


def _raster(triangles, width, height, deadline):
    """Cover each triangle's full horizontal span in each closed row of texels it touches.

    Sampling the centres would lose thin strips. The extrema in a row are on the three edges clipped to
    that row. Record the starts and ends of spans so a large triangle costs only one operation per row.
    """
    spans = np.zeros((height, width + 1), dtype=np.int32)
    for tri in triangles:
        _check(deadline)
        first = max(0, math.floor(tri[:, 1].min() - 1e-8))
        last = min(height - 1, math.floor(tri[:, 1].max() + 1e-8))
        rows = np.arange(first, last + 1)
        left = np.full(len(rows), np.inf)
        right = np.full(len(rows), -np.inf)
        for i in range(3):
            a, b = tri[i - 1], tri[i]
            if a[1] > b[1]:
                a, b = b, a
            hit = (rows <= b[1] + 1e-8) & (rows + 1 >= a[1] - 1e-8)
            if not hit.any():
                continue
            if b[1] == a[1]:
                lo, hi = min(a[0], b[0]), max(a[0], b[0])
            else:
                y = rows[hit]
                u = np.clip((y - a[1]) / (b[1] - a[1]), 0, 1)
                v = np.clip((y + 1 - a[1]) / (b[1] - a[1]), 0, 1)
                x0 = a[0] + u * (b[0] - a[0])
                x1 = a[0] + v * (b[0] - a[0])
                lo, hi = np.minimum(x0, x1), np.maximum(x0, x1)
            left[hit] = np.minimum(left[hit], lo)
            right[hit] = np.maximum(right[hit], hi)
        starts = np.maximum(0, np.floor(left - 1e-8).astype(int))
        ends = np.minimum(width, np.floor(right + 1e-8).astype(int) + 1)
        spans[rows, starts] += 1
        spans[rows, ends] -= 1
    return np.cumsum(spans[:, :-1], axis=1, dtype=np.int32) > 0


def _windows(mask, height, width):
    """For every position of a rectangle, whether it contains a set bit. Combine spans with shifted masks."""
    for axis, length in enumerate((height, width)):
        while length > 1:
            step = length // 2
            if axis == 0:
                mask = mask[:-step] | mask[step:]
            else:
                mask = mask[:, :-step] | mask[:, step:]
            length -= step
    return mask


def _position(used, mask, pad, deadline):
    h, w = mask.shape
    _check(deadline)
    if mask.all():
        collisions = _windows(used, h, w)
    else:
        # Correlation counts intersecting texels at every translation. Only read positions where the mask
        # lies wholly on the tile, so the circular part of the FFT never contributes.
        field = np.fft.rfft2(used)
        _check(deadline)
        shape = np.fft.rfft2(mask, s=used.shape, axes=(0, 1))
        _check(deadline)
        collisions = np.fft.irfft2(field * shape.conj()) > 0.5
    _check(deadline)
    free = ~collisions[pad:SIZE - h - pad + 1, pad:SIZE - w - pad + 1]
    if not free.any():
        return None
    y, x = divmod(int(free.argmax()), free.shape[1])
    return x + pad, y + pad


def _trial(islands, order, variants, scale, pad, deadline):
    used = np.zeros((SIZE, SIZE), dtype=bool)
    places = [None] * len(islands)
    for rank, i in enumerate(order):
        for degrees, extent in variants[i]:
            _check(deadline)
            # A small inset keeps extremal vertices off cell boundaries even after the float32 write.
            w, h = np.ceil(extent * (scale * SIZE) + 0.02).astype(int)
            if max(w, h) + 2 * pad > SIZE:
                continue
            points = islands[i] @ _rotation(degrees) * (scale * SIZE)
            origin = points.min(axis=(0, 1))
            mask = _raster(points - origin + 0.01, w, h, deadline)
            if not mask.any():
                return None
            pos = (pad, pad) if not rank else _position(used, mask, pad, deadline)
            if pos is None:
                continue
            x, y = pos
            places[i] = ((np.array(pos) + 0.01 - origin) / SIZE, degrees, scale)
            if rank + 1 < len(order):
                # Grow the occupied side once. Growing both sides would charge the requested gap twice.
                if pad:
                    mask = _windows(np.pad(mask, 2 * pad), 2 * pad + 1, 2 * pad + 1)
                used[y - pad:y + h + pad, x - pad:x + w + pad] |= mask
            break
        else:
            return None
    return places


def _separated(a, others, gap):
    """A separating axis with at least the requested clearance certifies a triangle pair."""
    edges = np.concatenate((np.broadcast_to(a - np.roll(a, 1, axis=0), others.shape),
                            others - np.roll(others, 1, axis=1)), axis=1)
    axes = edges[:, :, ::-1].copy()
    axes[:, :, 0] *= -1
    lengths = np.linalg.norm(axes, axis=2)
    pa = np.einsum("vi,bki->bvk", a, axes)
    pb = np.einsum("bvi,bki->bvk", others, axes)
    distance = np.maximum(pa.min(axis=1) - pb.max(axis=1), pb.min(axis=1) - pa.max(axis=1))
    return bool(np.all(np.any((lengths > 0) & (distance > 0) & (distance >= gap * lengths), axis=1)))


def valid(islands, margin, deadline=math.inf):
    """Check the actual UV triangles independently of the placement grid, including the tile boundary.

    A separating projection is sufficient for clearance. A close corner pair that cannot be certified this
    way is declined even if its exact Euclidean distance might suffice.
    """
    if not len(islands) or not math.isfinite(margin) or margin < 0:
        return False
    gap = margin / SIZE
    boxes = []
    for tri in islands:
        _check(deadline)
        if not len(tri) or not np.isfinite(tri).all() or tri.min() < gap or tri.max() > 1 - gap:
            return False
        boxes.append((tri.min(axis=(0, 1)), tri.max(axis=(0, 1))))
    bounds = np.asarray(boxes)
    for i, a in enumerate(islands):
        _check(deadline)
        lo, hi = boxes[i]
        near = np.all((bounds[:i, 1] + gap >= lo) & (bounds[:i, 0] <= hi + gap), axis=1)
        for j in np.flatnonzero(near):
            _check(deadline)
            b = islands[j]
            blo, bhi = boxes[j]
            candidates = a[np.all((a.max(axis=1) + gap >= blo) & (a.min(axis=1) <= bhi + gap), axis=1)]
            bmin, bmax = b.min(axis=1), b.max(axis=1)
            for t in candidates:
                _check(deadline)
                close = np.all((bmax + gap >= t.min(axis=0)) & (bmin <= t.max(axis=0) + gap), axis=1)
                indices = np.flatnonzero(close)
                for start in range(0, len(indices), 512):
                    _check(deadline)
                    if not _separated(t, b[indices[start:start + 512]], gap):
                        return False
    return True


def pack(islands, margin, rotations=ROTATIONS, seconds=5.0, scaled_margin=0.0):
    """Each island is an (n, 3, 2) array. Return (offset, degrees, common scale) in input order, or None.

    margin is the minimum gap in texels at 1024. scaled_margin, when supplied, is a further minimum in
    source UV units that grows with the trial scale. Only fully checked trials survive the deadline.
    """
    deadline = time.monotonic() + seconds
    if not all(math.isfinite(x) and x >= 0 for x in (margin, scaled_margin, seconds)):
        raise ValueError("Use finite non-negative margins and a finite non-negative time budget.")
    if not len(islands) or not len(rotations) or margin * 2 >= SIZE:
        return None
    best = None
    try:
        source, variants, lengths = [], [], []
        for island in islands:
            _check(deadline)
            tri = np.asarray(island, dtype=np.float64)
            if tri.ndim != 3 or tri.shape[1:] != (3, 2) or not len(tri) or not np.isfinite(tri).all():
                raise ValueError("Give each island at least one finite triangle with three UV pairs.")
            source.append(tri)
            choices = []
            for degrees in rotations:
                _check(deadline)
                points = tri @ _rotation(degrees)
                extent = np.ptp(points, axis=(0, 1))
                choices.append((degrees, extent))
            # Prefer compact boxes, then low rows. A strip can still turn if its preferred direction fails.
            choices.sort(key=lambda c: (round(float(c[1].prod()), 12), c[1][1]))
            variants.append(choices)
            lengths.append(min(float(extent.max()) for _, extent in choices))
        longest = max(lengths)
        if longest <= 0:
            return None
        order = sorted(range(len(source)), key=lambda i: -lengths[i])
        low = 0.0
        high = min((SIZE - 2 * math.ceil(margin) - 0.03) / (SIZE * longest),
                   (SIZE - 0.03) / (SIZE * (longest + 2 * scaled_margin)))
        # Try the geometric upper bound first. A frame containing all the other islands can reach it.
        for step in range(12):
            _check(deadline)
            scale = high if not step else (low + high) * 0.5
            if scale <= 0:
                break
            gap = max(margin, scaled_margin * scale * SIZE)
            places = _trial(source, order, variants, scale, math.ceil(gap), deadline)
            if places is not None:
                moved = []
                for tri, place in zip(source, places):
                    _check(deadline)
                    moved.append(transform(tri, place).astype(np.float32).astype(np.float64))
                if valid(moved, gap, deadline):
                    best = places
                    low = scale
                    if not step:
                        break
                    continue
            high = scale
    except _Expired:
        pass
    return best


def comparison(blender_fill, bitmap_fill):
    """Decide on unrounded measurements. A tie leaves the existing UVs alone."""
    if bitmap_fill is None:
        reason = "No complete layout passed the clearance checks in the search budget."
    elif bitmap_fill <= blender_fill:
        reason = "The bitmap layout did not improve Blender's fill."
    else:
        reason = "The bitmap layout fills more and passed the triangle and margin checks."
    return {"kept": "bitmap" if bitmap_fill is not None and bitmap_fill > blender_fill else "blender",
            "blenderFill": float(blender_fill), "bitmapFill": None if bitmap_fill is None else float(bitmap_fill),
            "reason": reason}
