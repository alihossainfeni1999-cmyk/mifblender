"""UV islands joined back over the seams they do not need, by unfolding one onto the other like a paper model.

WHY (2026-12-25). SMART cuts a mesh wherever its projection turns, so a box is six islands and a prop of many parts a few
thousand: seams nobody asked for, and margins that eat the tile. Measured on 20 props, a CAD part and a character: 433
islands where SMART left 1,597 (medians), 42 % less seam length, stretch 1.00 against 1.02.

HOW. Islands of one density are rigid pieces. Two that share an edge are tried in the order of the seam they would save
(flat seams first, since a seam on a crease shows least): the second is turned and moved, never scaled or mirrored, onto the
shared edges. The join stands when the shared corners land within the tolerance, the outlines do not cross, neither lies
inside the other, and the new outline is not a long arm that would pack badly. Nothing here calls Blender: numpy only.
"""
import heapq
import math

import numpy as np

FLAT_COS = math.cos(math.radians(30.0))
CREASE_WEIGHT = 0.25        # a seam on an edge folded over 30 degrees counts this much of a flat one's length


def _labels(n, a, b):
    """The root of each of n items after joining a[i] with b[i]."""
    parent = np.arange(n)
    while len(a):
        ra, rb = parent[a], parent[b]
        apart = ra != rb
        if not apart.any():
            break
        a, b, ra, rb = a[apart], b[apart], ra[apart], rb[apart]
        np.minimum.at(parent, np.maximum(ra, rb), np.minimum(ra, rb))
        while True:
            up = parent[parent]
            if (up == parent).all():
                break
            parent = up
    return parent


class Layout:
    """A polygon mesh and one UV per corner, in arrays: co (V,3), start and total per face, loop_v and loop_e per
    corner, uv (L,2)."""

    def __init__(self, co, start, total, loop_v, loop_e, uv):
        self.co, self.start, self.total, self.loop_v, self.loop_e = co, start, total, loop_v, loop_e
        self.uv = np.array(uv, dtype=np.float64)
        nl, nf = len(loop_v), len(start)
        order = np.argsort(start, kind="stable")
        self.face = np.repeat(order, total[order])
        nxt = np.arange(nl) + 1
        nxt[start + total - 1] = start
        self.nxt = nxt
        first = start[self.face]
        fan = np.nonzero((np.arange(nl) != first) & (nxt != first))[0]
        self.tri = np.stack([first[fan], fan, nxt[fan]], axis=1)         # corners, fan by fan
        p = co[loop_v[self.tri]]
        n3 = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        self.normal = np.zeros((nf, 3))
        np.add.at(self.normal, self.face[self.tri[:, 0]], n3)
        self.area3 = 0.5 * np.linalg.norm(self.normal, axis=1)
        self.normal /= np.maximum(np.linalg.norm(self.normal, axis=1), 1e-30)[:, None]
        # the two corners of each edge between exactly two faces that run opposite ways along it
        uses = np.bincount(loop_e, minlength=int(loop_e.max()) + 1 if nl else 0)
        by = np.argsort(loop_e, kind="stable")
        by = by[uses[loop_e[by]] == 2]
        a, b = by[0::2], by[1::2]
        ok = loop_v[a] != loop_v[b]
        self.a, self.b, self.nf = a[ok], b[ok], nf

    def split(self):
        """Per two-faced edge: do its faces hold different UVs there?"""
        a, b, uv = self.a, self.b, self.uv
        return (np.abs(uv[a] - uv[self.nxt[b]]).max(axis=1) > 1e-6) | (np.abs(uv[self.nxt[a]] - uv[b]).max(axis=1) > 1e-6)

    def charts(self):
        """The island of each face, 0 to n - 1."""
        keep = ~self.split()
        root = _labels(self.nf, self.face[self.a[keep]], self.face[self.b[keep]])
        return np.unique(root, return_inverse=True)[1].reshape(-1)

    def uv_areas(self):
        """Signed UV area per face."""
        q = self.uv[self.tri]
        d1, d2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
        return np.bincount(self.face[self.tri[:, 0]], weights=0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]),
                           minlength=self.nf)

    def equalize(self, chart):
        """Every island at one density: UV area = world area, sides facing out (a mirrored island is turned over)."""
        n = int(chart.max()) + 1
        area2 = np.bincount(chart, weights=self.uv_areas(), minlength=n)
        area3 = np.bincount(chart, weights=self.area3, minlength=n)
        k = np.sqrt(area3 / np.maximum(np.abs(area2), 1e-30))
        k[np.abs(area2) < 1e-20] = 0.0
        c = chart[self.face]
        self.uv *= k[c][:, None]
        self.uv[:, 0] *= np.where(area2 < 0.0, -1.0, 1.0)[c]


def stretch(lay, chart):
    """Each island's area-weighted stretch at one density, 1 = none: (s1^2 + s2^2 + 1/s1^2 + 1/s2^2) / 4 of each
    triangle's map from the surface to the tile, islands taken as equalize() leaves them. A turned-over triangle counts
    as 1000."""
    t, uv = lay.tri, lay.uv
    p, q = lay.co[lay.loop_v[t]], uv[t]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    l1 = np.maximum(np.linalg.norm(e1, axis=1), 1e-30)
    x2 = (e1 * e2).sum(axis=1) / l1
    y2 = np.linalg.norm(np.cross(e1, e2), axis=1) / l1
    area = 0.5 * l1 * y2
    y2 = np.maximum(y2, 1e-30)
    u1, u2 = (q[:, 1] - q[:, 0]) / l1[:, None], q[:, 2] - q[:, 0]
    w = (u2 - u1 * x2[:, None]) / y2[:, None]
    det = u1[:, 0] * w[:, 1] - u1[:, 1] * w[:, 0]
    norm2 = (u1 ** 2).sum(axis=1) + (w ** 2).sum(axis=1)     # s1^2 + s2^2; s1 s2 = det
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(det > 1e-9, 0.25 * norm2 * (1.0 + 1.0 / np.maximum(det, 1e-30) ** 2), 1000.0)
    d = np.minimum(np.where(area > 0.0, d, 0.0), 1000.0)
    c, n = chart[lay.face[t[:, 0]]], int(chart.max()) + 1
    return np.bincount(c, weights=d * area, minlength=n) / np.maximum(np.bincount(c, weights=area, minlength=n), 1e-30)


def _cross(o, p, q):
    return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])


def _outlines_cross(sa, sb, tol):
    """Do two sets of segments (n, 2, 2) properly cross, past a slack of tol?"""
    if not len(sa) or not len(sb):
        return False
    lo, hi = np.maximum(sa.min(axis=(0, 1)), sb.min(axis=(0, 1))), np.minimum(sa.max(axis=(0, 1)), sb.max(axis=(0, 1)))
    if (lo > hi - tol).any():
        return False
    ka = ((sa.max(axis=1) > lo) & (sa.min(axis=1) < hi)).all(axis=1)
    kb = ((sb.max(axis=1) > lo) & (sb.min(axis=1) < hi)).all(axis=1)
    sa, sb = sa[ka], sb[kb]
    if not len(sa) or not len(sb):
        return False
    if len(sa) * len(sb) > 400000:
        step = max(1, 400000 // len(sb))
        return any(_outlines_cross(sa[i:i + step], sb, tol) for i in range(0, len(sa), step))
    a0, a1, b0, b1 = sa[:, None, 0], sa[:, None, 1], sb[None, :, 0], sb[None, :, 1]
    la = np.maximum(np.linalg.norm(a1 - a0, axis=-1), 1e-30)
    lb = np.maximum(np.linalg.norm(b1 - b0, axis=-1), 1e-30)
    d1, d2 = _cross(a0, a1, b0) / la, _cross(a0, a1, b1) / la
    d3, d4 = _cross(b0, b1, a0) / lb, _cross(b0, b1, a1) / lb
    return bool((((d1 > tol) & (d2 < -tol)) | ((d1 < -tol) & (d2 > tol))).__and__(
        ((d3 > tol) & (d4 < -tol)) | ((d3 < -tol) & (d4 > tol))).any())


def _any_inside(pts, segs):
    """Is any of these points inside the outline (even-odd)?"""
    lo, hi = segs.min(axis=(0, 1)), segs.max(axis=(0, 1))
    pts = pts[((pts > lo) & (pts < hi)).all(axis=1)]
    if not len(pts):
        return False
    if len(pts) * len(segs) > 1000000:
        pts = pts[::len(pts) * len(segs) // 1000000 + 1]
    x, y = pts[:, 0:1], pts[:, 1:2]
    x0, y0, x1, y1 = segs[:, 0, 0], segs[:, 0, 1], segs[:, 1, 0], segs[:, 1, 1]
    hit = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return bool(((hit & (at > x)).sum(axis=1) % 2).any())


def crossed(lay, chart):
    """Per island: does it lie over itself - a triangle turned over, or an outline that crosses itself?"""
    n, uv = int(chart.max()) + 1, lay.uv
    q = uv[lay.tri]
    turned = _cross(q[:, 0], q[:, 1], q[:, 2]) < 0.0
    out = np.bincount(chart[lay.face[lay.tri[:, 0]]], weights=turned, minlength=n) > 0
    rim = np.ones(len(uv), dtype=bool)
    keep = ~lay.split()
    rim[lay.a[keep]] = rim[lay.b[keep]] = False
    rows = np.nonzero(rim)[0]
    c = chart[lay.face[rows]]
    order = np.argsort(c, kind="stable")
    rows, cuts = rows[order], np.searchsorted(c[order], np.arange(n + 1))
    for k in range(n):
        r = rows[cuts[k]:cuts[k + 1]]
        if not out[k] and len(r) > 3:
            segs = np.stack([uv[r], uv[lay.nxt[r]]], axis=1)
            size = float((segs.max(axis=(0, 1)) - segs.min(axis=(0, 1))).max())
            out[k] = _outlines_cross(segs, segs, 1e-5 * size)
    return out


def join(lay, tolerance=0.01, max_side=None, budget=None):
    """Join lay's islands in place; returns {before, after, joined, tried, stopped}. The UVs come out at one density in
    co's units, islands lying over one another where they were: pack after.

    tolerance: how far a shared corner may land from its partner, as a share of the shared run's length. max_side: the
    longest box side a joined island may have, in co's units (default 0.9 of a square holding the whole surface at 60 % fill).
    budget: seconds."""
    import time                                              # noqa: PLC0415
    began = time.time()
    chart = lay.charts()
    n = int(chart.max()) + 1 if len(chart) else 0
    lay.equalize(chart)
    if max_side is None:
        max_side = 0.9 * math.sqrt(max(float(lay.area3.sum()), 1e-30) / 0.6)
    uv, nxt, face = lay.uv, lay.nxt, lay.face
    c_of = chart[face]
    order = np.argsort(c_of, kind="stable")
    cuts = np.searchsorted(c_of[order], np.arange(n + 1))
    corners = [order[cuts[k]:cuts[k + 1]] for k in range(n)]
    # one id per UV point: corners of one island at one vertex with one UV
    _u, point = np.unique(np.stack([c_of, lay.loop_v, np.round(uv[:, 0] / 1e-7).astype(np.int64),
                                    np.round(uv[:, 1] / 1e-7).astype(np.int64)], axis=1), axis=0, return_inverse=True)
    point = point.reshape(-1)
    pos = np.zeros((int(point.max()) + 1 if len(point) else 0, 2))
    pos[point] = uv
    a, b = lay.a, lay.b
    within = (c_of[a] == c_of[b]) & (point[a] == point[nxt[b]]) & (point[nxt[a]] == point[b])
    rim = np.ones(len(uv), dtype=bool)                       # corners whose edge is on their island's outline
    rim[a[within]] = rim[b[within]] = False
    outline = [c[rim[c]] for c in corners]
    areas = np.bincount(chart, weights=lay.area3, minlength=n).tolist()
    seam = np.nonzero(c_of[a] != c_of[b])[0]
    length = np.linalg.norm(lay.co[lay.loop_v[a]] - lay.co[lay.loop_v[b]], axis=1)
    flat = (lay.normal[face[a]] * lay.normal[face[b]]).sum(axis=1) >= FLAT_COS
    worth = length * np.where(flat, 1.0, CREASE_WEIGHT)
    links = [{} for _ in range(n)]                           # island -> {neighbour: [edge rows]}
    for e, x, y in zip(seam.tolist(), c_of[a[seam]].tolist(), c_of[b[seam]].tolist()):
        links[x].setdefault(y, []).append(e)
        links[y].setdefault(x, []).append(e)
    tris = np.full((len(uv), 3), -1)                         # each triangle, on one corner of its own
    tris[lay.tri[:, 1]] = lay.tri
    stamp = [0] * n
    heap = [(-float(worth[rows].sum()), x, y, 0, 0) for x in range(n) for y, rows in links[x].items() if x < y]
    heapq.heapify(heap)
    alive, joined, tried, stopped = [k in range(n) and len(corners[k]) > 0 for k in range(n)], 0, 0, None

    def place(keep, move, rows):
        """The move's turn and shift onto keep over these edges: (turn as a complex, shift, corners that meet) or None."""
        rows = np.asarray(rows)
        here = c_of[a[rows]] == keep
        ka = np.where(here, a[rows], b[rows])
        mb = np.where(here, b[rows], a[rows])
        k = np.concatenate([point[ka], point[nxt[ka]]])
        m = np.concatenate([point[nxt[mb]], point[mb]])
        dst, src = pos[k, 0] + 1j * pos[k, 1], pos[m, 0] + 1j * pos[m, 1]
        cd, cs = dst.mean(), src.mean()
        t = ((dst - cd) * np.conj(src - cs)).sum()
        if abs(t) < 1e-30:
            return None
        t /= abs(t)
        s = cd - t * cs
        off = np.abs(t * src + s - dst)
        run = float(length[rows].sum())
        good = off <= tolerance * run
        both = good[:len(rows)] & good[len(rows):]
        return t, s, rows[both], ka[both], mb[both], run

    while heap:
        if budget is not None and time.time() - began > budget:
            stopped = "the time budget"
            break
        gain, x, y, sx, sy = heapq.heappop(heap)
        if not alive[x] or not alive[y] or stamp[x] != sx or stamp[y] != sy:
            continue
        tried += 1
        keep, move = (x, y) if len(corners[x]) >= len(corners[y]) else (y, x)
        rows = links[keep][move]
        fit = place(keep, move, rows)
        if fit is not None and len(fit[2]) < len(rows) and len(rows) > 1:
            fit = place(keep, move, [max(rows, key=lambda e: worth[e])])      # the whole run does not fit: its best edge
        if fit is None or not len(fit[2]):
            continue
        t, s, met, ka, mb, run = fit
        into = np.concatenate([point[ka], point[nxt[ka]]])
        frm = np.concatenate([point[nxt[mb]], point[mb]])
        ids = np.unique(point[corners[move]])
        was_into = pos[into].copy()
        z = t * (pos[ids, 0] + 1j * pos[ids, 1]) + s
        new = np.stack([z.real, z.imag], axis=1)
        old = pos[ids].copy()
        pos[ids] = new
        ok, oa, ob = True, outline[keep], outline[move]
        wa, wb = oa[~np.isin(oa, ka)], ob[~np.isin(ob, mb)]
        lo = np.minimum(pos[point[oa]].min(axis=0), pos[point[ob]].min(axis=0))
        hi = np.maximum(pos[point[oa]].max(axis=0), pos[point[ob]].max(axis=0))
        side = hi - lo
        if side.max() > max_side or side[0] * side[1] * 0.2 > areas[keep] + areas[move]:
            ok = False
        if ok:
            ta, tb = tris[corners[keep]], tris[corners[move]]
            ta, tb = ta[ta[:, 0] >= 0], tb[tb[:, 0] >= 0]
            both = point[np.concatenate([ta, tb])]
            size0 = _cross(pos[both[:, 0]], pos[both[:, 1]], pos[both[:, 2]])
            # one point where two met, at their mean - unless that turns a thin triangle over or squashes it
            pos[into] = pos[frm] = 0.5 * (pos[into] + pos[frm])
            sa = pos[np.stack([point[oa], point[nxt[oa]]], axis=1)]
            sb = pos[np.stack([point[ob], point[nxt[ob]]], axis=1)]
            size1 = _cross(pos[both[:, 0]], pos[both[:, 1]], pos[both[:, 2]])
            ok = not ((size1 < 0.7 * size0).any()
                      or _outlines_cross(sa[~np.isin(oa, ka)], sb[~np.isin(ob, mb)], 1e-5 * float(side.max()))
                      or _any_inside(pos[point[tb]].mean(axis=1), sa) or _any_inside(pos[point[ta]].mean(axis=1), sb))
        if not ok:
            pos[ids], pos[into] = old, was_into
            continue
        swap = dict(zip(frm.tolist(), into.tolist()))
        mc = corners[move]
        hit = np.isin(point[mc], frm)
        point[mc[hit]] = [swap[v] for v in point[mc[hit]].tolist()]
        corners[keep] = np.concatenate([corners[keep], mc])
        outline[keep] = np.concatenate([wa, wb])
        c_of[mc] = keep
        areas[keep] += areas[move]
        alive[move] = False
        joined += 1
        stamp[keep] += 1
        mine = links[keep]
        del mine[move]
        for z_, rows_ in links[move].items():
            if z_ == keep:
                continue
            mine.setdefault(z_, []).extend(rows_)
            other = links[z_]
            other.setdefault(keep, []).extend(other.pop(move))
        links[move] = {}
        corners[move] = outline[move] = mc[:0]
        for z_, rows_ in mine.items():
            lo_, hi_ = (keep, z_) if keep < z_ else (z_, keep)
            heapq.heappush(heap, (-float(worth[rows_].sum()), lo_, hi_, stamp[lo_], stamp[hi_]))
    lay.uv[:] = pos[point]
    return {"before": n, "after": n - joined, "joined": joined, "tried": tried, "stopped": stopped,
            "seconds": round(time.time() - began, 3)}
