# Copyright 2026 Mifsopo. All Rights Reserved.
"""kit_audit's stack: how far each part of a layered stack has to rise to lie clear of everything under it.

WHY (found 2026-12-06 building hair locks one by one): a pairwise verdict says that two plates cross, not which one must move
nor how far, and moving them by eye threw them outward. Each part's lift is a small linear program: a plane over the part
(an offset and a tilt along its own normal, so a flat plate stays flat), as low as it can be with the part's underside over the
tops of all the parts below, sampled on both.

No op lives here and nothing in the file is moved: ops_kit.op_kit_audit calls measure().
"""
import itertools
import math

import bpy
import numpy as np

from .ops_common import MifOpError, finite_floats

KEYS = ("order", "gap", "maxTilt", "up")
MAX_PARTS = 500


def read(raw, names, tail):
    """{order, gap, maxTilt, up} checked. order: bottom to top."""
    if raw is True:
        raw = {}
    if isinstance(raw, list):
        raw = {"order": raw}
    if not isinstance(raw, dict) or set(raw) - set(KEYS):
        raise MifOpError("stack is true (objects are listed bottom to top), a list of them in that order, or {%s}, got %r. %s"
                         % (", ".join(KEYS), raw, tail))
    order = raw.get("order") or list(names)
    if not isinstance(order, list) or len(order) < 2 or len(set(map(str, order))) != len(order) or set(map(str, order)) - set(names):
        raise MifOpError("stack order is two or more of objects, each once, bottom to top; got %r. %s" % (order, tail))
    if len(order) > MAX_PARTS:
        raise MifOpError("stack takes up to %d parts, got %d. %s" % (MAX_PARTS, len(order), tail))
    gap, tilt = finite_floats([raw.get("gap", 0.0005), raw.get("maxTilt", 30.0)], "stack gap, maxTilt")
    if gap < 0 or not 0 <= tilt <= 80:
        raise MifOpError("stack gap is 0 or more (scene units) and maxTilt 0 to 80 degrees, got %g and %g. %s" % (gap, tilt, tail))
    up = raw.get("up")
    if up is not None:
        if not isinstance(up, (list, tuple)) or len(up) != 3 or not any(finite_floats(list(up), "stack up")):
            raise MifOpError("stack up is [x, y, z], got %r. %s" % (up, tail))
        up = np.array(finite_floats(list(up), "stack up"))
        up = up / np.linalg.norm(up)
    return {"order": order, "gap": gap, "maxTilt": math.radians(tilt), "up": up}


class _Part:
    def __init__(self, name, depsgraph):
        ob = bpy.data.objects[name]
        me = ob.evaluated_get(depsgraph).data
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        mw = np.array(ob.matrix_world)
        self.name = name
        self.co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        self.polys = [tuple(p.vertices) for p in me.polygons]
        if not self.polys:
            raise MifOpError("'%s' has no faces to stack. NOTHING was audited." % name)
        edges = np.empty(len(me.edges) * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", edges)
        self.edges = edges.reshape(-1, 2)
        self.matrix = np.eye(4)
        self._tree()

    def _tree(self):
        from mathutils.bvhtree import BVHTree                        # noqa: PLC0415
        self.tree = BVHTree.FromPolygons(self.co.tolist(), self.polys)
        self.lo, self.hi = self.co.min(0), self.co.max(0)

    def face(self):
        """(its middle, its thin direction, whether that has a side): area-weighted, so a dense end does not pull it."""
        cen, nrm = [], []
        for p in self.polys:
            v = self.co[list(p)]
            nrm.append(np.cross(v - v[0], np.roll(v, -1, 0) - v[0]).sum(0) / 2)
            cen.append(v.mean(0))
        cen, nrm = np.array(cen), np.array(nrm)
        area = np.linalg.norm(nrm, axis=1)
        total = area.sum() or 1.0
        mid = (cen * area[:, None]).sum(0) / total
        mean = nrm.sum(0) / total
        if np.linalg.norm(mean) > .3:                                 # an open sheet faces one way
            return mid, mean / np.linalg.norm(mean), True
        # A CLOSED PLATE'S NORMALS CANCEL: the direction most of its area faces, either way, is its thin one
        w = nrm / np.maximum(area, 1e-30)[:, None]
        _val, vec = np.linalg.eigh((w * area[:, None]).T @ w)
        return mid, vec[:, 2], False

    def samples(self, step):
        """Its corners, points along its edges no further apart than step, and its faces' middles."""
        out = [self.co, np.array([self.co[list(p)].mean(0) for p in self.polys])]
        a, b = self.co[self.edges[:, 0]], self.co[self.edges[:, 1]]
        n = np.clip(np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(int), 1, 64)
        for k in range(2, int(n.max(initial=1)) + 1):
            m = n == k
            if m.any():
                t = (np.arange(1, k) / k)[None, :, None]
                out.append((a[m][:, None] * (1 - t) + b[m][:, None] * t).reshape(-1, 3))
        return np.concatenate(out)

    def lift(self, matrix):
        self.co = self.co @ matrix[:3, :3].T + matrix[:3, 3]
        self.matrix = matrix @ self.matrix
        self._tree()


def _crossings(a, b):
    """The edges of either part that pass through a face of the other."""
    if (a.lo > b.hi).any() or (b.lo > a.hi).any():
        return 0
    from mathutils import Vector                                     # noqa: PLC0415
    n = 0
    for p, q in ((a, b), (b, a)):
        s, e = p.co[p.edges[:, 0]], p.co[p.edges[:, 1]]
        near = ((np.minimum(s, e) <= q.hi) & (np.maximum(s, e) >= q.lo)).all(1)
        for u, v in zip(s[near], e[near]):
            d = v - u
            size = float(np.linalg.norm(d))
            if size > 1e-12 and q.tree.ray_cast(Vector(u), Vector(d / size), size)[0] is not None:
                n += 1
    return n


def _least_plane(uv, need, slope, size):
    """(offset, slope u, slope v) of the lowest plane over every need, its slopes within +-slope. The lowest: least in the
    middle, with a twentieth of what the tilt adds at the ends, so a part is not tilted for nothing. Three unknowns: the best
    corner of the constraints met so far, the worst broken one added until none is."""
    rows = np.column_stack([np.ones(len(uv)), uv])
    fixed = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    f_need = np.full(4, -slope)
    flat = np.array([[0, 1, 0], [0, 0, 1]], float)                    # where the cost bends, not limits
    picked = [int(np.argmax(need))]
    best = np.array([max(need.max(), 0.0), 0.0, 0.0])
    for _ in range(80):
        g, h = np.vstack([fixed, rows[picked]]), np.concatenate([f_need, need[picked]])
        all_g, all_h = np.vstack([g, flat]), np.concatenate([h, [0, 0]])
        trip = np.array(list(itertools.combinations(range(len(all_g)), 3)))
        mats, rhs = all_g[trip], all_h[trip]
        ok = np.abs(np.linalg.det(mats)) > 1e-12
        xs = np.linalg.solve(mats[ok], rhs[ok][..., None])[..., 0]
        xs = xs[(xs @ g.T >= h - 1e-9).all(1)]
        if not len(xs):
            return best
        x = xs[np.argmin(xs[:, 0] + .05 * size * np.abs(xs[:, 1:]).sum(1))]
        short = need - rows @ x
        worst = int(np.argmax(short))
        if short[worst] <= 1e-7 * max(size, 1e-6) or worst in picked:
            x[0] += max(float(short[worst]), 0.0)
            return x
        picked.append(worst)
    x[0] += max(float(short.max()), 0.0)
    return x


def _needs(part, lower, mid, n, u, v, step, gap):
    """[(u, v, rise)] - where part and lower lie over each other along n, how far part must rise there."""
    from mathutils import Vector                                     # noqa: PLC0415
    axes = np.stack([u, v], 1)
    p_uv, l_uv = (part.co - mid) @ axes, (lower.co - mid) @ axes
    if (p_uv.min(0) > l_uv.max(0)).any() or (l_uv.min(0) > p_uv.max(0)).any():
        return []
    heights = np.concatenate([(part.co - mid) @ n, (lower.co - mid) @ n])
    top, bottom = float(heights.max()) + 1.0, float(heights.min()) - 1.0
    vn = Vector(n)
    out = []
    for own, pts in ((True, part.samples(step)), (False, lower.samples(step))):
        at = (pts - mid) @ axes
        other = l_uv if own else p_uv
        keep = ((at >= other.min(0) - 1e-9) & (at <= other.max(0) + 1e-9)).all(1)
        for p, q in zip(pts[keep], at[keep]):
            h = float((p - mid) @ n)
            base = Vector(p - n * h)
            over = lower.tree.ray_cast(base + vn * top, -vn)[0]
            under = part.tree.ray_cast(base + vn * bottom, vn)[0]
            if (over if own else under) is None:
                continue                                             # the two do not lie over each other here
            hi = h if over is None else float((np.array(over) - mid) @ n)
            lo = h if under is None else float((np.array(under) - mid) @ n)
            out.append((q[0], q[1], hi - lo + gap))
    return out


def _ups(faces, up):
    """Which way each part faces the outside of the stack. Given up, that side. Else an open sheet knows; a closed plate's normals
    cancel, so it takes the side of the nearest part under it, and the whole stack is turned over when its parts then lie
    under one another's undersides more than over their tops. (Judged by the LOWER part's normal: a tipped shingle set to the
    side of the one below lies under its own plane, measured 2026-12-25.)"""
    out, vote = [], 0.0
    for j, (mid, n, sided) in enumerate(faces):
        if up is not None:
            out.append(-n if n @ up < 0 else n)
            continue
        k = min(range(j), key=lambda i: np.linalg.norm(faces[i][0] - mid)) if j else None
        if not sided and k is not None and n @ out[k] < 0:
            n = -n
        if k is not None:
            d = mid - faces[k][0]
            vote += float(d @ out[k]) / (np.linalg.norm(d) or 1.0)
        out.append(n)
    if up is None and vote < 0 and not any(s for _m, _n, s in faces):
        out = [-n for n in out]
    return out


def measure(spec, depsgraph):
    """The stack's answer: each part's lift from the bottom up, and the edge crossings before and after."""
    parts = [_Part(n, depsgraph) for n in spec["order"]]
    faces = [p.face() for p in parts]
    ups = _ups(faces, spec["up"])
    pairs = list(itertools.combinations(range(len(parts)), 2))
    before = sum(_crossings(parts[i], parts[j]) for i, j in pairs)
    rows = []
    for j, part in enumerate(parts):
        mid, n = faces[j][0], ups[j]
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < .9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        at = (part.co - mid) @ np.stack([u, v], 1)
        size = float(np.ptp(at, axis=0).max()) or 1e-6
        start, below, x = part.co, [], np.zeros(3)
        left = 0
        for fine in (1, 2, 4):
            # AN EDGE OVER AN EDGE is a high point between samples of either: closer ones when some crossing is left
            need, below = [], []
            for low in parts[:j]:
                got = _needs(part, low, mid, n, u, v, size / (24 * fine), spec["gap"])
                if got:
                    below.append(low.name)
                    need += got
            if not need:
                break
            arr = np.array(need)
            if arr[:, 2].max() <= 0:
                break
            # nothing sinks: the plane is 0 or more over the part's own corners too
            corners = np.column_stack([at, np.zeros(len(at))])
            arr = np.concatenate([arr, corners])
            x = _least_plane(arr[:, :2], np.maximum(arr[:, 2], 0.0), math.tan(spec["maxTilt"]), size)
            m = np.eye(4)
            slope = x[1] * u + x[2] * v
            m[:3, :3] += np.outer(n, slope)
            m[:3, 3] = n * (x[0] - float(mid @ slope))
            part.matrix = np.eye(4)
            part.co = start
            part.lift(m)
            left = sum(_crossings(part, low) for low in parts[:j])
            if not left:
                break
            if fine < 4:
                part.co = start
                part._tree()
        if not x.any():
            left = sum(_crossings(part, low) for low in parts[:j])
        rise = x[0] + at @ x[1:]
        rows.append({"object": part.name, "offset": round(float(x[0]), 6),
                     "tiltDegrees": round(math.degrees(math.atan(float(np.hypot(x[1], x[2])))), 3),
                     "maxLift": round(float(rise.max()), 6), "along": [round(float(c), 5) for c in n],
                     "over": below[:20], "crossingsLeft": left,
                     "matrix": None if not x.any() else [[round(float(c), 7) for c in r] for r in part.matrix]})
    return {"order": spec["order"], "gap": spec["gap"], "parts": rows,
            "toLift": sum(1 for r in rows if r["maxLift"] > 1e-6), "crossings": before,
            "crossingsLifted": sum(_crossings(parts[i], parts[j]) for i, j in pairs),
            "note": "lift each part's points by its world matrix, from the bottom up as listed: offset along its own normal at its "
                    "middle, tilted with it, so a flat part stays flat. Nothing was moved here"}
