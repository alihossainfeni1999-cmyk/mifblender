# Copyright 2026 Mifsopo. All Rights Reserved.
"""fasteners: rivets, bolts or beads set evenly along a ring, a line or an edge loop of a mesh, each seated on its surface
(2026-12-25).

THE GAP. A row of rivets was one hand-made head, an object_array round a radius that had to be worked out, and a look at
whether any floated: the array does not know the surface. Here every head is put on the nearest point of the evaluated
surface, turned to its normal, and its foot runs down past the lowest part of the surface under it, so none can float; the
reply says the number, the triangles and the gap measured on the finished mesh.
"""
from __future__ import annotations

import math

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .ops_common import (MifOpError, finite_floats, get_object, own_layers, reject_unknown, remove_objects, rnd, take, take_bool, take_float, take_int)

_KEYS = ("object", "ring", "line", "edges", "edge", "closed", "inset", "facing", "count", "spacing", "kind", "source",
         "size", "height", "segments", "washer", "material", "name", "join", "asDetail")
_KINDS = ("RIVET", "BOLT", "BEAD")
_HEIGHT = {"RIVET": 0.35, "BOLT": 0.42, "BEAD": 0.5}      # of the size, when none is given
_MAX = 2000


def _vec(raw, what, tail):
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("%s is [x, y, z] in world metres, got %r. %s" % (what, raw, tail))
    return Vector(finite_floats(list(raw), what))


def _edge_path(me, mw, params, tail):
    """The world points of an edge chain - the edges given, or the loop walked from one edge - and whether it closes, with
    per point the faces beside it: (points, closed, face pairs per piece, the edge indices)."""
    if params.get("edges") is not None and params.get("edge") is not None:
        raise MifOpError("edges is the whole chain, edge one edge of a loop to walk; pass one. %s" % tail)
    n = len(me.edges)
    walk = params.get("edge") is not None
    raw = [params["edge"]] if walk else params["edges"]
    if not isinstance(raw, (list, tuple)) or not raw or any(isinstance(e, bool) or not isinstance(e, int) or not 0 <= e < n
                                                            for e in raw):
        raise MifOpError("%s of the mesh's edges (0-%d), got %r. %s"
                         % ("edge is the index of one" if walk else "edges is a list of indices", n - 1,
                            params.get("edge") if walk else raw, tail))
    faces = {}
    for p in me.polygons:
        for k in p.edge_keys:
            faces.setdefault(k, []).append(p.index)
    co = [mw @ v.co for v in me.vertices]
    if walk:
        at = {}
        for e in me.edges:
            for v in e.vertices:
                at.setdefault(v, []).append(e.index)

        def bend(ei):
            """The angle between an edge's two faces: a rim is followed along its rim, a flat grid along its loop."""
            f = faces.get(tuple(sorted(me.edges[ei].vertices)), [])
            return me.polygons[f[0]].normal.angle(me.polygons[f[1]].normal, 0.0) if len(f) == 2 else math.pi
        sharp = bend(raw[0]) > math.radians(30)
        chain = [raw[0]]
        for forward in (True, False):
            cur = raw[0]
            tip = me.edges[cur].vertices[1 if forward else 0]
            while True:
                back = [v for v in me.edges[cur].vertices if v != tip][0]
                mine = set(faces.get(tuple(sorted(me.edges[cur].vertices)), []))
                options = []
                for e in at[tip]:
                    if e == cur or (bend(e) > math.radians(30)) != sharp:
                        continue
                    if not sharp and mine & set(faces.get(tuple(sorted(me.edges[e].vertices)), [])):
                        continue                                          # shares a face: a turn, not the loop going on
                    other = [v for v in me.edges[e].vertices if v != tip][0]
                    options.append(((co[tip] - co[back]).angle(co[other] - co[tip], math.pi), e, other))
                if not options or min(options)[0] > math.radians(75):
                    break
                _a, cur, nxt = min(options)
                if cur in chain:
                    break
                chain.insert(len(chain) if forward else 0, cur)
                tip = nxt
            if len(chain) > 2 and set(me.edges[chain[0]].vertices) & set(me.edges[chain[-1]].vertices):
                break                                                     # it came round
        raw = chain
    links = {}
    for e in dict.fromkeys(raw):
        a, b = me.edges[e].vertices
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    ends = [v for v, o in links.items() if len(o) == 1]
    if any(len(o) > 2 for o in links.values()) or len(ends) not in (0, 2):
        raise MifOpError("edges are not one chain: every vertex on it joins two of them, but for the two ends. %s" % tail)
    order, prev = [ends[0] if ends else next(iter(links))], None
    while True:
        nxt = [v for v in links[order[-1]] if v != prev]
        if not nxt or nxt[0] == order[0] or len(order) > len(links):
            break
        prev = order[-1]
        order.append(nxt[0])
    if len(order) != len(links):
        raise MifOpError("edges are more than one chain. %s" % tail)
    closed = not ends
    pieces = [(order[i], order[(i + 1) % len(order)]) for i in range(len(order) - (0 if closed else 1))]
    return [co[v] for v in order], closed, [faces.get(tuple(sorted(p)), []) for p in pieces], sorted(set(raw))


def _face_normal(obj, i):
    return (obj.matrix_world.to_3x3().inverted_safe().transposed() @ obj.data.polygons[i].normal).normalized()


def _inset_path(obj, pts, closed, beside, inset, margin, facing, tail):
    """The edge chain moved `inset` in over one face of each edge, mitred at its corners; an open chain also starts and ends
    `margin` in from its ends, so no head hangs over a corner. (points, pieces lost at the start)"""
    n, segs = len(pts), len(beside)
    if inset > 0:
        ins = []
        for i, near in enumerate(beside):
            if not near:
                raise MifOpError("a loose edge has no face to set them in from. %s" % tail)
            f = max(near, key=lambda j: _face_normal(obj, j).dot(facing) if facing is not None else obj.data.polygons[j].area)
            tan = (pts[(i + 1) % n] - pts[i]).normalized()
            v = _face_normal(obj, f).cross(tan).normalized()
            ins.append(v if (obj.matrix_world @ obj.data.polygons[f].center - pts[i]).dot(v) > 0 else -v)
        moved = []
        for i, p in enumerate(pts):
            a = ins[i - 1] if closed or i else ins[0]
            b = ins[i % segs] if closed or i < segs else ins[-1]
            moved.append(p + (a + b) * (inset / max(0.4, 1.0 + a.dot(b))))
        pts = moved
    gone = 0
    if not closed and margin > 0:
        total = sum((q - p).length for p, q in zip(pts, pts[1:]))
        if total <= 2 * margin:
            raise MifOpError("the edge is %.4g m long, too short for a head at each end. %s" % (total, tail))
        for end in range(2):                                              # shorten one end, turn round, shorten the other
            left = margin
            while (pts[1] - pts[0]).length <= left:
                left -= (pts[1] - pts[0]).length
                pts = pts[1:]
                gone += 1 - end
            pts = ([pts[0] + (pts[1] - pts[0]).normalized() * left] + list(pts[1:]))[::-1]
    return pts, gone


def _along(pts, closed, count, spacing, size, tail):
    """Evenly spaced places on the path: [(point, tangent, piece index)], the step between them."""
    segs = len(pts) if closed else len(pts) - 1
    lens = [(pts[(i + 1) % len(pts)] - pts[i]).length for i in range(segs)]
    total = sum(lens)
    if total < 1e-9:
        raise MifOpError("the path has no length. %s" % tail)
    if count is None:
        count = max(1, int(round(total / spacing))) + (0 if closed else 1)
    if not 1 <= count <= _MAX:
        raise MifOpError("that is %d fasteners; 1 to %d in one call. %s" % (count, _MAX, tail))
    step = total / count if closed else total / max(1, count - 1)
    if count > 1 and step < size:
        raise MifOpError("%d fasteners %.4g m wide do not fit on a path %.4g m long: they would be %.4g m apart. %s"
                         % (count, size, total, step, tail))
    out, i, done = [], 0, 0.0
    for k in range(count):
        want = step * k if count > 1 or closed else total / 2
        while i < segs - 1 and done + lens[i] < want - 1e-12:
            done += lens[i]
            i += 1
        a, b = pts[i], pts[(i + 1) % len(pts)]
        out.append((a.lerp(b, min(1.0, (want - done) / max(lens[i], 1e-12))), (b - a).normalized(), i))
    return out, step


def _head(kind, size, height, foot, segments, washer):
    """(vertices, faces, flat?) of one closed head standing on z 0, its foot down to -foot."""
    a = size / 2.0
    if kind == "BOLT":
        segments = 6
        prof = [(a, -foot), (a, height * 0.86), (a * 0.86, height)]
        if washer:
            return _turn([(a * 1.3, -foot), (a * 1.3, height * 0.2), (a, height * 0.2)], 12), \
                _turn([(a, height * 0.1)] + prof[1:], 6)
    elif kind == "BEAD":
        prof = [(a, -foot)] + [(a * math.cos(t), height * math.sin(t)) for t in (0.45, 0.95)] + [(0.0, height)]
    else:
        prof = [(a, -foot), (a, height * 0.18), (a * 0.72, height * 0.74), (0.0, height)]
    return (_turn(prof, segments),)


def _turn(prof, n):
    verts, faces, rows = [], [], []
    for r, z in prof:
        if r < 1e-12:
            rows.append([len(verts)])
            verts.append((0.0, 0.0, z))
        else:
            rows.append(list(range(len(verts), len(verts) + n)))
            verts += [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for k in range(n)]
    for lo, hi in zip(rows, rows[1:]):
        for k in range(n):
            q = (k + 1) % n
            faces.append([lo[k], lo[q], hi[0]] if len(hi) == 1 else [lo[k], lo[q], hi[q], hi[k]])
    faces.append(list(reversed(rows[0])))
    if len(rows[-1]) > 1:
        faces.append(list(rows[-1]))
    return verts, faces


def _source_part(src, size, tail):
    """The caller's own fastener: its origin is its seat, its +Z points out of the surface; scaled to size when given."""
    me = src.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    try:
        verts = [v.co.copy() for v in me.vertices]
        faces = [list(p.vertices) for p in me.polygons]
        mats = [p.material_index for p in me.polygons]
        smooth = [p.use_smooth for p in me.polygons]
    finally:
        src.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    if not faces:
        raise MifOpError("source '%s' has no faces. %s" % (src.name, tail))
    wide = max(max(v[i] for v in verts) - min(v[i] for v in verts) for i in (0, 1))
    if not wide > 1e-9:
        raise MifOpError("source '%s' has no width across X and Y; its +Z points out of the surface. %s" % (src.name, tail))
    if size is not None:
        verts = [v * (size / wide) for v in verts]
        wide = size
    return verts, faces, mats, smooth, wide


def op_fasteners(params):
    """Rivets, bolts or beads set evenly along a ring, a line or an edge loop, each seated on a mesh's surface and turned to it.

    object (str)      the mesh they sit on (its evaluated surface; it is not changed unless join is true)
    THE PATH, one of:
      ring {center, radius, axis}   a circle in the world; axis X | Y | Z or [x, y, z] (default Z), phase in degrees
      line [[x, y, z], ...]         through these world points; closed true joins the last to the first
      edge (int)                    one edge of the mesh: its whole loop or rim is walked
      edges [int]                   exactly this chain of edges
      inset (metres)                edge / edges: how far in from the edge, over the face that looks most along facing
                                    [x, y, z] (default the larger of the edge's two faces)
    count, or spacing in metres (rounded to a whole number that fits); an open path has one at each end
    kind RIVET (a domed head, default) | BOLT (a hexagon head, washer true adds one) | BEAD (a half ball), or source: an object
                      of your own, its origin the seat and its +Z the way out
    size (metres)     the head's width; height (default by kind); segments round it (default 8, 3-32; a bolt has 6)
    material, name    the new object's (default <object>_Fasteners); one object holds them all
    join true         puts them into the mesh itself
    asDetail true     makes <object>_detail, a copy of the mesh with the fasteners on it, to bake their normals from
                      (recipe_detail_bake {object, detail}): the game mesh keeps its triangles

    Reply: count, step, trianglesEach, triangles, seated (heads whose whole foot is under the surface, read off the finished
    mesh; always the count) and each place. Refused before anything exists: heads that would overlap, a path point farther
    from the surface than the head is wide (the ring or line is not on it), a chain that is no chain.
    """
    tail = "NOTHING was created."
    reject_unknown(params, _KEYS, "fasteners", {"radius": "a ring's radius goes in ring {center, radius, axis}; the head's "
                                                          "width is size"})
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    ways = [k for k in ("ring", "line", "edge", "edges") if params.get(k) is not None]
    if len(ways) != 1:
        raise MifOpError("pass one path: ring {center, radius, axis}, line [[x, y, z], ...], edge or edges; got %s. %s"
                         % (", ".join(ways) or "none", tail))
    join, detail = take_bool(params, "join", default=False), take_bool(params, "asDetail", default=False)
    if join and detail:
        raise MifOpError("join puts them on the mesh, asDetail on a copy of it; pass one. %s" % tail)
    kind = str(take(params, "kind", default="RIVET", kind=str)).upper()
    source = take(params, "source", default=None, kind=str)
    if source is None and kind not in _KINDS:
        raise MifOpError("kind is %s, or pass source, an object of your own; got %r. %s" % (", ".join(_KINDS), kind, tail))
    own = [k for k in ("kind", "height", "segments", "washer", "material") if source is not None and params.get(k) is not None]
    if own:
        raise MifOpError("source brings its own shape and materials: not with %s. %s" % (", ".join(own), tail))
    washer = take_bool(params, "washer", default=False)
    if washer and kind != "BOLT":
        raise MifOpError("washer goes under a BOLT. %s" % tail)
    size = take_float(params, "size", required=source is None)
    if size is not None and not size > 0:
        raise MifOpError("size is the head's width, above 0 metres, got %g. %s" % (size, tail))
    part = None
    if source is not None:
        part = _source_part(get_object(source, want_mesh=True), size, tail)
        size = part[4]
    rim = size / 2.0 * (1.3 if washer else 1.0)
    height = take_float(params, "height", default=None if source is not None else size * _HEIGHT[kind])
    segments = take_int(params, "segments", default=8)
    if not 3 <= segments <= 32 or (height is not None and not height > 0):
        raise MifOpError("segments is 3-32 and height above 0, got %d and %r. %s" % (segments, height, tail))
    count, spacing = take_int(params, "count", default=None), take_float(params, "spacing", default=None)
    if (count is None) == (spacing is None) or (spacing is not None and not spacing > 0):
        raise MifOpError("pass count, or spacing above 0 metres - one of the two. %s" % tail)
    mat = None
    if params.get("material") is not None:
        mat = bpy.data.materials.get(str(params["material"]))
        if mat is None:
            raise MifOpError("no material named %r. %s" % (params["material"], tail))
    for key in ("inset", "facing"):
        if params.get(key) is not None and ways[0] not in ("edge", "edges"):
            raise MifOpError("%s moves the row in from an edge: with edge or edges. %s" % (key, tail))
    if params.get("closed") is not None and ways[0] != "line":
        raise MifOpError("closed joins a line's ends; a ring is closed and an edge chain is as it is. %s" % tail)

    # the surface: evaluated, in the world
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        mw = ev.matrix_world.copy()
        co = [mw @ v.co for v in me.vertices]
        polys = [tuple(p.vertices) for p in me.polygons]
    finally:
        ev.to_mesh_clear()
    if not polys:
        raise MifOpError("'%s' has no faces to seat a fastener on. %s" % (obj.name, tail))
    tree = BVHTree.FromPolygons(co, polys)
    flip = -1.0 if mw.determinant() < 0 else 1.0

    edges_used, beside, inset, facing = None, None, 0.0, None
    if ways[0] == "ring":
        ring = params["ring"]
        if not isinstance(ring, dict) or set(ring) - {"center", "radius", "axis", "phase"} or ring.get("radius") is None:
            raise MifOpError("ring is {center [x, y, z], radius, axis, phase}, got %r. %s" % (ring, tail))
        centre = _vec(ring["center"], "ring.center", tail) if ring.get("center") is not None else mw.translation
        big, phase = take_float(ring, "radius"), math.radians(take_float(ring, "phase", default=0.0))
        ax = ring.get("axis", "Z")
        if isinstance(ax, str):
            if ax.upper() not in ("X", "Y", "Z"):
                raise MifOpError("ring.axis is X, Y, Z or [x, y, z], got %r. %s" % (ax, tail))
            ax = [1.0 if ax.upper() == c else 0.0 for c in "XYZ"]
        ax = _vec(ax, "ring.axis", tail)
        if not big > 0 or ax.length < 1e-9:
            raise MifOpError("ring.radius is above 0 and its axis not zero. %s" % tail)
        ax.normalize()
        u = (Vector((1, 0, 0)) if abs(ax.x) < 0.9 else Vector((0, 1, 0)))
        u = (u - ax * u.dot(ax)).normalized()
        v = ax.cross(u)
        if count is None:
            count = max(1, int(round(2 * math.pi * big / spacing)))
        if count > 1 and 2 * big * math.sin(math.pi / count) < size:
            raise MifOpError("%d fasteners %.4g m wide do not fit round a ring of radius %.4g m. %s"
                             % (count, size, big, tail))
        if not 1 <= count <= _MAX:
            raise MifOpError("that is %d fasteners; 1 to %d in one call. %s" % (count, _MAX, tail))
        places, step = [], 2 * math.pi * big / count
        for k in range(count):
            t = phase + 2 * math.pi * k / count
            places.append((centre + (u * math.cos(t) + v * math.sin(t)) * big, v * math.cos(t) - u * math.sin(t), 0))
    else:
        if ways[0] == "line":
            raw = params["line"]
            if not isinstance(raw, (list, tuple)) or len(raw) < 2:
                raise MifOpError("line is two or more [x, y, z] world points, got %r. %s" % (raw, tail))
            pts, closed = [_vec(p, "line", tail) for p in raw], take_bool(params, "closed", default=False)
        else:
            pts, closed, beside, edges_used = _edge_path(obj.data, obj.matrix_world, params, tail)
            inset = take_float(params, "inset", default=0.0)
            facing = _vec(params["facing"], "facing", tail) if params.get("facing") is not None else None
            if inset < 0:
                raise MifOpError("inset is 0 or above, got %g. %s" % (inset, tail))
            pts, gone = _inset_path(obj, pts, closed, beside, inset, max(inset, rim) if not closed else 0.0, facing, tail)
        places, step = _along(pts, closed, count, spacing, size, tail)
        if beside is not None:
            beside = beside[gone:]
        count = len(places)

    seats = []
    for k, (p, tan, piece) in enumerate(places):
        loc, nrm, _i, dist = tree.find_nearest(p)
        if loc is None or dist > size:
            raise MifOpError("place %d, at %s, is %.4g m from the surface of '%s' - farther than a head is wide, so the path is "
                             "not on it. The nearest surface point is %s. %s"
                             % (k, rnd(list(p), 4), dist, obj.name, rnd(list(loc), 4), tail))
        # on the edge between two facets of a round wall either face may be the nearest: the way between them is the wall's own
        near = {i: n for _p, n, i, _d in tree.find_nearest_range(loc, size * 0.2) if n.dot(nrm) > 0.75}
        both = sum(near.values(), Vector())
        nrm = ((both if both.length > 1e-6 else nrm) * flip).normalized()
        if inset <= 0 and beside is not None:                                 # on the edge itself: halfway between its faces
            both = sum((_face_normal(obj, i) for i in beside[piece]), Vector())
            nrm = both.normalized() if both.length > 1e-6 else nrm
        x = tan - nrm * tan.dot(nrm)
        if x.length < 1e-6:
            x = nrm.orthogonal()
        x.normalize()
        seats.append((loc, Matrix((x, nrm.cross(x), nrm)).transposed()))

    def under(loc, rot, r):
        """How far the surface falls away below a head's rim: the deepest of twelve points round it."""
        low = 0.0
        for j in range(12):
            t = math.pi * j / 6
            q = loc + rot @ Vector((r * math.cos(t), r * math.sin(t), 0.0))
            hit, _n, _f, d = tree.ray_cast(q + rot.col[2] * size, -rot.col[2], size * 3.0)
            low = max(low, (d - size) if hit is not None else size * 0.5)
        return low
    verts, faces, face_mats, smooth, uvs, lows = [], [], [], [], [], []
    for loc, rot in seats:
        low = under(loc, rot, rim)
        lows.append(low)
        if part is not None:
            pieces, sink = [(part[0], part[1])], low
        else:
            pieces, sink = _head(kind, size, height, low + 0.04 * size, segments, washer), 0.0
        for pv, pf in pieces:
            at = len(verts)
            verts += [loc + rot @ (Vector(v) - Vector((0, 0, sink))) for v in pv]
            for j, f in enumerate(pf):
                faces.append([i + at for i in f])
                face_mats.append(part[2][j] if part is not None else 0)
                smooth.append(part[3][j] if part is not None else kind != "BOLT")
                uvs.append([(0.5 + pv[i][0] / (2.7 * rim), 0.5 + pv[i][1] / (2.7 * rim)) for i in f])

    name = take(params, "name", default=obj.name + ("_detail" if detail else "_Fasteners"), kind=str)
    new = bpy.data.meshes.new(name)
    inv = obj.matrix_world.inverted_safe()
    new.from_pydata([inv @ v for v in verts], [], faces)
    if flip < 0:
        new.flip_normals()
    active_uv = obj.data.uv_layers.active
    layer = new.uv_layers.new(name=active_uv.name if active_uv is not None else "UVMap")
    for p, uv, s, m in zip(new.polygons, uvs, smooth, face_mats):
        p.use_smooth, p.material_index = s, m
        corners = uv if flip > 0 else list(reversed(uv))
        for li, c in zip(p.loop_indices, corners):
            layer.data[li].uv = c
    for m in ([s.material for s in bpy.data.objects[source].material_slots] if source is not None else [mat] if mat else []):
        new.materials.append(m)
    if mat is None and source is None and (join or detail) and obj.data.materials:
        new.materials.append(obj.data.materials[0])
    if new.validate():
        bpy.data.meshes.remove(new)
        raise MifOpError("the fasteners' mesh was not valid. %s" % tail)
    tris = sum(len(p.vertices) - 2 for p in new.polygons)
    made = bpy.data.objects.new(name, new)
    for col in obj.users_collection or [bpy.context.scene.collection]:
        col.objects.link(made)
    made.matrix_world = obj.matrix_world.copy()
    out = {"object": obj.name, "name": made.name, "kind": kind if source is None else None, "source": source, "count": count,
           "step": round(step, 6), "size": size, "height": height, "trianglesEach": tris // count, "triangles": tris,
           "path": ways[0], "edges": edges_used[:200] if edges_used else None,
           "deepestFoot": round(max(lows), 6),
           "places": [{"location": rnd(list(l)), "normal": rnd(list(r.col[2]), 4)} for l, r in seats[:50]]}
    if join or detail:
        from .ops_create import op_join_objects                           # noqa: PLC0415
        target = obj
        if detail:
            target = obj.copy()
            target.data = own_layers(obj.data.copy())
            for col in obj.users_collection or [bpy.context.scene.collection]:
                col.objects.link(target)
        bpy.context.view_layer.update()
        try:
            op_join_objects({"target": target.name, "objects": [made.name]})
        except Exception:
            for o in [made] + ([target] if detail else []):
                data = o.data
                remove_objects([o])
                bpy.data.meshes.remove(data)
            raise
        target.name = name if detail else target.name
        out.update(name=target.name, trianglesOfWhole=sum(len(p.vertices) - 2 for p in target.data.polygons))
        if detail:
            out["next"] = ("bl_recipe_detail_bake(object='%s', detail='%s') bakes them into the mesh's normal map; hide or delete "
                           "the detail mesh after" % (obj.name, target.name))
    # READ OFF THE FINISHED MESH: a foot vertex that is not under the surface would be a head that floats
    bpy.context.view_layer.update()
    me2, mw2 = bpy.data.objects[out["name"]].data, bpy.data.objects[out["name"]].matrix_world
    first = len(me2.vertices) - len(verts)
    per = len(verts) // count
    floats = []
    for k, (loc, rot) in enumerate(seats):
        z = [(mw2 @ me2.vertices[first + k * per + i].co - loc).dot(rot.col[2]) for i in range(per)]
        if min(z) > -lows[k] + 1e-5:
            floats.append(k)
    out["seated"] = count - len(floats)
    out["readBack"] = {"object": out["name"], "vertices": len(me2.vertices),
                       "triangles": sum(len(p.vertices) - 2 for p in me2.polygons), "seated": out["seated"]}
    if floats:
        out["warnings"] = ["%d of them stand off the surface: %s - the source's lowest point is above its origin"
                           % (len(floats), floats[:20])]
    return out


OPS = {"fasteners": op_fasteners}
