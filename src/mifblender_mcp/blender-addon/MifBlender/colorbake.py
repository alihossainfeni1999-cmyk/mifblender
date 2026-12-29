# Copyright 2026 Mifsopo. All Rights Reserved.
"""Base colour carried by the nearest surface, and the clean-up of a map of a few flat colours (bake_texture's colorTransfer and
colorCleanup).

WHY (found 2026-12-06, a quad master whose layers sit millimetres apart): a high-to-low bake casts a ray along the low's
normal, and between two layers that close the ray lands on the neighbour, so patches of the wrong layer's colour came back. The
nearest point of the source's surface to the texel is on the right layer whenever the low follows it. And a map of a few flat
colours came back with specks of one class inside another and borders in stair steps.

No op lives here: ops_material.op_bake_texture calls it in the place of Cycles.
"""
import bpy

from .ops_common import MifOpError, finite_floats

COLOR_TRANSFERS = ("RAYS", "NEAREST_SURFACE")
_CLEANUP_KEYS = {"palette", "clusters", "minIslandFaces", "mergeClasses", "borders"}
_BORDERS = ("SMOOTH", "KEEP")


def _np():
    import numpy as np   # noqa: PLC0415 - Blender ships numpy
    return np


def _to_srgb(np, x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055)


def _to_linear(np, x):
    return np.where(x <= 0.04045, x / 12.92, np.power((np.maximum(x, 0.0) + 0.055) / 1.055, 2.4))


# ------------------------------------------------------------------------------------------------ what a material's colour is

def _color_source(mat, obj, tail):
    """Where a material's Base Color can be read at a surface point without rendering: {kind const | image | attribute}. A
    node network between is refused by name - its value is only known to a renderer, which is the ray bake."""
    if mat is None:
        return {"kind": "const", "rgb": (0.8, 0.8, 0.8)}
    from .ops_material import _principled_of   # noqa: PLC0415
    bsdf = _principled_of(mat)
    if bsdf is None:
        raise MifOpError("colorTransfer NEAREST_SURFACE reads a Principled BSDF's Base Color, and material '%s' of '%s' has "
                         "none. %s" % (mat.name, obj.name, tail))
    sock = bsdf.inputs["Base Color"]
    if not sock.is_linked:
        return {"kind": "const", "rgb": tuple(sock.default_value)[:3]}
    link = sock.links[0]
    node = link.from_node
    while node.type == "REROUTE" and node.inputs[0].is_linked:
        link = node.inputs[0].links[0]
        node = link.from_node
    if node.type == "TEX_IMAGE" and node.image is not None and link.from_socket.name == "Color":
        uv = None
        vec = node.inputs["Vector"]
        plain = node.projection == "FLAT"
        if vec.is_linked:
            src = vec.links[0].from_node
            if src.type == "UVMAP":
                uv = src.uv_map or None
            elif not (src.type == "TEX_COORD" and vec.links[0].from_socket.name == "UV"):
                plain = False
        if plain and node.image.source in ("FILE", "GENERATED", "MOVIE", "SEQUENCE") and tuple(node.image.size) != (0, 0):
            return {"kind": "image", "image": node.image, "uv": uv, "extension": node.extension}
    if node.type in ("ATTRIBUTE", "VERTEX_COLOR"):
        name = node.attribute_name if node.type == "ATTRIBUTE" else node.layer_name
        cols = obj.data.color_attributes
        if not name and cols.active_color is not None:
            name = cols.active_color.name
        if cols.get(name) is not None:
            return {"kind": "attribute", "name": name}
    raise MifOpError("colorTransfer NEAREST_SURFACE reads a base color that is a value, an image through a UV map, or a color "
                     "attribute; in material '%s' of '%s' it comes from '%s' (%s). Bake that material's color to an image "
                     "first, or use RAYS. %s" % (mat.name, obj.name, node.name, node.type, tail))


def check_sources(plan, tail):
    """Every source's every used material resolved, so a refusal comes before anything is written."""
    for _low, srcs, _cage in plan:
        if not srcs:
            raise MifOpError("colorTransfer NEAREST_SURFACE carries the color of a source's nearest surface - pass source. %s"
                             % tail)
        for s in srcs:
            for i in sorted({p.material_index for p in s.data.polygons}):
                mat = s.material_slots[i].material if i < len(s.material_slots) else None
                src = _color_source(mat, s, tail)
                if src["kind"] == "image" and not s.data.uv_layers:
                    raise MifOpError("'%s' has no UV map for the image of material '%s'. %s" % (s.name, mat.name, tail))


def capture(plan, tail):
    """For each pair of the plan, how each source slot's colour is read - taken before a bake swaps the materials."""
    out = []
    for _low, srcs, _cage in plan:
        out.append([[_color_source(sl.material, s, tail) if any(p.material_index == i for p in s.data.polygons) else None
                     for i, sl in enumerate(s.material_slots)] or [{"kind": "const", "rgb": (0.8, 0.8, 0.8)}] for s in srcs])
    return out


# ---------------------------------------------------------------------------------------------------------- the transfer

def _mesh_arrays(np, obj, dg):
    """An object's evaluated triangles in world space: (corners [n,3,3], loops [n,3], material index [n], the mesh, clear)."""
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    m = np.array(ev.matrix_world)
    co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    lv = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", lv)
    ll = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("loops", ll)
    mi = np.empty(nt, dtype=np.int32)
    me.loop_triangles.foreach_get("material_index", mi)
    return co, lv.reshape(-1, 3), ll.reshape(-1, 3), mi, me, ev.to_mesh_clear


def _read_image(np, image):
    w, h = image.size
    px = np.empty(w * h * image.channels, dtype=np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, image.channels)
    rgb = px[..., :3] if image.channels >= 3 else np.repeat(px[..., :1], 3, axis=2)
    # linear, whatever the file holds, so every kind of source meets in one space
    return _to_linear(np, rgb) if image.colorspace_settings.name == "sRGB" and not image.is_float else rgb


def _sample(np, px, uv, extension):
    """Bilinear, at pixel centres; EXTEND and CLIP hold the edge, the rest repeat."""
    h, w = px.shape[:2]
    x, y = uv[:, 0] * w - 0.5, uv[:, 1] * h - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def at(ix, iy):
        if extension in ("EXTEND", "CLIP"):
            return px[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
        return px[iy % h, ix % w]
    return ((at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy)
            + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy)


def texel_values(np, obj, uv_name, w, h):
    """The object's evaluated faces in texel space: (world position per texel [h,w,3], its polygon [h,w], -1 outside)."""
    from .ops_detailbake import _uv_raster   # noqa: PLC0415 - the one raster of UV triangles
    dg = bpy.context.evaluated_depsgraph_get()
    co, _lv, _ll, _mi, me, clear = _mesh_arrays(np, obj, dg)
    try:
        n = len(me.loops)
        lv = np.empty(n, dtype=np.int32)
        me.loops.foreach_get("vertex_index", lv)
        poly = np.empty(n, dtype=np.float32)
        for p in me.polygons:
            poly[p.loop_start:p.loop_start + p.loop_total] = p.index
        vals = np.concatenate([co[lv], poly[:, None]], axis=1).astype(np.float64)
        into = np.zeros((h, w, 4), dtype=np.float64)

        class _Of:              # _uv_raster reads .data only
            data = me
        ids, _isl, _uv = _uv_raster(_Of, uv_name if uv_name and me.uv_layers.get(uv_name) is not None else None, w, h, vals,
                                    into)
    finally:
        clear()
    face = np.where(ids >= 0, np.rint(into[..., 3]).astype(np.int64), -1)
    return into[..., :3], face


def nearest_colors(low, srcs, how, uv_name, w, h):
    """(linear colour [h,w,3], inside mask, report): each texel of low's islands takes the base colour of the closest point on
    the sources' surfaces."""
    np = _np()
    from mathutils.bvhtree import BVHTree   # noqa: PLC0415
    dg = bpy.context.evaluated_depsgraph_get()
    verts, tris, owner, metas, base_v = [], [], [], [], 0
    clears = []
    try:
        for si, s in enumerate(srcs):
            co, lv, ll, mi, me, clear = _mesh_arrays(np, s, dg)
            clears.append(clear)
            verts.append(co)
            tris.append(lv + base_v)
            base_v += len(co)
            owner.append(np.full(len(lv), si, dtype=np.int32))
            uvs, attrs = {}, {}
            for c in how[si]:
                if c is None:
                    continue
                if c["kind"] == "image":
                    lay = (me.uv_layers.get(c["uv"]) if c["uv"] else None) or \
                        next((u for u in me.uv_layers if u.active_render), None) or me.uv_layers[0]
                    a = np.empty(len(me.loops) * 2, dtype=np.float32)
                    lay.data.foreach_get("uv", a)
                    uvs[c["uv"]] = a.reshape(-1, 2)
                elif c["kind"] == "attribute":
                    at = me.color_attributes[c["name"]]
                    a = np.empty(len(at.data) * 4, dtype=np.float32)
                    at.data.foreach_get("color", a)
                    attrs[c["name"]] = (a.reshape(-1, 4)[:, :3], at.domain)
            metas.append({"loops": ll, "verts": lv, "mat": mi, "uvs": uvs, "attrs": attrs})
        V = np.concatenate(verts).astype(np.float64)
        T = np.concatenate(tris)
        own = np.concatenate(owner)
        first = np.cumsum([0] + [len(t) for t in tris])
        # the tree in single precision about the sources' middle: far from the origin the layers would merge otherwise
        mid = (V.min(axis=0) + V.max(axis=0)) / 2.0
        Vc = V - mid
        tree = BVHTree.FromPolygons(Vc.tolist(), T.tolist(), all_triangles=True)
        pos, face = texel_values(np, low, uv_name, w, h)
        inside = face >= 0
        P = pos[inside] - mid
        hit = np.empty(len(P), dtype=np.int64)
        where = np.empty((len(P), 3))
        dist = np.empty(len(P))
        near = tree.find_nearest
        for k, q in enumerate(P.tolist()):
            loc, _n, idx, d = near(q)
            hit[k], where[k], dist[k] = idx, loc, d
        # barycentric weights of the hit in its triangle
        A, B, C = Vc[T[hit, 0]], Vc[T[hit, 1]], Vc[T[hit, 2]]
        e0, e1, e2 = B - A, C - A, where - A
        d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
        d20, d21 = (e2 * e0).sum(1), (e2 * e1).sum(1)
        den = d00 * d11 - d01 * d01
        den = np.where(np.abs(den) < 1e-30, 1.0, den)
        b1 = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
        b2 = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
        bar = np.stack([np.clip(1 - b1 - b2, 0, 1), b1, b2], axis=1)
        bar /= bar.sum(axis=1, keepdims=True)
        rgb = np.zeros((len(P), 3))
        images, per_source = {}, {}
        for si, s in enumerate(srcs):
            mine = own[hit] == si
            per_source[s.name] = int(mine.sum())
            local = hit - first[si]
            slots = how[si]
            for mi in np.unique(metas[si]["mat"][local[mine]]) if mine.any() else []:
                c = slots[min(int(mi), len(slots) - 1)] or {"kind": "const", "rgb": (0.8, 0.8, 0.8)}
                sel = np.nonzero(mine)[0]
                sel = sel[metas[si]["mat"][local[sel]] == mi]
                tri, bw = local[sel], bar[sel][:, :, None]
                if c["kind"] == "const":
                    rgb[sel] = c["rgb"]
                elif c["kind"] == "image":
                    uv = (metas[si]["uvs"][c["uv"]][metas[si]["loops"][tri]] * bw).sum(axis=1)
                    key = c["image"].name
                    if key not in images:
                        images[key] = _read_image(np, c["image"])
                    rgb[sel] = _sample(np, images[key], uv, c["extension"])
                else:
                    vals, domain = metas[si]["attrs"][c["name"]]
                    idx = metas[si]["loops"][tri] if domain == "CORNER" else metas[si]["verts"][tri]
                    rgb[sel] = (vals[idx] * bw).sum(axis=1)
    finally:
        for clear in clears:
            clear()
    out = np.zeros((h, w, 3))
    out[inside] = rgb
    rep = {"mode": "NEAREST_SURFACE", "texels": int(inside.sum()), "perSource": per_source,
           "distance": {"mean": round(float(dist.mean()), 6), "p99": round(float(np.percentile(dist, 99)), 6),
                        "max": round(float(dist.max()), 6)} if len(dist) else None}
    return out, inside, rep


def write_nearest(image, low, srcs, how, uv_name, margin, read_px, write_px):
    """nearest_colors into the image, with the margin grown from the islands; the report."""
    np = _np()
    from .ops_bakeplus import dilate_from   # noqa: PLC0415
    w, h = image.size
    col, inside, rep = nearest_colors(low, srcs, how, uv_name, w, h)
    px = read_px(image)
    own = np.concatenate([col if image.is_float or image.colorspace_settings.name != "sRGB" else _to_srgb(np, col),
                          np.ones((h, w, 1))], axis=2).astype(np.float32)
    px[inside] = own[inside]
    if margin > 0 and inside.any():
        px = dilate_from(px, inside, margin)[0]
    write_px(image, px)
    return rep


# ----------------------------------------------------------------------------------------------------------- the clean-up

def parse_cleanup(raw, tail):
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - _CLEANUP_KEYS or (raw.get("palette") is None) == (raw.get("clusters") is None):
        raise MifOpError("colorCleanup is {palette [[r, g, b], ...] or clusters (2-32), minIslandFaces, mergeClasses "
                         "[[from, to], ...], borders SMOOTH | KEEP}, with one of palette and clusters; got %r. %s" % (raw, tail))
    out = {"palette": None, "clusters": None}
    if raw.get("palette") is not None:
        pal = raw["palette"]
        if not isinstance(pal, list) or not 2 <= len(pal) <= 32 or any(not isinstance(c, (list, tuple)) or len(c) != 3
                                                                       for c in pal):
            raise MifOpError("colorCleanup.palette is 2-32 colours [r, g, b], as the image stores them (0-1). %s" % tail)
        out["palette"] = [finite_floats(list(c), "colorCleanup.palette") for c in pal]
    else:
        n = raw["clusters"]
        if isinstance(n, bool) or not isinstance(n, int) or not 2 <= n <= 32:
            raise MifOpError("colorCleanup.clusters is a whole number 2-32, got %r. %s" % (n, tail))
        out["clusters"] = n
    count = out["clusters"] or len(out["palette"])
    mif = raw.get("minIslandFaces", 0)
    if isinstance(mif, bool) or not isinstance(mif, int) or mif < 0:
        raise MifOpError("colorCleanup.minIslandFaces is a whole number of faces, 0 or more, got %r. %s" % (mif, tail))
    out["minIslandFaces"] = mif
    pairs = raw.get("mergeClasses") or []
    if not isinstance(pairs, list) or any(not isinstance(p, (list, tuple)) or len(p) != 2
                                          or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < count for i in p)
                                          for p in pairs):
        raise MifOpError("colorCleanup.mergeClasses is [[from, to], ...], indices 0-%d of the palette (clusters are ordered by "
                         "share, largest first), got %r. %s" % (count - 1, pairs, tail))
    if any(a == b for a, b in pairs) or len({a for a, _b in pairs}) != len(pairs) or {a for a, _b in pairs} & {b for _a, b
                                                                                                               in pairs}:
        raise MifOpError("colorCleanup.mergeClasses sends a class to itself, twice, or on to a class that is merged away "
                         "too: %r. %s" % (pairs, tail))
    out["mergeClasses"] = [tuple(p) for p in pairs]
    out["borders"] = str(raw.get("borders", "SMOOTH")).upper()
    if out["borders"] not in _BORDERS:
        raise MifOpError("colorCleanup.borders is SMOOTH (drawn anew from the faces' classes) or KEEP (each texel's own class), "
                         "got %r. %s" % (raw.get("borders"), tail))
    return out


def _classify(np, rgb, pal):
    lab = np.empty(len(rgb), dtype=np.int64)
    for a in range(0, len(rgb), 200000):
        lab[a:a + 200000] = ((rgb[a:a + 200000, None, :] - pal[None]) ** 2).sum(axis=2).argmin(axis=1)
    return lab


def _merge_islands(np, me, cls, least):
    """Edge-connected runs of one class under `least` faces joined to the class they share most border with, smallest first
    until none is left. Returns (classes, islands merged, faces moved)."""
    n = len(me.polygons)
    of_edge = {}
    for p in me.polygons:
        for k in p.edge_keys:
            of_edge.setdefault(k, []).append(p.index)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    nb = [[] for _ in range(n)]
    for (a, b), fs in of_edge.items():
        if len(fs) == 2 and fs[0] != fs[1]:
            ln = float(np.linalg.norm(co[a] - co[b]))
            nb[fs[0]].append((fs[1], ln))
            nb[fs[1]].append((fs[0], ln))
    cls = cls.copy()
    merged = moved = 0
    for _pass in range(64):
        comp = np.full(n, -1, dtype=np.int64)
        groups = []
        for f in range(n):
            if comp[f] >= 0:
                continue
            comp[f], stack, mem = len(groups), [f], []
            while stack:
                g = stack.pop()
                mem.append(g)
                for q, _l in nb[g]:
                    if comp[q] < 0 and cls[q] == cls[g]:
                        comp[q] = len(groups)
                        stack.append(q)
            groups.append(mem)
        did = False
        touched = set()
        for gi in sorted((i for i, m in enumerate(groups) if len(m) < least), key=lambda i: len(groups[i])):
            border = {}
            for f in groups[gi]:
                for q, ln in nb[f]:
                    if comp[q] != gi:
                        border[(int(cls[q]), int(comp[q]))] = border.get((int(cls[q]), int(comp[q])), 0.0) + ln
            if not border or any(c in touched for _k, c in border):
                continue                      # no neighbour at all, or one that moved in this pass: the next pass decides
            share = {}
            for (k, _c), ln in border.items():
                share[k] = share.get(k, 0.0) + ln
            cls[groups[gi]] = max(sorted(share), key=lambda k: share[k])
            touched.add(gi)
            merged += 1
            moved += len(groups[gi])
            did = True
        if not did:
            return cls, merged, moved, len(groups)
    return cls, merged, moved, len(groups)


def _fan_labels(np, me, uv, cls, weights, k, w, h, lab, face):
    """Each texel's class from its face's fan of triangles about the face's middle: the middle holds the face's own class,
    every corner the shares of the faces around it. A staircase of faces comes out as a line, and a band one face wide keeps
    its middle (interpolated from the corners alone it vanished, half its corners being the neighbours'). The texels a face
    owns stay in `face`; one no triangle of its face reaches keeps the face's class."""
    nl = len(me.loops)
    uvs = np.empty(nl * 2, dtype=np.float32)
    uv.data.foreach_get("uv", uvs)
    uvs = uvs.reshape(-1, 2).astype(np.float64) * [w, h]
    lv = np.empty(nl, dtype=np.int32)
    me.loops.foreach_get("vertex_index", lv)
    for p in me.polygons:
        a, n = p.loop_start, p.loop_total
        corners = weights[lv[a:a + n]]
        own = int(cls[p.index])
        if (corners.argmax(axis=1) == own).all() and (corners.max(axis=1) > 0.999).all():
            continue                                            # no other class near: the face's own class stands
        pts = uvs[a:a + n]
        mid, one = pts.mean(axis=0), np.zeros(k)
        one[own] = 1.0
        x0, y0 = np.maximum(np.floor(pts.min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(pts.max(axis=0)).astype(int), [w - 1, h - 1])
        if x1 < x0 or y1 < y0:
            continue
        here = face[y0:y1 + 1, x0:x1 + 1] == p.index
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        sub = lab[y0:y1 + 1, x0:x1 + 1]
        for i in range(n):
            (bx, by), (cx, cy) = pts[i], pts[(i + 1) % n]
            den = (by - cy) * (mid[0] - cx) + (cx - bx) * (mid[1] - cy)
            if abs(den) < 1e-12:
                continue
            l1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
            l2 = ((cy - mid[1]) * (xs - cx) + (mid[0] - cx) * (ys - cy)) / den
            l3 = 1.0 - l1 - l2
            ok = here & (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            if ok.any():
                val = l1[ok][:, None] * one + l2[ok][:, None] * corners[i] + l3[ok][:, None] * corners[(i + 1) % n]
                val[:, own] += 1e-9                             # a tie is the face's own
                sub[ok] = val.argmax(axis=1)


def clean_regions(image, objs, uv_name, opt, margin, read_px, write_px):
    """The clean-up over a baked map: the texels sorted into the palette, small islands of faces joined to their neighbour, the
    borders drawn from the faces, every texel that keeps its class keeping its own shade. Returns the report."""
    np = _np()
    from .ops_bakeplus import dilate_from   # noqa: PLC0415
    w, h = image.size
    px = read_px(image)
    maps = [(o, texel_values(np, o, uv_name, w, h)[1]) for o in objs]
    every = np.zeros((h, w), dtype=bool)
    for _o, face in maps:
        every |= face >= 0
    data = px[every][:, :3].astype(np.float64)
    if opt["palette"] is not None:
        pal = np.array(opt["palette"])
    else:
        from .ops_mat4 import _kmeans   # noqa: PLC0415
        pick = data[np.random.RandomState(0).permutation(len(data))[:40000]]
        cents, lab = _kmeans(np, pick, opt["clusters"])
        order = np.argsort(-np.bincount(lab, minlength=len(cents)), kind="stable")
        pal = cents[order]
    before = np.full((h, w), -1, dtype=np.int64)
    before[every] = _classify(np, data, pal)
    joined = before.copy()
    for a, b in opt["mergeClasses"]:
        joined[before == a] = b
    final = joined.copy()
    islands = islands_after = faces_moved = mixed = 0
    k = len(pal)
    for o, face in maps:
        on = face >= 0
        ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
        try:
            nf = len(me.polygons)
            votes = np.zeros((nf, k))
            np.add.at(votes, (face[on], joined[on]), 1)
            seen = votes.sum(axis=1)
            cls = votes.argmax(axis=1)
            mixed += int(((votes.max(axis=1) < seen) & (seen > 0)).sum())
            # a face too small for a texel centre takes a neighbour's class through the merge below, as an island of one
            cls[seen == 0] = np.bincount(joined[on], minlength=k).argmax() if on.any() else 0
            new, n_isl, n_faces, n_after = _merge_islands(np, me, cls, opt["minIslandFaces"])
            islands += n_isl
            faces_moved += n_faces
            islands_after += n_after
            if opt["borders"] == "KEEP":
                f = face[on]
                moved_face = new[f] != cls[f]
                lab = joined[on]
                lab[moved_face] = new[f][moved_face]
                final[on] = lab
            else:
                nl = len(me.loops)
                lv = np.empty(nl, dtype=np.int32)
                me.loops.foreach_get("vertex_index", lv)
                area = np.array([max(p.area, 1e-12) for p in me.polygons])
                lf = np.empty(nl, dtype=np.int64)
                for p in me.polygons:
                    lf[p.loop_start:p.loop_start + p.loop_total] = p.index
                w_v = np.zeros((len(me.vertices), k))
                np.add.at(w_v, (lv, new[lf]), area[lf])
                w_v /= np.maximum(w_v.sum(axis=1, keepdims=True), 1e-30)
                final[on] = new[face[on]]
                _fan_labels(np, me, me.uv_layers.get(uv_name) or me.uv_layers.active, new, w_v, k, w, h, final, face)
        finally:
            ev.to_mesh_clear()
    changed = every & (final != before)
    kept = every & ~changed
    out = px.copy()
    classes = []
    for c in range(k):
        same = kept & (before == c)
        shade = px[same][:, :3].mean(axis=0) if same.any() else pal[c]
        out[changed & (final == c), :3] = shade
        classes.append({"index": c, "color": [round(float(x), 4) for x in pal[c]], "texelsBefore": int((before == c).sum()),
                        "texelsAfter": int((every & (final == c)).sum())})
    if margin > 0 and every.any():
        out = dilate_from(out, every, margin)[0]
    write_px(image, out)
    return {"classes": classes, "borders": opt["borders"], "minIslandFaces": opt["minIslandFaces"],
            "mergedClasses": [list(p) for p in opt["mergeClasses"]], "texels": int(every.sum()),
            "texelsChanged": int(changed.sum()), "texelsChangedShare": round(float(changed.sum()) / max(1, int(every.sum())), 5),
            "islandsMerged": islands, "facesMoved": faces_moved, "islandsLeft": islands_after, "facesOfTwoClasses": mixed}
