# Copyright 2026 Mifsopo. All Rights Reserved.
"""build_decal's pattern "stamped": a pressed line or rib as an overlay sheet for a bake - swage lines, beads, ribs.

WHY (found 2026-12-08 on a vehicle's panels): the printed patterns are flat cards on one point. A pressed line follows a path
over the skin and is a HEIGHT across it: an overlay sheet, laid on the skin at a small offset, lifted by a cross-section
profile, faded at its ends and kept clear of holes, whose normals the bake takes from the skin's own.

No op lives here: ops_material.op_build_decal hands the call over.
"""
import math

import bpy

from .ops_common import MifOpError, finite_floats, get_object, reject_unknown, take, take_float, take_int

KEYS = {"pattern", "path", "band", "profile", "width", "height", "repeat", "endFade", "keepOut", "object", "normal", "offset",
        "resolution", "name", "collection", "material"}
OWN_KEYS = ("path", "band", "profile", "width", "height", "repeat", "endFade", "keepOut", "material")
SHAPES = {"ROUND": lambda t: .5 - .5 * math.cos(2 * math.pi * t),
          "FLAT": lambda t: _smooth(min(t, 1 - t) / .25),
          "CREASE": lambda t: 1 - abs(2 * t - 1)}
MAX_FACES = 300000


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _points(raw, key, tail):
    if not isinstance(raw, list) or len(raw) < 2 or any(not isinstance(p, (list, tuple)) or len(p) != 3 for p in raw):
        raise MifOpError("%s is two or more [x, y, z] points (world), got %r. %s" % (key, raw, tail))
    from mathutils import Vector                                     # noqa: PLC0415
    pts = [Vector(finite_floats(list(p), key)) for p in raw]
    out = pts[:1]
    for p in pts[1:]:
        if (p - out[-1]).length > 1e-9:
            out.append(p)
    if len(out) < 2:
        raise MifOpError("%s has no length: all its points are one place. %s" % (key, tail))
    return out


def _arc(pts):
    """Each point's share (0-1) of the line's length, and the length."""
    at = [0.0]
    for a, b in zip(pts, pts[1:]):
        at.append(at[-1] + (b - a).length)
    return [v / at[-1] for v in at], at[-1]


def _sample(pts, shares, t):
    for i in range(1, len(pts)):
        if t <= shares[i] or i == len(pts) - 1:
            span = shares[i] - shares[i - 1]
            return pts[i - 1].lerp(pts[i], min(max((t - shares[i - 1]) / span, 0.0), 1.0))
    return pts[-1].copy()


def _fill(marks, step):
    """The marks (rising) with each gap cut into equal parts no longer than step."""
    out = [marks[0]]
    for a, b in zip(marks, marks[1:]):
        if b - a < 1e-9:
            continue
        n = max(1, math.ceil((b - a) / step - 1e-6))
        out += [a + (b - a) * (k + 1) / n for k in range(n)]
    return out


def _profile(params, banded, tail):
    """(columns [distance in the unit across], height function, width): the cross-section, checked."""
    raw = params.get("profile", "ROUND")
    height = take_float(params, "height") if params.get("height") is not None else None
    width = take_float(params, "width") if params.get("width") is not None else None
    if banded and width is not None:
        raise MifOpError("width is for path - a band is as wide as the two lines it lies between. %s" % tail)
    if width is not None and not 1e-5 <= width <= 100:
        raise MifOpError("width runs 0.00001 to 100 m, got %g. %s" % (width, tail))
    if isinstance(raw, str):
        shape = SHAPES.get(raw.upper())
        if shape is None:
            raise MifOpError("profile is %s, or [[distance, height], ...], got %r. %s" % (", ".join(SHAPES), raw, tail))
        if height is None or not 0 < abs(height) <= 10:
            raise MifOpError("height (metres, negative presses in, up to 10) is required with profile %s, got %r. %s"
                             % (raw.upper(), params.get("height"), tail))
        if not banded and width is None:
            raise MifOpError("width (metres across the path) is required with profile %s. %s" % (raw.upper(), tail))
        marks = [0.0, .5, 1.0] if raw.upper() == "CREASE" else [0.0, 1.0]
        return marks, (lambda t: height * shape(t)), width or 1.0
    if not isinstance(raw, list) or len(raw) < 2 or any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in raw):
        raise MifOpError("profile is %s, or two or more [distance, height] pairs, got %r. %s" % (", ".join(SHAPES), raw, tail))
    if height is not None or width is not None:
        raise MifOpError("height and width go with a named profile - a list of [distance, height] has its own. %s" % tail)
    rows = [finite_floats(list(p), "profile") for p in raw]
    if any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise MifOpError("profile distances must rise from one pair to the next, got %r. %s" % ([p[0] for p in rows], tail))
    if banded and (abs(rows[0][0]) > 1e-6 or abs(rows[-1][0] - 1) > 1e-6):
        raise MifOpError("with band, profile distances are shares of the way across and run 0 to 1, got %g to %g. %s"
                         % (rows[0][0], rows[-1][0], tail))
    if max(abs(p[1]) for p in rows) > 10:
        raise MifOpError("profile heights are metres, up to 10, got %r. %s" % ([p[1] for p in rows], tail))
    lo, span = rows[0][0], rows[-1][0] - rows[0][0]
    marks = [(p[0] - lo) / span for p in rows]

    def at(t):
        for k in range(1, len(rows)):
            if t <= marks[k] or k == len(rows) - 1:
                f = min(max((t - marks[k - 1]) / (marks[k] - marks[k - 1]), 0.0), 1.0)
                return rows[k - 1][1] + (rows[k][1] - rows[k - 1][1]) * f
        return rows[-1][1]
    return marks, at, span


def _keep_outs(raw, fade, tail):
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise MifOpError("keepOut is a list of {at: [x, y, z], radius, fade}, got %r. %s" % (raw, tail))
    from mathutils import Vector                                     # noqa: PLC0415
    out = []
    for i, k in enumerate(raw):
        if not isinstance(k, dict) or set(k) - {"at", "radius", "fade"} or not isinstance(k.get("at"), (list, tuple)) \
                or len(k["at"]) != 3 or k.get("radius") is None:
            raise MifOpError("keepOut[%d] is {at: [x, y, z], radius, fade}, got %r. %s" % (i, k, tail))
        r, f = finite_floats([k["radius"], fade if k.get("fade") is None else k["fade"]], "keepOut")
        if r <= 0 or f < 0:
            raise MifOpError("keepOut[%d] needs a radius over 0 and a fade of 0 or more, got %r. %s" % (i, k, tail))
        out.append((Vector(finite_floats(list(k["at"]), "keepOut")), r, f))
    return out


class _Skin:
    """The surface as it is shown (modifiers on), in world space: nearest point, its smooth normal, its material."""

    def __init__(self, ob):
        from mathutils.bvhtree import BVHTree                        # noqa: PLC0415
        ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        self.me = ev.data
        mw = ob.matrix_world
        n3 = mw.to_3x3().inverted().transposed()
        self.co = [mw @ v.co for v in self.me.vertices]
        self.vn = [(n3 @ v.normal).normalized() for v in self.me.vertices]
        self.pn = [(n3 @ p.normal).normalized() for p in self.me.polygons]
        self.tree = BVHTree.FromPolygons(self.co, [tuple(p.vertices) for p in self.me.polygons])

    def at(self, p):
        """(point, normal, polygon index)"""
        from mathutils.interpolate import poly_3d_calc               # noqa: PLC0415
        hit, _n, i, _d = self.tree.find_nearest(p)
        poly, n = self.me.polygons[i], self.pn[i]
        if poly.use_smooth:
            vs = list(poly.vertices)
            s = sum((self.vn[v] * w for v, w in zip(vs, poly_3d_calc([self.co[v] for v in vs], hit))), n * 0.0)
            n = s.normalized() if s.length > 1e-6 else n
        return hit, n, i


def build(params):
    """The sheet, its reply. Everything is checked before anything is made."""
    from mathutils import Vector                                     # noqa: PLC0415
    tail = "NOTHING was created."
    reject_unknown(params, KEYS, "build_decal (pattern stamped)")
    if (params.get("path") is None) == (params.get("band") is None):
        raise MifOpError("pattern stamped needs path [[x, y, z], ...] (the line's middle) or band [line, line] (the two lines "
                         "it lies between), one of them. %s" % tail)
    banded = params.get("band") is not None
    if banded:
        band = params["band"]
        if not isinstance(band, list) or len(band) != 2:
            raise MifOpError("band is two lines, each [[x, y, z], ...], got %r. %s" % (band, tail))
        lines = [_points(b, "band[%d]" % i, tail) for i, b in enumerate(band)]
    else:
        lines = [_points(params["path"], "path", tail)]
    arcs = [_arc(line) for line in lines]
    length = max(a[1] for a in arcs)
    marks, height_at, width = _profile(params, banded, tail)
    if banded:
        width = sum((_sample(lines[0], arcs[0][0], t) - _sample(lines[1], arcs[1][0], t)).length for t in (0, .25, .5, .75, 1)) / 5
        if width < 1e-6:
            raise MifOpError("band's two lines lie on each other. %s" % tail)
    repeat = take_int(params, "repeat", default=1)
    if not 1 <= repeat <= 200:
        raise MifOpError("repeat runs 1-200, got %d. %s" % (repeat, tail))
    res = take_int(params, "resolution", default=16)
    if not 1 <= res <= 256:
        raise MifOpError("resolution runs 1-256, got %d. %s" % (res, tail))
    offset = take_float(params, "offset", default=0.001)
    if not 0.0 <= offset <= 1.0:
        raise MifOpError("offset runs 0 to 1 m, got %g. %s" % (offset, tail))
    fade = params.get("endFade")
    if fade is None:
        fade = min(width / repeat, length / 4)
    fades = finite_floats(list(fade) if isinstance(fade, (list, tuple)) else [fade, fade], "endFade")
    if len(fades) != 2 or min(fades) < 0 or sum(fades) > length + 1e-9:
        raise MifOpError("endFade is metres from each end, or [start, end], together no longer than the line (%.4g m), got %r. "
                         "%s" % (length, params.get("endFade"), tail))
    outs = _keep_outs(params.get("keepOut"), width / repeat / 4, tail)
    # A REPEATED PROFILE IS LAID SIDE BY SIDE; with path each one keeps its width, so the sheet is repeat times as wide
    total = width if banded else width * repeat
    one = _fill(marks, 1.0 / res)
    cols = [(k + t) / repeat for k in range(repeat) for t in (one if k == 0 else one[1:])]
    # THE PLACE WHERE TWO COPIES MEET takes the first one's last height, or it would carry both
    heights = [height_at(t) for k in range(repeat) for t in (one if k == 0 else one[1:])]
    step = (total / repeat / res) / length
    along = _fill(sorted({round(s, 9) for a in arcs for s in a[0]}), step)
    faces_n = (len(along) - 1) * (len(cols) - 1)
    if faces_n > MAX_FACES:
        raise MifOpError("this would be %d faces, over %d: the grid is %.4g m a cell over %.4g m - pass a lower resolution, or a "
                         "shorter line. %s" % (faces_n, MAX_FACES, step * length, length, tail))
    skin, surf = None, None
    if params.get("object") is not None:
        surf = get_object(take(params, "object", kind=str), want_mesh=True)
        if not surf.data.polygons:
            raise MifOpError("'%s' has no faces to lay the sheet on. %s" % (surf.name, tail))
        skin = _Skin(surf)
    given = params.get("normal")
    if given is None and skin is None:
        raise MifOpError("normal is required without object - which way the sheet faces. %s" % tail)
    if given is not None:
        if not isinstance(given, (list, tuple)) or len(given) != 3:
            raise MifOpError("normal is [x, y, z], got %r. %s" % (given, tail))
        given = Vector(finite_floats(list(given), "normal"))
        if given.length < 1e-9:
            raise MifOpError("normal is zero. %s" % tail)
        given.normalize()
    mat_name = take(params, "material", kind=str)
    mat = bpy.data.materials.get(mat_name) if mat_name is not None else None
    if mat_name is not None and mat is None:
        raise MifOpError("no material '%s' in this file. %s" % (mat_name, tail))

    # A PRESSED-IN PROFILE IS LIFTED WHOLE, its lowest point at the offset: under the skin no bake ray would reach it
    lift = offset + max(0.0, -min(heights))
    base = []
    for t in along:
        if banded:
            base.append((_sample(lines[0], arcs[0][0], t), _sample(lines[1], arcs[1][0], t)))
            continue
        p = _sample(lines[0], arcs[0][0], t)
        base.append(skin.at(p)[:2] if skin else (p, given))
    verts, normals, polys_hit, dropped = [], [], {}, []
    for i, t in enumerate(along):
        if not banded:
            p, n = base[i]
            n = given if given is not None else n
            tangent = base[min(i + 1, len(base) - 1)][0] - base[max(i - 1, 0)][0]
            side = tangent.cross(n)
            if side.length < 1e-9:
                raise MifOpError("the path runs straight along the normal near %r. %s" % ([round(c, 4) for c in p], tail))
            side.normalize()
        ends = 1.0
        if fades[0] > 0:
            ends = min(ends, _smooth(t * length / fades[0]))
        if fades[1] > 0:
            ends = min(ends, _smooth((1 - t) * length / fades[1]))
        for c, h in zip(cols, heights):
            q = base[i][0].lerp(base[i][1], c) if banded else p + side * ((c - .5) * total)
            m = given if banded else n
            if skin is not None:
                q, m, k = skin.at(q)
                polys_hit[k] = polys_hit.get(k, 0) + 1
            near = min([_smooth(((q - at).length - r) / f) if f > 0 else float((q - at).length >= r) for at, r, f in outs] or [1.0])
            dropped.append(any((q - at).length < r for at, r, _f in outs))
            verts.append(q + m * (lift + h * ends * near))
            normals.append(m)
    w = len(cols)
    quads = [(i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j)
             for i in range(len(along) - 1) for j in range(w - 1)]
    kept = [q for q in quads if not any(dropped[v] for v in q)]
    if not kept:
        raise MifOpError("keepOut covers the whole sheet. %s" % tail)

    def facing(q):
        return (verts[q[2]] - verts[q[0]]).cross(verts[q[3]] - verts[q[1]]).dot(normals[q[0]])
    wrong = sum(1 for q in kept if facing(q) < 0)
    if wrong * 2 > len(kept):                                         # a band given with its lines the other way round
        kept, wrong = [q[::-1] for q in kept], len(kept) - wrong

    name = take(params, "name", default="Decal_Stamped", kind=str)
    coll_name = take(params, "collection", default="MifDecals", kind=str)
    used = sorted({v for q in kept for v in q})
    renum = {v: k for k, v in enumerate(used)}
    origin = sum((verts[v] for v in used), Vector((0, 0, 0))) / len(used)
    me = bpy.data.meshes.new(name)
    me.from_pydata([verts[v] - origin for v in used], [], [tuple(renum[v] for v in q) for q in kept])
    me.update()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    uvl = me.uv_layers.new(name="UVMap")
    for lp in me.loops:
        v = used[lp.vertex_index]
        uvl.data[lp.index].uv = (along[v // w], cols[v % w])
    ob = bpy.data.objects.new(name, me)
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        coll = bpy.data.collections.new(coll_name)
        bpy.context.scene.collection.children.link(coll)
    coll.objects.link(ob)
    ob.location = origin
    ob["mif_decal"] = surf.name if surf is not None else ""
    borrowed = None
    if mat is None and surf is not None and surf.material_slots:
        k = max(polys_hit, key=polys_hit.get)
        mat = surf.material_slots[min(skin.me.polygons[k].material_index, len(surf.material_slots) - 1)].material
        borrowed = mat.name if mat is not None else None
    if mat is None:
        mat = bpy.data.materials.new(name)
    me.materials.append(mat)
    pictures = bool(borrowed) and mat.node_tree is not None and any(n.type == "TEX_IMAGE" for n in mat.node_tree.nodes)
    over = [(verts[v] - skin.at(verts[v])[0]).length for v in used[:: max(1, len(used) // 2000)]] if skin else []
    top = lift + max(0.0, max(heights))
    sources = [ob.name] + ([surf.name] if surf is not None else [])
    out = {"ok": True, "object": ob.name, "material": mat.name, "materialFrom": borrowed and surf.name, "collection": coll.name,
           "pattern": "stamped", "vertices": len(me.vertices), "faces": len(me.polygons), "length": round(length, 6),
           "width": round(total, 6), "repeat": repeat, "heights": [round(min(heights), 6), round(max(heights), 6)],
           "endFade": [round(f, 6) for f in fades], "facesKeptOut": len(quads) - len(kept), "foldedFaces": wrong,
           "onSurface": surf.name if surf is not None else None, "offset": offset, "lift": round(lift, 6),
           "aboveSurface": {"min": round(min(over), 6), "max": round(max(over), 6)} if over else None,
           "bakeSources": sources, "bakeExtrusion": round(top * 1.25, 6),
           "note": "bake it into the low with bake_texture_set object=<low> source=%s extrusion=%.4g or more (its top is "
                   "%.4g m over the surface); it is never joined to the low - leave it out of the export."
                   % (sources if surf is not None else [ob.name, "<high>"], top * 1.25, top)}
    warn = []
    if wrong:
        warn.append("%d face(s) fold over: the line turns tighter than half its width" % wrong)
    if pictures:
        warn.append("'%s' has image textures and this sheet has its own UVs, so a base colour bake would show them misplaced: "
                    "pass material, or bake the colour from the surface alone" % mat.name)
    if warn:
        out["warning"] = "; ".join(warn)
    return out
