"""recipe_game_ready's generated pass: a mesh a 3D generator made, taken from its raw file to one engine's asset.

A generated mesh arrives split along its texture seams, with small open holes, whole parts sealed inside others and a
texture laid out for its own triangles. MEASURED 2026-12-26 on eight recorded generated meshes (1,000 to 30,000 triangles):
a weld at one millionth of the size closes 95 to 99% of the open edges, what is left are holes of a few edges, and 2 to 13%
of the faces are reached by no ray from outside (ops_mesh4._hidden_faces).

The steps, in order: keep the source (hidden, untouched, in place) - scale to a height - weld and clean - drop the loose parts
no ray reaches - close the holes - retopologize (hard: a collapse to the budget; organic: a voxel shell, then QuadriFlow) -
then recipe_game_ready's own steps (transform, unwrap, name, hull, measure) - the drift from the source - the source's maps
baked onto the new UVs - LODs - the target's check. Each composes an op that already exists; this file owns the order, the
holes and the numbers between the steps.
"""
import math
import time

import bmesh
import bpy
from mathutils.bvhtree import BVHTree

from .ops_common import (MifOpError, check_writable_dir, finite_float, get_object, own_layers, reject_unknown, remove_objects, take,
                         take_bool, take_int)

GENERATED_KEYS = ("surface", "height", "folder", "bake", "textureSize", "samples", "interior", "lods", "source")
_SURFACES = ("hard", "organic")
_WELD_REL = 1e-6              # of the longest side: a generator's seam copies sit on the same coordinates
_SHEET_SHARE = 0.35           # design choice: a part whose holes cover more than this share of its surface is a sheet
_OUTLINE_KEPT = 0.95             # overlap of both outlines, from any axis, below which the answer warns
_SHEET_THICK_REL = (0.002, 0.001, 0.0005, 0.00025)      # design choice: and gets a back this far behind it, a share of the
#                               longest side: the first at which the part does not pass through itself
_VOXELS = 256                 # design choice: voxels along the longest side of the organic shell
_HULL_TARGETS = ("unreal", "uefn")      # the two that read a UCX_ hull from the file; the others make their own collider
_MAPS = ["BASE_COLOR", "NORMAL", "ROUGHNESS", "METALLIC", "AO"]
_CLOSED_TARGETS = ("roblox",)           # refuses a mesh that is not watertight
_TAIL = "NOTHING was changed."


def parse(params):
    """`generated` read and checked: None when not asked, else the settings. Raises before anything is changed."""
    raw = params.get("generated")
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise MifOpError("generated is true or {%s}, got %r. %s" % (", ".join(GENERATED_KEYS), raw, _TAIL))
    reject_unknown(raw, GENERATED_KEYS, "recipe_game_ready generated")
    surface = str(take(raw, "surface", default="hard", kind=str)).lower()
    if surface not in _SURFACES:
        raise MifOpError("generated.surface is hard (flat faces and corners: a crate, a building) or organic (a body, a "
                         "rock), got %r. %s" % (surface, _TAIL))
    height = raw.get("height")
    if height is not None:
        height = finite_float(height, "generated.height")
        if height <= 0:
            raise MifOpError("generated.height is the finished height in meters, above 0, got %r. %s" % (height, _TAIL))
    bake = take_bool(raw, "bake", default=True)
    folder = take(raw, "folder", kind=str)
    if bake and not folder:
        raise MifOpError("generated.folder names the folder the baked maps go to; bake false leaves the bake out. %s"
                         % _TAIL)
    size = take_int(raw, "textureSize", default=None)
    if size is not None and not 64 <= size <= 8192:
        raise MifOpError("generated.textureSize is 64-8192 pixels, got %d. %s" % (size, _TAIL))
    samples = take_int(raw, "samples", default=16)
    if not 1 <= samples <= 4096:
        raise MifOpError("generated.samples is 1-4096, got %d. %s" % (samples, _TAIL))
    return {"surface": surface, "height": height, "bake": bake, "folder": folder, "textureSize": size, "samples": samples,
            "interior": take_bool(raw, "interior", default=True), "lods": take_bool(raw, "lods", default=True),
            "source": take(raw, "source", kind=str)}


# ------------------------------------------------------------------------------------------------------ the mesh's state

def surface_state(obj):
    """{faces, triangles, boundaryEdges, nonManifoldEdges, looseEdges, parts, closed}: parts joined by an edge."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        parts = _parts(bm)
        open_, over, loose = 0, 0, 0
        for e in bm.edges:
            n = len(e.link_faces)
            open_ += n == 1
            over += n > 2
            loose += n == 0
        return {"faces": len(bm.faces), "triangles": sum(len(f.verts) - 2 for f in bm.faces), "boundaryEdges": open_,
                "nonManifoldEdges": over, "looseEdges": loose, "parts": len(parts), "closed": not (open_ or over or loose)}
    finally:
        bm.free()


def _parts(bm):
    seen, out = set(), []
    for f0 in bm.faces:
        if f0 in seen:
            continue
        seen.add(f0)
        stack, part = [f0], []
        while stack:
            f = stack.pop()
            part.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g not in seen:
                        seen.add(g)
                        stack.append(g)
        out.append(part)
    return out


def _volume(part):
    """Six times the signed volume of a part's faces, about its own first vertex: below 0 its faces point inward."""
    o = part[0].verts[0].co
    total = 0.0
    for f in part:
        v = [q.co - o for q in f.verts]
        total += sum(v[0].dot(v[k].cross(v[k + 1])) for k in range(1, len(v) - 1))
    return total


def _drop_sealed_parts(obj):
    """Delete the loose parts none of whose faces a ray from outside reaches. A hidden face of a part that shows elsewhere
    stays, since taking it would open the part; hiddenKept counts those."""
    from .ops_mesh4 import _hidden_faces                       # noqa: PLC0415
    hidden, _cast, saved = _hidden_faces(obj.data, 64, 5)
    hidden = set(hidden)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        whole = [p for p in _parts(bm) if all(f.index in hidden for f in p)]
        gone = sum(len(p) for p in whole)
        where = [v.co.copy() for p in whole for v in {v for f in p for v in f.verts}]
        if whole and gone < len(bm.faces):
            bmesh.ops.delete(bm, geom=[f for p in whole for f in p], context="FACES")
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
            bm.to_mesh(obj.data)
            obj.data.update()
        else:
            whole, gone, where = [], 0, []
        return {"hiddenFaces": len(hidden), "partsRemoved": len(whole), "facesRemoved": gone,
                "hiddenKept": len(hidden) - gone, "secondLookKept": saved}, where
    finally:
        bm.free()


def close_holes(obj):
    """Close every open boundary: at most four rounds of taking edges of three or more faces apart, giving a sheet (cloth, a
    leaf: a part that is mostly opening) a back, and filling what is left with triangles. Nothing that was there moves."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        before = sum(1 for e in bm.edges if len(e.link_faces) != 2)
        size = [max(v.co[k] for v in bm.verts) - min(v.co[k] for v in bm.verts) for k in range(3)] if bm.verts else [1.0]
        faces0 = len(bm.faces)
        split = rounds = sheets = 0
        for rounds in range(1, 5):
            over = [e for e in bm.edges if len(e.link_faces) > 2]
            if over:
                bmesh.ops.split_edges(bm, edges=over)
                split += len(over)
            loose = [e for e in bm.edges if not e.link_faces]
            if loose:
                bmesh.ops.delete(bm, geom=loose, context="EDGES")
            for v in [v for v in bm.verts if v.link_faces and not v.is_manifold]:
                if v.is_valid:                                    # a bow-tie: two fans of faces meeting at one vertex
                    bmesh.utils.vert_separate(v, [e for e in v.link_edges if len(e.link_faces) == 1])
            bm.normal_update()
            if not any(len(e.link_faces) == 1 for e in bm.edges):
                break
            for part in _parts(bm):
                rim = {e for f in part for e in f.edges if len(e.link_faces) == 1}
                if not rim:
                    continue
                loops = _loops(rim)
                opening = sum(_loop_area([v.co for v in ring]) for ring in loops)
                if opening > _SHEET_SHARE * sum(f.calc_area() for f in part):
                    thick = _best_back(part, max(size))
                    if thick is None:
                        for ring in loops:
                            _fill(bm, ring)
                    else:
                        _back(bm, part, rim, thick)
                        sheets += 1
                else:
                    for ring in loops:
                        _fill(bm, ring)
        left = sum(1 for e in bm.edges if len(e.link_faces) != 2)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        for part in _parts(bm):                                 # each closed part faces out by its own volume
            if _volume(part) < 0.0 and all(len(e.link_faces) == 2 for f in part for e in f.edges):
                bmesh.ops.reverse_faces(bm, faces=part)
        added = len(bm.faces) - faces0
        bm.to_mesh(obj.data)
        obj.data.update()
        return {"openEdgesBefore": before, "openEdgesAfter": left, "facesAdded": added, "edgesSplit": split,
                "sheetsBacked": sheets, "rounds": rounds}
    finally:
        bm.free()


def _loops(rim):
    """The closed loops of a set of open edges, each a list of vertices in order."""
    left, out = set(rim), []
    while left:
        e = left.pop()
        ring = [e.verts[0]]
        v = e.verts[1]
        while v is not ring[0]:
            ring.append(v)
            nxt = next((q for q in v.link_edges if q in left), None)
            if nxt is None:
                break
            left.discard(nxt)
            v = nxt.other_vert(v)
        if v is ring[0] and len(ring) > 2:
            out.append(ring)
    return out


def _loop_area(cos):
    total = cos[0] * 0.0
    for a, b in zip(cos[1:], cos[2:]):
        total = total + (a - cos[0]).cross(b - cos[0])
    return total.length / 2.0


def _best_back(part, longest):
    """The thickness a sheet's back takes without passing through the sheet, tried on a copy: a folded sheet's back would
    come out of its own other side. None when filling the openings crosses less than any back does."""
    tries = []
    for thick in [longest * t for t in _SHEET_THICK_REL] + [None]:
        bm = bmesh.new()
        try:
            at = {}
            for f in part:
                for v in f.verts:
                    if v not in at:
                        at[v] = bm.verts.new(v.co)
                bm.faces.new([at[v] for v in f.verts])
            bm.normal_update()
            rim = {e for e in bm.edges if len(e.link_faces) == 1}
            if thick is None:
                for ring in _loops(rim):
                    _fill(bm, ring)
            else:
                _back(bm, list(bm.faces), rim, thick)
            bm.verts.index_update()
            bm.faces.index_update()
            crossed = len(_crossings(bm))
        finally:
            bm.free()
        if not crossed:
            return thick
        tries.append((crossed, len(tries), thick))
    return min(tries)[2]


def _back(bm, part, rim, thick):
    """Give a sheet a second side `thick` behind the first, joined along the rim."""
    twin = {}
    for f in part:
        for v in f.verts:
            if v not in twin:
                twin[v] = None
    for v in twin:
        n = sum((f.normal * f.calc_area() for f in v.link_faces), v.co * 0.0)
        twin[v] = bm.verts.new(v.co - (n.normalized() if n.length > 1e-12 else v.normal) * thick)
    walls = []
    for e in rim:
        loop = e.link_loops[0]
        walls.append((loop.vert, loop.link_loop_next.vert, loop.face.material_index))
    layers = list(bm.loops.layers.uv.values())
    at = [{(e, k): next(q[lay].uv.copy() for q in e.link_loops[0].face.loops if q.vert is e.verts[k])
           for e in rim for k in (0, 1)} for lay in layers]
    ends = [(e, e.verts[0], e.verts[1]) for e in rim]
    for f in part:
        g = bm.faces.new([twin[v] for v in reversed(f.verts)])
        g.material_index = f.material_index
        for q, was in zip(g.loops, reversed(f.loops)):           # the back wears the front's texture, mirrored
            for lay in layers:
                q[lay].uv = was[lay].uv
    for (a, b, mat), (e, v0, _v1) in zip(walls, ends):
        for tri in ((b, a, twin[a]), (b, twin[a], twin[b])):
            g = bm.faces.new(tri)
            g.material_index = mat
            for q in g.loops:
                for lay, uv in zip(layers, at):
                    q[lay].uv = uv[(e, 0 if q.vert in (v0, twin[v0]) else 1)]


def _fill(bm, ring):
    """Fill one loop with triangles between its own vertices; with a fan to a new vertex in the middle where such a triangle
    would lie on an edge or a face that is there already."""
    near = next((e.link_loops[0] for v in ring for e in v.link_edges if len(e.link_faces) == 1), None)
    mat = near.face.material_index if near is not None else 0
    # one color for the whole cover, the rim's: corners spread over the rim's own places would smear the texture across
    spot = [(lay, near[lay].uv.copy()) for lay in bm.loops.layers.uv.values()] if near is not None else []

    def paint(faces):
        for f in faces:
            f.material_index = mat
            for q in f.loops:
                for lay, uv in spot:
                    q[lay].uv = uv
    ringset = set(ring)
    joined = any(e.other_vert(v) in ringset and len(e.link_faces) != 1 for v in ring for e in v.link_edges)
    if not joined and bm.faces.get(ring) is None:
        face = bm.faces.new(ring)
        face.normal_update()
        paint([face])
        if len(ring) > 3:
            paint(bmesh.ops.triangulate(bm, faces=[face], quad_method="BEAUTY", ngon_method="BEAUTY")["faces"])
        return
    c = bm.verts.new(sum((v.co for v in ring), ring[0].co * 0.0) / len(ring))
    paint([bm.faces.new((a, b, c)) for a, b in zip(ring, ring[1:] + ring[:1])])


def _skin(obj, source):
    """What the maps are baked from: the mesh as it is once closed, with the source's texture layout, materials and corner
    normals. The source itself has a hole wherever the finished mesh has a cover, and a ray over a hole hits nothing."""
    skin = obj.copy()
    skin.data = own_layers(obj.data.copy())
    skin.name = source.name + "_Skin"
    bpy.context.scene.collection.objects.link(skin)
    a, b = source.data, skin.data
    if hasattr(a, "calc_normals_split"):                        # before 4.1
        a.calc_normals_split()
        given = [q.normal.copy() for q in a.loops]
        b.use_auto_smooth = True
        b.auto_smooth_angle = math.pi
    else:
        given = [q.vector.copy() for q in a.corner_normals]
    mw = source.matrix_world
    turn = mw.to_3x3().inverted_safe().transposed()
    grid = max(max(obj.dimensions), 1e-6) * _WELD_REL * 4.0
    held = {}
    for p in a.polygons:
        face = (turn @ p.normal).normalized()
        for li in p.loop_indices:
            co = mw @ a.vertices[a.loops[li].vertex_index].co
            held.setdefault(tuple(round(c / grid) for c in co), []).append((face, (turn @ given[li]).normalized()))
    out = [(0.0, 0.0, 0.0)] * len(b.loops)                      # a zero normal leaves a corner to Blender (a cover's)
    sw = skin.matrix_world
    back = sw.to_3x3().transposed()
    for p in b.polygons:
        p.use_smooth = True
        n = (sw.to_3x3().inverted_safe().transposed() @ p.normal).normalized()
        for li in p.loop_indices:
            key = tuple(round(c / grid) for c in sw @ b.vertices[b.loops[li].vertex_index].co)
            best = max(held.get(key, ()), key=lambda r: r[0].dot(n), default=None)
            if best is not None and best[0].dot(n) > 0.5:
                out[li] = tuple((back @ best[1]).normalized())
    b.normals_split_custom_set(out)
    b.update()
    return skin


# ------------------------------------------------------------------------------------------------------------- the drift

def _world_surface(obj):
    mw = obj.matrix_world
    return [mw @ v.co for v in obj.data.vertices], [tuple(p.vertices) for p in obj.data.polygons]


def drift(obj, source, sealed=()):
    """How far the finished mesh stands from its source, both ways, as shares of the source's longest side; and the area each
    covers seen along x, y and z. A point of the source that lies inside the finished mesh, or on one of the `sealed`
    parts dropped on purpose, is not a drift to see: it is left out of sourceToMesh and counted in sourceInside."""
    va, fa = _world_surface(obj)
    vb, fb = _world_surface(source)
    ta, tb = BVHTree.FromPolygons(va, fa), BVHTree.FromPolygons(vb, fb)
    longest = max(max(v[k] for v in vb) - min(v[k] for v in vb) for k in range(3)) or 1.0

    def one_way(points, tree, skip_inside):
        got, inside = [], 0
        for p in points:
            co, n, _i, d = tree.find_nearest(p)
            if d is None:
                continue
            if skip_inside and (p - co).dot(n) < 0.0:
                inside += 1
                continue
            got.append(d)
        got.sort()
        if not got:
            return {"points": 0}, inside
        return {"points": len(got), "mean": round(sum(got) / len(got) / longest, 6),
                "p95": round(got[min(len(got) - 1, int(len(got) * 0.95))] / longest, 6),
                "max": round(got[-1] / longest, 6)}, inside
    centres = [sum((va[i] for i in f), va[f[0]] * 0.0) / len(f) for f in fa]
    mesh_to, _n = one_way(va + centres, tb, False)
    grid = longest * 1e-5
    gone = {tuple(round(c / grid) for c in p) for p in sealed}
    seen = [p for p in vb if tuple(round(c / grid) for c in p) not in gone] if gone else vb
    source_to, inside = one_way(seen, ta, True)
    inside += len(vb) - len(seen)
    views = {}
    for k, axis in enumerate("xyz"):
        a, b = _shadow(va, ta, vb, tb, k)
        views[axis] = {"overlap": round(a / b, 4) if b else None}
    return {"longestSideM": round(longest, 6), "meshToSource": mesh_to, "sourceToMesh": source_to, "sourceInside": inside,
            "silhouette": views, "unit": "share of the source's longest side; overlap = both outlines / either"}


def _shadow(va, ta, vb, tb, k, res=128):
    """(cells both outlines cover, cells either covers) looking along axis k on a res x res grid over both."""
    from mathutils import Vector                                # noqa: PLC0415
    pts = va + vb
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    u, w = [i for i in range(3) if i != k]
    d = Vector((0.0, 0.0, 0.0))
    d[k] = 1.0
    reach = (hi[k] - lo[k]) * 1.2 + 1.0
    both = either = 0
    for i in range(res):
        for j in range(res):
            o = Vector((0.0, 0.0, 0.0))
            o[k] = lo[k] - 0.5
            o[u] = lo[u] + (i + 0.5) / res * (hi[u] - lo[u])
            o[w] = lo[w] + (j + 0.5) / res * (hi[w] - lo[w])
            a = ta.ray_cast(o, d, reach)[0] is not None
            b = tb.ray_cast(o, d, reach)[0] is not None
            both += a and b
            either += a or b
    return both, either


# --------------------------------------------------------------------------------------------------------------- the maps

def black_inside(path, obj, layer):
    """Texels inside the UV islands of a saved map that are pure black, and the texels inside."""
    import numpy as np                                          # noqa: PLC0415
    from .ops_image import _uv_cover_mask                       # noqa: PLC0415
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        mask, _used = _uv_cover_mask(obj.name, layer, w, h, None, "NOTHING was read.")[:2]
        rgb = px.reshape(h, w, 4)[..., :3]
        return int(((rgb.max(axis=-1) <= 0.0) & mask).sum()), int(mask.sum())
    finally:
        bpy.data.images.remove(img)


def _black_warning(maps, source):
    """What to say when a baked color or normal map still holds pure black inside the islands, else None."""
    left = {k: n for k, n in ((maps or {}).get("blackInside") or {}).items() if n}
    if not left:
        return None
    return ("%s inside the UV islands: the source's own black, or rays that found nothing. A target's check that passes does "
            "not see this - look at the map beside '%s' before using it"
            % (", ".join("%d of %d texels of %s are pure black" % (n, maps.get("texelsInside") or 0, k)
                         for k, n in sorted(left.items())), source))


def _fill_tiny(paths, obj, layer):
    """Give the texel under a triangle too small to hold a texel's centre the value of the nearest face across the mesh that
    was baked, and a lone missed texel the mean of its neighbours. A bake writes a texel only where its centre lies in a face:
    336 of the 337 black texels of a recorded hard-surface mesh were such triangles, each packed as an island of its own.
    Returns the texels filled in each file."""
    import numpy as np                                          # noqa: PLC0415
    me = obj.data
    me.calc_loop_triangles()
    tris = list(me.loop_triangles)
    uv = np.empty(len(me.uv_layers[layer].data) * 2, dtype=np.float64)
    me.uv_layers[layer].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)[np.array([t.loops[:] for t in tris])]     # (T, 3, 2)
    edges, near = {}, [[] for _ in tris]
    for k, t in enumerate(tris):
        a, b, c = t.vertices
        for e in ((a, b), (b, c), (c, a)):
            edges.setdefault(frozenset(e), []).append(k)
    for ks in edges.values():
        for k in ks:
            near[k].extend(q for q in ks if q != k)
    plans, out = {}, {}
    for path in paths:
        img = bpy.data.images.load(path, check_existing=False)
        try:
            w, h = img.size
            if (w, h) not in plans:
                plans[(w, h)] = _tiny_plan(uv, near, w, h)
            inside, copies = plans[(w, h)]
            px = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            px = px.reshape(h, w, 4)
            for (x, y), (fx, fy) in copies:
                px[y, x] = px[fy, fx]
            lone = 0
            black = inside & (px[..., :3].max(axis=-1) <= 0.0)
            for y, x in zip(*np.nonzero(black)):
                y0, x0 = max(y - 1, 0), max(x - 1, 0)
                lit = inside[y0:y + 2, x0:x + 2] & ~black[y0:y + 2, x0:x + 2]
                if lit.sum() >= 3 and black[y0:y + 2, x0:x + 2].sum() == 1:   # a black area of the source's stays
                    px[y, x] = px[y0:y + 2, x0:x + 2][lit].mean(axis=0)
                    lone += 1
            if copies or lone:
                img.pixels.foreach_set(px.ravel())
                img.save()
            out[path] = len(copies) + lone
        finally:
            bpy.data.images.remove(img)
    for img in bpy.data.images:                                 # the baked material shows the file, not what it was
        if img.filepath and bpy.path.abspath(img.filepath) in out and img.source == "FILE":
            img.reload()
    return out


def _tiny_plan(uv, near, w, h):
    """(texels whose centre lies in a face, [(texel, the texel to copy)] for the faces that hold no centre)."""
    import numpy as np                                          # noqa: PLC0415
    px = uv * np.array([w, h], dtype=np.float64) - 0.5          # texel centres at whole numbers
    inside = np.zeros((h, w), dtype=bool)
    first = [None] * len(px)
    for k, ((ax, ay), (bx, by), (cx, cy)) in enumerate(px):
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        x0, x1 = max(int(np.ceil(min(ax, bx, cx))), 0), min(int(np.floor(max(ax, bx, cx))), w - 1)
        y0, y1 = max(int(np.ceil(min(ay, by, cy))), 0), min(int(np.floor(max(ay, by, cy))), h - 1)
        if abs(d) < 1e-12 or x1 < x0 or y1 < y0:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        l1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / d
        l2 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / d
        hit = (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
        if hit.any():
            inside[y0:y1 + 1, x0:x1 + 1] |= hit
            q = int(np.argmax(np.where(hit, np.minimum(np.minimum(l1, l2), 1 - l1 - l2), -1.0)))
            first[k] = (int(xs.flat[q]), int(ys.flat[q]))       # its innermost texel
    copies = {}
    for k in [k for k, f in enumerate(first) if f is None]:
        cx, cy = np.rint(px[k].mean(axis=0)).astype(int)
        if not (0 <= cx < w and 0 <= cy < h) or inside[cy, cx] or (int(cx), int(cy)) in copies:
            continue
        seen, ring, found = {k}, [k], None
        while ring and found is None:
            step = []
            for j in ring:
                for q in near[j]:
                    if q not in seen:
                        seen.add(q)
                        step.append(q)
            found = next((first[q] for q in step if first[q] is not None), None)
            ring = step
        if found is not None:
            copies[(int(cx), int(cy))] = found
    return inside, sorted(copies.items())


def _shown(obj):
    """Put an object in the view for a bake; returns what puts it back."""
    was = (obj.hide_render, obj.hide_viewport, obj.hide_get())
    obj.hide_render = obj.hide_viewport = False
    obj.hide_set(False)

    def back():
        obj.hide_render, obj.hide_viewport = was[0], was[1]
        obj.hide_set(was[2])
    return back


# --------------------------------------------------------------------------------------------------------------- the pass

def run(params, cfg):
    """The generated pass. `params` is recipe_game_ready's own dictionary, `cfg` what parse() read from its `generated`."""
    from . import budgets                                       # noqa: PLC0415
    from . import ops_mesh as M                                 # noqa: PLC0415
    target = take(params, "target", kind=str)
    if target is None or target.strip().lower() not in budgets.TARGETS:
        raise MifOpError("generated needs target, one of %s: its triangle budget, texture size, LODs and check. %s"
                         % (", ".join(budgets.TARGETS), _TAIL))
    target = target.strip().lower()
    row = budgets.table()[target]
    inner = {k: v for k, v in params.items() if k != "generated"}
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    if obj.data.shape_keys is not None or any(m.type == "ARMATURE" for m in obj.modifiers) \
            or (obj.parent is not None and obj.parent.type == "ARMATURE"):
        raise MifOpError("'%s' is rigged or has shape keys, and the pass makes new vertices they cannot follow. Run it on "
                         "the unrigged mesh, then rig the result. %s" % (obj.name, _TAIL))
    if obj.modifiers:
        raise MifOpError("'%s' has modifiers (%s); apply or remove them first - the pass works on the mesh itself. %s"
                         % (obj.name, ", ".join(m.name for m in obj.modifiers), _TAIL))
    if not obj.data.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, _TAIL))
    budget = take_int(params, "triangleBudget", default=None) or row["triangles"]
    hard = budgets.hard_triangle_limit(target)
    if budget < 1 or (hard is not None and budget > hard):
        raise MifOpError("triangleBudget %d is outside 1-%s for %s. %s" % (budget, hard or "any", target, _TAIL))
    source_name = cfg["source"] or (obj.name + "_Source")
    if bpy.data.objects.get(source_name) is not None:
        raise MifOpError("an object named '%s' exists already, and the untouched source is kept under that name - pass "
                         "generated.source. %s" % (source_name, _TAIL))
    if cfg["bake"]:
        try:                                                    # refused here, before anything is changed
            check_writable_dir(bpy.path.abspath(cfg["folder"]))
        except OSError as exc:
            raise MifOpError("generated.folder %s cannot be written: %s. %s" % (cfg["folder"], exc, _TAIL)) from exc
    began, steps, done = time.perf_counter(), [], []
    last = [began]

    def step(name, before, after, **more):
        now = time.perf_counter()
        steps.append(dict({"step": name, "before": before, "after": after, "seconds": round(now - last[0], 1)}, **more))
        last[0] = now
        done.append(name)

    def guard(name, fn, *args, **kw):
        try:
            return fn(*args, **kw)
        except MifOpError as exc:
            raise MifOpError("the generated pass stopped at %s: %s WHAT IS LEFT BEHIND: the steps that ran (%s) are not "
                             "undone%s." % (name, exc, ", ".join(done) or "none",
                                            "; the untouched mesh is '%s'" % source_name if "source" in done else "")) from exc

    # the height first, on the object: the source copy then carries the same scale and both stay in one place
    M.bpy.context.view_layer.update()
    lo, hi = M.world_vertex_bounds(obj)
    was_height = hi[2] - lo[2]
    if cfg["height"] is not None:
        if was_height <= 0:
            raise MifOpError("'%s' is flat along Z, so it has no height to scale. %s" % (obj.name, _TAIL))
        k = cfg["height"] / was_height
        obj.scale = [s * k for s in obj.scale]
        bpy.context.view_layer.update()
    source = obj.copy()
    source.data = own_layers(obj.data.copy())
    source.name = source_name
    for coll in obj.users_collection:
        coll.objects.link(source)
    source.hide_render = True
    source.hide_set(True)
    step("source", None, {"object": source.name, "triangles": surface_state(obj)["triangles"]}, hidden=True)
    if cfg["height"] is not None:
        step("height", round(was_height, 6), cfg["height"])

    # in world size from here on, so a distance means the same on every axis
    guard("applyTransform", M.op_apply_transform, {"object": obj.name, "location": False, "rotation": True, "scale": True})
    if obj.data.users > 1:
        obj.data = own_layers(obj.data.copy())
    longest = max(obj.dimensions) or 1.0
    before = surface_state(obj)
    guard("clean", M.op_clean_mesh, {"object": obj.name, "mergeDistance": max(longest * _WELD_REL, 1e-9),
                                     "removeLoose": True, "dissolveDegenerate": True, "removeDuplicateFaces": True})
    after = surface_state(obj)
    step("clean", before, after)
    sealed = []
    if cfg["interior"]:
        got, sealed = _drop_sealed_parts(obj)
        sealed = [obj.matrix_world @ c for c in sealed]
        before, after = after, surface_state(obj)
        step("interior", before["faces"], after["faces"], **got)
    skins = []

    def snap():
        if cfg["bake"]:
            skins.append(_skin(obj, source))
            skins[0].hide_render = True
            skins[0].hide_set(True)
    if cfg["surface"] == "organic":
        after = _organic(obj, budget, longest, step, guard, after, snap)
    else:
        got = close_holes(obj)
        snap()
        before, after = after, surface_state(obj)
        step("close", before["boundaryEdges"] + before["nonManifoldEdges"], got["openEdgesAfter"], **got)
        if after["triangles"] > budget:
            # A COLLAPSE CAN FOLD A THIN PART INTO AN EDGE OF THREE FACES, and closing that adds faces again: a few rounds
            before, after = after, _collapse(obj, budget, guard)
            step("retopology", before["triangles"], after["triangles"], method="collapse", closed=after["closed"])
        else:
            step("retopology", after["triangles"], after["triangles"], method="none",
                 detail="within the budget of %d" % budget)
        if target in _CLOSED_TARGETS and not after["closed"]:
            after = _organic(obj, budget, longest, step, guard, after)

    got = _uncross(obj, budget, cfg["surface"] == "organic")
    step("crossings", got["crossingsBefore"], got["crossingsAfter"])
    # the recipe dissolves zero-area triangles, which could open an edge again: none are left for it here
    now = surface_state(obj)
    if now["triangles"] > budget or (after["closed"] and (not now["closed"] or M._degenerate_triangle_count(obj))):
        _collapse(obj, budget, guard)
    while len(obj.data.uv_layers) > 1:                          # the generator's own layouts; the source keeps them
        obj.data.uv_layers.remove(obj.data.uv_layers[-1])
    _shade(obj, 180.0 if cfg["surface"] == "organic" else 40.0)
    size = cfg["textureSize"] or row["textureMax"]
    if inner.get("unwrap", True):
        laid = guard("unwrap", _unwrap, obj, size)
        step("unwrap", None, laid)
    inner.update(target=target, triangleBudget=budget, forceUnwrap=False)
    if target in _HULL_TARGETS and "collision" not in inner and not inner.get("full"):
        inner["collision"] = "convex"
    ready = guard("recipe", M.op_recipe_game_ready, inner)
    obj = bpy.data.objects[ready["object"]]
    done.extend(s["step"] for s in ready["steps"] if s.get("changed"))

    far = drift(obj, source, sealed)
    step("drift", None, {"meshToSourceP95": far["meshToSource"].get("p95"), "sourceToMeshP95": far["sourceToMesh"].get("p95")})
    maps = None
    if skins:
        try:
            maps = guard("bake", _bake, obj, skins[0], cfg, row, far, longest)
        finally:
            data = skins[0].data
            remove_objects([skins[0]])
            bpy.data.meshes.remove(data)
    if maps is not None:
        step("bake", None, {"size": maps["size"], "maps": sorted(maps["files"]), "blackInside": maps["blackInside"]})
    lods = None
    if cfg["lods"] and row["lodRatios"]:
        from .ops_kit import op_build_lod_chain                 # noqa: PLC0415
        got = guard("lods", op_build_lod_chain, {"object": obj.name, "ratios": list(row["lodRatios"])})
        lods = {"ratios": list(row["lodRatios"]), "group": got.get("group"), "lods": got.get("lods")}
        step("lods", 1, 1 + len(row["lodRatios"]))
    check = _check(obj, target, ready, budget, guard)
    step("check", None, check["pass"], tool=check["tool"])
    lost = {k: v["overlap"] for k, v in (far.get("silhouette") or {}).items() if v.get("overlap", 1.0) < _OUTLINE_KEPT}
    ready["generated"] = {
        "surface": cfg["surface"], "source": source.name, "steps": steps, "drift": far, "bake": maps, "lods": lods,
        "lodsNote": row.get("lodsNote"), "check": check, "surfaceState": surface_state(obj),
        "collisionNote": None if target in _HULL_TARGETS else "%s makes its own collider from the mesh; no hull is made"
                                                             % target,
        "seconds": round(time.perf_counter() - began, 1)}
    if lost:
        ready["generated"]["outlineWarning"] = (
            "the outline is not the source's along %s: a cover across an opening shows, or cutting crossing faces took a "
            "part away. A check that passes does not see this - compare with '%s' before using the mesh"
            % (", ".join("%s (overlap %.2f)" % kv for kv in sorted(lost.items())), source.name))
    dark = _black_warning(maps, source.name)
    if dark:
        ready["generated"]["blackWarning"] = dark
    return ready


def _organic(obj, budget, longest, step, guard, state, skin=None):
    """One closed skin: a voxel shell over every part, then QuadriFlow to the budget (Blender 4.4's crashes: a collapse)."""
    from . import ops_topology as T                             # noqa: PLC0415
    from . import ops_mesh as M                                 # noqa: PLC0415
    # CLOSED FIRST: an open part has no inside, and the voxel shell of one is two skins with a bubble between them
    left = close_holes(obj)["openEdgesAfter"]
    if skin is not None:
        skin()
    args = {"object": obj.name, "mode": "VOXEL", "voxelSize": longest / _VOXELS}
    if left:
        args["allowOpen"] = True
    guard("close", T.op_remesh_mesh, args)
    dropped = _drop_bubbles(obj)
    shell = surface_state(obj)
    step("close", state, shell, method="voxel shell", voxel=round(longest / _VOXELS, 6), **dropped)
    method = "quadriflow"
    if bpy.app.version[:2] == (4, 4):
        method = "collapse"
    else:
        try:
            T.op_remesh_mesh({"object": obj.name, "mode": "QUADRIFLOW", "targetFaces": max(8, int(budget * 0.45)),
                              "decimateFirst": True, "prepare": True})
        except MifOpError as exc:
            method = "collapse"
            step("quadriflow", None, None, refused=str(exc)[:300])
    got = surface_state(obj)
    if method == "collapse" or got["triangles"] > budget or not got["closed"]:
        got = _collapse(obj, budget, guard)
    step("retopology", shell["triangles"], got["triangles"], method=method, closed=got["closed"])
    return got


def _collapse(obj, budget, guard):
    """Collapse to the budget and leave the surface closed. A COLLAPSE CAN FOLD A THIN PART INTO AN EDGE OF THREE FACES, and
    closing that adds faces again, so a few rounds; the zero-area faces go first, since dissolving them opens edges too."""
    from . import ops_mesh as M                                 # noqa: PLC0415
    got = None
    for share in (1.0, 0.97, 0.94, 0.9):
        if surface_state(obj)["triangles"] > budget * share:
            guard("retopology", M.op_decimate_mesh, {"object": obj.name, "targetTris": max(4, int(budget * share))})
        for _ in range(3):
            guard("retopology", M.op_clean_mesh, {"object": obj.name, "removeLoose": True, "dissolveDegenerate": True,
                                                  "removeDuplicateFaces": True})
            close_holes(obj)
            got = surface_state(obj)
            if got["closed"] and not M._degenerate_triangle_count(obj):
                break
        if got["triangles"] <= budget and got["closed"]:
            break
    return got


def _crossings(bm):
    """The face pairs mesh_quality gameReady fails: a closed skin passing through itself. Parts set into each other are the
    generator's design and are not among them."""
    from . import ops_mesh as M                                 # noqa: PLC0415
    bm.faces.ensure_lookup_table()
    pairs = M._crossing_face_pairs(bm, want_list=True) or []
    if not pairs:
        return []

    def keys(f):
        return {(round(v.co.x / 1e-7), round(v.co.y / 1e-7), round(v.co.z / 1e-7)) for v in f.verts}
    pairs = [p for p in pairs if not (keys(bm.faces[p[0]]) & keys(bm.faces[p[1]]))]
    part = [None] * len(bm.faces)
    inward = {w["firstFace"] for w in M._winding_scan(bm, part)[1]}
    return M._classify_crossings(pairs, part, inward)[0]


def _uncross(obj, budget, smooth):
    """Take a skin that passes through itself apart: relax the vertices round each crossing (organic), or cut the crossing
    faces out and close the hole (hard, and what relaxing left). Every other vertex stays where it is."""
    before = left = None
    for turn in range(18):
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            pairs = _crossings(bm)
            left = len(pairs)
            if before is None:
                before = left
            if not pairs or turn == 17:
                break
            faces = {bm.faces[i] for p in pairs for i in p}
            relax = smooth and turn < 9
            if relax:
                near = {v for f in faces for v in f.verts}
                near |= {e.other_vert(v) for v in list(near) for e in v.link_edges}
                for _ in range(2 + turn % 5):
                    bmesh.ops.smooth_vert(bm, verts=list(near), factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
            else:
                if turn % 3 == 2:                               # the same place crossed twice: cut one row wider
                    faces |= {g for f in list(faces) for v in f.verts for g in v.link_faces}
                bmesh.ops.delete(bm, geom=list(faces), context="FACES")
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
            if not bm.faces:
                break
            bm.to_mesh(obj.data)
            obj.data.update()
        finally:
            bm.free()
        if not relax:
            close_holes(obj)
    return {"crossingsBefore": before, "crossingsAfter": left}


def _drop_bubbles(obj):
    """The voxel shell's leftovers: skins turned inside out (the wall of a hollow, negative volume) and crumbs under a
    thousandth of the surface."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        parts = _parts(bm)
        area = [sum(f.calc_area() for f in p) for p in parts]
        total = sum(area) or 1.0
        doomed, hollow = [], 0
        for p, a in zip(parts, area):
            volume = _volume(p)
            hollow += volume < 0.0
            if volume < 0.0 or a < total * 1e-3:
                doomed.append(p)
        if doomed and len(doomed) < len(parts):
            bmesh.ops.delete(bm, geom=[f for p in doomed for f in p], context="FACES")
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
            bm.to_mesh(obj.data)
            obj.data.update()
        else:
            doomed = []
        return {"skinsDropped": len(doomed), "hollowSkins": hollow}
    finally:
        bm.free()


def _shade(obj, degrees):
    """Smooth faces with the edges sharper than `degrees` marked sharp, and no stale custom normals from the import."""
    me = obj.data
    if getattr(me, "has_custom_normals", False):
        with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
    limit = math.radians(degrees)
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        for f in bm.faces:
            f.smooth = True
        for e in bm.edges:
            e.smooth = not (len(e.link_faces) == 2 and e.calc_face_angle(0.0) > limit)
        bm.to_mesh(me)
    finally:
        bm.free()
    if hasattr(me, "use_auto_smooth"):                          # before 4.1 a sharp edge is read only with this on
        me.use_auto_smooth = True
        me.auto_smooth_angle = math.pi
    me.update()


def _unwrap(obj, size):
    """UV0 laid out for the finished triangles: islands joined over the seams they do not need, faces nobody sees shrunk,
    packed with a margin in pixels of the texture."""
    from .ops_mesh import op_uv_unwrap                          # noqa: PLC0415
    args = {"object": obj.name, "method": "SMART", "joinIslands": True,
            "repack": {"textureSize": size, "marginPx": max(2, size // 512)}}
    if obj.data.uv_layers:
        args.update(uvLayer=obj.data.uv_layers[0].name, replace=True)
    try:
        got = op_uv_unwrap(dict(args, hiddenFaces={"visibility": True}))
    except MifOpError:                                          # nothing hidden: that test refuses, and changed nothing
        got = op_uv_unwrap(args)
    fill = got.get("repack") or {}
    return {"islands": (got.get("joinIslands") or {}).get("after"), "fill": fill.get("fill") or fill.get("uvArea"),
            "overlapTexels": (got.get("uvDegenerate") or {}).get("overlapTexels")}


def _bake(obj, source, cfg, row, far, longest):
    from .ops_gamebake import op_bake_texture_set               # noqa: PLC0415
    size = cfg["textureSize"] or row["textureMax"]
    # the rays start just outside most of the surface: a start past the farthest drift would lie beyond the next limb and
    # bring that one's color home, so it grows only while texels are missed
    reach = max((far["meshToSource"].get("p95") or 0.0) * 1.5, 0.004) * longest
    layer = obj.data.uv_layers.active.name
    back = _shown(source)
    try:
        for grow in (1.0, 2.0, 4.0):
            got = op_bake_texture_set({
                "object": obj.name, "types": list(_MAPS), "folder": cfg["folder"], "width": size, "height": size,
                "samples": cfg["samples"], "source": source.name, "extrusion": reach * grow,
                "maxRayDistance": reach * grow * 2.5, "packOrm": True, "outOfProcess": False,
                # Blender's own margin leaves the texels a face only touches black where no face lies across the edge
                "margin": max(4, size // 128), "coverage": "TEXEL_CENTRE",
                "bakedMaterial": obj.name + "_Baked", "bakedMaterialMode": "replace", "assignBaked": True})
            # tangent-space normals do not carry over to a face turned another way; the bake left flat blue there
            rows = [r for r in got.get("maps") or [] if r.get("file")]
            tiny = _fill_tiny([r["file"] for r in rows if r.get("type") != "NORMAL"]
                              + ([got["orm"]["file"]] if (got.get("orm") or {}).get("file") else []), obj, layer)
            black, files, missed = {}, {}, 0
            for r in got.get("maps") or []:
                path = r.get("file")
                files[r.get("type")] = path
                missed += (r.get("normalCheck") or {}).get("texelsMissed") or 0
                # roughness, metallic and occlusion can be 0 in truth; a color or a normal of pure black is a missed ray
                if path and r.get("type") in ("BASE_COLOR", "NORMAL"):
                    black[r["type"]], inside = black_inside(path, obj, layer)
            if not missed and not black.get("NORMAL"):
                break
    finally:
        back()
    return {"size": size, "files": files, "orm": (got.get("orm") or {}).get("file"), "material": (got.get("bakedMaterial") or {}).get("name"),
            "extrusion": round(reach * grow, 6), "blackInside": black, "texelsMissed": missed,
            "texelsFilled": max(tiny.values(), default=0), "texelsInside": inside}


def _check(obj, target, ready, budget, guard):
    """The target's own check. Roblox's lives in the MCP server, which runs it on the answer; here its geometry half."""
    if target == "uefn":
        from .ops_handoff import op_uefn_check                  # noqa: PLC0415
        got = guard("check", op_uefn_check, {"objects": [obj.name]})
        return {"tool": "uefn_check", "pass": got.get("pass") if got.get("pass") is not None
                else (got.get("counts") or {}).get("fail") == 0,
                "counts": got.get("counts"), "failed": [c for c in got.get("checks") or [] if c.get("severity") == "fail"]}
    from .ops_mesh import op_mesh_quality                       # noqa: PLC0415
    # a generated crate is planks standing beside each other: parts apart are the source's own design
    q = guard("check", op_mesh_quality, {"object": obj.name, "gameReady": {
        "triangleBudget": budget, "uvOneTile": True, "allowFloating": True}})
    g = q.get("gameReady") or {}
    return {"tool": "mesh_quality gameReady", "pass": g.get("pass", g.get("ready")), "reasons": g.get("reasons"),
            "next": "bl_roblox_preflight" if target == "roblox" else None}
