"""One line about each mesh a modeling call touched: closed or open, its shells, genus, volume and size.

WHY (2026-12-25). mesh_quality and mesh_stats answer these facts when asked, so a hole a cut opened or a stray piece was
found in a render, or not at all. Every call that changes a mesh's elements now answers `check`, a row per object, read
off the finished mesh by one measuring function.

One door, as game_ready_build: server._execute calls before() and finish(), so no op carries its own copy. A batch is
checked once, at its end. `check: false` beside an op's params turns it off for the call; set_game_ready_on_build
check:false for the session.
"""
import bpy

STATE = {"on": True}
MAX_VERTS = 150000        # an object over this answers counts only
MAX_TOTAL = 400000        # vertices measured for one reply
MAX_ROWS = 6
MAX_MEASURED = 60
MAX_NEAR_VERTS = 20000    # vertices of the object and its neighbours read for one near-miss look
MAX_NEAR = 6              # neighbours looked at

# Calls that bring a mesh in, take one away, copy one or put an older one back: they do not model. run_python answers its
# own changed meshes.
_SKIP = frozenset({
    "undo", "redo", "open_file", "new_file", "file_recover", "clear_scene", "delete_object", "delete_collection", "delete_scene",
    "import_scene", "import_mesh", "append_from_file", "library_override", "duplicate_object", "duplicate_collection",
    "add_collection_instance", "rename_object", "batch_rename", "remap_datablock", "purge_orphans", "run_python", "create_scene",
    "set_current_scene", "bake_mesh_cache", "gen_asset", "gen_mesh", "gen_status", "reference_sheet", "capture_views",
    "open_for_review", "gltf_validate", "io_roundtrip_check", "export_mesh", "export_scene", "render_still"})


def applies(endpoint, params):
    if not isinstance(endpoint, str) or endpoint in _SKIP or not isinstance(params, dict):
        return False
    from . import extensions, ops_undo                                  # noqa: PLC0415
    if extensions.is_extension(endpoint):
        return False
    return endpoint == "batch" or ops_undo.changes_scene(endpoint, params)


def take_flag(endpoint, params):
    """(True to check this call, refusal text or None). `check` is taken off params: no op declares it."""
    if not applies(endpoint, params):
        return False, None
    if "check" not in params:
        return STATE["on"], None
    want = params.pop("check")
    if not isinstance(want, bool):
        return False, ("check must be true or false, got %r: false leaves the check row of each touched mesh out of the "
                       "reply. NOTHING was run." % (want,))
    return want, None


def before():
    sig = {}
    for o in bpy.data.objects:
        me = o.data if o.type == "MESH" else None
        if me is not None:
            sig[o.name] = (me.as_pointer(), len(me.vertices), len(me.edges), len(me.polygons), len(me.loops))
    return sig


def _components(np, n, a, b):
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


def _num(v):
    return float("%.4g" % v)


def measure(obj, max_verts=MAX_VERTS):
    """{object, watertight, boundaryEdges, nonManifoldEdges, shells, genus, volumeCm3, sizeCm, faces} of a mesh object, as
    it stands in the file (modifiers not applied). genus and the volume only of a closed mesh."""
    from .ops_mesh import _cm_per_unit                                  # noqa: PLC0415
    me = obj.data
    nv, ne, nf, nl = len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)
    row = {"object": obj.name, "faces": nf}
    if nv > max_verts:
        row.update(vertices=nv, skipped="over %d vertices: counts only, mesh_quality measures it" % max_verts)
        return row
    if not nf:
        row.update(watertight=False, vertices=nv, edges=ne)
        return row
    import numpy as np                                                  # noqa: PLC0415
    co = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    lv, le = np.empty(nl, dtype=np.int32), np.empty(nl, dtype=np.int32)
    me.loops.foreach_get("vertex_index", lv)
    me.loops.foreach_get("edge_index", le)
    start, total = np.empty(nf, dtype=np.int32), np.empty(nf, dtype=np.int32)
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    face = np.empty(nl, dtype=np.int64)
    order = np.argsort(start, kind="stable")
    face[:] = np.repeat(order, total[order])
    following = np.arange(nl) + 1
    last = start + total - 1
    following[last] = start
    uses = np.bincount(le, minlength=ne)
    boundary, wire, many = int((uses == 1).sum()), int((uses == 0).sum()), int((uses > 2).sum())
    row["watertight"] = not (boundary or wire or many)
    row["boundaryEdges"], row["nonManifoldEdges"] = boundary, many
    if wire:
        row["looseEdges"] = wire
    used = np.zeros(nv, dtype=bool)
    used[lv] = True
    ev = np.empty(ne * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", ev)
    touched = used.copy()
    touched[ev] = True
    if not touched.all():
        row["looseVerts"] = int((~touched).sum())
    # the two loops of each edge between two faces
    by_edge = np.argsort(le, kind="stable")
    pair = by_edge[uses[le[by_edge]] == 2]
    l1, l2 = pair[0::2], pair[1::2]
    # shells: faces joined over an edge, whatever number of faces it has
    same = by_edge[1:][le[by_edge][1:] == le[by_edge][:-1]]
    prev = by_edge[:-1][le[by_edge][1:] == le[by_edge][:-1]]
    shell = _components(np, nf, face[prev], face[same])
    row["shells"] = len(np.unique(shell))
    flipped = int((lv[l1] == lv[l2]).sum())
    if flipped:
        row["flippedEdges"] = flipped                                   # neighbours whose normals disagree
    world = np.array(obj.matrix_world, dtype=np.float64)
    cm = _cm_per_unit()
    if row["watertight"]:
        # A VERTEX WHERE TWO SOLIDS TOUCH IS COUNTED ONCE FOR EACH: the corners round it are joined over the edges they
        # share, and each fan is one vertex of the surface, so the Euler number stays that of the closed shells.
        n1, n2 = following[l1], following[l2]
        turned = lv[l1] == lv[l2]
        a = np.concatenate([l1, n1])
        b = np.concatenate([np.where(turned, l2, n2), np.where(turned, n2, l2)])
        fans = len(np.unique(_components(np, nl, a, b)))
        twice = 2 * row["shells"] - (fans - ne + nf)
        if twice >= 0 and twice % 2 == 0:
            row["genus"] = twice // 2
        first = start[face]
        mid = (np.arange(nl) != first) & (np.arange(nl) != last[face])
        p = co - co.mean(axis=0)
        a3, b3, c3 = p[lv[first[mid]]], p[lv[np.nonzero(mid)[0]]], p[lv[following[mid]]]
        vol = float(np.einsum("ij,ij->i", a3, np.cross(b3, c3)).sum() / 6.0)
        row["volumeCm3"] = _num(abs(vol * np.linalg.det(world[:3, :3])) * cm ** 3)
        if vol < 0 and not flipped:
            row["insideOut"] = True
    pts = co[touched] @ world[:3, :3].T
    row["sizeCm"] = [_num(v) for v in (pts.max(axis=0) - pts.min(axis=0)) * cm]
    return row


def near_misses(obj, shells=2, budget=MAX_NEAR_VERTS):
    """[{to, gapMm, move, (part)}] of the parts of obj that stand off a neighbour, or off another of its own parts, by under
    1 % of the smaller one's size and do not touch: a handle 0.3 mm off its mug looks joined in the numbers and in most
    views. move (world units) closes it. [] when nothing is near, or there is too much to read for a one-line check."""
    from mathutils import Vector                                        # noqa: PLC0415
    from . import assembly                                              # noqa: PLC0415
    from .ops_handoff import _HULL_PREFIXES                              # noqa: PLC0415

    def box(o):
        pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
        return [min(p[k] for p in pts) for k in range(3)], [max(p[k] for p in pts) for k in range(3)]
    left = budget - len(obj.data.vertices)
    if left < 0 or not obj.data.polygons or obj.hide_get():
        return []
    lo, hi = box(obj)
    size, near = max(hi[k] - lo[k] for k in range(3)), []
    for o in bpy.context.view_layer.objects:
        if o is obj or o.type != "MESH" or not o.data.polygons or o.name.startswith(_HULL_PREFIXES) or o.hide_get():
            continue
        a, b = box(o)
        gap = sum(max(0.0, a[k] - hi[k], lo[k] - b[k]) ** 2 for k in range(3)) ** 0.5
        if gap <= 0.01 * min(size, max(b[k] - a[k] for k in range(3))):
            near.append((gap, len(o.data.vertices), o.name, o))
    take = [obj]
    for _gap, count, _name, o in sorted(near, key=lambda r: r[:3])[:MAX_NEAR]:
        if count <= left:
            take.append(o)
            left -= count
    if len(take) == 1 and shells < 2:                                   # one piece with nothing beside it
        return []
    out = []
    for r in assembly.part_gaps(take, None, True, only=obj.name).get("nearTouches") or []:
        here, there = (r["a"], r["b"]) if r["a"]["object"] == obj.name else (r["b"], r["a"])
        sign = 1.0 if r["fix"]["move"] == here else -1.0
        row = {"to": there["object"], "gapMm": _num(r["gapMm"]), "move": [_num(sign * v) for v in r["fix"]["by"]]}
        if "part" in here:
            row["part"] = here["part"]
        if "part" in there:
            row["toPart"] = there["part"]
        out.append(row)
    return out


def rows(was, limit=MAX_ROWS):
    """(rows, what was left out or None) for every mesh object that is new or whose elements changed since before()."""
    from .ops_handoff import _HULL_PREFIXES                              # noqa: PLC0415
    changed, seen = [], set()
    for name, sig in before().items():
        obj = bpy.data.objects.get(name)
        if was.get(name) == sig or sig[0] in seen or obj is None or name.startswith(_HULL_PREFIXES):
            continue
        seen.add(sig[0])                                                 # objects sharing one mesh answer once
        changed.append(obj)
    if not changed:
        return [], None
    bpy.context.view_layer.update()                                      # matrix_world of an object just moved
    out, left, near_left = [], MAX_TOTAL, limit                          # near misses only for as many as are shown
    for obj in changed[:MAX_MEASURED]:
        row = measure(obj, max_verts=min(MAX_VERTS, max(left, 0)) if left < MAX_VERTS else MAX_VERTS)
        if "skipped" not in row:
            left -= len(obj.data.vertices)
            if near_left > 0:
                near_left -= 1
                close = near_misses(obj, row.get("shells", 2))
                if close:
                    row["nearTouches"] = close[:3]
                    if len(close) > 3:
                        row["nearTouchCount"] = len(close)
        out.append(row)
    if len(changed) <= limit:
        return out, None
    out.sort(key=lambda r: r.get("watertight", True) and "nearTouches" not in r)                    # the open ones are the ones to see
    rest = out[limit:]
    more = {"objects": len(changed) - limit, "watertight": sum(1 for r in rest if r.get("watertight")),
            "open": sum(1 for r in rest if r.get("watertight") is False)}
    if len(changed) > MAX_MEASURED:
        more["notMeasured"] = len(changed) - MAX_MEASURED
    return out[:limit], more


def finish(was, response):
    """Add `check` to a reply. Never raises: a check must not cost the call it describes."""
    if was is None or not isinstance(response, dict) or "check" in response or "variants" in response or response.get("nothingWritten"):
        return response
    try:
        found, more = rows(was)
        if found:
            response["check"] = found
        if more:
            response["checkMore"] = more
    except Exception as exc:                                             # noqa: BLE001
        response["checkError"] = "%s: %s" % (type(exc).__name__, exc)
    return response
