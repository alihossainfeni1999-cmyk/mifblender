"""Retopology: an edge loop set to follow the curve of the surface across it (Set Flow), the loops and rings of a quad
mesh and where each one stops, and how dense the mesh is where.

WHAT THIS IS FOR. A loop added to a curved quad mesh (a loop cut, a slid edge, a hand-placed retopo strip) lands on the
straight chord between its neighbours, so the form goes flat along it. Set Flow moves each vertex of the loop onto the
smooth curve through the rings on either side, so the new loop sits where the surface would be.

THE CURVE. For a loop vertex v with ring neighbours a and b across the loop (the two edges of v that are not on the
loop) and their next ring vertices a2 and b2 (continuing straight through a and b, across the quad), the new position is
the middle of the cubic Hermite curve from a to b:

    t0 = the tangent at a of the circle through a2, a, b:  unit((a - a2) |b - a| / |a - a2| + (b - a) |a - a2| / |b - a|)
    t1 = the same at b, through a, b, b2
    theta = the angle between t0 and t1,  m = 2 |b - a| tan(theta / 4) / sin(theta / 2) x tension  (|b - a| at theta 0)
    p = (a + b) / 2 + (t0 - t1) m / 8

The tangent is the three-point circle's, exact on a circle; m is the cubic's circle length (a cubic Bezier's control
arm 4/3 tan(theta / 4) R, three times over), so on rings that lie on a circle p lands on it, and on a straight, evenly
spaced ring p is the midpoint. tension multiplies m (1, the default, is the circle - a design choice; above 1 bulges
past it). mix blends from the vertex's position (0) to p (1).

THE DATA PATH. World space through the object's matrix, written back to mesh.vertices in local space with foreach_set,
in object mode; every figure in the reply is read back off the mesh after the write. A mesh with shape keys is refused
(the base mesh moves under its keys).

LOOPS AND RINGS (retopo_ring_report, read-only). An edge LOOP runs through a vertex of valence 4 whose four faces are
quads, leaving by the one edge that shares no face with the edge it came in on - Blender's Select Loop. Along an open
boundary it follows the boundary through valence-3 vertices. It stops at a pole (an interior vertex of valence other
than 4), at a vertex with a face that is not a quad (nonQuad), or where it meets the boundary from inside (boundary); a
loop that comes back to its first edge is closed. An edge RING crosses each quad to the opposite edge - Blender's Select
Ring - and stops at a boundary edge or a face that is not a quad. Lengths are world units.

FEWER LOOPS, POLES MOVED (retopo_redirect, 2026-12-25). A strip of n quads becomes n - 2 in one row of quads: the row's
two outermost loops are one loop turned round in a U, over n - 1 new vertices at the row's half height, and every row
after it is laid again with its lines at every n / (n - 2) old columns. That leaves two 3-poles and two 5-poles, and only
an even step is possible: a patch of quads has an even number of border edges. A pole moves by turning one edge across
its two quads, which takes an edge from each of its ends and gives one to two others - so a 3-pole and a 5-pole beside
each other move together, and one alone does not. New vertices and corners read their UVs, weights and colours off the old
faces they lie on.

DENSITY (retopo_density_map). Each vertex's density figure is the mean world length of its edges; points [x, y, z] give
that figure at the nearest vertex - what Blender's Sample Detail reads under the cursor. A target edge length makes each
vertex's ratio to it; band [low, high] (default [0.5, 2.0], a design choice) counts the vertices too dense (ratio under
low) and too coarse (over high). attribute writes the per-vertex figure (or the ratio) as a FLOAT point attribute, the
only write this op makes.
"""
from __future__ import annotations

import array
import math

import bmesh
import bpy
from mathutils import Vector

from .ops_common import (MifOpError, finite_floats, get_object, reject_unknown, require_editable, shared_data_note, take, take_bool,
                         take_float, take_int)

RETOPO_REDIRECT_PARAMS = ("object", "name", "mode", "edges", "toward", "to", "rows", "pole", "relax", "dryRun")
_REDIRECT_KEYS = {"REDUCE": ("edges", "to", "rows"), "MOVE_POLE": ("pole", "relax")}
RETOPO_RING_REPORT_PARAMS = ("object", "name", "kind", "edges", "listLimit")
RETOPO_DENSITY_MAP_PARAMS = ("object", "name", "target", "band", "points", "bins", "attribute", "listLimit")
BINS_KEYS = ("axis", "step")
RETOPO_EDGE_FLOW_PARAMS = ("object", "name", "edges", "vertices", "tension", "mix", "iterations", "dryRun",
                           "listLimit")


def _circle_tangent(p0, p1, p2):
    """The unit tangent at p1 of the circle through p0, p1, p2 (the chords weighted by each other's length); a zero
    vector when two points coincide."""
    u, w = p1 - p0, p2 - p1
    lu, lw = u.length, w.length
    if lu < 1e-12 or lw < 1e-12:
        return u * 0.0
    t = u * (lw / lu) + w * (lu / lw)
    return t.normalized() if t.length > 1e-12 else t


def _beyond(bm_vert, edge):
    """The vertex across the quad from `edge` at bm_vert: bm_vert's one edge that shares no face with `edge` - the ring
    continuing straight through it. None at a pole, a boundary or a non-quad."""
    if len(bm_vert.link_edges) != 4 or bm_vert.is_boundary:
        return None
    faces = set(edge.link_faces)
    cand = [e for e in bm_vert.link_edges if e is not edge and not (set(e.link_faces) & faces)]
    return cand[0].other_vert(bm_vert) if len(cand) == 1 else None


def op_retopo_edge_flow(params):
    """Set an edge loop's vertices onto the smooth curve through the rings on either side (Set Flow), so a loop cut on a
    curved quad surface follows the form instead of its flat chord.

    params:
      object (str)        a mesh, in object or edit mode (edit mode is left to write)
      edges [indices] | vertices [indices]   the loop (or loops) to set: every vertex of these edges, or these vertices
      tension (float)     the tangents' length over the circle's, default 1.0 (a design choice); above 1 bulges more
      mix (0-1)           how far each vertex moves toward the curve, default 1
      iterations (1-50)   repeat, each pass from the last one's positions, default 1
      dryRun (bool)       measure the moves and write nothing
      listLimit (int)     per-vertex rows listed, default 50
    A vertex is set when it has valence 4 with exactly two edges off the set, each continuing through a valence-4,
    non-boundary vertex; any other is skipped and counted by reason (pole, boundary, not two edges across).
    Reply: verticesSet, skipped by reason, maxMove and meanMove (world units, read back off the mesh), and per vertex
    its move.
    """
    reject_unknown(params, RETOPO_EDGE_FLOW_PARAMS, "retopo_edge_flow")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    edges_raw, verts_raw = params.get("edges"), params.get("vertices")
    if (edges_raw is None) == (verts_raw is None):
        raise MifOpError("pass edges (the loop's edge indices) OR vertices (its vertex indices). %s" % tail)
    raw = edges_raw if edges_raw is not None else verts_raw
    key = "edges" if edges_raw is not None else "vertices"
    count = len(me.edges) if key == "edges" else len(me.vertices)
    if not isinstance(raw, (list, tuple)) or not raw:
        raise MifOpError("%s is a non-empty list of indices. %s" % (key, tail))
    bad = [i for i in raw if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < count]
    if bad:
        raise MifOpError("%s %s are not %s indices of '%s' (it has %d). %s" % (key, bad[:10], key[:-1], obj.name,
                                                                               count, tail))
    tension = take_float(params, "tension", default=1.0)
    if not 0.0 <= tension <= 10.0:
        raise MifOpError("tension is 0 to 10 (1 = tangents as long as the span), got %r. %s" % (tension, tail))
    mix = take_float(params, "mix", default=1.0)
    if not 0.0 < mix <= 1.0:
        raise MifOpError("mix is above 0 and at most 1, got %r. %s" % (mix, tail))
    iters = take_int(params, "iterations", default=1)
    if not 1 <= iters <= 50:
        raise MifOpError("iterations is 1-50, got %r. %s" % (iters, tail))
    dry = take_bool(params, "dryRun", default=False)
    limit = take_int(params, "listLimit", default=50)
    if not 0 <= limit <= 100000:
        raise MifOpError("listLimit is a whole number from 0 to 100000, got %r. %s" % (limit, tail))
    if not dry:
        require_editable(obj, "set the edge flow of")
        if me.shape_keys is not None:
            raise MifOpError("'%s' has shape keys, and Set Flow moves the base mesh under them. %s" % (obj.name, tail))
    if obj.mode != "OBJECT" and bpy.context.object is not None:
        bpy.ops.object.mode_set(mode="OBJECT")
    mw = obj.matrix_world
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        if key == "edges":
            sel_edges = {bm.edges[i] for i in raw}
            sel = {v for e in sel_edges for v in e.verts}
        else:
            sel = {bm.verts[i] for i in raw}
            sel_edges = {e for e in bm.edges if e.verts[0] in sel and e.verts[1] in sel}
        plan, skipped = [], {"pole": 0, "boundary": 0, "notTwoAcross": 0, "ringEnds": 0}
        skipped_ids = []
        for v in sorted(sel, key=lambda x: x.index):
            if v.is_boundary:
                skipped["boundary"] += 1
                skipped_ids.append(v.index)
                continue
            if len(v.link_edges) != 4:
                skipped["pole"] += 1
                skipped_ids.append(v.index)
                continue
            across = [e for e in v.link_edges if e not in sel_edges]
            if len(across) != 2:
                skipped["notTwoAcross"] += 1
                skipped_ids.append(v.index)
                continue
            a, b = across[0].other_vert(v), across[1].other_vert(v)
            a2, b2 = _beyond(a, across[0]), _beyond(b, across[1])
            if a2 is None or b2 is None:
                skipped["ringEnds"] += 1
                skipped_ids.append(v.index)
                continue
            plan.append((v.index, a.index, a2.index, b.index, b2.index))
        if not plan:
            raise MifOpError("no vertex of the %d given can be set: %s - each needs valence 4, two edges across the loop "
                             "and a quad ring continuing past both. %s"
                             % (len(sel), ", ".join("%s %d" % kv for kv in skipped.items() if kv[1]), tail))
        pos = {v.index: mw @ v.co for v in bm.verts}
        start = {p[0]: pos[p[0]].copy() for p in plan}
        for _ in range(iters):
            new = {}
            for vi, ai, a2i, bi, b2i in plan:
                a, a2, b, b2 = pos[ai], pos[a2i], pos[bi], pos[b2i]
                d = (b - a).length
                t0, t1 = _circle_tangent(a2, a, b), _circle_tangent(a, b, b2)
                th = t0.angle(t1, 0.0) if t0.length > 0.5 and t1.length > 0.5 else 0.0
                m = d if th < 1e-9 else 2.0 * d * math.tan(th / 4.0) / math.sin(th / 2.0)
                target = (a + b) * 0.5 + (t0 - t1) * (m * tension * 0.125)
                new[vi] = pos[vi].lerp(target, mix)
            pos.update(new)
    finally:
        bm.free()
    inv = mw.inverted_safe()
    out = {"object": obj.name, "tension": tension, "mix": mix, "iterations": iters, "dryRun": dry,
           "verticesGiven": len(sel), "verticesSet": len(plan), "skipped": skipped,
           "skippedVertices": skipped_ids[:limit]}
    if not dry:
        flat = array.array("f", [0.0]) * (3 * len(me.vertices))
        me.vertices.foreach_get("co", flat)
        for vi, *_r in plan:
            lc = inv @ pos[vi]
            flat[3 * vi:3 * vi + 3] = array.array("f", (lc.x, lc.y, lc.z))
        me.vertices.foreach_set("co", flat)
        me.update()
        back = {vi: mw @ me.vertices[vi].co for vi, *_r in plan}
    else:
        back = {vi: pos[vi] for vi, *_r in plan}
    moves = [(vi, (back[vi] - start[vi]).length) for vi, *_r in plan]
    out.update(maxMove=round(max(m for _v, m in moves), 6), meanMove=round(sum(m for _v, m in moves) / len(moves), 6),
               moves=[{"vertex": vi, "move": round(m, 6), "to": [round(x, 6) for x in back[vi]]}
                      for vi, m in moves[:limit]])
    if dry:
        out["note"] = "dryRun: nothing was written; drop it to set the loop"
    else:
        out.update(shared_data_note(obj))
    return out


# --------------------------------------------------------------------------------------------------- ring report
def _all_quads(v):
    return all(len(f.verts) == 4 for f in v.link_faces)


def _loop_next(e, v):
    """(next edge, None) continuing the loop from edge e through vertex v, or (None, the reason it stops)."""
    if e.is_boundary:
        if not v.is_boundary:
            return None, "boundary"
        nxt = [x for x in v.link_edges if x is not e and x.is_boundary]
        if len(nxt) != 1 or len(v.link_edges) != 3:
            return None, "pole"
        if not _all_quads(v):
            return None, "nonQuad"
        return nxt[0], None
    if v.is_boundary:
        return None, "boundary"
    if len(v.link_edges) != 4:
        return None, "pole"
    if not _all_quads(v):
        return None, "nonQuad"
    faces = set(e.link_faces)
    cand = [x for x in v.link_edges if x is not e and not (set(x.link_faces) & faces)]
    if len(cand) != 1:
        return None, "nonQuad"
    return cand[0], None


def _loop_step(e, v):
    nxt, why = _loop_next(e, v)
    return nxt, (nxt.other_vert(v) if nxt is not None else None), why


def _ring_step(e, f):
    """From edge e across quad f: (the opposite edge, the face beyond it, None) or (None, None, the reason it stops)."""
    if f is None:
        return None, None, "boundary"
    if len(f.verts) != 4:
        return None, None, "nonQuad"
    vs = set(e.verts)
    opp = [x for x in f.edges if not (set(x.verts) & vs)]
    if len(opp) != 1:
        return None, None, "nonQuad"
    nxt = opp[0]
    beyond = [g for g in nxt.link_faces if g is not f]
    if len(beyond) > 1:
        return None, None, "nonManifold"
    return nxt, (beyond[0] if beyond else None), None


def _walk(start, step, first_states):
    """Walk a chain of edges both ways from start. step(edge, state) -> (next edge, next state, stop reason).
    Returns (edges in order, closed, [the stop reason at each open end])."""
    chain, ends, closed = [start], [], False
    seen = {start}
    for d, state in enumerate(first_states):
        e, st = start, state
        part = []
        while True:
            nxt, st2, why = step(e, st)
            if nxt is None:
                ends.append(why)
                break
            if nxt is start:
                closed = True
                break
            if nxt in seen:
                ends.append("revisits")
                break
            seen.add(nxt)
            part.append(nxt)
            e, st = nxt, st2
        if closed:
            chain += part
            break
        chain = (list(reversed(part)) + chain) if d == 0 else (chain + part)
    return chain, closed, ends


def _summary(chains, mw, limit, focus):
    ends = {}
    for _e, _closed, why in chains:
        for w in why:
            ends[w] = ends.get(w, 0) + 1
    closed = sum(1 for c in chains if c[1])
    rows = []
    for edges, is_closed, why in chains:
        ids = {e.index for e in edges}
        if focus is not None and not (focus & ids):
            continue
        length = sum(((mw @ e.verts[0].co) - (mw @ e.verts[1].co)).length for e in edges)
        row = {"edges": len(edges), "closed": is_closed, "length": round(length, 6),
               "edgeIndices": [e.index for e in edges][:200]}
        if not is_closed:
            row["ends"] = why
        if focus is not None:
            row["given"] = sorted(focus & ids)
        rows.append(row)
    rows.sort(key=lambda r: (-r["edges"], r["edgeIndices"][:1]))
    return {"count": len(chains), "closed": closed, "open": len(chains) - closed, "ends": ends,
            "rows": rows[:limit]}


def op_retopo_ring_report(params):
    """Every edge loop and edge ring of a quad mesh, whether each one closes, and where and why each open one stops -
    at a pole, a boundary, a triangle or an n-gon. Read-only.

    params:
      object (str)      a mesh in object mode
      kind              LOOPS, RINGS or BOTH (default)
      edges [indices]   list only the loops / rings through these edges (the counts stay whole-mesh)
      listLimit (int)   rows listed per kind, default 50, longest first
    Reply per kind: count, closed, open, ends by reason (pole, boundary, nonQuad, nonManifold, revisits), and rows
    {edges, closed, length (world), ends, edgeIndices}; quads and nonQuads counted over the mesh; rings add
    edgesInNoQuad (edges no ring crosses).
    """
    reject_unknown(params, RETOPO_RING_REPORT_PARAMS, "retopo_ring_report")
    tail = "NOTHING was measured."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    kind = str(take(params, "kind", default="BOTH", kind=str)).strip().upper()
    if kind not in ("LOOPS", "RINGS", "BOTH"):
        raise MifOpError("kind is LOOPS, RINGS or BOTH, got %r. %s" % (kind, tail))
    limit = take_int(params, "listLimit", default=50)
    if not 0 <= limit <= 100000:
        raise MifOpError("listLimit is a whole number from 0 to 100000, got %r. %s" % (limit, tail))
    focus = None
    raw = params.get("edges")
    if raw is not None:
        if not isinstance(raw, (list, tuple)) or not raw:
            raise MifOpError("edges is a non-empty list of edge indices. %s" % tail)
        bad = [i for i in raw if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(me.edges)]
        if bad:
            raise MifOpError("edges %s are not edge indices of '%s' (it has %d). %s" % (bad[:10], obj.name,
                                                                                         len(me.edges), tail))
        focus = set(raw)
    if not len(me.polygons):
        raise MifOpError("'%s' has no faces, so no loop or ring. %s" % (obj.name, tail))
    mw = obj.matrix_world
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.edges.ensure_lookup_table()
        quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        out = {"object": obj.name, "kind": kind, "faces": len(bm.faces), "quads": quads,
               "nonQuads": len(bm.faces) - quads}
        if kind in ("LOOPS", "BOTH"):
            done, chains = set(), []
            for e in bm.edges:
                if e in done or not e.link_faces:
                    continue
                chain = _walk(e, _loop_step, (e.verts[0], e.verts[1]))
                done.update(chain[0])
                chains.append(chain)
            out["loops"] = _summary(chains, mw, limit, focus)
        if kind in ("RINGS", "BOTH"):
            done, chains, lone = set(), [], 0
            for e in bm.edges:
                if e in done:
                    continue
                lf = list(e.link_faces)
                if len(lf) > 2 or not any(len(f.verts) == 4 for f in lf):
                    lone += 1
                    done.add(e)
                    continue
                chain = _walk(e, _ring_step, (lf[0], lf[1] if len(lf) > 1 else None))
                done.update(chain[0])
                chains.append(chain)
            out["rings"] = _summary(chains, mw, limit, focus)
            out["rings"]["edgesInNoQuad"] = lone
    finally:
        bm.free()
    return out


# --------------------------------------------------------------------------------------------------- density map
def _stats(vals):
    if not vals:
        return {"count": 0}
    s = sorted(vals)
    n = len(s)

    def pct(q):
        return round(s[min(n - 1, int(round(q * (n - 1))))], 6)
    return {"count": n, "min": round(s[0], 6), "max": round(s[-1], 6), "mean": round(sum(s) / n, 6),
            "median": pct(0.5), "p5": pct(0.05), "p95": pct(0.95)}


def op_retopo_density_map(params):
    """How dense a mesh is where: each vertex's mean world edge length, its spread, the figure at given points (Sample
    Detail), by band along an axis, against a target edge length - optionally written as a point attribute.

    params:
      object (str)          a mesh in object mode
      target (float)        the edge length wanted, world units: adds each vertex's ratio and the tooDense / tooCoarse
                            counts
      band [low, high]      the ratio band counted as on target, default [0.5, 2.0] (a design choice)
      points [[x, y, z]]    world points: the nearest vertex's mean edge length there (Sample Detail), up to 100
      bins {axis X|Y|Z, step}   world bands along the axis from the lowest vertex, each with its stats
      attribute (str)       write the per-vertex figure (the ratio when target is given) as a FLOAT point attribute
      listLimit (int)       rows of the densest and coarsest vertices listed, default 10
    Reply: vertices, edgeLength stats (edges), vertexDensity stats (per-vertex means), surfaceArea,
    facesPerSquareUnit, samples, bins, target block, densest and coarsest vertices; the attribute block read back.
    """
    reject_unknown(params, RETOPO_DENSITY_MAP_PARAMS, "retopo_density_map")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    target = take_float(params, "target", default=None)
    if target is not None and not target > 0.0:
        raise MifOpError("target is an edge length above 0 (world units), got %r. %s" % (target, tail))
    band = params.get("band")
    if band is not None:
        if target is None:
            raise MifOpError("band is a ratio to target, and no target was given. %s" % tail)
        if not isinstance(band, (list, tuple)) or len(band) != 2:
            raise MifOpError("band is [low, high] ratios to target, got %r. %s" % (band, tail))
        band = finite_floats(list(band), "band")
        if not 0.0 < band[0] < 1.0 < band[1]:
            raise MifOpError("band is [low, high] with 0 < low < 1 < high, got %r. %s" % (band, tail))
    else:
        band = [0.5, 2.0]
    pts = params.get("points")
    if pts is not None:
        if not isinstance(pts, (list, tuple)) or not pts or len(pts) > 100:
            raise MifOpError("points is a list of 1-100 [x, y, z] world points. %s" % tail)
        bad = [p for p in pts if not isinstance(p, (list, tuple)) or len(p) != 3]
        if bad:
            raise MifOpError("each point is [x, y, z], got %r. %s" % (bad[0], tail))
        pts = [Vector(finite_floats(list(p), "points")) for p in pts]
    bins = params.get("bins")
    if bins is not None:
        if not isinstance(bins, dict):
            raise MifOpError("bins is {axis: X|Y|Z, step: world length}, got %r. %s" % (bins, tail))
        extra = sorted(k for k in bins if k not in BINS_KEYS)
        if extra:
            raise MifOpError("bins takes axis and step, not %s. %s" % (", ".join(extra), tail))
        ax = str(bins.get("axis", "Z")).strip().upper()
        if ax not in ("X", "Y", "Z"):
            raise MifOpError("bins.axis is X, Y or Z, got %r. %s" % (bins.get("axis"), tail))
        step = take_float(bins, "step", required=True)
        if not step > 0.0:
            raise MifOpError("bins.step is a world length above 0, got %r. %s" % (step, tail))
        bins = ("XYZ".index(ax), ax, step)
    attr_name = take(params, "attribute", default=None, kind=str)
    limit = take_int(params, "listLimit", default=10)
    if not 0 <= limit <= 10000:
        raise MifOpError("listLimit is 0-10000, got %r. %s" % (limit, tail))
    if not len(me.edges):
        raise MifOpError("'%s' has no edges to measure. %s" % (obj.name, tail))
    if attr_name is not None:
        require_editable(obj, "write a density attribute on")
        if not attr_name.strip() or attr_name.startswith(".") or len(attr_name) > 63:
            raise MifOpError("attribute is a name of 1-63 characters not starting with '.', got %r. %s"
                             % (attr_name, tail))
        old = me.attributes.get(attr_name)
        if old is not None and (old.domain != "POINT" or old.data_type != "FLOAT"):
            raise MifOpError("'%s' already has an attribute %r on %s as %s - give another name. %s"
                             % (obj.name, attr_name, old.domain, old.data_type, tail))
    mw = obj.matrix_world
    world = [mw @ v.co for v in me.vertices]
    nv = len(world)
    sums, cnt, lengths = [0.0] * nv, [0] * nv, []
    for e in me.edges:
        a, b = e.vertices
        d = (world[a] - world[b]).length
        lengths.append(d)
        sums[a] += d
        sums[b] += d
        cnt[a] += 1
        cnt[b] += 1
    dens = [sums[i] / cnt[i] if cnt[i] else None for i in range(nv)]
    have = [i for i in range(nv) if dens[i] is not None]
    area = 0.0
    for p in me.polygons:
        vs = [world[i] for i in p.vertices]
        for k in range(1, len(vs) - 1):
            area += (vs[k] - vs[0]).cross(vs[k + 1] - vs[0]).length * 0.5
    out = {"object": obj.name, "vertices": nv, "verticesMeasured": len(have), "edgeLength": _stats(lengths),
           "vertexDensity": _stats([dens[i] for i in have]), "surfaceArea": round(area, 6),
           "facesPerSquareUnit": round(len(me.polygons) / area, 6) if area > 0 else None}
    order = sorted(have, key=lambda i: dens[i])
    out["densest"] = [{"vertex": i, "meanEdge": round(dens[i], 6), "at": [round(x, 6) for x in world[i]]}
                      for i in order[:limit]]
    out["coarsest"] = [{"vertex": i, "meanEdge": round(dens[i], 6), "at": [round(x, 6) for x in world[i]]}
                       for i in list(reversed(order))[:limit]]
    if pts is not None:
        from mathutils.kdtree import KDTree               # noqa: PLC0415 - the offline stub has no submodule
        kd = KDTree(len(have))
        for i in have:
            kd.insert(world[i], i)
        kd.balance()
        out["samples"] = []
        for p in pts:
            _co, i, d = kd.find(p)
            out["samples"].append({"point": [round(x, 6) for x in p], "vertex": i, "distance": round(d, 6),
                                   "meanEdge": round(dens[i], 6)})
    if bins is not None:
        k, ax, step = bins
        lo = min(world[i][k] for i in have)
        groups = {}
        for i in have:
            groups.setdefault(int((world[i][k] - lo) // step), []).append(dens[i])
        out["bins"] = {"axis": ax, "step": step, "from": round(lo, 6),
                       "rows": [dict(_stats(groups[b]), band=[round(lo + b * step, 6), round(lo + (b + 1) * step, 6)])
                                for b in sorted(groups)]}
    figure = dens
    if target is not None:
        ratio = [d / target if d is not None else None for d in dens]
        dense = [i for i in have if ratio[i] < band[0]]
        coarse = [i for i in have if ratio[i] > band[1]]
        out["target"] = {"edgeLength": target, "band": band, "ratio": _stats([ratio[i] for i in have]),
                         "tooDense": len(dense), "tooCoarse": len(coarse),
                         "onTarget": len(have) - len(dense) - len(coarse),
                         "tooDenseVertices": dense[:limit], "tooCoarseVertices": coarse[:limit]}
        figure = ratio
    if attr_name is not None:
        attr = me.attributes.get(attr_name) or me.attributes.new(attr_name, "FLOAT", "POINT")
        attr.data.foreach_set("value", [f if f is not None else 0.0 for f in figure])
        me.update()
        back = [0.0] * nv
        me.attributes[attr_name].data.foreach_get("value", back)
        wrong = [i for i in have if abs(back[i] - figure[i]) > 1e-5 * max(1.0, abs(figure[i]))]
        out["attribute"] = {"name": attr_name, "holds": "ratio to target" if target is not None else "mean edge length",
                            "min": round(min(back), 6), "max": round(max(back), 6), "readBack": not wrong}
        out.update(shared_data_note(obj))
    return out


# --------------------------------------------------------------------------------------- fewer loops, poles moved
def _blend(dst, dst_layers, srcs, weights, src_layers):
    """dst's UV, number and colour layers become the weighted sum of srcs'. Whole numbers, flags and names stay as dst has
    them."""
    for kind in ("uv", "float", "float_vector", "color", "float_color", "shape"):
        mine, theirs = getattr(dst_layers, kind, None), getattr(src_layers, kind, None)
        if mine is None or theirs is None:
            continue
        for name in theirs.keys():
            if name not in mine:
                continue
            a, b = mine[name], theirs[name]
            if kind == "uv":
                uv = srcs[0][b].uv * weights[0]
                for s, w in zip(srcs[1:], weights[1:]):
                    uv = uv + s[b].uv * w
                dst[a].uv = uv
            elif kind == "float":
                dst[a] = sum(s[b] * w for s, w in zip(srcs, weights))
            else:
                dst[a] = [sum(s[b][k] * w for s, w in zip(srcs, weights)) for k in range(len(srcs[0][b]))]


def _copy_layers(dst, src, layers):
    """Every layer value of src onto dst, one layer at a time: copy_from and
    copy_from_vert_interp also hand over Blender's own record of which Python name stands for which element, and the source
    then reads as removed (5.2.1)."""
    for kind in ("int", "float", "bool", "string", "float_vector", "color", "float_color", "uv", "bevel_weight", "crease"):
        coll = getattr(layers, kind, None)
        for layer in (coll.values() if coll is not None else ()):
            if kind == "uv":
                dst[layer].uv = src[layer].uv
                if hasattr(src[layer], "pin_uv"):
                    dst[layer].pin_uv = src[layer].pin_uv
            else:
                dst[layer] = src[layer]


def _blend_weights(dst, dst_layer, srcs, weights, src_layer):
    total = {}
    for s, w in zip(srcs, weights):
        for g, x in s[src_layer].items():
            total[g] = total.get(g, 0.0) + x * w
    dst[dst_layer].clear()
    for g, x in total.items():
        if x > 1e-7:
            dst[dst_layer][g] = x


def _regular_off(v):
    """How many edges a vertex has over (or under) a regular quad grid's: 4 inside, 3 on a border. 0 is regular."""
    return len(v.link_edges) - (3 if v.is_boundary else 4)


def _grid_counts(bm):
    """Vertices, faces, face sides, poles inside and irregular border vertices, by valence."""
    sides, poles, border = {}, {}, {}
    for f in bm.faces:
        k = str(len(f.verts))
        sides[k] = sides.get(k, 0) + 1
    for v in bm.verts:
        if v.link_faces and _regular_off(v):
            d = border if v.is_boundary else poles
            k = str(len(v.link_edges))
            d[k] = d.get(k, 0) + 1
    return {"vertices": len(bm.verts), "faces": len(bm.faces), "faceSides": dict(sorted(sides.items())),
            "poles": dict(sorted(poles.items())), "borderValences": dict(sorted(border.items()))}


def _uv_split(e, uv_layers):
    """Do the two faces of edge e hold different UVs at it, in any layer?"""
    if len(e.link_loops) != 2:
        return False
    a, b = e.link_loops
    an, bn = a.link_loop_next, b.link_loop_next
    pairs = ((a, bn), (an, b)) if a.vert is not b.vert else ((a, b), (an, bn))
    return any((p[u].uv - q[u].uv).length > 1e-5 for u in uv_layers for p, q in pairs)


def _steps_from(v):
    """{vertex: how many edges it is from v}."""
    dist, front = {v: 0}, [v]
    while front:
        nxt = []
        for a in front:
            for e in a.link_edges:
                b = e.other_vert(a)
                if b not in dist:
                    dist[b] = dist[a] + 1
                    nxt.append(b)
        front = nxt
    return dist


def _toward_vertex(bm, mw, raw, tail):
    if isinstance(raw, int) and not isinstance(raw, bool):
        if not 0 <= raw < len(bm.verts):
            raise MifOpError("toward %d is not a vertex index (0 to %d). %s" % (raw, len(bm.verts) - 1, tail))
        return bm.verts[raw]
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        p = Vector(finite_floats(raw, "toward"))
        return min(bm.verts, key=lambda v: ((mw @ v.co) - p).length_squared)
    raise MifOpError("toward is a vertex index or a world point [x, y, z], got %r. %s" % (raw, tail))


def _ring_strip(bm, raw, tail):
    """The given edges as a strip of quads side by side: ([edges in order], [the quads between them])."""
    if not isinstance(raw, (list, tuple)) or not raw or any(isinstance(i, bool) or not isinstance(i, int) or
                                                            not 0 <= i < len(bm.edges) for i in raw):
        raise MifOpError("edges is a list of edge indices (0 to %d): neighbours in one edge ring, one more than the faces "
                         "across. %s" % (len(bm.edges) - 1, tail))
    sel = [bm.edges[i] for i in dict.fromkeys(raw)]
    inside, near = set(sel), {}
    for e in sel:
        for f in e.link_faces:
            opp, _b, why = _ring_step(e, f)
            if why is None and opp in inside:
                near.setdefault(e, []).append((opp, f))
    ends = [e for e in sel if len(near.get(e, ())) == 1]
    if len(sel) > 2 and all(len(near.get(e, ())) == 2 for e in sel):
        raise MifOpError("the %d edges are a whole closed ring, so there is no first and last column: give a run of "
                         "neighbours in it, one more than the faces across. %s" % (len(sel), tail))
    if len(ends) != 2:
        raise MifOpError("the %d edges are not one clean quad ring: each must face the next across a quad "
                         "(retopo_ring_report kind RINGS lists every ring's edges). %s" % (len(sel), tail))
    order, faces, prev = [min(ends, key=lambda e: e.index)], [], None
    while True:
        step = [(o, f) for o, f in near[order[-1]] if o is not prev]
        if not step:
            break
        prev = order[-1]
        order.append(step[0][0])
        faces.append(step[0][1])
    if len(order) != len(sel):
        raise MifOpError("the %d edges are in more than one run of a ring: %d of them join up. Give one run. %s"
                         % (len(sel), len(order), tail))
    return order, faces


def _strip_rows(bm, order, faces, dist, limit, tail):
    """The rows of quads from the strip toward the target: (rows of faces, lines of vertices, why it ended)."""
    n = len(faces)
    p, q = [order[0].verts[0]], [order[0].verts[1]]
    for e in order[1:]:
        a, b = e.verts
        if bm.edges.get((p[-1], a)) is None or bm.edges.get((q[-1], b)) is None:
            a, b = b, a
        p.append(a)
        q.append(b)
    far = max(dist.values(), default=0) + 1
    dp, dq = min(dist.get(v, far) for v in p), min(dist.get(v, far) for v in q)
    if dp == dq:
        raise MifOpError("toward is as many edges from one side of the strip as from the other (%d): name a vertex on the "
                         "side that is to have fewer loops. %s" % (dp, tail))
    lines = [p, q] if dq < dp else [q, p]
    rows, seen = [list(faces)], set(faces)
    while True:
        r, line = len(rows), lines[-1]
        over = []
        for i in range(n):
            beyond = [f for f in bm.edges.get((line[i], line[i + 1])).link_faces if f is not rows[-1][i]]
            over.append(beyond[0] if len(beyond) == 1 else ("many" if beyond else None))
        if all(f is None for f in over):
            alone = all(set(v.link_faces) <= seen for v in line[1:-1])
            return rows, lines, ("border" if alone else "a vertex shared with another part")
        if limit is not None and r >= limit:
            return rows, lines, "rows"
        if any(f is None or f == "many" or len(f.verts) != 4 for f in over):
            return rows, lines, "a triangle, an n-gon or a broken border"
        if any(f in seen for f in over) or len(set(over)) != n:
            return rows, lines, "the strip running into itself"
        top = []
        for i, f in enumerate(over):
            side = []
            for v, partner in ((line[i], line[i + 1]), (line[i + 1], line[i])):
                lp = next(x for x in f.loops if x.vert is v)
                side.append(lp.link_loop_prev.vert if lp.link_loop_next.vert is partner else lp.link_loop_next.vert)
            if i and top[-1] is not side[0]:
                return rows, lines, "a pole"
            top += side if not i else side[1:]
        if len(set(top)) != n + 1 or any(len(v.link_edges) != 4 for v in line[1:-1]):
            return rows, lines, "a pole"
        rows.append(over)
        seen.update(over)
        lines.append(top)


def _reduce_strip(bm, rows, lines, back, uv_layers, tail):
    """Two faces fewer across, in quads: the first row turns the outermost loop round (a U), the rows after it are laid
    again two narrower, and with `back` the last row turns the other way."""
    n, m, last = len(rows[0]), len(rows[0]) - 2, len(rows) - 1
    dl = bm.verts.layers.deform.active
    for r in range(len(rows)):
        for i in range(1, n):
            e = bm.edges.get((lines[r][i], lines[r + 1][i]))
            if _uv_split(e, uv_layers):
                raise MifOpError("the UVs are split along edge %d, inside the strip: a loop taken out there would tear the "
                                 "map. Choose a strip beside the UV seam, or unwrap after. %s" % (e.index, tail))
    at = [k * n / m for k in range(m + 1)]                   # where each new line stands, in old columns

    def made(a, b, f):
        v = bm.verts.new(a.co.lerp(b.co, f))
        _copy_layers(v, b if f > 0.5 else a, bm.verts.layers)
        _blend(v, bm.verts.layers, (a, b), (1.0 - f, f), bm.verts.layers)
        if dl is not None:
            _blend_weights(v, dl, (a, b), (1.0 - f, f), dl)
        return v

    def between(r, s):
        j = min(int(s + 1e-9), n - 1)
        return made(lines[r][j], lines[r][j + 1], max(0.0, s - j))
    stop = last if back else last + 1                        # lines 1 to stop are laid again
    narrow = {r: [lines[r][0]] + [between(r, s) for s in at[1:-1]] + [lines[r][n]] for r in range(1, stop + 1)}
    quads = []                                               # (four corners as (vertex, column, height), row)

    def turn(r, wide, slim, h_wide):
        c = [None] + [(made(lines[r][i], lines[r + 1][i], 0.5), float(i), 0.5) for i in range(1, n)]
        lo = [(v, float(i), h_wide) for i, v in enumerate(wide)]
        t = [(v, at[i], 1.0 - h_wide) for i, v in enumerate(slim)]
        quads.append(((lo[0], lo[1], c[1], t[0]), r))
        for i in range(1, n - 1):
            quads.append(((lo[i], lo[i + 1], c[i + 1], c[i]), r))
            quads.append(((c[i], c[i + 1], t[i], t[i - 1]), r))
        quads.append(((lo[n - 1], lo[n], t[m], c[n - 1]), r))
    turn(0, lines[0], narrow[1], 0.0)
    for r in range(1, stop):
        a, b = narrow[r], narrow[r + 1]
        for i in range(m):
            quads.append((((a[i], at[i], 0.0), (a[i + 1], at[i + 1], 0.0), (b[i + 1], at[i + 1], 1.0),
                           (b[i], at[i], 1.0)), r))
    if back:
        turn(last, lines[last + 1], narrow[last], 1.0)
    ll, fresh, mixed = bm.loops.layers, [], 0
    for corners, r in quads:
        s_mid = sum(c[1] for c in corners) / 4.0
        src = rows[r][min(int(s_mid), n - 1)]
        base = next(x for x in rows[r][0].loops if x.vert is lines[r][0])
        forward = base.link_loop_next.vert is lines[r][1]
        from_top = corners[0][2] > corners[2][2]             # the turn back is listed from its wide line, the top one
        order = corners if forward != from_top else tuple(reversed(corners))
        f = bm.faces.new([c[0] for c in order])
        _copy_layers(f, src, bm.faces.layers)
        f.material_index, f.smooth, f.hide = src.material_index, src.smooth, False
        mixed += len({x.material_index for x in rows[r]}) > 1
        for lp, (_v, s, h) in zip(f.loops, order):
            j = min(int(s + 1e-9), n - 1)
            if abs(s - round(s)) < 1e-9 and s_mid < s:       # on a line: read it from the side this face is on
                j = max(0, int(round(s)) - 1)
            k, by = s - j, {x.vert: x for x in rows[r][j].loops}
            four = (by[lines[r][j]], by[lines[r][j + 1]], by[lines[r + 1][j + 1]], by[lines[r + 1][j]])
            w = ((1 - k) * (1 - h), k * (1 - h), k * h, (1 - k) * h)
            _copy_layers(lp, four[max(range(4), key=lambda x: w[x])], ll)
            _blend(lp, ll, four, w, ll)
        fresh.append(f)
    kept = set()

    def carry(a, b, src):
        e = bm.edges.get((a, b))
        if e is not None and e is not src:
            _copy_layers(e, src, bm.edges.layers)
            e.seam, e.smooth = src.seam, src.smooth
        kept.add(src)
    for r in range(1, stop + 1):
        for i in range(m):
            j = min(int((at[i] + at[i + 1]) / 2.0), n - 1)
            carry(narrow[r][i], narrow[r][i + 1], bm.edges.get((lines[r][j], lines[r][j + 1])))
            if r < stop and i and abs(at[i] - round(at[i])) < 1e-9:
                k = int(round(at[i]))
                carry(narrow[r][i], narrow[r + 1][i], bm.edges.get((lines[r][k], lines[r + 1][k])))
    lost = {"seams": 0, "sharp": 0}
    for r in range(len(rows)):
        for i in range(1, n):
            e = bm.edges.get((lines[r][i], lines[r + 1][i]))
            if e not in kept:
                lost["seams"] += int(e.seam)
                lost["sharp"] += int(not e.smooth)
    gone = [v.co.copy() for r in range(1, stop + 1) for v in lines[r][1:-1]]
    bmesh.ops.delete(bm, geom=[f for row in rows for f in row], context="FACES")
    return {"fresh": fresh, "gone": gone, "touched": {v for f in fresh for v in f.verts}, "lost": lost, "mixed": mixed}


def _pole_moves(v, uv_layers, bm):
    """(every way to move pole v by turning one edge with the pole counts unchanged, how many a mark or a split blocks).
    A turned edge takes one edge off each of its ends and gives one to two others, so it moves a 3-pole and a 5-pole
    together; a pole with no partner beside it has no such edge."""
    out, blocked, want = [], 0, _regular_off(v)
    for e in sorted({e for f in v.link_faces for e in f.edges}, key=lambda x: x.index):
        if len(e.link_faces) != 2 or any(len(f.verts) != 4 for f in e.link_faces):
            continue
        a, b = e.link_loops
        if a.vert is b.vert:                                 # the two faces run opposite ways
            continue
        # face a runs x, y, p, q and face b runs y, x, r, s: round the outside that is y, p, q, x, r, s
        x, y = a.vert, b.vert
        p, q = a.link_loop_next.link_loop_next.vert, a.link_loop_prev.vert
        r, s = b.link_loop_next.link_loop_next.vert, b.link_loop_prev.vert
        ring = (y, p, q, x, r, s)
        if len(set(ring)) != 6 or v not in ring:
            continue
        for ends in ((p, r), (q, s)):
            if bm.edges.get(ends) is not None:
                continue
            before = {w: _regular_off(w) for w in (x, y) + ends}
            after = {w: k + (1 if w in ends else -1) for w, k in before.items()}
            if before.get(v) != want or after.get(v) != 0 or sorted(before.values()) != sorted(after.values()):
                continue
            takers = [w for w in after if after[w] == want and before[w] != want]
            if not takers:
                continue
            if e.seam or not e.smooth or _uv_split(e, uv_layers) or a.face.material_index != b.face.material_index:
                blocked += 1
                continue
            out.append((e, ring, ends, takers, before, after))
    return out, blocked


def _turn_edge(bm, e, ring, ends):
    """Edge e becomes the one between `ends`, across the hexagon of its two quads; corners keep their own data."""
    olds = list(e.link_faces)
    corner = {lp.vert: lp for f in olds for lp in f.loops}
    i, j = sorted((ring.index(ends[0]), ring.index(ends[1])))
    fresh = []
    for quad in (ring[i:j + 1], ring[j:] + ring[:i + 1]):
        f = bm.faces.new(quad)
        _copy_layers(f, olds[0], bm.faces.layers)
        f.material_index, f.smooth = olds[0].material_index, olds[0].smooth
        for lp in f.loops:
            _copy_layers(lp, corner[lp.vert], bm.loops.layers)
        fresh.append(f)
    bmesh.ops.delete(bm, geom=olds, context="FACES")
    return fresh


def _settle(bm, was, verts, passes):
    """Even out `verts` along the old surface, each inside its own old faces, with its UVs, colours and weights read where
    it lands. A border, seam, sharp edge, UV split, material change or fold over 50 degrees holds its vertices."""
    from mathutils.bvhtree import BVHTree                    # noqa: PLC0415
    from mathutils.interpolate import poly_3d_calc           # noqa: PLC0415
    was.verts.ensure_lookup_table()
    split = was.loops.layers.uv.values()
    free = {}
    for v in verts:
        o = was.verts[v.index]
        fs = list(o.link_faces)
        if o.is_boundary or not o.is_manifold or len({f.material_index for f in fs}) > 1:
            continue
        if any(e.seam or not e.smooth or _uv_split(e, split) or e.calc_face_angle(0.0) > math.radians(50.0)
               for e in o.link_edges):
            continue
        ids = {w: k for k, w in enumerate({w for f in fs for w in f.verts})}
        free[v] = (fs, BVHTree.FromPolygons([w.co for w in ids], [[ids[w] for w in f.verts] for f in fs]))
    where = {}
    for _ in range(passes):
        spots = {}
        for v, (fs, tree) in free.items():
            mean = Vector((0.0, 0.0, 0.0))
            for e in v.link_edges:
                mean += e.other_vert(v).co
            hit, _n, k, _d = tree.find_nearest(v.co.lerp(mean / len(v.link_edges), 0.5))
            if hit is not None:
                spots[v], where[v] = hit, fs[k]
        for v, p in spots.items():
            v.co = p
    dl, odl = bm.verts.layers.deform.active, was.verts.layers.deform.active
    for v, f in where.items():
        w = poly_3d_calc([x.co for x in f.verts], v.co)
        if dl is not None:
            _blend_weights(v, dl, list(f.verts), w, odl)
        _blend(v, bm.verts.layers, list(f.verts), w, was.verts.layers)
        for lp in v.link_loops:
            _blend(lp, bm.loops.layers, list(f.loops), w, was.loops.layers)
    return len(where)


def _folded(faces):
    """The quads that turn over themselves: a corner whose normal points against the face's own."""
    bad = []
    for f in faces:
        f.normal_update()
        for lp in f.loops:
            a, b = lp.link_loop_prev.vert.co - lp.vert.co, lp.link_loop_next.vert.co - lp.vert.co
            if b.cross(a).dot(f.normal) < -1e-6 * a.length * b.length:
                bad.append(f)
                break
    return bad


def _redirect_reduce(bm, params, dist, uv_layers, out, tail):
    """mode REDUCE on bm: (the new faces, where the old vertices were, the vertices of the new faces)."""
    to = take_int(params, "to", default=None) if params.get("to") is not None else None
    ask = take_int(params, "rows", default=None) if params.get("rows") is not None else None
    if ask is not None and ask < 2:
        raise MifOpError("rows is 2 or more: one row to go down and one to come back, got %d. %s" % (ask, tail))
    order, faces = _ring_strip(bm, params["edges"], tail)
    n = len(faces)
    to = n - 2 if to is None else to
    if to < 1 or to >= n or (n - to) % 2:
        raise MifOpError("%d faces across cannot become %d in quads: the count goes down by two (3 to 1, 4 to 2, 5 to 3), and "
                         "an odd step needs a triangle or an n-gon. %s" % (n, to, tail))
    if n - to != 2:
        raise MifOpError("%d to %d is more than one step: each call takes out two. Go to %d here, then again further on. %s"
                         % (n, to, n - 2, tail))
    rows, lines, why = _strip_rows(bm, order, faces, dist, ask, tail)
    if ask is None and why != "border":
        raise MifOpError("the strip does not reach a border: %d clean row(s), then %s. %s %s"
                         % (len(rows), why, "Pass rows 2 to %d to come back to %d across before it." % (len(rows), n)
                            if len(rows) > 1 else "There is no room for it here.", tail))
    if ask is not None and len(rows) < ask:
        raise MifOpError("rows is %d and the strip has %d clean one(s), then %s. %s"
                         % (ask, len(rows), "the border" if why == "border" else why, tail))
    did = _reduce_strip(bm, rows, lines, ask is not None, uv_layers, tail)
    out.update(across=n, to=to, rows=len(rows), endsAt="rows" if ask is not None else "border", lost=did["lost"])
    if did["mixed"]:
        out["warnings"] = ["%d new faces are in rows with more than one material: each took the one at its middle"
                           % did["mixed"]]
    return did["fresh"], did["gone"], did["touched"]


def _redirect_pole(bm, was, params, target, dist, relax, uv_layers, out, tail):
    """mode MOVE_POLE on bm: (the faces round the move, where their vertices were, the six vertices of it)."""
    pole = take_int(params, "pole", required=True)
    if not 0 <= pole < len(bm.verts):
        raise MifOpError("pole %d is not a vertex index (0 to %d). %s" % (pole, len(bm.verts) - 1, tail))
    v = bm.verts[pole]
    if not v.link_faces or not _regular_off(v):
        raise MifOpError("vertex %d is no pole: it has %d edges, as a regular vertex there has. mesh_quality poles lists "
                         "them. %s" % (pole, len(v.link_edges), tail))
    if v not in dist:
        raise MifOpError("toward is on another loose part than pole %d. %s" % (pole, tail))
    if v is target:
        raise MifOpError("pole %d is already at toward. %s" % (pole, tail))
    moves, blocked = _pole_moves(v, uv_layers, bm)
    good = [(min(dist[w] for w in m[3]), k) for k, m in enumerate(moves) if min(dist[w] for w in m[3]) < dist[v]]
    if not good:
        could = sorted({w.index for m in moves for w in m[3]})
        raise MifOpError("pole %d (%d edges) cannot go nearer to vertex %d with the pole counts kept: %s%s. %s"
                         % (pole, len(v.link_edges), target.index,
                            "from here it can go to vertices %s" % could if could else
                            "it moves only with a pole of the other kind (3 with 5) beside it, and there is none",
                            "; %d more ways cross a seam, a sharp edge, a UV split or a material" % blocked if blocked
                            else "", tail))
    e, ring, ends, takers, before, after = moves[min(good)[1]]
    taker = min(takers, key=lambda w: dist[w])
    around = set(ring) | {x.other_vert(w) for w in ring for x in w.link_edges}
    _turn_edge(bm, e, ring, ends)
    settled = _settle(bm, was, around, relax) if relax else 0
    faces = {f for w in around for f in w.link_faces}
    bad = _folded(faces)
    if bad:
        raise MifOpError("%d faces would fold over themselves there%s. %s"
                         % (len(bad), "" if relax else ": give relax, the vertices need to even out", tail))
    out.update(pole=pole, movedTo=taker.index, relaxed=settled,
               changed=[{"vertex": w.index, "edgesBefore": before[w] + (3 if w.is_boundary else 4),
                         "edgesAfter": after[w] + (3 if w.is_boundary else 4)} for w in before])
    return list(faces), [was.verts[w.index].co.copy() for w in around], set(ring)


def op_retopo_redirect(params):
    """Fewer edge loops down a quad mesh, or a pole moved one loop, with every face still a quad.

    params:
      object (str)         the mesh; where it is worked on it has quads only
      mode (str)           REDUCE (default) or MOVE_POLE
      REDUCE - two loops fewer on one side of a strip: 3 faces across become 1, 4 become 2, 5 become 3
      edges [indices]      neighbours in one edge ring: one more than the faces across (4 edges for 3 to 1)
      toward (index | [x, y, z])   a vertex, or a world point, on the side that is to have fewer
      to (int)             the faces across there: two fewer than now, the default. An odd step (2 to 1, 4 to 1) needs a
                           triangle or an n-gon and is refused
      rows (int, 2 up)     come back to the full count after so many rows; without it the strip stays narrow to the border
      MOVE_POLE - a 3- or 5-pole one loop nearer to a vertex
      pole (index)         the pole
      toward (index | [x, y, z])   where it is to go
      relax (0-100)        evening passes along the old surface over the vertices round it, default 10
      dryRun (bool)        answer everything and write nothing

    REDUCE puts two 5-poles and two 3-poles in the first row (and in the last with rows). MOVE_POLE turns one edge, so a pole
    moves with a partner of the other kind beside it; one alone cannot move in quads, and is refused.
    UVs, weights, colours, materials, seams and sharp edges are carried; the marks on loops taken out are counted in lost.
    Refused: edges that are not one clean quad ring, a UV split inside the strip, a pole, triangle or n-gon before the border
    (rows ends it sooner), a move that folds a face. Reply: before and after (faceSides, poles and borderValences by edge
    count, after read back off the mesh), newPoles or movedTo and changed, shapeChange (the furthest an old vertex is from the
    new surface, world units).
    """
    from mathutils.bvhtree import BVHTree                    # noqa: PLC0415
    reject_unknown(params, RETOPO_REDIRECT_PARAMS, "retopo_redirect")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    mode = str(params.get("mode") or "REDUCE").upper()
    if mode not in _REDIRECT_KEYS:
        raise MifOpError("mode is REDUCE or MOVE_POLE, got %r. %s" % (params.get("mode"), tail))
    other = "MOVE_POLE" if mode == "REDUCE" else "REDUCE"
    stray = sorted(k for k in _REDIRECT_KEYS[other] if params.get(k) is not None)
    if stray:
        raise MifOpError("%s goes with mode %s, not %s. %s" % (", ".join(stray), other, mode, tail))
    for key in ("edges" if mode == "REDUCE" else "pole", "toward"):
        if params.get(key) is None:
            raise MifOpError("mode %s needs %s. %s" % (mode, key, tail))
    relax = take_int(params, "relax", default=10)
    if not 0 <= relax <= 100:
        raise MifOpError("relax is 0 to 100 passes, got %d. %s" % (relax, tail))
    dry = take_bool(params, "dryRun", default=False)
    if not dry:
        require_editable(obj, "redirect the loops of")
    if mode == "MOVE_POLE" and me.shape_keys is not None and relax:
        raise MifOpError("'%s' has shape keys, and evening the vertices would move the base under them: pass relax 0. %s"
                         % (obj.name, tail))
    if obj.mode != "OBJECT" and bpy.context.object is not None:
        bpy.ops.object.mode_set(mode="OBJECT")
    mw = obj.matrix_world.copy()
    bm, was = bmesh.new(), None
    out = {"object": obj.name, "mode": mode, "dryRun": dry}
    try:
        bm.from_mesh(me)
        for seq in (bm.verts, bm.edges, bm.faces):
            seq.ensure_lookup_table()
        uv_layers = bm.loops.layers.uv.values()
        out["before"] = _grid_counts(bm)
        target = _toward_vertex(bm, mw, params["toward"], tail)
        dist = _steps_from(target)
        if mode == "REDUCE":
            fresh, gone, touched = _redirect_reduce(bm, params, dist, uv_layers, out, tail)
        else:
            was = bm.copy()
            fresh, gone, touched = _redirect_pole(bm, was, params, target, dist, relax, uv_layers, out, tail)
        bm.normal_update()
        bm.verts.index_update()
        spots = {v: k for k, v in enumerate({v for f in fresh for v in f.verts})}
        tree = BVHTree.FromPolygons([mw @ v.co for v in spots], [[spots[v] for v in f.verts] for f in fresh])
        out["shapeChange"] = round(max((tree.find_nearest(mw @ p)[3] or 0.0 for p in gone), default=0.0), 6)
        if mode == "REDUCE":
            out["newPoles"] = [{"vertex": v.index, "edges": len(v.link_edges), "at": [round(c, 5) for c in mw @ v.co]}
                               for v in sorted(touched, key=lambda x: x.index) if _regular_off(v) and not v.is_boundary]
        if not dry:
            bm.to_mesh(me)
            me.update()
            bm.clear()
            bm.from_mesh(me)
            if getattr(me, "has_custom_normals", False):
                out.setdefault("warnings", []).append("the mesh has custom normals: the new faces took the nearest old "
                                                      "corner's, so set them again if the shading shows it")
        out["after"] = _grid_counts(bm)
    finally:
        bm.free()
        if was is not None:
            was.free()
    if dry:
        out["note"] = "dryRun: nothing was written; the indices are those the call would give"
    else:
        out.update(shared_data_note(obj))
        kinds = [len(p.vertices) for p in obj.data.polygons]
        out["readBack"] = {"vertices": len(obj.data.vertices), "faces": len(kinds), "quads": kinds.count(4)}
    return out


OPS = {
    "retopo_edge_flow": op_retopo_edge_flow,
    "retopo_ring_report": op_retopo_ring_report,
    "retopo_redirect": op_retopo_redirect,
    "retopo_density_map": op_retopo_density_map,
}
