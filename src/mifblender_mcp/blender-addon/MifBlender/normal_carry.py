# Copyright 2026 Mifsopo. All Rights Reserved.
"""Custom normals over a change of topology: carried from the surface a mesh had, or rebuilt from its sharp edges.

WHY (found 2026-12-25). A collapse rewrites every face, so a mesh whose shading lived in custom normals - a weighted
bevel, flat slats beside rounded ends - came out of a reduction with none, and its flat faces shaded as if rounded. The
old answer was a warning.

CARRY reads the old surface twice for each new corner. A point a little inside the new face says which side of an edge
the corner belongs to; the old surface around the corner itself gives the normal of that side. Reading only inside the
face would tilt neighbouring corners of one smooth vertex apart, and reading only at the corner cannot tell the two
sides of a hard edge.
"""
from __future__ import annotations

import math

import bmesh
import bpy

INSIDE = 0.12                 # how far from the corner toward the face's middle the side is read
FLAT_DEG = 3.0                # a face whose middle reads within this of one direction lies on a flat part
MERGE_DEG = 12.0              # corners of one vertex closer than this share their mean, so a smooth vertex stays smooth


def corner_normals(mesh):
    """One normal per corner in object space, as Blender shades them now."""
    if "calc_normals_split" in mesh.bl_rna.functions:          # 3.6 - 4.0
        mesh.calc_normals_split()
        return [lp.normal.copy() for lp in mesh.loops]
    return [n.vector.copy() for n in mesh.corner_normals]


def had_custom(mesh):
    return bool(getattr(mesh, "has_custom_normals", False))


class Surface:
    """A mesh's surface and corner normals as they are now, kept while the mesh is rebuilt."""

    def __init__(self, mesh):
        from mathutils.bvhtree import BVHTree              # noqa: PLC0415 - Blender's own
        mesh.calc_loop_triangles()
        co = [v.co.copy() for v in mesh.vertices]
        tris = [tuple(t.vertices) for t in mesh.loop_triangles]
        self.loops = [tuple(t.loops) for t in mesh.loop_triangles]
        self.co = [(co[a], co[b], co[c]) for a, b, c in tris]
        self.face_n = [t.normal.copy() for t in mesh.loop_triangles]
        self.normals = corner_normals(mesh)
        self.tree = BVHTree.FromPolygons(co, tris) if tris else None

    def at(self, tri, point):
        """The shaded normal at a point of one triangle."""
        from mathutils.geometry import barycentric_transform          # noqa: PLC0415
        a, b, c = self.co[tri]
        n = [self.normals[i] for i in self.loops[tri]]
        if (b - a).cross(c - a).length_squared < 1e-24:
            return n[0]
        # the normals are the corners of a second triangle, so mapping the point across interpolates them
        w = barycentric_transform(point, a, b, c, *(_unit(i) for i in range(3)))
        k = [min(1.0, max(0.0, w[i])) for i in range(3)]
        out = n[0] * k[0] + n[1] * k[1] + n[2] * k[2]
        return out.normalized() if out.length > 1e-9 else self.face_n[tri]

    def side(self, point, face_normal, reach):
        """The triangle under a point whose own direction fits the new face: the nearest one, unless it faces another way
        and one that fits lies within `reach`."""
        hit = self.tree.find_nearest(point)
        if hit[2] is None:
            return None, None
        if self.face_n[hit[2]].dot(face_normal) > 0.8:
            return hit[2], hit[0]
        best = (self.face_n[hit[2]].dot(face_normal), hit[2], hit[0])
        for loc, _n, idx, _d in self.tree.find_nearest_range(point, hit[3] + reach):
            d = self.face_n[idx].dot(face_normal)
            if d > best[0] + 1e-6:
                best = (d, idx, loc)
        return best[1], best[2]

    def corner(self, point, inside, face_normal, reach):
        """The normal for one new corner, or None when no old surface is near."""
        tri, loc = self.side(inside, face_normal, reach)
        if tri is None:
            return None
        want = self.at(tri, loc)
        near = self.tree.find_nearest(point)
        best = None
        for loc, _n, idx, _d in self.tree.find_nearest_range(point, near[3] + 0.25 * reach):
            n = self.at(idx, loc)
            d = n.dot(want)
            if best is None or d > best[0] + 1e-6:
                best = (d, n)
        # what lies at the corner belongs to another side when it points clearly elsewhere: the inside reading stands
        return best[1] if best is not None and best[0] > 0.7 else want


_UNIT = []


def _unit(i):
    if not _UNIT:
        from mathutils import Vector                       # noqa: PLC0415
        _UNIT.extend((Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))))
    return _UNIT[i]


def _flat(surface, points, face_normal, reach):
    """The one normal a new face shades with when it lies on a flat part of the old surface - every point read across its
    middle agrees - else None. A long thin face's corners can sit on the rounding beside its flat part (a halved slat
    kept a dark end that way), and reading at the corner alone hands them the rounding's normal."""
    limit = math.cos(math.radians(FLAT_DEG))
    seen = []
    for q in points:
        tri, loc = surface.side(q, face_normal, reach)
        if tri is None:
            return None
        n = surface.at(tri, loc)
        if seen and any(n.dot(m) < limit for m in seen):
            return None
        seen.append(n)
    total = seen[0].copy()
    for n in seen[1:]:
        total += n
    return total.normalized()


def _merge_close(mesh, out):
    """Corners of one vertex that point nearly the same way share their mean."""
    limit = math.cos(math.radians(MERGE_DEG))
    at_vertex = {}
    for i, lp in enumerate(mesh.loops):
        at_vertex.setdefault(lp.vertex_index, []).append(i)
    for idx in at_vertex.values():
        groups = []
        for i in idx:
            for g in groups:
                if out[g[0]].dot(out[i]) >= limit:
                    g.append(i)
                    break
            else:
                groups.append([i])
        for g in groups:
            if len(g) > 1:
                m = out[g[0]].copy()
                for i in g[1:]:
                    m += out[i]
                if m.length > 1e-9:
                    m.normalize()
                    for i in g:
                        out[i] = m


def write(mesh, normals):
    """Store the corner normals; the largest difference between what was written and what Blender shades, degrees."""
    if "use_auto_smooth" in mesh.bl_rna.properties:            # up to 4.0 custom normals show only with it on
        mesh.use_auto_smooth = True
        mesh.auto_smooth_angle = math.pi
    mesh.normals_split_custom_set([tuple(n) for n in normals])
    mesh.update()
    worst = 1.0
    for a, b in zip(normals, corner_normals(mesh)):
        worst = min(worst, a.dot(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, worst))))


def carry(surface, mesh):
    """Give `mesh` the shading of the surface it was made from. {corners, fromFace, readBackErrorDeg}."""
    out = [None] * len(mesh.loops)
    vs = mesh.vertices
    missed = 0
    for p in mesh.polygons:
        c, n = p.center.copy(), p.normal.copy()
        idx = list(p.vertices)
        reach = 0.1 * min((vs[idx[k]].co - vs[idx[k - 1]].co).length for k in range(len(idx)))
        flat = None
        if surface.tree is not None:
            flat = _flat(surface, [c] + [vs[vi].co.lerp(c, 0.5) for vi in idx], n, reach)
        for k, vi in enumerate(idx):
            co = vs[vi].co
            got = flat
            if got is None and surface.tree is not None:
                got = surface.corner(co, co.lerp(c, INSIDE), n, reach)
            if got is None or got.dot(n) < 0.05:           # nothing near, or a normal that faces away from its own face
                got, missed = n, missed + 1
            out[p.loop_start + k] = got
    _merge_close(mesh, out)
    return {"corners": len(out), "fromFace": missed, "readBackErrorDeg": round(write(mesh, out), 3)}


def rebuild(mesh, angle):
    """Shade from the mesh's own edges: an edge marked sharp, or turning more than `angle` degrees, divides; within each
    part of a vertex's faces the normal is their mean weighted by area, so a large flat face stays flat beside a small
    bevel. {corners, sharpEdges, readBackErrorDeg}."""
    limit = math.radians(angle)
    out = [None] * len(mesh.loops)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.normal_update()
        bm.faces.ensure_lookup_table()
        sharp = {e for e in bm.edges if not e.smooth or len(e.link_faces) != 2 or e.calc_face_angle(0.0) > limit}
        for v in bm.verts:
            todo = {lp.face: lp for lp in v.link_loops}
            while todo:
                start, _lp = next(iter(todo.items()))
                part, stack = [], [start]
                while stack:
                    f = stack.pop()
                    lp = todo.pop(f, None)
                    if lp is None:
                        continue
                    part.append((f, lp))
                    for e in f.edges:
                        if v in e.verts and e not in sharp:
                            stack.extend(g for g in e.link_faces if g in todo)
                m = part[0][0].normal * part[0][0].calc_area()
                for f, _lp in part[1:]:
                    m = m + f.normal * f.calc_area()
                m = m.normalized() if m.length > 1e-12 else part[0][0].normal.copy()
                for f, lp in part:
                    out[lp.index] = m
        count = sum(1 for e in sharp if len(e.link_faces) == 2)
        for e in bm.edges:
            if e in sharp:
                e.smooth = False
        for f in bm.faces:
            f.smooth = True
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return {"corners": len(out), "sharpEdges": count, "readBackErrorDeg": round(write(mesh, out), 3)}


def drop(obj):
    """Remove what a rebuilt mesh still holds of its old custom normals: averaged leftovers, not anyone's shading."""
    if had_custom(obj.data):
        with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj],
                                       selected_editable_objects=[obj]):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
