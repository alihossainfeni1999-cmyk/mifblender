# Copyright 2026 Mifsopo. All Rights Reserved.
"""wood_material: solid wood for any mesh of boards, its grain along the longest side of each and different in each
(2026-12-25).

THE GAP. A wood material made by hand was a noise stretched along one axis of the object, so every board lying the other way
had its grain across it, all of them showed the same piece of it, and close up it was streaks. Timber is cut from a log: the
growth rings are cylinders round its middle, and a board's faces are slices through them - long lines and arches on the wide
face, closer lines on the narrow one, curved rings on the end. So each board (a loose part of the mesh) is given its own place
in a log, written on its vertices as the attribute WoodGrain: how far along the grain, and where across the log. The shader
reads the rings, the pores and the figure off that place. No UVs are needed, and a bake carries it into a game's textures.
"""
from __future__ import annotations

import math
import random

import bpy
import numpy as np
from mathutils import Vector

from .ops_common import (MifOpError, finite_floats, get_object, reject_unknown, rnd, take, take_float, take_int)

GRAIN, TONE = "WoodGrain", "WoodTone"
_KEYS = ("objects", "object", "name", "species", "color", "color2", "ringWidth", "contrast", "roughness", "bump", "grain",
         "seed", "slot")
# earlywood and latewood in linear light, the width of a growth ring in metres, how strongly the pores show
SPECIES = {"OAK": ((0.40, 0.245, 0.125), (0.235, 0.125, 0.055), 0.0045, 1.0),
           "PINE": ((0.60, 0.41, 0.215), (0.41, 0.215, 0.085), 0.0060, 0.35),
           "WALNUT": ((0.155, 0.082, 0.044), (0.065, 0.032, 0.017), 0.0050, 0.7),
           "BIRCH": ((0.62, 0.47, 0.30), (0.50, 0.345, 0.195), 0.0040, 0.3),
           "MAHOGANY": ((0.27, 0.105, 0.05), (0.145, 0.048, 0.024), 0.0055, 0.8)}


def parts_of(mesh):
    """One number per vertex: which loose part it belongs to."""
    n = len(mesh.vertices)
    root = np.arange(n)
    ed = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    while len(ed):
        low = np.minimum(root[ed[:, 0]], root[ed[:, 1]])
        new = root.copy()
        np.minimum.at(new, ed[:, 0], low)
        np.minimum.at(new, ed[:, 1], low)
        new = new[new]
        if np.array_equal(new, root):
            break
        root = new
    return np.unique(root, return_inverse=True)[1].reshape(-1)


def write_grain(obj, seed, axis=None):
    """WoodGrain and WoodTone on obj's vertices. Returns [{along (world), length}] per board. The place is worked out in the
    object's own axes at its world size, so a scaled object's rings keep their width."""
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    scale = np.array(obj.matrix_world.to_scale())
    co = co.reshape(-1, 3) * scale
    part = parts_of(me)
    weight = np.zeros(n)
    for p in me.polygons:                                             # by area, so a rounded edge's many points do not count more
        weight[list(p.vertices)] += p.area / len(p.vertices)
    out, tone, boards = np.zeros((n, 3)), np.zeros(n), []
    rng = random.Random(seed)
    turn = obj.matrix_world.to_quaternion()
    for b in range(int(part.max()) + 1 if n else 0):
        at = np.nonzero(part == b)[0]
        pts, w = co[at], np.maximum(weight[at], 1e-12)
        mid = (pts * w[:, None]).sum(0) / w.sum()
        rel = pts - mid
        if axis is not None:
            u = np.array(turn.inverted() @ Vector(axis).normalized())
        else:
            vals, vecs = np.linalg.eigh((rel * w[:, None]).T @ rel)
            u = vecs[:, 2] if vals[2] > vals[1] * 1.05 else np.eye(3)[int(np.argmax(np.ptp(rel, axis=0)))]
            u = u if u[int(np.argmax(np.abs(u)))] > 0 else -u
        # the wide way across: what is left of the spread once the grain's own direction is taken out
        flat = rel - np.outer(rel @ u, u)
        vals, vecs = np.linalg.eigh((flat * w[:, None]).T @ flat)
        v = vecs[:, 2] - u * (vecs[:, 2] @ u)
        v = v / (np.linalg.norm(v) or 1.0)
        t = np.cross(u, v)
        a, y, z = rel @ u, rel @ v, rel @ t
        # its place in a log: some boards near the middle (arches on the face), some far out (straight lines), a little off
        # the log's axis, and anywhere along it
        far, ang, lean = rng.uniform(0.02, 0.16), rng.uniform(0.25, 1.3) * rng.choice((-1, 1)), rng.uniform(-0.03, 0.03)
        out[at, 0] = a + rng.uniform(-40.0, 40.0)
        out[at, 1] = y + far * math.cos(ang) + a * lean
        out[at, 2] = z + far * math.sin(ang) + a * lean * 0.4
        tone[at] = rng.random()
        boards.append({"along": rnd(list(turn @ Vector(u)), 4), "length": round(float(np.ptp(a)), 4)})
    for name, kind, data in ((GRAIN, "FLOAT_VECTOR", out), (TONE, "FLOAT", tone)):
        old = me.attributes.get(name)
        if old is not None:
            me.attributes.remove(old)
        attr = me.attributes.new(name, kind, "POINT")
        attr.data.foreach_set("vector" if kind == "FLOAT_VECTOR" else "value", np.ravel(data).astype(np.float32))
    me.update()
    return boards


def grain_nodes(nt, ring=0.005, pores=1.0):
    """(late 0-1, fibre 0-1, tone 0-1): how much a point is the dark late wood of its ring, its pores, its board's tone."""
    from .ops_nature import _math, _noise, _sock                      # noqa: PLC0415 - ops_nature's node helpers
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name, attr.name, attr.label = GRAIN, "WoodPlace", "each board's place in its log"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(_sock(attr.outputs, "Vector"), sep.inputs[0])

    def stretched(along, across):
        m = nt.nodes.new("ShaderNodeMapping")
        nt.links.new(_sock(attr.outputs, "Vector"), _sock(m.inputs, "Vector"))
        _sock(m.inputs, "Scale").default_value = (along, across, across)
        return _sock(m.outputs, "Vector")
    # the log is not round: it swells over a hand's width and wavers along the board
    swell = _noise(nt, stretched(1.1, 7.0), 1.0, 2.0, 0.5)
    waver = _noise(nt, stretched(6.0, 45.0), 1.0, 3.0, 0.55)
    y, z = sep.outputs[1], sep.outputs[2]
    far = _math(nt, "SQRT", _math(nt, "ADD", _math(nt, "MULTIPLY", y, y), _math(nt, "MULTIPLY", z, z)))
    far = _math(nt, "ADD", far, _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", swell, 0.5), 0.05))
    far = _math(nt, "ADD", far, _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", waver, 0.5), 0.35 * ring))
    count = _math(nt, "DIVIDE", far, ring)
    # good years and bad ones: rings are not all one width
    count = _math(nt, "ADD", count, _math(nt, "MULTIPLY", _math(nt, "SINE", _math(nt, "MULTIPLY", count, 0.83)), 0.55))
    ring_at = _math(nt, "FRACT", count)
    # pale for most of the year, darkening to its end, then a quick step back: the edge a ring has
    rise = _math(nt, "POWER", ring_at, 2.6)
    fall = _math(nt, "SUBTRACT", 1.0, _math(nt, "DIVIDE", _math(nt, "SUBTRACT", ring_at, 0.9), 0.1, clamp=True))
    late = _math(nt, "MULTIPLY", rise, fall, clamp=True)
    fibre = _noise(nt, stretched(9.0, 900.0), 1.0, 3.0, 0.6)
    long_pores = _noise(nt, stretched(22.0, 1500.0), 1.0, 1.0, 0.5)
    pore = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", long_pores, 0.60), 7.0, clamp=True)
    pore = _math(nt, "MULTIPLY", pore, pores)
    streak = _noise(nt, stretched(0.7, 60.0), 1.0, 3.0, 0.6)
    late = _math(nt, "ADD", _math(nt, "MULTIPLY", late, 0.75), _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", streak, 0.35), 0.6))
    late = _math(nt, "ADD", late, _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", fibre, 0.5), 0.35))
    late = _math(nt, "ADD", late, _math(nt, "MULTIPLY", pore, 0.45), clamp=True)
    tone = nt.nodes.new("ShaderNodeAttribute")
    tone.attribute_name, tone.name = TONE, "WoodBoardTone"
    height = _math(nt, "SUBTRACT", _math(nt, "MULTIPLY", fibre, 0.4), _math(nt, "MULTIPLY", pore, 0.8))
    return late, height, _sock(tone.outputs, "Fac", "Factor")


def _material(name, light, dark, ring, pores, contrast, roughness, bump):
    from .ops_nature import _find_type, _math, _mix_color, _sock      # noqa: PLC0415
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = _find_type(nt.nodes, "BSDF_PRINCIPLED")
    late, height, tone = grain_nodes(nt, ring, pores)
    col = _mix_color(nt, _math(nt, "MULTIPLY", late, contrast, clamp=True), light, dark)
    hue = nt.nodes.new("ShaderNodeHueSaturation")
    nt.links.new(_math(nt, "ADD", _math(nt, "MULTIPLY", tone, 0.36), 0.82), _sock(hue.inputs, "Value"))
    nt.links.new(_math(nt, "ADD", _math(nt, "MULTIPLY", tone, -0.2), 1.1), _sock(hue.inputs, "Saturation"))
    nt.links.new(col, _sock(hue.inputs, "Color"))
    nt.links.new(_sock(hue.outputs, "Color"), _sock(bsdf.inputs, "Base Color"))
    nt.links.new(_math(nt, "ADD", _math(nt, "MULTIPLY", late, 0.12), roughness - 0.05, clamp=True), _sock(bsdf.inputs, "Roughness"))
    if bump > 0:
        node = nt.nodes.new("ShaderNodeBump")
        _sock(node.inputs, "Strength").default_value = min(1.0, bump)
        _sock(node.inputs, "Distance").default_value = 0.0004
        nt.links.new(height, _sock(node.inputs, "Height"))
        nt.links.new(_sock(node.outputs, "Normal"), _sock(bsdf.inputs, "Normal"))
    return mat


def _tint(params, key, default, tail):
    if params.get(key) is None:
        return default
    raw = finite_floats(list(params[key]), key) if isinstance(params[key], (list, tuple)) else []
    if len(raw) not in (3, 4) or not all(0.0 <= c <= 1.0 for c in raw):
        raise MifOpError("%s is [r, g, b], linear, 0-1, got %r. %s" % (key, params[key], tail))
    return tuple(raw[:3])


def op_wood_material(params):
    """A wood material whose grain runs along the longest side of every board, with a different piece of a log in each: growth
    rings, arches on a wide face, rings on the end, pores. A board is a loose part of a mesh (or a whole object); no UVs are
    needed.

    objects ([str]) or object   the meshes; they all get this one material
    species     OAK (default) | PINE | WALNUT | BIRCH | MAHOGANY: colors, ring width and pores
    color, color2 ([r, g, b] linear 0-1)   the pale early wood and the dark late wood, in place of the species'
    ringWidth (metres)  a growth ring, default 0.004-0.006 by species; contrast (0-1, default 0.8)
    roughness (default 0.55), bump (0-1, default 0.35)
    grain       AUTO (default: each board's longest side) or a world direction [x, y, z] for all of them
    seed        which piece of the log each board gets (default 1)
    slot (int)  put it in this material slot only; default it becomes the object's one material
    name        default M_Wood_<species>
    The place in the log is written on the vertices (attributes WoodGrain and WoodTone), so run it again after boards are added
    or reshaped. For a game engine bake it: bake_texture_set.
    Reply: boards - how many, and the first 50 with their direction and length. One welded mesh is one board: keep boards loose.
    """
    tail = "NOTHING was changed."
    reject_unknown(params, _KEYS, "wood_material", {"scale": "ringWidth sets the size of the grain, in metres"})
    names = params.get("objects") if params.get("objects") is not None else params.get("object")
    names = [names] if isinstance(names, str) else names
    if not isinstance(names, (list, tuple)) or not names:
        raise MifOpError("objects is a list of mesh names (or object, one). %s" % tail)
    objs = [get_object(n, want_mesh=True) for n in dict.fromkeys(names)]
    bare = [o.name for o in objs if not o.data.polygons]
    if bare:
        raise MifOpError("no faces on %s. %s" % (", ".join(bare), tail))
    species = str(take(params, "species", default="OAK", kind=str)).upper()
    if species not in SPECIES:
        raise MifOpError("species is one of %s, got %r. %s" % (", ".join(SPECIES), species, tail))
    light, dark, ring, pores = SPECIES[species]
    light, dark = _tint(params, "color", light, tail), _tint(params, "color2", dark, tail)
    ring = take_float(params, "ringWidth", default=ring)
    contrast, rough = take_float(params, "contrast", default=0.8), take_float(params, "roughness", default=0.55)
    bump, seed = take_float(params, "bump", default=0.35), take_int(params, "seed", default=1)
    if not 0.0003 <= ring <= 0.2:
        raise MifOpError("ringWidth is a growth ring in metres, 0.0003 to 0.2 (real ones are 0.001 to 0.01), got %g. %s"
                         % (ring, tail))
    for key, val in (("contrast", contrast), ("roughness", rough), ("bump", bump)):
        if not 0.0 <= val <= 1.0:
            raise MifOpError("%s is 0-1, got %g. %s" % (key, val, tail))
    axis = params.get("grain")
    if isinstance(axis, str) and axis.upper() == "AUTO":
        axis = None
    if axis is not None:
        axis = finite_floats(list(axis), "grain") if isinstance(axis, (list, tuple)) else []
        if len(axis) != 3 or not any(axis):
            raise MifOpError("grain is AUTO or a world direction [x, y, z], got %r. %s" % (params["grain"], tail))
    slot = take_int(params, "slot", default=None)
    if slot is not None and any(not 0 <= slot < max(1, len(o.material_slots)) for o in objs):
        raise MifOpError("slot %d is not one every object has. %s" % (slot, tail))
    mat = _material(take(params, "name", default="M_Wood_" + species.capitalize(), kind=str), light, dark, ring, pores,
                    contrast, rough, bump)
    boards, rows, done = 0, [], {}
    for k, obj in enumerate(objs):
        me = obj.data
        if me.name in done:                                          # two objects of one mesh share its boards
            continue
        done[me.name] = True
        got = write_grain(obj, seed * 7919 + k, axis)
        boards += len(got)
        rows += [dict(object=obj.name, **g) for g in got][:50 - len(rows)]
        if slot is not None and me.materials:
            me.materials[slot] = mat
        else:
            me.materials.clear()
            me.materials.append(mat)
            me.polygons.foreach_set("material_index", [0] * len(me.polygons))
    out = {"material": mat.name, "species": species, "objects": [o.name for o in objs], "boards": boards, "ringWidth": ring,
           "grain": "AUTO" if axis is None else axis, "seed": seed, "firstBoards": rows, "attributes": [GRAIN, TONE]}
    out["readBack"] = {"materialOn": sum(any(s.material == mat for s in o.material_slots) for o in objs),
                       "attributesOn": sum(all(a in o.data.attributes for a in (GRAIN, TONE)) for o in objs)}
    if boards == 1 and len(objs[0].data.polygons) > 60:
        out["note"] = "the mesh is one connected piece, so it is one board with one grain direction"
    return out


OPS = {"wood_material": op_wood_material}
