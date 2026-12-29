"""Building rules - doors, stairs, rails, ramps and headroom measured in a scene and held against a rule table (2026-12-25).

WHAT THIS IS FOR. An interior can look right and be wrong in ways only a measurement shows: a door that swings into a
cabinet, a handle hard against a corner, one riser taller than the rest, a beam at forehead height. building_rules_check
measures those on the evaluated geometry and compares each with a table of rules the caller passes (rules) or one of the
two starter tables. It changes nothing.

THE TABLES are data: rule id, measure, min and/or max, unit, source. The two shipped ones hold only numbers printed in
public United States federal texts, each cited to its section: the 2010 ADA Standards for Accessible Design (read on
ada.gov, 2026-12-25) and OSHA 29 CFR 1910 subpart D (read on osha.gov, 2026-12-25). Both ask for uniform risers and treads
without printing a tolerance, so those two rules take uniformToleranceMm and their source line says so. Other places have
other codes: pass rules. A pass here is a measurement, never a statement that a building complies with any law.

HOW THINGS ARE FOUND. By object name patterns (doors "*door*", ...), or by the names, patterns and objects the caller
gives. An object that was named but could not be measured is listed in notMeasured with the reason - silence would read
as a pass - and a scene in which nothing was measured is refused.

UNITS. Lengths are metres in the reply (Blender units x scale_length); angles are degrees; a slope is rise / run.
"""
import fnmatch
import math
import re

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .ops_common import MifOpError, reject_unknown, take, take_bool, take_float, take_int

_UNIT_M = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}

# measure -> (kind of value, what it is)
MEASURES = {
    "doorClearWidth": ("length", "opening between the jambs or stops, less the leaf's thickness (the door open 90 degrees)"),
    "doorClearHeight": ("length", "floor to the head of the opening"),
    "doorSwing": ("deg", "how far the leaf turns, up to 90, before it meets something"),
    "doorLatchClearance": ("length", "free wall beside the latch on the side the door opens to, counting what stands "
                                     "more than 205 mm out from the leaf's face"),
    "doorHandleHeight": ("length", "middle of the handle above the floor"),
    "stairRiser": ("length", "each riser's height"),
    "stairRiserSpread": ("length", "highest less lowest riser in one flight"),
    "stairTread": ("length", "each tread's depth, nosing to nosing"),
    "stairTreadSpread": ("length", "deepest less shallowest tread in one flight"),
    "stairAngle": ("deg", "pitch of the line through the nosings"),
    "stairWidth": ("length", "width of the treads"),
    "stairOpenRisers": ("count", "risers one can see through"),
    "stairHeadroom": ("length", "from a tread's nosing up to what is above it"),
    "stairRails": ("count", "handrails and guards along a flight of 4 risers or more"),
    "handrailHeight": ("length", "top of a handrail above the nosings, or above the floor or ramp"),
    "handrailClearance": ("length", "gap between a handrail and what is beside it"),
    "guardHeight": ("length", "top of a guard above the floor"),
    "stairGuardHeight": ("length", "top of a guard above the nosings of a flight"),
    "rampSlope": ("ratio", "rise / run of a ramp"),
    "rampRise": ("length", "rise of one ramp run"),
    "rampWidth": ("length", "width of a ramp run"),
    "floorHeadroom": ("length", "from a floor up to a beam, duct, stair or ceiling; furniture that stands on it is left out"),
}

_ADA = "2010 ADA Standards for Accessible Design, "
_OSHA = "OSHA 29 CFR "
_UNIFORM = " (uniform; the text prints no tolerance, this is uniformToleranceMm)"


def _rule(rid, measure, unit, source, lo=None, hi=None):
    return {"id": rid, "measure": measure, "min": lo, "max": hi, "unit": unit, "source": source}


def _tables(uniform_mm):
    return {
        "ada_2010": [
            _rule("ada-door-width", "doorClearWidth", "in", _ADA + "404.2.3", lo=32),
            _rule("ada-door-open-90", "doorSwing", "deg", _ADA + "404.2.3 (clear width is measured with the door open "
                                                                "90 degrees)", lo=90),
            _rule("ada-door-headroom", "doorClearHeight", "in", _ADA + "307.4", lo=80),
            _rule("ada-door-latch-side", "doorLatchClearance", "in", _ADA + "Table 404.2.4.1 (front approach, pull side) "
                                                                           "and 404.2.4.3", lo=18),
            _rule("ada-door-hardware", "doorHandleHeight", "in", _ADA + "404.2.7", lo=34, hi=48),
            _rule("ada-riser", "stairRiser", "in", _ADA + "504.2", lo=4, hi=7),
            _rule("ada-riser-uniform", "stairRiserSpread", "mm", _ADA + "504.2" + _UNIFORM, hi=uniform_mm),
            _rule("ada-tread", "stairTread", "in", _ADA + "504.2", lo=11),
            _rule("ada-tread-uniform", "stairTreadSpread", "mm", _ADA + "504.2" + _UNIFORM, hi=uniform_mm),
            _rule("ada-open-risers", "stairOpenRisers", "count", _ADA + "504.3", hi=0),
            _rule("ada-stair-headroom", "stairHeadroom", "in", _ADA + "307.4", lo=80),
            _rule("ada-handrail-height", "handrailHeight", "in", _ADA + "505.4", lo=34, hi=38),
            _rule("ada-handrail-clearance", "handrailClearance", "in", _ADA + "505.5", lo=1.5),
            _rule("ada-ramp-slope", "rampSlope", "ratio", _ADA + "405.2 (1:12)", hi=1.0 / 12.0),
            _rule("ada-ramp-rise", "rampRise", "in", _ADA + "405.6", hi=30),
            _rule("ada-ramp-width", "rampWidth", "in", _ADA + "405.5", lo=36),
            _rule("ada-headroom", "floorHeadroom", "in", _ADA + "307.4", lo=80)],
        "osha_1910_d": [
            _rule("osha-stair-headroom", "stairHeadroom", "in", _OSHA + "1910.25(b)(2)", lo=80),
            _rule("osha-riser-uniform", "stairRiserSpread", "mm", _OSHA + "1910.25(b)(3)" + _UNIFORM, hi=uniform_mm),
            _rule("osha-tread-uniform", "stairTreadSpread", "mm", _OSHA + "1910.25(b)(3)" + _UNIFORM, hi=uniform_mm),
            _rule("osha-stair-angle", "stairAngle", "deg", _OSHA + "1910.25(c)(1)", lo=30, hi=50),
            _rule("osha-riser", "stairRiser", "in", _OSHA + "1910.25(c)(2)", hi=9.5),
            _rule("osha-tread", "stairTread", "in", _OSHA + "1910.25(c)(3)", lo=9.5),
            _rule("osha-stair-width", "stairWidth", "in", _OSHA + "1910.25(c)(4)", lo=22),
            _rule("osha-stair-rails", "stairRails", "count", _OSHA + "1910.28(b)(11)(ii)", lo=1),
            _rule("osha-handrail-height", "handrailHeight", "in", _OSHA + "1910.29(f)(1)(i)", lo=30, hi=38),
            _rule("osha-handrail-clearance", "handrailClearance", "in", _OSHA + "1910.29(f)(2)", lo=2.25),
            _rule("osha-guard-height", "guardHeight", "in", _OSHA + "1910.29(b)(1) (42 inches, plus or minus 3; more is "
                                                                   "allowed there when the rest is met)", lo=39),
            _rule("osha-stair-rail-height", "stairGuardHeight", "in", _OSHA + "1910.29(f)(1)(ii)(B)", lo=42)],
    }


_PATTERNS = {"doors": ["*door*"], "stairs": ["*stair*", "*steps*"], "handrails": ["*handrail*", "*hand_rail*"],
             "guards": ["*guard*", "*railing*", "*balustrade*"], "ramps": ["*ramp*"], "floors": ["*floor*"]}
# a name the default pattern matches that is part of the thing, not the thing
_NOT_THE_THING = {"doors": ("frame", "jamb", "handle", "knob", "lever", "mat", "bell", "trim", "casing", "stop", "hinge",
                            "closer", "lock"),
                  "stairs": ("rail", "guard", "stringer", "light", "downstairs", "upstairs"),
                  "handrails": ("bracket", "post"), "guards": ("handrail", "hand_rail"), "ramps": ("rail", "guard", "lamp"),
                  "floors": ("lamp", "light", "mat", "drain")}
_HANDLE = ("*handle*", "*knob*", "*lever*")
_IGNORE = ["UCX_*", "UBX_*", "USP_*", "UCP_*"]
_FURNITURE_LOW = 0.685      # 27 in: 307.4 has a barrier's edge at or under this; an object that low stands on the floor
_LATCH_DEPTHS = (0.22, 0.5, 0.8, 1.1, 1.5)      # beyond 205 mm (404.2.4.3), to 1525 mm (Table 404.2.4.1)
_Z = Vector((0.0, 0.0, 1.0))


class _World:
    """Every drawn surface in metres, its owner known per triangle, and one tree to cast rays at. An instance belongs to
    the object that draws it."""

    def __init__(self, ignore):
        dg = bpy.context.evaluated_depsgraph_get()
        self.k = bpy.context.scene.unit_settings.scale_length or 1.0
        self.tris, verts, polys, self.owner = {}, [], [], []
        meshes = {}
        for inst in dg.object_instances:
            ob = inst.object
            if ob.type not in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
                continue
            if inst.is_instance:
                top = inst.parent.original if inst.parent is not None else ob.original
            else:
                top = ob.original
                if not inst.show_self:
                    continue
            if not top.visible_get() or any(fnmatch.fnmatchcase(top.name, p) for p in ignore):
                continue
            key = ob.name_full
            if key not in meshes:
                try:
                    me = ob.to_mesh()
                except RuntimeError:
                    me = None
                if me is None:
                    meshes[key] = ([], [])
                else:
                    me.calc_loop_triangles()
                    meshes[key] = ([v.co.copy() for v in me.vertices], [tuple(t.vertices) for t in me.loop_triangles])
                    ob.to_mesh_clear()
            vs, ts = meshes[key]
            if not ts:
                continue
            mw = inst.matrix_world.copy()
            flip = mw.to_3x3().determinant() < 0
            wv = [(mw @ v) * self.k for v in vs]
            base = len(verts)
            verts.extend(wv)
            out = self.tris.setdefault(top.name, [])
            for a, b, c in ts:
                if flip:
                    b, c = c, b
                polys.append((base + a, base + b, base + c))
                self.owner.append(top.name)
                out.append((wv[a], wv[b], wv[c]))
        self.tree = BVHTree.FromPolygons(verts, polys, all_triangles=True) if polys else None
        self.box = {}
        for n, ts in self.tris.items():
            ps = [p for t in ts for p in t]
            self.box[n] = (Vector([min(p[i] for p in ps) for i in range(3)]), Vector([max(p[i] for p in ps) for i in range(3)]))

    def cast(self, origin, direction, distance, skip=(), accept=None):
        """(distance, owner) of the first surface that is not skipped, else (None, None)."""
        d = direction.normalized()
        gone, o = 0.0, origin.copy()
        for _ in range(400):
            hit, normal, idx, dist = self.tree.ray_cast(o, d, distance - gone)
            if hit is None:
                return None, None
            name = self.owner[idx]
            self.leaving = normal.dot(d) > 0       # the surface faces away: the ray came from inside, or it is one-sided
            if name not in skip and (accept is None or accept(name)):
                return gone + dist, name
            # two surfaces in one plane (a stair standing on a floor): the tree answers one, the other is this hit too
            for _c, n2, i2, _d2 in self.tree.find_nearest_range(hit, 1.5e-4):
                other = self.owner[i2]
                if other != name and abs(n2.dot(d)) > 0.1 and other not in skip and (accept is None or accept(other)):
                    self.leaving = n2.dot(d) > 0
                    return gone + dist, other
            step = dist + 1e-4
            gone += step
            if gone >= distance:
                return None, None
            o = o + d * step
        return None, None


def _points(tris):
    return [p for t in tris for p in t]


def _normal(t):
    n = (t[1] - t[0]).cross(t[2] - t[0])
    a = n.length
    return (n / a, a / 2.0) if a > 1e-12 else (None, 0.0)


def _extent(points, axis):
    vals = [p.dot(axis) for p in points]
    return min(vals), max(vals)


def _frame(points):
    """(long horizontal axis, short one) of the smallest box round the points seen from above."""
    from mathutils.geometry import box_fit_2d                # noqa: PLC0415
    ang = box_fit_2d([(p.x, p.y) for p in points])
    best = None
    for a in (0.0, ang, -ang):
        u = Vector((math.cos(a), math.sin(a), 0.0))
        v = Vector((-u.y, u.x, 0.0))
        eu, ev = _extent(points, u), _extent(points, v)
        area = (eu[1] - eu[0]) * (ev[1] - ev[0])
        if best is None or area < best[0] - 1e-9:
            best = (area, u, v) if eu[1] - eu[0] >= ev[1] - ev[0] else (area, v, -u)
    return best[1], best[2]


def _at(u, s, v, t, z):
    return Vector((u.x * s + v.x * t, u.y * s + v.y * t, z))


def _slice(tris, axis, s0):
    """The points where the triangles' edges cross the vertical plane axis = s0."""
    out = []
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            da, db = a.dot(axis) - s0, b.dot(axis) - s0
            if (da <= 0 <= db or db <= 0 <= da) and abs(da - db) > 1e-12:
                out.append(a.lerp(b, da / (da - db)))
    return out


def _median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


class _Sheet:
    def __init__(self):
        self.rows, self.skipped = [], []

    def add(self, kind, obj, measure, values, **detail):
        vals = values if isinstance(values, (list, tuple)) else [values]
        vals = [v for v in vals if v is not None]
        if vals:
            self.rows.append(dict({"kind": kind, "object": obj, "measure": measure, "lo": min(vals), "hi": max(vals)}, **detail))

    def skip(self, kind, obj, why):
        self.skipped.append({"kind": kind, "object": obj, "reason": why})


# ------------------------------------------------------------------------------------------------------------- finding

def _absent(name):
    if bpy.data.objects.get(name) is None:
        return "no object named '%s'." % name
    return "'%s' draws no surface in this scene (hidden, ignored, or not a mesh)." % name


def _entries(params, key, world, sheet, tail):
    """[(label, [owner names], the entry's own settings)] for one kind."""
    given = params.get(key)
    names = sorted(world.tris)
    if given is None:
        return [(n, [n], {}) for n in names if any(fnmatch.fnmatchcase(n.lower(), p) for p in _PATTERNS[key])
                and not any(w in n.lower() for w in _NOT_THE_THING[key])]
    if not isinstance(given, list):
        raise MifOpError("%s is a list of object names, name patterns, or {object or objects, ...}. %s" % (key, tail))
    out = []
    for e in given:
        if isinstance(e, dict):
            allowed = {"object", "objects", "name"} | ({"handle", "hinge", "opensTo"} if key == "doors" else set())
            bad = sorted(set(e) - allowed)
            if bad:
                raise MifOpError("%s: unknown key %s; an entry takes %s. %s"
                                 % (key, ", ".join(bad), ", ".join(sorted(allowed)), tail))
            objs = e.get("objects") if e.get("objects") is not None else [e.get("object")]
            if not isinstance(objs, list) or not objs or any(not isinstance(n, str) or not n for n in objs):
                raise MifOpError("%s: an entry needs object (a name) or objects (names). %s" % (key, tail))
            for n in objs:
                if n not in world.tris:
                    raise MifOpError(_absent(n) + " " + tail)
            out.append((e.get("name") or objs[0], objs,
                        {k: e[k] for k in ("handle", "hinge", "opensTo") if e.get(k) is not None}))
        elif isinstance(e, str) and e:
            if any(c in e for c in "*?["):
                hits = [n for n in names if fnmatch.fnmatchcase(n.lower(), e.lower())]
                if not hits:
                    sheet.skip(key, e, "no visible object matches this pattern")
                out.extend((n, [n], {}) for n in hits)
            elif e in world.tris:
                out.append((e, [e], {}))
            else:
                raise MifOpError(_absent(e) + " " + tail)
        else:
            raise MifOpError("%s holds names or objects, not %r. %s" % (key, e, tail))
    return out


def _family(name):
    ob = bpy.data.objects.get(name)
    return {name} | ({c.name for c in ob.children_recursive} if ob is not None else set())


def _place(value, key, world, tail):
    """A point in metres from [x, y, z] in Blender units or an object's name."""
    if isinstance(value, str):
        ob = bpy.data.objects.get(value)
        if ob is None:
            raise MifOpError("%s: no object named '%s'. %s" % (key, value, tail))
        return ob.matrix_world.translation * world.k
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(c) for c in value):
        return Vector(value) * world.k
    raise MifOpError("%s is a point [x, y, z] or an object's name, not %r. %s" % (key, value, tail))


# --------------------------------------------------------------------------------------------------------------- doors

def _door(label, objs, extra, world, sheet, tail):
    pts = _points([t for n in objs for t in world.tris[n]])
    w, n = _frame(pts)
    (w0, w1), (n0, n1), (z0, z1) = _extent(pts, w), _extent(pts, n), _extent(pts, _Z)
    width, thick, height = w1 - w0, n1 - n0, z1 - z0
    if not (0.4 <= width <= 2.5 and 1.2 <= height <= 4.0 and thick <= 0.3):
        return sheet.skip("doors", label, "not the shape of a door leaf: %.2f m wide, %.2f m high, %.2f m thick"
                          % (width, height, thick))
    wc, nc = (w0 + w1) / 2, (n0 + n1) / 2
    skip = set()
    for o in objs:
        skip |= _family(o)
    # a frame has a leaf's outline and nothing in the middle
    if not any(world.cast(_at(w, wc + f * width, n, n0 - 0.05, z0 + g * height), n, thick + 0.1,
                          accept=lambda o: o in skip)[1] for f in (0.0, 0.2, -0.2) for g in (0.3, 0.5, 0.7)):
        return sheet.skip("doors", label, "it is open in the middle, so it is a frame and not a leaf")
    handles = []
    if extra.get("handle") is not None:
        h = extra["handle"]
        handles = h if isinstance(h, list) else [h]
        for o in handles:
            if o not in world.tris:
                raise MifOpError(_absent(str(o)) + " " + tail)
    else:
        for o, (lo, hi) in world.box.items():
            c = (lo + hi) / 2
            if (o not in objs and any(fnmatch.fnmatchcase(o.lower(), p) for p in _HANDLE)
                    and w0 <= c.dot(w) <= w1 and n0 - 0.15 <= c.dot(n) <= n1 + 0.15 and z0 <= c.z <= z1):
                handles.append(o)
    skip |= set(handles)
    d, _o = world.cast(_at(w, wc, n, nc, z0 + 0.1), -_Z, 0.4, skip)
    floor = z0 + 0.1 - d if d is not None else z0

    # clear width: from the leaf's middle to the nearest jamb or stop each way, in the leaf's plane and just off both faces
    half, sides = width / 2, []
    for sgn in (-1, 1):
        ds = [world.cast(_at(w, wc, n, nc + off, z0 + g * height), w * sgn, half + 0.15, skip)[0]
              for off in (-thick / 2 - 0.01, 0.0, thick / 2 + 0.01) for g in (0.15, 0.5, 0.85)]
        ds = [x for x in ds if x is not None and x >= half - 0.08]
        sides.append(min(ds) if ds else None)
    jambs = None not in sides
    sheet.add("door", label, "doorClearWidth", (sum(sides) if jambs else width) - thick,
              measuredFrom="jambs" if jambs else "leaf (no jamb within 15 cm of both edges)")
    ups = [world.cast(_at(w, wc, n, nc + off, floor + 0.05), _Z, 6.0, skip)[0]
           for off in (-thick / 2 - 0.01, 0.0, thick / 2 + 0.01)]
    ups = [x + 0.05 for x in ups if x is not None and x + 0.05 >= z1 - floor - 0.08]
    if ups and min(ups) <= z1 - floor + 0.15:
        sheet.add("door", label, "doorClearHeight", min(ups), measuredFrom="head")
    else:
        sheet.add("door", label, "doorClearHeight", z1 - floor, measuredFrom="leaf (no head within 15 cm of its top)")
    for h in handles:
        lo, hi = world.box[h]
        sheet.add("door", label, "doorHandleHeight", (lo.z + hi.z) / 2 - floor, handle=h)

    # the hinge edge: said, or the leaf's origin when it sits at an edge, or the edge away from the handle
    how = None
    if extra.get("hinge") is not None:
        s = _place(extra["hinge"], "hinge", world, tail).dot(w)
        hinge_low, how = abs(s - w0) < abs(s - w1), "hinge"
    else:
        ob = bpy.data.objects.get(objs[0])
        s = (ob.matrix_world.translation * world.k).dot(w)
        if min(abs(s - w0), abs(s - w1)) <= 0.12 * width:
            hinge_low, how = abs(s - w0) < abs(s - w1), "origin"
        elif handles:
            c = sum(((world.box[h][0] + world.box[h][1]) / 2).dot(w) for h in handles) / len(handles)
            if abs(c - wc) > 0.2 * width:
                hinge_low, how = c > wc, "opposite the handle"
    if how is None:
        return sheet.skip("doors", label, "swing and latch side: the hinge edge is not known (the leaf's origin is not at "
                                          "an edge and no handle shows it); pass hinge")
    to_latch = w if hinge_low else -w
    hs = w0 if hinge_low else w1
    if extra.get("opensTo") is not None:
        ways = [1 if _place(extra["opensTo"], "opensTo", world, tail).dot(n) > nc else -1]
    else:
        ways = [1, -1]
    best = None
    for way in ways:
        face = nc + way * thick / 2
        pivot = _at(w, hs, n, face, 0.0)
        free, block = 90.0, None
        heights = [floor + 0.06, floor + 0.2, floor + 0.45, floor + 0.75, floor + 0.9, floor + 1.2, floor + 1.6, z1 - 0.05]
        for a in range(2, 91, 2):
            r = math.radians(a)
            along = to_latch * math.cos(r) + n * (way * math.sin(r))
            off = n * (way * math.cos(r)) - to_latch * math.sin(r)
            for z in heights:
                if z >= z1:
                    continue
                o = pivot - off * (thick / 2) + along * 0.08
                o.z = z
                _dd, who = world.cast(o, along, width - 0.09, skip)
                if who:
                    free, block = float(a - 2), who
                    break
            if block:
                break
        room, beside = 1.0, None
        latch = hs + (width if hinge_low else -width)
        for depth in _LATCH_DEPTHS:
            for z in (floor + 0.3, floor + 0.9, floor + 1.3):
                dd, who = world.cast(_at(w, latch, n, face + way * depth, z) - to_latch * 0.05, to_latch, 1.05, skip)
                if dd is not None and dd - 0.05 < room:
                    room, beside = max(0.0, dd - 0.05), who
        if best is None or (free, room) > best[:2]:
            best = (free, room, block, beside)
    free, room, block, beside = best
    note = {"hingeFrom": how, "opensTo": "as given" if len(ways) == 1 else "not given: the freer of the two sides is reported"}
    sheet.add("door", label, "doorSwing", free, **dict(note, **({"blockedBy": block} if block else {})))
    sheet.add("door", label, "doorLatchClearance", room,
              **dict(note, **({"beside": beside} if beside else {"atLeast": True})))


# -------------------------------------------------------------------------------------------------------------- stairs

def _levels(objs, world):
    """The level surfaces of a stair one can stand on, lowest first: (z, points, area). A step's body under its tread
    board faces up as well: a surface with another of the stair's within 8 cm above it is not one."""
    flat, own = [], set(objs)
    for t in (t for n in objs for t in world.tris[n]):
        nn, a = _normal(t)
        if nn is not None and nn.z > 0.95:
            mid = (t[0] + t[1] + t[2]) / 3.0
            if a > 1e-6 and world.cast(mid + _Z * 0.001, _Z, 0.08, (), lambda nm: nm in own)[1]:
                continue
            flat.append((sum(p.z for p in t) / 3.0, a, t))
    flat.sort(key=lambda f: f[0])
    groups = []
    for z, a, t in flat:
        if groups and z - groups[-1][0] <= 0.02:
            groups[-1][0] = z
            groups[-1][1] += a
            groups[-1][2].extend(t)
        else:
            groups.append([z, a, list(t)])
    if not groups:
        return []
    typical = _median([g[1] for g in groups])
    return [(max(p.z for p in g[2]), g[2], g[1]) for g in groups if g[1] >= 0.25 * typical]


def _middle(points, axis):
    a, b = _extent(points, axis)
    return (a + b) / 2


def _centre(points):
    return Vector([(min(p[i] for p in points) + max(p[i] for p in points)) / 2 for i in range(3)])


def _stair(label, objs, world, sheet, rails):
    """Measure every flight; returns the flights for the rails."""
    levels = _levels(objs, world)
    if len(levels) < 2:
        sheet.skip("stairs", label, "%d level tread(s) found; a flight needs at least 2" % len(levels))
        return []
    typical = _median([a for _z, _p, a in levels])
    # a landing is much larger than a tread; it ends one flight and starts the next
    flights, run = [], []
    for lv in levels:
        landing = lv[2] > 2.2 * typical
        run.append((lv, landing))
        if landing:
            if len(run) > 1:
                flights.append(run)
            run = [(lv, True)]
    if len(run) > 1:
        flights.append(run)
    out = []
    base = min(world.box[n][0].z for n in objs)
    for num, fl in enumerate(flights, 1):
        name = "%s flight %d" % (label, num) if len(flights) > 1 else label
        body = [lv for lv, _l in fl]
        begins, ends = fl[0][1], fl[-1][1]
        treads = body[1 if begins else 0: len(body) - (1 if ends else 0)]
        if not treads:
            continue
        a, b = _centre(treads[0][1]), _centre(treads[-1][1])
        d = Vector((b.x - a.x, b.y - a.y, 0.0))
        if d.length < 0.05:
            sheet.skip("stairs", name, "one tread, so its direction is not known")
            continue
        d.normalize()
        lat = Vector((-d.y, d.x, 0.0))
        turning = False
        for p, q in zip(treads, treads[1:]):
            step = _centre(q[1]) - _centre(p[1])
            step.z = 0.0
            if step.length < 1e-3 or step.normalized().dot(d) < math.cos(math.radians(10)):
                turning = True
        zs = [z for z, _p, _a in treads]
        noses = [_extent(p, d)[0] for _z, p, _a in treads]
        mids = [_middle(p, lat) for _z, p, _a in treads]
        if begins:
            start, start_from = body[0][0], "landing"
        else:
            dd, _o = world.cast(_at(d, noses[0] - 0.1, lat, mids[0], zs[0] + 0.02), -_Z, 0.6)
            start, start_from = (zs[0] + 0.02 - dd, "floor") if dd is not None else (base, "bottom of the mesh")
        if zs[0] - start < 0.02:        # the lowest level is the floor it stands on, modelled with it
            start = zs[0]
            zs, noses, mids, treads = zs[1:], noses[1:], mids[1:], treads[1:]
            if not treads:
                continue
        risers = [zs[0] - start] + [q - p for p, q in zip(zs, zs[1:])]
        goings = [q - p for p, q in zip(noses, noses[1:])]
        top = None
        if ends:
            top = body[-1][0]
            goings.append(_extent(body[-1][1], d)[0] - noses[-1])
        else:                           # the floor above, when the top tread is one riser under it
            back = _extent(treads[-1][1], d)[1]
            dd, _o = world.cast(_at(d, back + 0.15, lat, mids[-1], zs[-1] + 0.5), -_Z, 0.46)
            if dd is not None:
                top = zs[-1] + 0.5 - dd
                goings.append(back - noses[-1])
        if top is not None:
            risers.append(top - zs[-1])
        sheet.add("stair", name, "stairRiser", risers, risers=len(risers), startsFrom=start_from)
        if len(risers) > 1:
            usual = _median(risers)
            sheet.add("stair", name, "stairRiserSpread", max(risers) - min(risers),
                      oddRiser=1 + max(range(len(risers)), key=lambda i: abs(risers[i] - usual)))
        if turning or not goings or min(goings) <= 0:
            sheet.skip("stairs", name, "tread depth, pitch, width, headroom and rails: the flight turns, so nosing to "
                                       "nosing is not one direction")
            continue
        width = _median([b - a for a, b in (_extent(p, lat) for _z, p, _a in treads)])
        sheet.add("stair", name, "stairTread", goings)
        if len(goings) > 1:
            sheet.add("stair", name, "stairTreadSpread", max(goings) - min(goings))
        if len(zs) > 1:
            sheet.add("stair", name, "stairAngle", math.degrees(math.atan2(zs[-1] - zs[0], noses[-1] - noses[0])))
        sheet.add("stair", name, "stairWidth", width)
        ups = []
        for z, s, m in zip(zs, noses, mids):
            for f in (-0.25, 0.0, 0.25):
                dd, who = world.cast(_at(d, s + 0.02, lat, m + f * width, z + 0.02), _Z, 30.0, rails)
                if dd is not None:
                    ups.append((dd + 0.02, who))
        if ups:
            low = min(ups, key=lambda u: u[0])
            sheet.add("stair", name, "stairHeadroom", low[0], under=low[1])
        opened = 0
        tops = [start] + zs + ([top] if top is not None else [])
        fronts = [noses[0] - 0.2] + noses
        for i in range(len(tops) - 1):
            reach = (noses[i] if i < len(noses) else fronts[i] + goings[-1]) - fronts[i]
            dd, _o = world.cast(_at(d, fronts[i] + 0.01, lat, mids[min(i, len(mids) - 1)], (tops[i] + tops[i + 1]) / 2), d,
                                reach + 0.06, rails)
            opened += dd is None
        sheet.add("stair", name, "stairOpenRisers", opened)
        out.append({"name": name, "d": d, "lat": lat, "mid": _median(mids), "width": width, "noses": noses, "zs": zs,
                    "risers": len(risers), "rails": 0})
    return out


# --------------------------------------------------------------------------------------------------------------- rails

def _rail(label, objs, kind, flights, world, sheet):
    tris = [t for n in objs for t in world.tris[n]]
    pts = _points(tris)
    own = set(objs)
    on_stair = False
    for fl in flights:
        reach = fl["width"] / 2 + 0.3
        for side, sgn in (("left", 1), ("right", -1)):
            part = [t for t in tris if (sum(p.dot(fl["lat"]) for p in t) / 3 - fl["mid"]) * sgn > 0]
            hs = []
            for s, z in zip(fl["noses"], fl["zs"]):
                cut = [p.z - z for p in _slice(part, fl["d"], s + 1e-4)
                       if abs(p.dot(fl["lat"]) - fl["mid"]) <= reach and 0.3 <= p.z - z <= 1.6]
                if cut:
                    hs.append(max(cut))
            if len(hs) >= max(2, len(fl["noses"]) // 2):
                on_stair = True
                fl["rails"] += 1
                sheet.add(kind, label, "handrailHeight" if kind == "handrail" else "stairGuardHeight", hs,
                          along=fl["name"], side=side, nosings=len(hs))
    u, v = _frame(pts)
    u0, u1 = _extent(pts, u)
    if u1 - u0 < 0.2:
        return sheet.skip(kind + "s", label, "shorter than 20 cm")
    heights, gaps, beside = [], [], None
    for i in range(9):
        s = u0 + (u1 - u0) * (0.06 + 0.11 * i)
        cut = _slice(tris, u, s)
        if not cut:
            continue
        top = max(cut, key=lambda p: p.z)
        if not on_stair:
            falls = []
            for off in (0.0, 0.15, -0.15, 0.3, -0.3):
                dd, _o = world.cast(_at(u, s, v, top.dot(v) + off, top.z - 0.01), -_Z, 3.0, own)
                if dd is not None and dd >= 0.3:
                    falls.append(dd + 0.01)
            if falls:
                heights.append(min(falls))
        if kind == "handrail":
            head = [p.dot(v) for p in cut if p.z > top.z - 0.06]
            here = []
            for edge, way in ((max(head), 1), (min(head), -1)):
                dd, who = world.cast(_at(u, s, v, edge + way * 0.0005, top.z - 0.02), v * way, 0.3, own)
                if dd is not None:
                    here.append((dd + 0.0005, who))
            if here:
                g = min(here, key=lambda h: h[0])
                gaps.append(g[0])
                beside = g[1]
    if heights:
        sheet.add(kind, label, "handrailHeight" if kind == "handrail" else "guardHeight", heights, stations=len(heights))
    elif not on_stair:
        sheet.skip(kind + "s", label, "height: no floor within 3 m under it")
    if gaps:
        sheet.add(kind, label, "handrailClearance", _median(gaps), beside=beside)


# ------------------------------------------------------------------------------------------------------ ramps and floors

def _ramp(label, objs, sheet, world):
    runs = []
    for t in [t for n in objs for t in world.tris[n]]:
        nn, a = _normal(t)
        if nn is None or not 0.7 <= nn.z <= 0.99995 or a < 1e-4:
            continue
        up = Vector((-nn.x, -nn.y, 0.0)).normalized()
        for r in runs:
            if r["up"].dot(up) > 0.97:
                break
        else:
            r = {"up": up, "tris": []}
            runs.append(r)
        r["tris"].append((t, a, math.hypot(nn.x, nn.y) / nn.z))
    split = []
    for r in runs:                      # two runs the same way with a landing between are two runs
        rows = sorted(r["tris"], key=lambda x: min(p.dot(r["up"]) for p in x[0]))
        cur, end = [], None
        for row in rows:
            lo, hi = _extent(row[0], r["up"])
            if cur and lo > end + 0.3:
                split.append((r["up"], cur))
                cur, end = [], None
            cur.append(row)
            end = hi if end is None else max(end, hi)
        split.append((r["up"], cur))
    total = sum(x[1] for _u, rows in split for x in rows)
    split = [(u, rows) for u, rows in split if sum(x[1] for x in rows) >= 0.1 * total]
    if not split:
        return sheet.skip("ramps", label, "no sloping surface found on it")
    for i, (up, rows) in enumerate(split, 1):
        name = "%s run %d" % (label, i) if len(split) > 1 else label
        pts = [p for r in rows for p in r[0]]
        area = sum(r[1] for r in rows)
        # the steepest slope that is a real part of the run, not one odd sliver
        sheet.add("ramp", name, "rampSlope", max(g for g in (r[2] for r in rows)
                                                 if sum(r[1] for r in rows if r[2] >= g - 1e-6) >= 0.05 * area))
        z = _extent(pts, _Z)
        sheet.add("ramp", name, "rampRise", z[1] - z[0])
        e = _extent(pts, Vector((-up.y, up.x, 0.0)))
        sheet.add("ramp", name, "rampWidth", e[1] - e[0])


def _floor(label, objs, world, sheet, step, skip, stairs, tail):
    tris = [t for n in objs for t in world.tris[n]]
    pts = _points(tris)
    lo, hi = [[f(p[i] for p in pts) for i in range(3)] for f in (min, max)]
    flat, idx = [], []
    for t in tris:
        nn, _a = _normal(t)
        if nn is not None and nn.z > 0.7:
            idx.append((len(flat), len(flat) + 1, len(flat) + 2))
            flat.extend(t)
    if not idx:
        return sheet.skip("floors", label, "no surface on it faces up")
    nx, ny = int((hi[0] - lo[0]) / step) + 1, int((hi[1] - lo[1]) / step) + 1
    if nx * ny > 40000:
        raise MifOpError("floors: '%s' is %.0f x %.0f m, %d points at gridStep %g m; the limit is 40000. Raise gridStep or "
                         "name a smaller floor. %s" % (label, hi[0] - lo[0], hi[1] - lo[1], nx * ny, step, tail))
    tree = BVHTree.FromPolygons(flat, idx, all_triangles=True)

    def overhead(name, level):
        if name in stairs or name in objs:
            return True
        a, b = world.box[name]
        if a.z - level > _FURNITURE_LOW:
            return True
        return b.x - a.x >= 2.0 and b.y - a.y >= 2.0 and b.z - a.z >= 2.0       # a room in one piece

    seen, points = {}, 0
    for ix in range(nx):
        for iy in range(ny):
            o = Vector((lo[0] + (ix + 0.5) * (hi[0] - lo[0]) / nx, lo[1] + (iy + 0.5) * (hi[1] - lo[1]) / ny, hi[2] + 0.01))
            hit, _n, _i, _d = tree.ray_cast(o, -_Z, hi[2] - lo[2] + 0.02)
            if hit is None:
                continue
            points += 1
            dd, who = world.cast(hit + _Z * 0.02, _Z, 30.0, skip, lambda nm, lv=hit.z: overhead(nm, lv))
            if who and world.leaving and world.cast(hit + _Z * 0.02, -_Z, 3.0, (), lambda nm, w=who: nm == w)[1]:
                continue                # under the solid itself (a stair or ramp down to the ground): nobody stands there
            # lower than 30 cm is the foot of a stair or a skirting, not a place anyone walks under
            if dd is not None and dd + 0.02 >= 0.3:
                row = seen.setdefault(who, [dd + 0.02, hit.copy(), 0])
                row[2] += 1
                if dd + 0.02 < row[0]:
                    row[0], row[1] = dd + 0.02, hit.copy()
    if not points:
        return sheet.skip("floors", label, "no surface on it was met by the grid")
    for who, (low, at, count) in sorted(seen.items(), key=lambda kv: kv[1][0]):
        sheet.add("floor", label, "floorHeadroom", low, under=who, at=[round(c / world.k, 3) for c in at], points=count)
    if not seen:
        sheet.skip("floors", label, "nothing is above it")


# ---------------------------------------------------------------------------------------------------------------- rules

_RULE_KEYS = {"id", "measure", "min", "max", "unit", "source"}


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _user_rules(rules, tail):
    if not isinstance(rules, list) or not rules:
        raise MifOpError("rules is a non-empty list of {id, measure, min and/or max, unit, source}. %s" % tail)
    ids, out = set(), []
    for r in rules:
        if not isinstance(r, dict) or set(r) - _RULE_KEYS:
            raise MifOpError("a rule takes %s, not %r. %s" % (", ".join(sorted(_RULE_KEYS)), r, tail))
        rid, measure = r.get("id"), r.get("measure")
        if not isinstance(rid, str) or not rid or rid in ids:
            raise MifOpError("every rule needs its own id, not %r. %s" % (rid, tail))
        ids.add(rid)
        if measure not in MEASURES:
            raise MifOpError("rule '%s': unknown measure %r. Measures: %s. %s" % (rid, measure, ", ".join(MEASURES), tail))
        if not isinstance(r.get("source"), str) or not r["source"].strip():
            raise MifOpError("rule '%s' needs source: where its number comes from. %s" % (rid, tail))
        lo, hi = r.get("min"), r.get("max")
        if (lo is None and hi is None) or any(x is not None and not _number(x) for x in (lo, hi)):
            raise MifOpError("rule '%s' needs min, max or both, as numbers. %s" % (rid, tail))
        if lo is not None and hi is not None and lo > hi:
            raise MifOpError("rule '%s' has min %g above max %g. %s" % (rid, lo, hi, tail))
        kind = MEASURES[measure][0]
        unit = r.get("unit") or ("m" if kind == "length" else kind)
        if (kind == "length" and unit not in _UNIT_M) or (kind != "length" and unit != kind):
            raise MifOpError("rule '%s': unit %r does not fit %s, which takes %s. %s"
                             % (rid, unit, measure, " / ".join(_UNIT_M) if kind == "length" else kind, tail))
        out.append(_rule(rid, measure, unit, r["source"], lo, hi))
    return out


BUILDING_RULES_CHECK_PARAMS = ["table", "rules", "doors", "stairs", "handrails", "guards", "ramps", "floors", "ignore",
                               "gridStep", "toleranceMm", "uniformToleranceMm", "measurements", "limit"]


def op_building_rules_check(params):
    """Measure doors, stairs, rails, ramps and headroom, and hold each against a rule table. Changes nothing.

    WHAT IT CHECKS AGAINST
      table (str)     "ada_2010" (default when rules is not given) or "osha_1910_d"
      rules (list)    [{id, measure, min and/or max, unit, source}], alone or added to a named table; a rule with the id
                      of one in the table replaces it. unit: m, cm, mm, in, ft for lengths (default m). MEASURES above
                      names every measure; an unknown one is refused with the list.
      toleranceMm     how far past a limit a length may be before it is reported, default 1
      uniformToleranceMm  what the tables' "uniform" risers and treads allow, default 5
    WHAT IT MEASURES   doors, stairs, handrails, guards, ramps, floors: each a list of object names, patterns ("*door*") or
                      {objects: [...], name}; [] leaves that kind out; not given looks for the usual words in the names.
                      A door entry also takes hinge and opensTo (a point or an object's name) and handle (its object).
      ignore (list)   name patterns that are not there, for rays too; default the collision prefixes UCX_ UBX_ USP_ UCP_
      gridStep (m)    spacing of the headroom points on floors, default 0.25
      measurements    true lists every value measured, not only the findings
    REPLY  passed, findings (object, measure, value, limit, rule, source), counts, notMeasured, rulesWithoutAMeasurement.
    """
    tail = "Nothing was changed."
    reject_unknown(params, BUILDING_RULES_CHECK_PARAMS, "building_rules_check")
    uniform = take_float(params, "uniformToleranceMm", default=5.0)
    tol = take_float(params, "toleranceMm", default=1.0)
    step = take_float(params, "gridStep", default=0.25)
    limit = take_int(params, "limit", default=100)
    if not 0 <= uniform <= 100 or not 0 <= tol <= 100:
        raise MifOpError("toleranceMm and uniformToleranceMm are 0 to 100. %s" % tail)
    if not 0.02 <= step <= 5:
        raise MifOpError("gridStep is 0.02 to 5 metres, not %g. %s" % (step, tail))
    if not 1 <= limit <= 10000:
        raise MifOpError("limit is 1 to 10000, not %d. %s" % (limit, tail))
    tables = _tables(uniform)
    table = take(params, "table", kind=str)
    if table is not None and table not in tables:
        raise MifOpError("table is %s, not %r. %s" % (" or ".join(sorted(tables)), table, tail))
    own = _user_rules(params["rules"], tail) if params.get("rules") is not None else []
    if table is None and not own:
        table = "ada_2010"
    mine = {r["id"] for r in own}
    rules = [r for r in tables.get(table, []) if r["id"] not in mine] + own
    ignore = params.get("ignore")
    if ignore is None:
        ignore = _IGNORE
    elif not isinstance(ignore, list) or any(not isinstance(p, str) for p in ignore):
        raise MifOpError("ignore is a list of name patterns. %s" % tail)

    world, sheet = _World(ignore), _Sheet()
    if world.tree is None:
        raise MifOpError("this scene draws no surface, so nothing was checked. %s" % tail)
    found = {k: _entries(params, k, world, sheet, tail) for k in _PATTERNS}
    rails = {n for k in ("handrails", "guards") for _l, objs, _e in found[k] for n in objs}
    for label, objs, extra in found["doors"]:
        _door(label, objs, extra, world, sheet, tail)
    # steps modelled one object each: those with a single level and a common stem are one stair
    stairs, loose = [], {}
    for label, objs, _e in found["stairs"]:
        if len(objs) == 1 and len(_levels(objs, world)) <= 1:
            loose.setdefault(re.sub(r"[\s._-]*\d+$", "", label), []).append(objs[0])
        else:
            stairs.append((label, objs))
    stairs.extend(sorted(loose.items()))
    flights = []
    for label, objs in stairs:
        flights.extend(_stair(label, objs, world, sheet, rails))
    for key, kind in (("handrails", "handrail"), ("guards", "guard")):
        for label, objs, _e in found[key]:
            _rail(label, objs, kind, flights, world, sheet)
    for fl in flights:
        if fl["risers"] >= 4:
            sheet.add("stair", fl["name"], "stairRails", fl["rails"])
    for label, objs, _e in found["ramps"]:
        _ramp(label, objs, sheet, world)
    doors = {m for _l, objs, _e in found["doors"] for n in objs for m in _family(n)}
    rises = {n for _l, objs in stairs for n in objs} | {n for _l, objs, _e in found["ramps"] for n in objs}
    for label, objs, _e in found["floors"]:
        _floor(label, objs, world, sheet, step, rails | doors, rises, tail)

    if not sheet.rows:
        why = "; ".join("%s: %s" % (s["object"], s["reason"]) for s in sheet.skipped[:5])
        raise MifOpError("nothing in this scene could be measured, so nothing was checked%s. Name the objects in doors, "
                         "stairs, handrails, guards, ramps or floors. %s" % (" (%s)" % why if why else "", tail))
    findings, used, checks = [], set(), 0
    for row in sheet.rows:
        kind = MEASURES[row["measure"]][0]
        for r in rules:
            if r["measure"] != row["measure"]:
                continue
            used.add(r["id"])
            checks += 1
            k = _UNIT_M[r["unit"]] if kind == "length" else 1.0
            slack = tol / 1000.0 if kind == "length" else {"deg": 0.1, "ratio": 0.0005, "count": 0}[kind]
            for side, val in (("min", row["lo"]), ("max", row["hi"])):
                lim = r[side]
                if lim is None or (val >= lim * k - slack if side == "min" else val <= lim * k + slack):
                    continue
                f = {key: v for key, v in row.items() if key not in ("lo", "hi")}
                f.update({"value": round(val, 4), side: round(lim * k, 4), "unit": "m" if kind == "length" else kind,
                          "asWritten": "%s %.6g %s" % (side, lim, r["unit"]), "rule": r["id"], "source": r["source"]})
                findings.append(f)
    if not checks:
        raise MifOpError("%d value(s) were measured and none of the %d rule(s) is about them, so nothing was checked. "
                         "Measured: %s. %s" % (len(sheet.rows), len(rules),
                                               ", ".join(sorted({r["measure"] for r in sheet.rows})), tail))
    counts = {}
    for row in sheet.rows:
        counts.setdefault(row["kind"], set()).add(row["object"])
    out = {"passed": not findings, "table": table, "rules": len(rules), "checks": checks, "findingCount": len(findings),
           "findings": findings[:limit], "measuredObjects": {k: len(v) for k, v in counts.items()},
           "notMeasured": sheet.skipped[:limit], "notMeasuredCount": len(sheet.skipped),
           "rulesWithoutAMeasurement": [r["id"] for r in rules if r["id"] not in used],
           "note": "a measurement of this scene, not a statement that it complies with any law or code"}
    if take_bool(params, "measurements", default=False):
        out["measurements"] = [dict({k: v for k, v in r.items() if k not in ("lo", "hi")},
                                    min=round(r["lo"], 4), max=round(r["hi"], 4),
                                    unit="m" if MEASURES[r["measure"]][0] == "length" else MEASURES[r["measure"]][0])
                               for r in sheet.rows[:limit]]
        out["measurementCount"] = len(sheet.rows)
    return out


OPS = {"building_rules_check": op_building_rules_check}
