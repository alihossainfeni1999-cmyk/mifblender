# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox Studio to Blender: a model's parts, meshes and textures, with nothing uploaded, exported or saved by hand.

    rbx_send_to_blender   MeshParts and plain parts under a target, read through the plugin and placed in Blender

A plugin cannot write a file, but it can open a mesh the account may use (AssetService:CreateEditableMeshAsync) and an
image (CreateEditableImageAsync) and read them; plugin 0.17.25's asset_read op sends each whole, as one blob through the
daemon. This module writes them into one glTF binary (.glb) and MifBlender imports it.

AXES AND SIZE. Roblox (x, y, z) is Blender (-x, z, y), the inverse of the map mif_preview_in_roblox and Studio's own FBX
import use, so a model that faces Studio's front (-Z) faces Blender's front (-Y). A glTF importer applies (x, -z, y), so
every point here is turned half round about Y first. One stud is one Blender unit unless meters_per_stud says otherwise.

COLOURS. Roblox colours and colour maps are sRGB; a glTF colour factor is linear, its colour texture sRGB. A colour map
whose alpha means Overlay shows the part's colour through, so the two are mixed into one picture. glTF keeps roughness in
the green and metalness in the blue channel of one picture; Roblox has one picture each, so they are packed together.

NEVER RAISE.
"""
import functools
import json
import math
import os
import re
import struct
import tempfile
from typing import Any

from mif_roblox import png as P
from mif_roblox import values as V

__all__ = []

PART_LIMIT = 2000
CHECK_LIMIT = 200           # objects whose size is read back from Blender
PART_PROPS = ("Name", "Size", "CFrame", "Color", "Transparency", "Material", "Shape", "MeshId", "MeshSize", "TextureID",
              "DoubleSided")
SA_PROPS = ("ColorMap", "NormalMap", "RoughnessMap", "MetalnessMap", "AlphaMode", "Color")
METAL = ("Metal", "DiamondPlate", "CorrodedMetal", "Foil")
SMOOTH = {"Glass": 0.05, "SmoothPlastic": 0.4, "Plastic": 0.5, "Metal": 0.35, "Foil": 0.3, "Neon": 0.5, "Marble": 0.2, "Ice": 0.1}


def _T():
    from mif_roblox import tools as T
    return T


def _tool(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        _T()._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


# ---------------------------------------------------------------- numbers
def linear(c):
    """An sRGB channel 0-1 as linear light."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def turned_quaternion(m):
    """[x, y, z, w] of a CFrame's rotation (9 numbers, row by row) seen after the half turn about Y: Y * M * Y."""
    s = (-1.0, 1.0, -1.0)
    r = [[m[3 * i + j] * s[i] * s[j] for j in range(3)] for i in range(3)]
    t = r[0][0] + r[1][1] + r[2][2]
    if t > 0:
        k = math.sqrt(t + 1.0) * 2
        q = [(r[2][1] - r[1][2]) / k, (r[0][2] - r[2][0]) / k, (r[1][0] - r[0][1]) / k, k / 4]
    else:
        i = max(range(3), key=lambda a: r[a][a])
        j, h = (i + 1) % 3, (i + 2) % 3
        k = math.sqrt(max(1e-12, 1.0 + r[i][i] - r[j][j] - r[h][h])) * 2
        q = [0.0] * 4
        q[i], q[j], q[h], q[3] = k / 4, (r[j][i] + r[i][j]) / k, (r[h][i] + r[i][h]) / k, (r[h][j] - r[j][h]) / k
    n = math.sqrt(sum(x * x for x in q)) or 1.0
    return [x / n for x in q]


# ---------------------------------------------------------------- shapes: vertices, triangles, corner UVs, corner normals
def _flat(faces):
    """A mesh of flat polygons, each with its own corners: (positions, triangles, uvs, normals), one row per corner."""
    pos, tri, uv, nor = [], [], [], []
    for poly in faces:
        a, b, c = poly[0], poly[1], poly[2]
        u, w = [b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)]
        n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]
        ln = math.sqrt(sum(x * x for x in n)) or 1.0
        base = len(pos)
        square = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
        for k, p in enumerate(poly):
            pos.append(p)
            uv.append(square[k % 4])
            nor.append([x / ln for x in n])
        for k in range(1, len(poly) - 1):
            tri += [base, base + k, base + k + 1]
    return pos, tri, uv, nor


def shape_mesh(kind, size):
    """A plain part's mesh in studs about its centre, or None for a shape this module does not draw. A Ball's diameter is
    the part's smallest side; a Cylinder lies along X with the smaller of Y and Z as its diameter; a Wedge is full height
    at the back (+Z) and slopes down to the front."""
    x, y, z = (s / 2 for s in size)
    if kind == "Block":
        c = [[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z], [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]]
        return _flat([[c[i] for i in f] for f in ((1, 0, 3, 2), (4, 5, 6, 7), (0, 4, 7, 3), (5, 1, 2, 6), (7, 6, 2, 3), (0, 1, 5, 4))])
    if kind == "Wedge":
        a, b, c, d, e, f = [-x, -y, -z], [x, -y, -z], [x, -y, z], [-x, -y, z], [-x, y, z], [x, y, z]
        return _flat([[a, b, c, d], [d, c, f, e], [b, a, e, f], [a, d, e], [c, b, f]])
    if kind == "Ball":
        r, seg, rings = min(x, y, z), 32, 16
        pos, uv, nor, tri = [], [], [], []
        for i in range(rings + 1):
            for j in range(seg + 1):
                t, p = math.pi * i / rings, 2 * math.pi * j / seg
                n = [math.sin(t) * math.cos(p), math.cos(t), -math.sin(t) * math.sin(p)]
                nor.append(n)
                pos.append([r * q for q in n])
                uv.append((j / seg, i / rings))
        for i in range(rings):
            for j in range(seg):
                a, b = i * (seg + 1) + j, (i + 1) * (seg + 1) + j
                tri += ([a, b, b + 1] if i < rings - 1 else []) + ([a, b + 1, a + 1] if i else [])
        return pos, tri, uv, nor
    if kind == "Cylinder":
        r, seg = min(y, z), 32
        ring = [(r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
        pos, tri, uv, nor = _flat([[[x, a, b] for a, b in ring], [[-x, a, b] for a, b in reversed(ring)]])
        base = len(pos)
        for k in range(seg + 1):
            a, b = ring[k % seg]
            for side in (-x, x):
                pos.append([side, a, b])
                nor.append([0.0, a / r if r else 0.0, b / r if r else 0.0])
                uv.append((k / seg, 1.0 if side < 0 else 0.0))
        for k in range(seg):
            a = base + 2 * k
            tri += [a, a + 2, a + 3, a, a + 3, a + 1]
        return pos, tri, uv, nor
    return None


def unpack_mesh(blob, nv, nf, has_uv, has_normal):
    """asset_read's mesh blob as (positions, triangles, uvs or None, normals or None), one row per distinct corner."""
    want = nv * 12 + nf * 72
    if len(blob) != want:
        raise ValueError("the mesh came as %d bytes; %d vertices and %d triangles are %d" % (len(blob), nv, nf, want))
    n = nf * 3
    p = struct.unpack_from("<%df" % (nv * 3), blob, 0)
    ix = struct.unpack_from("<%dI" % n, blob, nv * 12)
    uv = struct.unpack_from("<%df" % (n * 2), blob, nv * 12 + n * 4)
    no = struct.unpack_from("<%df" % (n * 3), blob, nv * 12 + n * 12)
    if n and max(ix) >= nv:
        raise ValueError("a triangle names vertex %d of %d" % (max(ix), nv))
    seen, pos, tri, uvs, nor = {}, [], [], [], []
    for k in range(n):
        key = (ix[k], uv[2 * k:2 * k + 2] if has_uv else None, no[3 * k:3 * k + 3] if has_normal else None)
        at = seen.get(key)
        if at is None:
            at = seen[key] = len(pos)
            pos.append(p[3 * ix[k]:3 * ix[k] + 3])
            uvs.append(key[1])
            nor.append(key[2])
        tri.append(at)
    return pos, tri, (uvs if has_uv else None), (nor if has_normal else None)


# ---------------------------------------------------------------- pictures
def over_color(rgba, color):
    """A colour map laid over the part's colour by its alpha, opaque: what AlphaMode Overlay and TextureID show."""
    a = rgba[3::4]
    if not a or min(a) == 255:
        return rgba
    out = bytearray(rgba)
    for ch in range(3):
        back = color[ch] * 255.0
        out[ch::4] = bytes(int((s * t + back * (255 - t)) / 255.0 + 0.5) for s, t in zip(rgba[ch::4], a))
    out[3::4] = b"\xff" * len(a)
    return bytes(out)


def resized(img, w, h):
    """(w, h, rgba) by nearest pixel: only for a roughness and a metalness map of two sizes."""
    if (img[0], img[1]) == (w, h):
        return img
    cols = [x * img[0] // w for x in range(w)]
    out = bytearray()
    for y in range(h):
        row = (y * img[1] // h) * img[0]
        for x in cols:
            out += img[2][(row + x) * 4:(row + x) * 4 + 4]
    return w, h, bytes(out)


def packed_rough_metal(rough, metal):
    """One glTF picture from Roblox's two greyscale maps: green roughness, blue metalness, 255 where a map is missing."""
    w, h = max(i[0] for i in (rough, metal) if i), max(i[1] for i in (rough, metal) if i)
    out = bytearray(b"\xff" * (w * h * 4))
    if rough:
        out[1::4] = resized(rough, w, h)[2][0::4]
    if metal:
        out[2::4] = resized(metal, w, h)[2][0::4]
    return w, h, bytes(out)


# ---------------------------------------------------------------- the .glb
class Glb:
    """The few parts of glTF 2.0 this send writes: meshes, materials, pictures, nodes; one buffer."""

    def __init__(self):
        self.bin = bytearray()
        self.doc = {"asset": {"version": "2.0", "generator": "MifBridge"}, "scene": 0, "scenes": [{"nodes": []}], "nodes": []}

    def add(self, key, row):
        self.doc.setdefault(key, []).append(row)
        return len(self.doc[key]) - 1

    def view(self, data, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        row = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            row["target"] = target
        self.bin += data
        return self.add("bufferViews", row)

    def floats(self, rows, kind):
        flat = [x for r in rows for x in r]
        n = {"VEC2": 2, "VEC3": 3}[kind]
        row = {"bufferView": self.view(struct.pack("<%df" % len(flat), *flat), 34962), "componentType": 5126, "count": len(rows), "type": kind}
        if kind == "VEC3":
            packed = struct.unpack("<%df" % len(flat), struct.pack("<%df" % len(flat), *flat))
            row["min"], row["max"] = [min(packed[i::n]) for i in range(n)], [max(packed[i::n]) for i in range(n)]
        return self.add("accessors", row)

    def geometry(self, mesh, unit):
        """The accessors of one mesh, its points turned half round about Y and in Blender units."""
        pos, tri, uv, nor = mesh
        out = {"POSITION": self.floats([(-p[0] * unit, p[1] * unit, -p[2] * unit) for p in pos], "VEC3")}
        if nor:
            unit_n = []
            for n in nor:
                ln = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) or 1.0
                unit_n.append((-n[0] / ln, n[1] / ln, -n[2] / ln))
            out["NORMAL"] = self.floats(unit_n, "VEC3")
        if uv:
            out["TEXCOORD_0"] = self.floats(uv, "VEC2")
        ind = self.add("accessors", {"bufferView": self.view(struct.pack("<%dI" % len(tri), *tri), 34963), "componentType": 5125,
                                     "count": len(tri), "type": "SCALAR"})
        return {"attributes": out, "indices": ind}

    def picture(self, name, w, h, rgba):
        img = self.add("images", {"name": name, "mimeType": "image/png", "bufferView": self.view(P.encode_rgba(w, h, rgba))})
        return {"index": self.add("textures", {"source": img})}

    def write(self, path):
        while len(self.bin) % 4:
            self.bin.append(0)
        self.doc["buffers"] = [{"byteLength": len(self.bin)}]
        js = json.dumps(self.doc, separators=(",", ":")).encode("utf-8")
        js += b" " * (-len(js) % 4)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(self.bin)) + struct.pack("<I4s", len(js), b"JSON") + js
                     + struct.pack("<I4s", len(self.bin), b"BIN\0") + bytes(self.bin))


# ---------------------------------------------------------------- the send
class _Send:
    def __init__(self, unit, textures):
        self.unit, self.textures = unit, textures
        self.glb, self.not_carried, self.warnings = Glb(), {}, []
        self.shapes, self.images, self.materials, self.meshes = {}, {}, {}, {}

    def skip(self, why, name):
        row = self.not_carried.setdefault(why, {"count": 0, "names": []})
        row["count"] += 1
        if len(row["names"]) < 10:
            row["names"].append(name)

    def asset(self, kind, reach, prop):
        T = _T()
        r = T._rbx("asset_read", kind=kind, target=list(reach), prop=prop, timeout=180)
        if not r.get("ok"):
            return None, None, r.get("error") or "no answer"
        blob, status = T._fetch_blob(r.get("blobId"), timeout=120.0)
        if blob is None:
            return None, None, "the daemon has no blob %s (HTTP %s)" % (r.get("blobId"), status)
        return r, blob, None

    def mesh(self, row):
        """The accessors of a MeshPart's mesh and its span, read once per mesh id; or (None, why)."""
        val = row["values"].get("MeshId")
        key = val if isinstance(val, str) and val else "part:" + row["path"]
        if key not in self.shapes:
            r, blob, why = self.asset("mesh", row["reach"], "MeshContent")
            if why:
                self.shapes[key] = (None, why)
            else:
                nf = r["triangles"]
                got = unpack_mesh(blob, r["vertices"], nf, r.get("cornersWithoutUv", 0) < nf * 3, not r.get("cornersWithoutNormal"))
                if not got[0]:
                    self.shapes[key] = (None, "the mesh has no triangles")
                else:
                    span = [max(p[i] for p in got[0]) - min(p[i] for p in got[0]) for i in range(3)]
                    self.shapes[key] = ({"prim": self.glb.geometry(got, self.unit), "span": span, "triangles": nf}, None)
                    if r.get("bones"):
                        self.skip("a skeleton (the mesh comes in its rest pose, without bones or weights)", row["path"])
                    if r.get("colors", 0) > 1:
                        self.skip("vertex colours", row["path"])
        return key, self.shapes[key]

    def shape(self, row):
        """A plain part's mesh: drawn at its own size, so a sphere stays round and its scale stays 1."""
        kind = {"Ball": "Ball", "Cylinder": "Cylinder", "Wedge": "Wedge", "Block": "Block"}.get(str(_enum(row["values"].get("Shape")) or "Block"))
        kind = "Wedge" if row["className"] == "WedgePart" else kind
        if kind is None or row["className"] not in ("Part", "WedgePart", "SpawnLocation", "Seat", "VehicleSeat"):
            return None, None
        size = _xyz(row["values"].get("Size"))
        key = "shape:%s:%s" % (kind, ",".join("%.6g" % s for s in size))
        if key not in self.shapes:
            got = shape_mesh(kind, size)
            self.shapes[key] = ({"prim": self.glb.geometry(got, self.unit), "span": size, "triangles": len(got[1]) // 3}, None)
        return key, self.shapes[key]

    def image(self, row, prop, val):
        """(w, h, rgba) of a content property, read once per id; None when empty or not readable (then named)."""
        if not val:
            return None
        key = val if isinstance(val, str) else "%s:%s" % (row["path"], prop)
        if key not in self.images:
            r, blob, why = self.asset("image", row["reach"], prop)
            if not why and len(blob) != int(r["width"]) * int(r["height"]) * 4:
                why = "%d bytes for %s x %s pixels" % (len(blob), r["width"], r["height"])
            if why:
                self.warnings.append("%s of %s was not read: %s" % (prop, row["path"], why))
            self.images[key] = None if why else (int(r["width"]), int(r["height"]), blob)
        return self.images[key]

    def material(self, row, sa):
        v = row["values"]
        color, name = _rgb(v.get("Color")), str(_enum(v.get("Material")) or "Plastic")
        see = min(1.0, max(0.0, float(v.get("Transparency") or 0.0)))
        sv = sa["values"] if sa else {}
        tex = v.get("TextureID") if not sa and row["className"] == "MeshPart" else None
        maps = (tuple(str(sv.get(k)) for k in SA_PROPS) if sa else (str(tex or ""),)) if self.textures else ()
        key = (tuple(round(c, 4) for c in color), name, round(see, 4), bool(v.get("DoubleSided")), maps)
        if key in self.materials:
            return self.materials[key]
        pbr = {"baseColorFactor": [linear(c) for c in color] + [1.0 - see], "metallicFactor": 1.0 if name in METAL else 0.0,
               "roughnessFactor": SMOOTH.get(name, 0.8)}
        mat = {"name": "%s_%s" % (row["values"].get("Name") or "Part", name), "pbrMetallicRoughness": pbr}
        if see > 0:
            mat["alphaMode"] = "BLEND"
        if v.get("DoubleSided"):
            mat["doubleSided"] = True
        if name == "Neon":
            mat["emissiveFactor"] = pbr["baseColorFactor"][:3]
        elif name not in SMOOTH and name not in METAL and not sa:
            self.skip("the surface pattern of a built-in material (its colour comes)", "%s (%s)" % (row["path"], name))
        if self.textures and (sa or tex):
            src = sa or row
            col = self.image(src, "ColorMap" if sa else "TextureID", sv.get("ColorMap") if sa else tex)
            if col:
                mode = str(_enum(sv.get("AlphaMode")) or "Overlay")
                rgba = col[2]
                if mode == "Overlay":
                    rgba = over_color(rgba, color)
                elif mode == "Transparency" and min(rgba[3::4]) < 255:
                    mat["alphaMode"] = "BLEND"
                elif mode not in ("Overlay", "Transparency"):
                    self.skip("AlphaMode %s" % mode, src["path"])
                tint = _rgb(sv.get("Color")) if sv.get("Color") else [1.0] * 3
                pbr["baseColorFactor"] = [linear(c) for c in tint] + [1.0 - see]
                pbr["baseColorTexture"] = self.glb.picture(mat["name"] + "_Color", col[0], col[1], rgba)
            if sa:
                rough, metal = (self.image(sa, k, sv.get(k)) for k in ("RoughnessMap", "MetalnessMap"))
                if rough or metal:
                    pbr["metallicRoughnessTexture"] = self.glb.picture(mat["name"] + "_RoughMetal", *packed_rough_metal(rough, metal))
                    pbr["roughnessFactor"], pbr["metallicFactor"] = 1.0 if rough else 0.8, 1.0 if metal else 0.0
                normal = self.image(sa, "NormalMap", sv.get("NormalMap"))
                if normal:
                    mat["normalTexture"] = self.glb.picture(mat["name"] + "_Normal", *normal)
        self.materials[key] = self.glb.add("materials", mat)
        return self.materials[key]

    def place(self, row, sa):
        """One part as a node: (node name, the size it should have in Blender, triangles), or None when it was skipped."""
        v = row["values"]
        size, cf = _xyz(v.get("Size")), v.get("CFrame")
        if size is None or not isinstance(cf, dict):
            self.skip("a part whose size or place did not read", row["path"])
            return None
        if row["className"] == "MeshPart":
            key, (shape, why) = self.mesh(row)
            if shape is None:
                self.skip("a mesh Studio did not hand over: %s" % why, row["path"])
                return None
            whole = _xyz(v.get("MeshSize")) or shape["span"]
            scale = [s / m if m > 1e-9 else 1.0 for s, m in zip(size, whole)]
        else:
            key, got = self.shape(row)
            if key is None:
                self.skip("%s (no mesh a plugin can read)" % row["className"], row["path"])
                return None
            shape, scale = got[0], [1.0] * 3
        mat = self.material(row, sa)
        if (key, mat) not in self.meshes:
            self.meshes[(key, mat)] = self.glb.add("meshes", {"name": str(v.get("Name") or "Part"), "primitives": [dict(shape["prim"], material=mat)]})
        p, name = cf["position"], str(v.get("Name") or "Part")
        node = {"name": name, "mesh": self.meshes[(key, mat)], "rotation": turned_quaternion(cf["rotation"]),
                "translation": [-p[0] * self.unit, p[1] * self.unit, -p[2] * self.unit], "extras": {"robloxPath": row["path"]}}
        if any(abs(s - 1.0) > 1e-6 for s in scale):
            node["scale"] = scale
        self.glb.doc["scenes"][0]["nodes"].append(self.glb.add("nodes", node))
        span = [a * b * self.unit for a, b in zip(shape["span"], scale)]
        return {"path": row["path"], "name": name, "size": [span[0], span[2], span[1]],        # Blender's x, y, z
                "location": [-p[0] * self.unit, p[2] * self.unit, p[1] * self.unit], "triangles": shape["triangles"]}


def _xyz(v):
    if isinstance(v, dict) and all(isinstance(v.get(k), (int, float)) for k in "xyz"):
        return [float(v[k]) for k in "xyz"]
    return None


def _rgb(v):
    if isinstance(v, dict) and all(isinstance(v.get(k), (int, float)) for k in "rgb"):
        return [min(1.0, max(0.0, float(v[k]))) for k in "rgb"]
    return [0.639, 0.635, 0.647]        # Medium stone grey, a new part's colour


def _enum(v):
    """An enum item's name: values.decode answers it bare, a text read answers 'Enum.Material.Wood'."""
    return v.rsplit(".", 1)[-1] if isinstance(v, str) else None


def _file_name(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "Roblox"


@_tool
def rbx_send_to_blender(target: Any, collection: str = None, textures: bool = True, meters_per_stud: float = 1.0,
                        limit: int = 500, file: str = None) -> dict:
    "Roblox Studio to Blender in one call, nothing uploaded and no export menu: the MeshParts and plain parts at and under target, each at its place, size and rotation, with their pictures as materials. target is a part, Model or Folder path. collection names the Blender collection (default the target's name). textures false leaves the pictures out (SurfaceAppearance's maps, or a MeshPart's TextureID). meters_per_stud is the size of a stud in Blender (default 1, as mif_preview_in_roblox has it; 0.28 is Roblox's own figure). limit is the most parts taken (default 500, at most 2000; a larger model is refused whole). file keeps the .glb that was sent, a path that does not exist yet. Roblox (x, y, z) is Blender (-x, z, y), so Studio's front is Blender's front. Parts of one MeshId share one mesh; each object carries robloxPath. A Block, Wedge, Ball or Cylinder is drawn at its size. Colour, transparency, Neon, metal and AlphaMode come across. notCarried names what does not, with paths: unions, skeletons, vertex colours, a built-in material's pattern, and a mesh this account may not open. verified is true when every object's place and size read back from Blender match Studio's. Needs plugin 0.17.25 and a running Blender with MifBlender. Studio is only read."
    from mif_roblox import domain_looks as L
    T = _T()
    parts, err = T._target(target)
    if err:
        return err
    if not isinstance(textures, bool):
        return _no("textures is true or false")
    if isinstance(meters_per_stud, bool) or not isinstance(meters_per_stud, (int, float)) or not 0.001 <= meters_per_stud <= 1000:
        return _no("meters_per_stud is a number from 0.001 to 1000 (1, or 0.28 for Roblox's own figure of a stud)")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= PART_LIMIT:
        return _no("limit is 1 to %d parts" % PART_LIMIT)
    if collection is not None and (not isinstance(collection, str) or not collection.strip()):
        return _no("collection is a name")
    if file is not None and (not isinstance(file, str) or not file.lower().endswith(".glb") or not os.path.isdir(os.path.dirname(os.path.abspath(file)))):
        return _no("file is a .glb path in a folder that exists")
    if file is not None and os.path.exists(file):
        return _no("%s exists; name another file" % file, refusedRule="exists")
    if T.BLENDER is None:
        return _no("Blender is reached through the MCP server, and this module was loaded without it")
    up = T.BLENDER("ping")
    if not isinstance(up, dict) or up.get("ok") is False:
        return _no("Blender does not answer: %s. NOTHING was read from Studio." % ((up or {}).get("error") if isinstance(up, dict) else up))
    root = T._rbx("resolve", target=parts)
    if not root.get("ok"):
        return dict(root, ok=False)
    path = V.join_path(parts)
    rows, truncated, err = L.collect(path, ["BasePart"])
    if err:
        return err
    if T._catalog()[0].is_a(root.get("className") or "", "BasePart"):
        rows.insert(0, {"path": path, "reach": parts, "className": root["className"]})
    if not rows:
        return _no("no part under %s" % path)
    if truncated or len(rows) > limit:
        return _no("%s holds %s parts, over limit %d: name a smaller model, or raise limit (at most %d)"
                   % (path, ("over " if truncated else "") + str(len(rows)), limit, PART_LIMIT), refusedRule="over-limit", parts=len(rows))
    unread, err = L.read(rows, lambda _c: list(PART_PROPS))
    if err:
        return err
    looks, _t, err = L.collect(path, ["SurfaceAppearance"])
    if err:
        return err
    if looks:
        more, err = L.read(looks, lambda _c: list(SA_PROPS))
        if err:
            return err
        unread += more
    by_parent = {tuple(str(x) for x in s["reach"][:-1]): s for s in looks}
    s = _Send(float(meters_per_stud), textures)
    bad = {u["path"] for u in unread}
    placed = []
    for row in rows:
        if row["path"] in bad:
            s.skip("a part that did not read", row["path"])
            continue
        got = s.place(row, by_parent.get(tuple(str(x) for x in row["reach"])))
        if got:
            placed.append(got)
    out = {"target": path, "parts": len(rows), "notCarried": s.not_carried, "warnings": s.warnings[:20],
           "metersPerStud": float(meters_per_stud), "axes": "Roblox (x, y, z) is Blender (-x, z, y); Studio's front is Blender's front"}
    if not placed:
        return dict(out, ok=False, ran=True, error="none of the %d parts could be read, so nothing was sent to Blender" % len(rows))
    keep = file is not None
    glb = os.path.abspath(file) if keep else os.path.join(tempfile.mkdtemp(prefix="mif_rbx_"), _file_name(parts[-1]) + ".glb")
    s.glb.write(glb)
    try:
        return _into_blender(T.BLENDER, s, out, placed, glb, collection or parts[-1], keep)
    finally:
        if not keep:
            os.remove(glb)
            os.rmdir(os.path.dirname(glb))


def _into_blender(blender, s, out, placed, glb, collection, keep):
    out["ran"] = True
    made = blender("create_collection", name=collection)
    fresh = made.get("ok") is not False
    collection = (made.get("collection") or collection) if fresh else collection
    got = blender("import_mesh", file=glb, clearScene=False)
    if got.get("ok") is False:
        return dict(out, ok=False, step="import_mesh", error=got.get("error"))
    names = [o["name"] if isinstance(o, dict) else o for o in got.get("imported") or []]
    out.update(collection=collection, objects=len(names), meshes=len(s.glb.doc.get("meshes", [])), materials=len(s.materials),
               images=sum(1 for i in s.images.values() if i), triangles=sum(p["triangles"] for p in placed), sample=names[:20])
    if not fresh:
        out["collectionNote"] = "the collection was there before (%s), so the parts joined it" % (made.get("error") or "")[:120]
    if keep:
        out["file"] = glb
    problems = []
    if names:
        link = blender("link_objects", objects=names, collection=collection, move=True)
        if link.get("ok") is False:
            problems.append("the objects were not moved into %s: %s" % (collection, link.get("error")))
    if len(names) != len(placed):
        problems.append("Blender holds %d objects and %d parts were sent" % (len(names), len(placed)))
    wrong, checked = _differ(blender, names, placed)
    if wrong:
        problems.append("%d object(s) differ from Studio: %s" % (len(wrong), "; ".join(wrong[:5])))
    out.update(checked=checked, ok=not problems, verified=not problems and checked["sizes"] == len(names))
    if problems:
        out["error"] = "; ".join(problems)
    return out


def _differ(blender, names, placed):
    """([what differs], {places, sizes}): each object found by the path it carries (the importer renames on a clash), its
    place for every one and its size for the first CHECK_LIMIT."""
    checked, wrong = {"places": 0, "sizes": 0}, []
    if not names:
        return wrong, checked
    fd, f = tempfile.mkstemp(prefix="mif_rbx_", suffix=".json")
    os.close(fd)
    try:
        r = blender("layout_json", file=f, action="EXPORT", objects=names, overwrite=True, listLimit=1)
        if r.get("ok") is False:
            return ["the places were not read back: %s" % r.get("error")], checked
        with open(f, encoding="utf-8") as fh:
            rows = json.load(fh)["objects"]
    finally:
        os.remove(f)
    want = {p["path"]: p for p in placed}
    for row in rows:
        part = want.pop((row.get("customProperties") or {}).get("robloxPath"), None)
        if part is None:
            wrong.append("%s carries no path of a part that was sent" % row["name"])
            continue
        checked["places"] += 1
        far = max(abs(a - b) for a, b in zip(row["location"], part["location"]))
        if far > 1e-3 + 1e-5 * max(abs(x) for x in part["location"]):
            wrong.append("%s stands %.4g off its place" % (row["name"], far))
        if checked["sizes"] >= CHECK_LIMIT:
            continue
        info = (blender("object_info", object=row["name"]).get("object") or {}).get("dimensionsBU")
        checked["sizes"] += 1
        if not info or any(abs(a - b) > 1e-3 + 1e-4 * b for a, b in zip(info, part["size"])):
            wrong.append("%s measures %s, Studio's part %s" % (row["name"], info, [round(x, 4) for x in part["size"]]))
    wrong += ["%s did not arrive" % p for p in want]
    return wrong, checked
