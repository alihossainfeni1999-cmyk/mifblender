# Copyright 2026 Mifsopo. All Rights Reserved.
"""Read and map a Figma frame once, then build the selected engine's editable UI."""
import math
import os
import re

from mif_web import tools as figma

_BOX = {"HORIZONTAL": "HBoxContainer", "VERTICAL": "VBoxContainer"}
_SIDES = ("Left", "Top", "Right", "Bottom")
_COLOR = re.compile(r"#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?")
_LIMIT = 2000
_FRAMES = ("FRAME", "COMPONENT", "INSTANCE")
_CORNERS = ("topLeft", "topRight", "bottomRight", "bottomLeft")
_ALIGN = ("MIN", "CENTER", "MAX")


def _number(v):
    return type(v) in (float, int) and math.isfinite(v)


def _clean(name, fallback):
    return re.sub(r"[^A-Za-z0-9_]+", "_", name or "").strip("_") or fallback


def _unique(name, used):
    candidate, i = name, 2
    while candidate in used:
        candidate = "%s_%d" % (name, i)
        i += 1
    used.add(candidate)
    return candidate


def _tokens(collections, integer=True):
    items, skipped, used = {}, [], set()
    for collection in collections:
        modes = collection.get("modes") or []
        for var in collection.get("variables") or []:
            name = var["name"]
            for mode in modes:
                value = (var.get("values") or {}).get(mode)
                if var["type"] == "COLOR" and isinstance(value, str) and _COLOR.fullmatch(value):
                    section = "colors"
                elif var["type"] == "FLOAT" and _number(value):
                    section, value = "constants", round(value) if integer else value
                else:
                    skipped.append({"name": name, "mode": mode, "type": var["type"],
                                    "reason": "need a direct color or number in this mode"})
                    continue
                key = name if len(modes) == 1 else name + "_" + mode
                key = _unique(_clean(key, "token"), used)
                items.setdefault(section, {"FigmaTokens": {}})["FigmaTokens"][key] = value
    return items, skipped


def _image(n, paint, images, target, project):
    # Figma supplies a hash. Only the caller can name the corresponding local file and published image.
    entry = images.get(n["id"]) or images.get(paint.get("imageHash"))
    if isinstance(entry, str):
        entry = {"file": entry}
    path = entry.get("file") if isinstance(entry, dict) else None
    if not isinstance(path, str) or not path:
        return "image needs a file in images under its node id or image hash"
    path = os.path.realpath(path)
    try:
        if not os.path.isfile(path) or not os.path.getsize(path):
            return "image file is missing or empty"
    except OSError:
        return "image file could not be read"
    if paint.get("opacity", 1) != 1 or paint.get("scaleMode", "FILL") not in ("FILL", "FIT"):
        return "image opacity, cropping or tiling is not mapped"
    if target == "roblox":
        asset = entry.get("assetId")
        if type(asset) is not int or asset <= 0:
            return "image needs its published Roblox image assetId alongside file"
        n["image"] = "rbxassetid://%d" % asset
    else:
        if project:
            assets = os.path.realpath(os.path.join(project, "Assets"))
            try:
                if os.path.commonpath([assets, path]) != assets:
                    return "put the image file under the Unity project's Assets folder"
            except ValueError:
                return "put the image file under the Unity project's Assets folder"
        n["image"] = path
    n["fit"] = paint.get("scaleMode") == "FIT"
    return None


def _unsupported(n, positioned, target, images, project):
    kind = n["type"]
    frame = kind in _FRAMES
    if not frame and kind not in ("TEXT", "RECTANGLE"):
        return "%s has no mapping to %s" % (kind, target)
    if n.get("visible") is False:
        return "hidden node"
    if n.get("blendMode", "NORMAL") not in ("NORMAL", "PASS_THROUGH"):
        return "blend mode %s is not mapped" % n["blendMode"]
    for effect in n.get("effects") or []:
        if not isinstance(effect, dict) or effect.get("visible") is not False:
            return "effect %s is not mapped" % (effect.get("type", "unknown") if isinstance(effect, dict) else effect)
    if n.get("rotation", 0) != 0:
        return "rotation is not mapped"
    if n.get("opacity", 1) != 1:
        return "node opacity is not mapped"
    if not all(_number(n.get(k)) and n[k] > 0 for k in ("width", "height")):
        return "missing or empty size"
    if positioned and not all(_number(n.get(k)) for k in ("x", "y")):
        return "missing position"
    if n["depth"] and not positioned and n.get("layoutPositioning") == "ABSOLUTE":
        return "absolute child of an auto layout is not mapped"
    fills = n.get("fills")
    if not isinstance(fills, list):
        return "missing or mixed fills"
    if len(fills) > 1:
        return "multiple fills are not mapped"
    if fills:
        paint = fills[0]
        if paint.get("blendMode", "NORMAL") != "NORMAL":
            return "fill blend mode %s is not mapped" % paint["blendMode"]
        if paint.get("type") == "IMAGE" and target != "godot" and kind == "RECTANGLE":
            reason = _image(n, paint, images, target, project)
            if reason:
                return reason
        elif paint.get("type") != "SOLID":
            return "%s fill is not mapped" % paint.get("type", "unknown")
        elif not _COLOR.fullmatch(str(paint.get("color", ""))):
            return "need a visible solid color"
    elif not frame and (kind == "TEXT" or target == "godot" or not n.get("strokes")):
        return "no solid fill"
    strokes = n.get("strokes") or []
    if strokes:
        if target == "godot" or kind == "TEXT":
            return "strokes are not mapped on this element"
        if not isinstance(strokes, list) or len(strokes) != 1:
            return "multiple or mixed strokes are not mapped"
        stroke = strokes[0]
        if (stroke.get("type") != "SOLID" or not _COLOR.fullmatch(str(stroke.get("color", "")))
                or n.get("dashPattern")):
            return "need one visible solid stroke without dashes"
        if stroke.get("blendMode", "NORMAL") != "NORMAL":
            return "stroke blend mode %s is not mapped" % stroke["blendMode"]
        widths = [n.get("stroke" + s + "Weight", n.get("strokeWeight")) for s in _SIDES]
        if not all(_number(w) and w >= 0 for w in widths):
            return "missing or mixed stroke widths"
        if target == "roblox" and len(set(widths)) != 1:
            return "UIStroke needs the same width on every side"
        if target == "unity" and n.get("strokeAlign", "INSIDE") != "INSIDE":
            return "UI Toolkit borders need inside strokes"
        n["border"] = {"color": stroke["color"], "widths": widths, "align": n.get("strokeAlign", "INSIDE")}
    if kind == "TEXT":
        if not isinstance(n.get("characters"), str) or not _number(n.get("fontSize")) or n["fontSize"] < 1:
            return "missing text or missing or mixed font size"
        if target != "godot":
            font = n.get("fontName", {})
            if not isinstance(font, dict):
                return "mixed text fonts are not mapped"
            style = str(font.get("style", "Regular")).lower().replace(" ", "")
            if style not in ("regular", "normal", "bold", "italic", "bolditalic"):
                return "font style %s is not mapped" % style
            n["fontStyle"] = "normal" if style == "regular" else style
            if (n.get("textAlignHorizontal", "LEFT") not in ("LEFT", "CENTER", "RIGHT")
                    or n.get("textAlignVertical", "TOP") not in ("TOP", "CENTER", "BOTTOM")):
                return "unsupported text alignment"
    else:
        radii = [n.get(k + "Radius", n.get("cornerRadius", 0)) for k in _CORNERS]
        if not all(_number(r) and r >= 0 for r in radii):
            return "missing or mixed corner radii"
        if target == "godot" and not _number(n.get("cornerRadius", 0)):
            return "mixed corner radii are not mapped"
        n["radii"] = radii
    if frame:
        mode = n.get("layoutMode")
        if mode not in _BOX and mode != "NONE":
            return "missing or unsupported layout mode"
        if mode in _BOX:
            if not all(_number(n.get(k)) for k in ["itemSpacing"] + ["padding" + s for s in _SIDES]):
                return "missing auto layout spacing or padding"
            if n.get("layoutWrap", "NO_WRAP") != "NO_WRAP":
                return "wrapped auto layout is not mapped"
            main, cross = n.get("primaryAxisAlignItems", "MIN"), n.get("counterAxisAlignItems", "MIN")
            if main not in _ALIGN + ("SPACE_BETWEEN",) or cross not in _ALIGN:
                return "unsupported auto layout alignment"
            if target == "godot" and (main != "MIN" or cross != "MIN"):
                return "this Godot layout needs start alignment on both axes"
    return None


def _read(node):
    tree = figma.figma_node_tree(root=node, depth=_LIMIT, limit=_LIMIT)
    if not tree.get("ok"):
        return dict(tree, step="figma_node_tree")
    rows = tree.get("nodes") or []
    if not rows or rows[0].get("type") != "FRAME":
        return {"ok": False, "error": "Give the id or unique name of a Figma frame."}
    if tree.get("truncated") or tree.get("total", len(rows)) != len(rows):
        return {"ok": False, "error": "The frame tree was cut short. Choose a smaller frame."}
    nodes, stack = [], []
    for row in rows:
        depth = row.get("depth")
        if type(depth) is not int or depth < 0 or depth > len(stack) or (nodes and depth == 0):
            return {"ok": False, "error": "Incomplete Figma hierarchy. Read the frame again."}
        stack = stack[:depth]
        if stack:
            stack[-1]["seen"] += 1
        n = dict(row, seen=0)
        if row["type"] in _FRAMES + ("RECTANGLE", "TEXT"):
            reply = figma.figma_node_get(row["id"])
            if not reply.get("ok"):
                return dict(reply, step="figma_node_get", figmaNode=row["id"])
            detail = reply.get("node") or {}
            if detail.get("id") != row["id"] or detail.get("type") != row["type"]:
                return {"ok": False, "error": "The Figma tree changed. Read the frame again."}
            n.update(detail)
        stack.append(n)
        nodes.append(n)
    if any(n["seen"] != n.get("children", n["seen"]) for n in nodes):
        return {"ok": False, "error": "The frame's children changed or were cut short. Read the frame again."}
    variables = figma.figma_variables_get()
    if not variables.get("ok"):
        return dict(variables, step="figma_variables_get")
    if not isinstance(variables.get("collections"), list):
        return {"ok": False, "error": "No variable collections reply. Check figma_variables_get and try again."}
    return {"ok": True, "nodes": nodes, "collections": variables["collections"]}


def _map(nodes, collections, target, name, images, project):
    tokens, skipped = _tokens(collections, integer=target == "godot")
    out = {"ok": True, "target": target, "mapped": {}, "notMapped": {}, "notMappedMore": {},
           "examples": {"mapped": {}, "notMapped": {}}, "tokensNotMapped": skipped,
           "note": "Uses resolved paints and sizes. Variable bindings and font family files are not imported."}
    if any(n["type"] in _FRAMES and "effects" not in n for n in nodes):
        out["warning"] = ("The Figma plugin did not report effects. Effects and blend modes could not be fully "
                          "checked. Update the Figma plugin and read the frame again.")
    layers, stack, orders = [], [], {}
    for n in nodes:
        # Switched-off paints contribute nothing, even when the layer still has visible children.
        for key in ("fills", "strokes"):
            if isinstance(n.get(key), list):
                n[key] = [p for p in n[key] if p.get("visible") is not False]
        depth = n["depth"]
        stack = stack[:depth]
        parent = stack[-1] if stack else None
        auto = parent is not None and layers[parent]["layout"] in _BOX
        # Moving a skipped parent's children would change their coordinate system.
        if depth and parent is None:
            reason = "parent was not mapped"
        else:
            reason = _unsupported(n, depth > 0 and not auto, target, images, project)
        kind = n["type"]
        group = "notMapped" if reason else "mapped"
        out[group][kind] = out[group].get(kind, 0) + 1
        examples = out["examples"][group].setdefault(kind, [])
        if len(examples) < (40 if reason else 4):
            examples.append({"id": n["id"], "name": n["name"], "reason": reason or "mapped to " + target})
        elif reason:
            out["notMappedMore"][kind] = out[group][kind] - len(examples)
        if reason:
            stack.append(None)
            continue
        mode = n.get("layoutMode", "NONE")
        layer = {"id": n["id"], "kind": "FRAME" if kind in _FRAMES else kind,
                 "name": (name if not depth and name else n["name"]) or kind,
                 "parent": parent, "order": orders.get(parent, 0), "size": [n["width"], n["height"]],
                 "position": None if auto else [n["x"], n["y"]] if depth else [0, 0],
                 "color": n["fills"][0].get("color") if n["fills"] else None,
                 "layout": mode, "radii": n.get("radii"), "border": n.get("border"),
                 "clip": n.get("clipsContent", False)}
        orders[parent] = layer["order"] + 1
        if mode in _BOX:
            layer.update(padding=[n["padding" + s] for s in _SIDES], gap=n["itemSpacing"],
                         main=n.get("primaryAxisAlignItems", "MIN"), cross=n.get("counterAxisAlignItems", "MIN"))
        if kind == "TEXT":
            layer.update(text=n["characters"], fontSize=n["fontSize"], fontStyle=n.get("fontStyle", "normal"),
                         horizontal=n.get("textAlignHorizontal", "LEFT"), vertical=n.get("textAlignVertical", "TOP"))
        if "image" in n:
            layer.update(image=n["image"], fit=n["fit"])
        stack.append(len(layers))
        layers.append(layer)
    if not layers:
        out.update(ok=False, error="The root frame could not be mapped. See examples.notMapped.")
    elif len(nodes) == 1 or len(layers) == 1:
        out.update(ok=False, error="The frame has no mapped children. Choose a frame with supported visible layers.")
    return out, layers, tokens


def _plan(layers, tokens, out, scene, overwrite):
    root = _clean(layers[0]["name"], "Frame")
    path = scene if scene is not None else "res://_mif/%s.tscn" % root
    theme = path.rsplit(".", 1)[0] + "_theme.tres" if tokens else None
    calls, expected, names = [], {}, {}
    out.update(scene=path, theme=theme)

    def call(endpoint, **params):
        calls.append({"endpoint": endpoint, "params": params})

    def add(parent, cls, label, size):
        label = _unique(_clean(label, cls), names.setdefault(parent, set()))
        child = label if parent == "." else parent + "/" + label
        call("node_add", parent=parent, name=label, **{"class": cls})
        expected[child] = {"name": label, "class": cls, "size": size}
        return child

    parents = []
    for n in layers:
        kind, size = n["kind"], n["size"]
        cls = {"FRAME": "Control", "TEXT": "Label", "RECTANGLE": "Panel"}[kind]
        if n["parent"] is None:
            target = "."
            call("scene_new", path=path, rootClass="Control", rootName=root, overwrite=overwrite)
            expected[target] = {"name": root, "class": cls, "size": size}
            if theme:
                call("theme_write", path=theme, **tokens)
                call("node_set", node=target, properties={"theme": theme})
        else:
            target = add(parents[n["parent"]], cls, n["name"], size)
        if n["position"] is None:
            # A box owns its children's positions. Shrink flags keep their Figma cross-axis sizes.
            call("ui_layout_set", node=target, minSize=size, sizeFlagsHorizontal="shrink_begin",
                 sizeFlagsVertical="shrink_begin")
        else:
            x, y = n["position"]
            offsets = {"left": x, "top": y, "right": x + size[0], "bottom": y + size[1]}
            call("ui_layout_set", node=target, offsets=offsets)
            expected[target]["position"] = [x, y]
        if kind == "TEXT":
            expected[target]["text"] = n["text"]
            call("ui_text_set", node=target, text=n["text"], fontSize=round(n["fontSize"]),
                 fontColor=n["color"])
        elif n["color"]:
            panel = target
            if kind == "FRAME":
                panel = add(target, "Panel", "Background", size)
                call("ui_layout_set", node=panel, preset="full_rect")
            style = {"class": "StyleBoxFlat", "bgColor": n["color"], "cornerRadius": round(n["radii"][0])}
            call("ui_override_set", node=panel, styleboxes={"panel": style})
        mode = n["layout"]
        if kind == "FRAME" and mode in _BOX:
            margins = [round(v) for v in n["padding"]]
            pad = add(target, "MarginContainer", "Padding", size)
            call("ui_layout_set", node=pad, preset="full_rect")
            call("ui_container_set", node=pad, margins=margins)
            inner = [size[0] - margins[0] - margins[2], size[1] - margins[1] - margins[3]]
            box = add(pad, _BOX[mode], "Items", inner)
            call("ui_container_set", node=box, separation=round(n["gap"]))
            parents.append(box)
        else:
            parents.append(target)
    call("scene_save")
    return dict(out, plan=calls, expected=expected)


def _same_pair(want, got):
    return (isinstance(got, list) and len(got) == 2
            and all(_number(v) and abs(v - w) <= 0.01 for w, v in zip(want, got)))


def _read_back(gd, scene, expected):
    # File searches need a filter. The saved tree carries identity, the settled UI carries actual sizes and words.
    limit = len(expected) + 1
    tree = gd.gd_scene_tree(path=scene, name="*", limit=limit)
    if not tree.get("ok"):
        return dict(tree, step="gd_scene_tree")
    layout = gd.gd_ui_layout_read(depth=len(expected), limit=limit, includeHidden=True, settle=True)
    if not layout.get("ok"):
        return dict(layout, step="gd_ui_layout_read")
    nodes, rows = tree.get("nodes") or [], layout.get("rows") or []
    saved = {r.get("path"): r for r in nodes}
    controls = {r.get("node"): r for r in rows}
    differences = []
    for path, want in expected.items():
        found, measured = saved.get(path, {}), controls.get(path, {})
        for key, value in want.items():
            actual = (found if key in ("name", "class") else measured).get(key)
            same = _same_pair(value, actual) if key in ("size", "position") else value == actual
            if not same:
                differences.append({"node": path, "field": key, "expected": value, "found": actual})
    extra = sorted(str(p) for p in (set(saved) | set(controls)) - set(expected))
    truncated = bool(tree.get("truncated") or layout.get("truncated"))
    ok = (bool(expected) and len(nodes) == len(rows) == len(expected) and not differences and not extra
          and not truncated and all(r.get("scene") == scene for r in nodes))
    return {"ok": ok, "expected": len(expected), "found": len(nodes), "measured": len(rows),
            "differences": differences, "unexpected": extra, "truncated": truncated}


def send(node, scene, name, overwrite, dry_run, target="godot", folder=None, project=None, studio=None, images=None):
    if not isinstance(node, str) or not node.strip():
        return {"ok": False, "error": "Give a Figma frame id or name."}
    if target not in ("godot", "unity", "roblox"):
        return {"ok": False, "error": "Choose target godot, unity or roblox."}
    if scene is not None and (target != "godot" or not isinstance(scene, str) or not scene.endswith((".tscn", ".scn"))):
        return {"ok": False, "error": "Use scene only for Godot, for example res://_mif/Card.tscn."}
    if name is not None and not isinstance(name, str):
        return {"ok": False, "error": "Give a string for the root name."}
    if type(overwrite) is not bool or type(dry_run) is not bool:
        return {"ok": False, "error": "Give true or false for overwrite and dryRun."}
    if images is not None and (target == "godot" or not isinstance(images, dict)):
        return {"ok": False, "error": "For Unity or Roblox give images as an object keyed by node id or image hash."}
    if project is not None:
        if target != "unity" or not isinstance(project, str) or not project.strip():
            return {"ok": False, "error": "Use project only for Unity and give the project's folder."}
        project = os.path.abspath(project)
        if not os.path.isdir(os.path.join(project, "Assets")):
            return {"ok": False, "error": "Choose a Unity project folder containing Assets."}
    if studio is not None and (target != "roblox" or type(studio) is not int or studio <= 0):
        return {"ok": False, "error": "For Roblox give the connected Studio process id from rbx_status."}
    if folder is not None and (target == "godot" or project or studio or not isinstance(folder, str) or not folder.strip()):
        return {"ok": False, "error": "Use folder for Unity or Roblox file output without project or studio."}
    source = _read(node)
    if not source.get("ok"):
        return source
    out, layers, tokens = _map(source["nodes"], source["collections"], target, name, images or {}, project)
    out["dryRun"] = dry_run
    if not out["ok"]:
        return out
    if target != "godot":
        from mif_web import figma_engines
        return figma_engines.write(out, layers, tokens, folder, project, studio, overwrite)
    out = _plan(layers, tokens, out, scene, overwrite)
    if dry_run:
        return out

    from mif_godot import tools as gd
    from mif_godot.families.core import BATCH_MAX

    calls, expected = out.pop("plan"), out.pop("expected")
    written = out["written"] = []
    for start in range(0, len(calls), BATCH_MAX):
        if start:
            current = gd.gd_scene_tree(depth=0)
            if not current.get("ok") or current.get("scene") != out["scene"]:
                return dict(out, ok=False, step="gd_scene_tree", reply=current,
                            error="The edited scene changed or could not be checked. Inspect written before retrying.")
        batch = calls[start:start + BATCH_MAX]
        result = gd.gd_batch(batch)
        results = result.get("results") or []
        for call, row in zip(batch, results):
            ep, reply = call["endpoint"], row.get("reply") or {}
            if row.get("endpoint") != ep or not reply.get("ok"):
                if reply.get("written") or (ep == "scene_new" and "overwrote" in reply):
                    written.append({"endpoint": ep, "target": reply.get("path"), "verified": False})
                return dict(out, ok=False, step="gd_" + ep, reply=reply,
                            refusedRule=reply.get("refusedRule"), requestId=result.get("requestId"),
                            error=reply.get("error") or "Godot did not confirm this call. Inspect written before retrying.")
            params = call["params"]
            target = reply.get("path") or reply.get("node") or params.get("node")
            written.append({"endpoint": ep, "target": target})
            if ep == "scene_save" and reply.get("path") != out["scene"]:
                return dict(out, ok=False, step="gd_scene_save", reply=reply,
                            error="Godot saved a different scene. Check the edited tab and written.")
        if not result.get("ok") or len(results) != len(batch):
            return dict(out, ok=False, step="gd_batch", reply=result,
                        error=result.get("error") or "Incomplete batch reply. Inspect written and the scene before retrying.")
    back = _read_back(gd, out["scene"], expected)
    out["readBack"] = back
    if not back.get("ok"):
        return dict(out, ok=False, step=back.get("step", "readBack"),
                    error=back.get("error") or "The saved UI differs from the plan. Inspect readBack and the scene.")
    return out
