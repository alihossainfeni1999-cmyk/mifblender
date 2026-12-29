# Copyright 2026 Mifsopo. All Rights Reserved.
"""Write the shared Figma layer plan as UI Toolkit assets or a Roblox GUI."""
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

from mif_web import backend
from mif_web.figma_godot import _SIDES, _clean, _unique

_UI = "UnityEngine.UIElements"
_FLEX = {"MIN": "flex-start", "CENTER": "center", "MAX": "flex-end", "SPACE_BETWEEN": "space-between"}
_CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")


def _px(value):
    return "%spx" % value


def _color_bytes(color):
    return list(bytes.fromhex(color[1:].ljust(8, "f")))


def _uss_value(value):
    if isinstance(value, list):
        r, g, b, a = value
        return "rgba(%d, %d, %d, %g)" % (r, g, b, a / 255)
    return value


def _unity_style(n, parent, directory):
    w, h = n["size"]
    style = {"width": _px(w), "height": _px(h), "flex-shrink": "0"}
    if n["kind"] == "TEXT":
        # Reset the theme's Label spacing before adding the gap between siblings.
        style.update(padding="0", margin="0")
    if parent is not None:
        if n["position"] is not None:
            x, y = n["position"]
            style.update(position="absolute", left=_px(x), top=_px(y))
        elif n["order"] and parent["main"] != "SPACE_BETWEEN":
            # UI Toolkit versions without gap still support margins between successive children.
            side = "left" if parent["layout"] == "HORIZONTAL" else "top"
            style["margin-" + side] = _px(parent["gap"])
    if n["layout"] != "NONE":
        style["flex-direction"] = "row" if n["layout"] == "HORIZONTAL" else "column"
        style["justify-content"] = _FLEX[n["main"]]
        style["align-items"] = _FLEX[n["cross"]]
        for side, value in zip(_SIDES, n["padding"]):
            style["padding-" + side.lower()] = _px(value)
    if n["clip"]:
        style["overflow"] = "hidden"
    if n["kind"] == "TEXT":
        vertical = {"TOP": "upper", "CENTER": "middle", "BOTTOM": "lower"}[n["vertical"]]
        style.update({"color": _color_bytes(n["color"]), "font-size": _px(n["fontSize"]),
                      "-unity-font-style": {"bolditalic": "bold-and-italic"}.get(n["fontStyle"], n["fontStyle"]),
                      "-unity-text-align": vertical + "-" + n["horizontal"].lower(),
                      "white-space": "normal"})
    elif n["color"]:
        style["background-color"] = _color_bytes(n["color"])
    if "image" in n:
        relative = os.path.relpath(n["image"], directory).replace(os.sep, "/")
        style["background-image"] = 'url("%s")' % quote(relative, safe="/._-")
        style["-unity-background-scale-mode"] = "scale-to-fit" if n["fit"] else "scale-and-crop"
    for corner, radius in zip(_CORNERS, n["radii"] or []):
        style["border-" + corner + "-radius"] = _px(radius)
    if n["border"]:
        for side, width in zip(_SIDES, n["border"]["widths"]):
            key = "border-" + side.lower()
            style[key + "-width"] = _px(width)
            style[key + "-color"] = _color_bytes(n["border"]["color"])
    return style


def _unity(layers, tokens, directory, stem):
    root = ET.Element("ui:UXML", {"xmlns:ui": _UI})
    ET.SubElement(root, "Style", src=stem + ".uss")
    elements, expected, used = [], [], set()
    rules = {":root": {}}
    for kind, section in tokens.items():
        for key, value in section["FigmaTokens"].items():
            rules[":root"]["--" + key] = _color_bytes(value) if kind == "colors" else str(value)
    for n in layers:
        parent = n["parent"]
        cls = _clean(n["name"], "Layer")
        cls = _unique("Layer_" + cls if cls[0].isdigit() else cls, used)
        attrs = {"name": n["name"], "class": cls}
        tag = "Label" if n["kind"] == "TEXT" else "VisualElement"
        if tag == "Label":
            attrs.update(text=n["text"], **{"enable-rich-text": "false"})
        element = ET.SubElement(root if parent is None else elements[parent], "ui:" + tag, attrs)
        elements.append(element)
        style = _unity_style(n, None if parent is None else layers[parent], directory)
        rules["." + cls] = style
        expected.append(dict(attrs, tag=tag, parent=parent, style=style))
    css = []
    for selector, style in rules.items():
        css.append(selector + " {")
        css.extend("    %s: %s;" % (key, _uss_value(value)) for key, value in style.items())
        css.append("}")
    ET.indent(root)
    files = {stem + ".uss": "\n".join(css) + "\n",
             stem + ".uxml": ET.tostring(root, encoding="unicode") + "\n"}
    return files, expected, rules[":root"]


def _parse_uss(text):
    # Read the emitted subset strictly. A partial rule or duplicate declaration must fail verification.
    rules, current = {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if current is None:
            match = re.fullmatch(r"(:root|\.[A-Za-z_][A-Za-z0-9_]*)\s*\{", line)
            if not match or match[1] in rules:
                raise ValueError("invalid or duplicate USS selector")
            current = rules[match[1]] = {}
        elif line == "}":
            current = None
        else:
            key, sep, value = line.partition(":")
            if not sep or not value.endswith(";") or key in current or not value[:-1].strip():
                raise ValueError("invalid or duplicate USS declaration")
            value = value[:-1].strip()
            if value.startswith("rgba("):
                match = re.fullmatch(r"rgba\((\d+),\s*(\d+),\s*(\d+),\s*(\d+(?:\.\d+)?)\)", value)
                if not match:
                    raise ValueError("invalid USS color for " + key)
                rgb = [int(match[i]) for i in (1, 2, 3)]
                alpha = float(match[4])
                if max(rgb) > 255 or not 0 <= alpha <= 1:
                    raise ValueError("USS color channel out of range for " + key)
                # Compare the saved channels with the original Figma bytes.
                value = rgb + [round(alpha * 255)]
            current[key] = value
    if current is not None or ":root" not in rules:
        raise ValueError("incomplete USS or missing :root")
    return rules


def _read_unity(files, stem):
    rules = _parse_uss(files[stem + ".uss"])
    tokens = rules.pop(":root")
    root = ET.fromstring(files[stem + ".uxml"])
    if root.tag != "{%s}UXML" % _UI or not len(root) or root[0].tag != "Style" or root[0].get("src") != stem + ".uss":
        raise ValueError("the UXML root or stylesheet link is missing")
    rows = []

    def visit(element, parent):
        tag = element.tag
        if tag not in ("{%s}Label" % _UI, "{%s}VisualElement" % _UI):
            raise ValueError("unexpected UXML element %s" % tag)
        index = len(rows)
        style = rules.pop("." + element.get("class", ""), None)
        rows.append(dict(element.attrib, parent=parent, tag=tag.split("}")[-1], style=style))
        for child in element:
            visit(child, index)

    for element in root[1:]:
        visit(element, None)
    if rules:
        raise ValueError("USS contains rules without matching elements")
    return rows, tokens


def _rgb(color):
    return [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def _transparency(color):
    return 1 - int(color[7:9], 16) / 255 if len(color) == 9 else 0


def _offset(pair):
    return [0, round(pair[0]), 0, round(pair[1])]


def _gui(cls, name, **props):
    node = {"class": cls, "name": name, "children": []}
    # The bridge checks every supplied property map and refuses an empty one.
    if props:
        node["props"] = props
    return node


def _roblox(layers):
    screen = _gui("ScreenGui", layers[0]["name"] + "Gui")
    elements = []
    for n in layers:
        parent = screen if n["parent"] is None else elements[n["parent"]]
        name = _unique(n["name"], {c["name"] for c in parent["children"]})
        cls = "TextLabel" if n["kind"] == "TEXT" else "ImageLabel" if "image" in n else "Frame"
        element = _gui(cls, name, Size=_offset(n["size"]), LayoutOrder=n["order"], BorderSizePixel=0,
                       BackgroundTransparency=1)
        parent["children"].append(element)
        elements.append(element)
        props, children = element["props"], element["children"]
        if n["position"] is not None:
            props["Position"] = _offset(n["position"])
        if n["clip"]:
            props["ClipsDescendants"] = True
        color = n["color"]
        if cls == "TextLabel":
            props.update(Text=n["text"], TextSize=n["fontSize"], TextColor3=_rgb(color),
                         TextTransparency=_transparency(color), TextWrapped=True, RichText=False,
                         TextXAlignment=n["horizontal"].title(), TextYAlignment=n["vertical"].title())
            if n["fontStyle"] != "normal":
                props["FontFace"] = {"family": "rbxasset://fonts/families/GothamSSm.json",
                                     "weight": "Bold" if "bold" in n["fontStyle"] else "Regular",
                                     "style": "Italic" if "italic" in n["fontStyle"] else "Normal"}
        elif cls == "ImageLabel":
            props.update(Image=n["image"], ScaleType="Fit" if n["fit"] else "Crop")
        elif color:
            props.update(BackgroundColor3=_rgb(color), BackgroundTransparency=_transparency(color))
        if n["layout"] != "NONE":
            horizontal = n["layout"] == "HORIZONTAL"
            x, y = (n["main"], n["cross"]) if horizontal else (n["cross"], n["main"])
            spread = n["main"] == "SPACE_BETWEEN"
            layout = _gui("UIListLayout", "Layout", FillDirection=n["layout"].title(),
                          Padding=[0, 0 if spread else round(n["gap"])], SortOrder="LayoutOrder",
                          HorizontalAlignment={"MAX": "Right", "CENTER": "Center"}.get(x, "Left"),
                          VerticalAlignment={"MAX": "Bottom", "CENTER": "Center"}.get(y, "Top"))
            if spread:
                layout["props"]["HorizontalFlex" if horizontal else "VerticalFlex"] = "SpaceBetween"
            children.append(layout)
            children.append(_gui("UIPadding", "Padding", **{
                "Padding" + side: [0, round(value)] for side, value in zip(_SIDES, n["padding"])}))
        radii = n["radii"]
        if radii and any(radii):
            if len(set(radii)) == 1:
                children.append(_gui("UICorner", "Corner", CornerRadius=[0, round(radii[0])]))
            else:
                corners = ("TopLeftRadius", "TopRightRadius", "BottomRightRadius", "BottomLeftRadius")
                children.append(_gui("UICorner", "Corner", **{
                    k: [0, round(v)] for k, v in zip(corners, radii)}))
        border = n["border"]
        if border:
            position = {"INSIDE": "Inner", "OUTSIDE": "Outer", "CENTER": "Center"}[border["align"]]
            children.append(_gui("UIStroke", "Stroke", Color=_rgb(border["color"]),
                                 Transparency=_transparency(border["color"]), Thickness=border["widths"][0],
                                 ApplyStrokeMode="Border", BorderStrokePosition=position))
    return screen


# Studio takes enum names through the bridge. A model file stores the numeric enum values.
_ENUMS = {
    "FillDirection": {"Horizontal": 0, "Vertical": 1},
    "SortOrder": {"LayoutOrder": 2},
    "HorizontalAlignment": {"Center": 0, "Left": 1, "Right": 2},
    "VerticalAlignment": {"Center": 0, "Top": 1, "Bottom": 2},
    "TextXAlignment": {"Left": 0, "Right": 1, "Center": 2},
    "TextYAlignment": {"Top": 0, "Center": 1, "Bottom": 2},
    "ScaleType": {"Fit": 3, "Crop": 4},
    "ApplyStrokeMode": {"Border": 1},
    "BorderStrokePosition": {"Outer": 0, "Center": 1, "Inner": 2},
    "HorizontalFlex": {"SpaceBetween": 3},
    "VerticalFlex": {"SpaceBetween": 3},
}
_VECTORS = {"UDim2": ("XS", "XO", "YS", "YO"), "UDim": ("S", "O"), "Color3": ("R", "G", "B")}


def _property_type(key):
    if key in _ENUMS:
        return "token"
    if key in ("Size", "Position"):
        return "UDim2"
    if key.startswith("Padding") or key.endswith("Radius"):
        return "UDim"
    if key in ("Color", "TextColor3", "BackgroundColor3"):
        return "Color3"
    if key in ("Name", "Text"):
        return "string"
    if key in ("LayoutOrder", "BorderSizePixel"):
        return "int"
    if key in ("ClipsDescendants", "TextWrapped", "RichText"):
        return "bool"
    if key == "Image":
        return "Content"
    if key == "FontFace":
        return "Font"
    return "float"


def _rbxmx(spec):
    root = ET.Element("roblox", version="4")
    count = 0

    def item(parent, node):
        nonlocal count
        element = ET.SubElement(parent, "Item", {"class": node["class"], "referent": "RBX%d" % count})
        count += 1
        props = ET.SubElement(element, "Properties")
        for key, value in dict(Name=node["name"], **node.get("props", {})).items():
            kind = _property_type(key)
            prop = ET.SubElement(props, kind, name=key)
            if kind in _VECTORS:
                for tag, number in zip(_VECTORS[kind], value):
                    ET.SubElement(prop, tag).text = str(number)
            elif kind == "token":
                prop.text = str(_ENUMS[key][value])
            elif kind == "Content":
                ET.SubElement(prop, "url").text = value
            elif kind == "Font":
                ET.SubElement(ET.SubElement(prop, "Family"), "url").text = value["family"]
                ET.SubElement(prop, "Weight").text = "700" if value["weight"] == "Bold" else "400"
                ET.SubElement(prop, "Style").text = value["style"]
            else:
                prop.text = str(value).lower() if kind == "bool" else str(value)
        for child in node["children"]:
            item(element, child)

    item(root, spec)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode").replace("\r", "&#13;") + "\n"


def _read_rbxmx(text):
    root = ET.fromstring(text)
    if root.tag != "roblox" or root.get("version") != "4" or len(root) != 1:
        raise ValueError("expected one Roblox model root")

    def item(element):
        props = {}
        if element.tag != "Item" or len(element.findall("Properties")) != 1:
            raise ValueError("missing Item or Properties")
        for p in element.find("Properties"):
            key = p.attrib["name"]
            if key in props or p.tag != _property_type(key):
                raise ValueError("duplicate or wrong property type for " + key)
            if p.tag in _VECTORS:
                if [v.tag for v in p] != list(_VECTORS[p.tag]):
                    raise ValueError("incomplete vector for " + key)
                value = [float(v.text) for v in p]
            elif p.tag == "token":
                value = {v: k for k, v in _ENUMS[key].items()}[int(p.text)]
            elif p.tag == "Content":
                value = p.findtext("url")
            elif p.tag == "Font":
                value = {"family": p.findtext("Family/url"), "style": p.findtext("Style"),
                         "weight": {"400": "Regular", "700": "Bold"}[p.findtext("Weight")]}
            elif p.tag == "bool":
                value = {"true": True, "false": False}[p.text]
            elif p.tag == "string":
                value = p.text or ""
            else:
                value = int(p.text) if p.tag == "int" else float(p.text)
            props[key] = value
        return {"class": element.attrib["class"], "name": props.pop("Name"), "props": props,
                "children": [item(c) for c in element if c.tag != "Properties"]}

    return item(root[0])


def _flatten(spec):
    rows = []

    def visit(node, parent):
        index = len(rows)
        rows.append({"name": node["name"], "class": node["class"], "parent": parent, "props": node.get("props", {})})
        for child in node["children"]:
            visit(child, index)

    visit(spec, None)
    return rows


def _check(expected, found, tokens=None, read_tokens=None):
    differences = []
    if len(expected) != len(found):
        differences.append({"field": "count", "expected": len(expected), "found": len(found)})
    for i, (want, got) in enumerate(zip(expected, found)):
        for key in sorted(set(want) | set(got)):
            if want.get(key) != got.get(key):
                differences.append({"node": i, "field": key, "expected": want.get(key), "found": got.get(key)})
    if tokens != read_tokens:
        differences.append({"field": "tokens", "expected": tokens, "found": read_tokens})
    return {"ok": bool(found) and not differences, "expected": len(expected), "found": len(found),
            "differences": differences}


def _studio(out, spec, studio, overwrite):
    from mif_roblox import tools as rbx
    from mif_roblox import values

    if rbx._own_studio_pid() != studio:
        return dict(out, ok=False, step="rbx_status",
                    error="The connected Studio does not match studio. Check plugin.studioPid in rbx_status.")
    # This route checks the catalog and batches the existing create calls into one undo recording.
    built = rbx.rbx_ui_build(spec=spec, parent="StarterGui", replace=overwrite)
    if not built.get("ok") or not built.get("verified"):
        return dict(out, ok=False, step="rbx_ui_build", reply=built,
                    error=built.get("error") or "Studio did not verify the GUI. Inspect the tree before retrying.")
    out["paths"] = built.get("paths") or []
    out["written"] = out["paths"]
    expected = _flatten(spec)
    path = ["StarterGui", spec["name"]]
    tree = rbx.rbx_tree(root=path, depth=20, limit=len(expected) + 1)
    if not tree.get("ok") or not tree.get("root") or tree.get("truncated"):
        return dict(out, ok=False, step="rbx_tree", reply=tree,
                    error="Studio returned an incomplete GUI. Inspect the created paths before retrying.")
    found = []

    def visit(node, planned, parts, parent):
        index = len(found)
        props = planned.get("props", {})
        actual = {}
        if props:
            read = rbx.rbx_get_props(target=parts, props=list(props))
            if not read.get("ok") or not read.get("values"):
                raise ValueError(read.get("error") or "Studio returned no properties for " + values.path_text(parts))
            actual = dict(read["values"])
            for key, value in actual.items():
                if _property_type(key) == "Color3" and isinstance(value, dict):
                    actual[key] = [value[c] for c in "rgb"]
                # Studio stores color and transparency channels as floats.
                if key in props and values._same_any(props[key], actual[key], 0.00001):
                    actual[key] = props[key]
        found.append({"class": node["className"], "name": node["name"], "parent": parent, "props": actual})
        children = node.get("children") or []
        by_name = {c["name"]: c for c in children}
        if (node.get("truncated") or node.get("childCount") != len(children)
                or len(by_name) != len(children) or len(children) != len(planned["children"])):
            raise ValueError("incomplete or unexpected children under " + values.path_text(parts))
        for child in planned["children"]:
            if child["name"] not in by_name:
                raise ValueError("missing child " + child["name"])
            visit(by_name[child["name"]], child, parts + [child["name"]], index)

    try:
        visit(tree["root"], spec, path, None)
        back = _check(expected, found)
        if tree.get("nodes") != len(found) or len(out["paths"]) != len(expected) or rbx._own_studio_pid() != studio:
            raise ValueError("the Studio connection or returned element count changed")
    except (KeyError, TypeError, ValueError) as exc:
        back = {"ok": False, "expected": len(expected), "found": len(found), "differences": [{"error": str(exc)}]}
    out["readBack"] = back
    if not back["ok"]:
        return dict(out, ok=False, step="readBack", error="The Studio GUI differs from the plan. Inspect readBack.")
    return out


def write(out, layers, tokens, folder, project, studio, overwrite):
    target = out["target"]
    stem = _clean(layers[0]["name"], "Frame")
    directory = Path(project, "Assets", "_Mif") if project else Path(folder or backend.default_out("figma", target))
    directory = directory.absolute()
    out["written"] = []
    try:
        if target == "unity":
            files, expected, properties = _unity(layers, tokens, directory, stem)
        else:
            spec = _roblox(layers)
            expected = _flatten(spec)
            for section in tokens.values():
                for key in section["FigmaTokens"]:
                    out["tokensNotMapped"].append({"name": key, "reason": "Roblox GUI uses resolved property values"})
            out["note"] += " Roblox offsets are rounded to whole pixels."
            if studio:
                out.update(studio=studio, root=["StarterGui", spec["name"]])
                if out["dryRun"]:
                    return dict(out, plan=spec, expected=len(expected))
                return _studio(out, spec, studio, overwrite)
            files = {stem + ".rbxmx": _rbxmx(spec)}
        out["files"] = [str(directory / filename) for filename in files]
        if project:
            out["project"] = project
            out["assets"] = ["Assets/_Mif/" + filename for filename in files]
        if out["dryRun"]:
            return dict(out, plan=files, expected=len(expected))
        for filename in files:
            path = directory / filename
            if path.is_symlink() or (path.exists() and not overwrite):
                return dict(out, ok=False, error="Choose a new output name or allow overwrite of a regular file: %s" % path)
        if not project:
            directory.mkdir(parents=True, exist_ok=True)
        for filename, text in files.items():
            path = directory / filename
            if project:
                import unity_backend
                # Select this editor for each call without changing the server's pinned project.
                asset = "Assets/_Mif/" + filename
                reply = unity_backend._unity("uitk_write", _project=project, path=asset, text=text, overwrite=overwrite)
                if not reply.get("ok"):
                    return dict(out, ok=False, step="uy_uitk_write", reply=reply,
                                error=reply.get("error") or "Unity refused the asset. Check its import errors and path.")
            else:
                with path.open("w" if overwrite else "x", encoding="utf-8", newline="\n") as fh:
                    fh.write(text)
            out["written"].append(str(path))
        try:
            saved = {key: (directory / key).read_text(encoding="utf-8-sig") for key in files}
            if target == "unity":
                rows, read_tokens = _read_unity(saved, stem)
                back = _check(expected, rows, properties, read_tokens)
            else:
                back = _check(expected, _flatten(_read_rbxmx(saved[stem + ".rbxmx"])))
        except (ET.ParseError, OSError, ValueError, KeyError, TypeError) as exc:
            back = {"ok": False, "expected": len(expected), "found": 0, "differences": [{"error": str(exc)}]}
        out["readBack"] = back
        if not back["ok"]:
            return dict(out, ok=False, step="readBack",
                        error="The saved UI could not be verified. Inspect readBack and the written files.")
        return out
    except (OSError, ValueError, RecursionError) as exc:
        return dict(out, ok=False, error="Could not build the UI. Check the output paths and frame depth: %s" % exc)
