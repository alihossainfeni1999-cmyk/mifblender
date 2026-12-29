# Copyright 2026 Mifsopo. All Rights Reserved.
"""fidelity_pass: one round of "match the reference", with what is still off and what changed since the last round
(2026-12-25).

THE GAP. A round was three tools and bookkeeping by hand: render every view at a matched camera, compare each with its
reference region by region, then read the numbers against a note of the last round's. This is the loop round the two ops that
already do the work - render_still draws, compare_to_reference measures - and it keeps each round's numbers on the scene, so
the next call says which places improved and which got worse, and saving the file saves them.

AN EMPTY ROUND IS NEVER A PASS: a view with no reference, a render with nothing in it and a comparison with nothing in both
are refused, and a refused round leaves the last one's numbers as they were.
"""
from __future__ import annotations

import json
import os
import re

import bpy
import numpy as np

from .ops_common import (MifOpError, abs_output_path, check_output_path, file_before, finite_float, finite_int,
                         reject_unknown, replaced_fields, take, take_bool, take_float)

_STATE = "mif_fidelity_rounds"
_KEYS = {"views", "out", "camera", "resolution", "samples", "mode", "regions", "grid", "misses", "minChange", "comparePx",
         "threshold", "subjectKey", "normalize", "transparent", "restart", "overwrite"}
_VIEW_KEYS = {"name", "reference", "camera", "weight", "regions", "threshold", "subjectKey", "referenceMask",
              "referenceSubjectKey", "normalize"}
_COMPARE_VIEW_KEYS = ("weight", "threshold", "subjectKey", "referenceMask", "referenceSubjectKey", "normalize")
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_ROWS = {1: ("",), 2: ("top", "bottom"), 3: ("top", "middle", "bottom")}
_COLS = {1: ("",), 2: ("left", "right"), 3: ("left", "centre", "right")}


def _grid(cells):
    """The frame cut into cells x cells boxes, named by where they are up to 3 x 3 and by row and column past it."""
    out = []
    for r in range(cells):
        for c in range(cells):
            name = (" ".join(p for p in (_ROWS[cells][r], _COLS[cells][c]) if p) or "whole" if cells <= 3
                    else "row %d column %d" % (r + 1, c + 1))
            out.append({"name": name, "box": [c / cells, r / cells, (c + 1) / cells, (r + 1) / cells]})
    return out


def _state(sc):
    try:
        got = json.loads(sc.get(_STATE) or "null")
    except (TypeError, ValueError):
        return None
    return got if isinstance(got, dict) and isinstance(got.get("round"), int) and isinstance(got.get("views"), list) else None


def _size_of(path):
    img = bpy.data.images.load(path)
    try:
        return int(img.size[0]), int(img.size[1])
    finally:
        bpy.data.images.remove(img)


def _blank(path):
    """Why a render shows nothing, or None: nothing drawn at all, or one flat colour from edge to edge."""
    from .ops_render import _load_scaled                                     # noqa: PLC0415
    px, _w, _h = _load_scaled(path, 256)
    alpha = px[..., 3]
    if float(alpha.max()) < 0.02:
        return "nothing is in frame: every pixel is transparent"
    if float(alpha.min()) > 0.98 and float(px[..., :3].reshape(-1, 3).std(axis=0).max()) < 1.0 / 255.0:
        return "every pixel is the same colour"
    return None


def _plan_views(params, sc, last, tail):
    raw = params.get("views")
    if raw is None:
        if last is None:
            raise MifOpError("views is a list of {name, reference, camera}: one reference picture per view. This scene has "
                             "no earlier round to take them from. %s" % tail)
        raw = last["views"]
    if not isinstance(raw, list) or not 1 <= len(raw) <= 12:
        raise MifOpError("views is a list of 1-12 {name, reference, camera}. %s" % tail)
    top_cam = take(params, "camera", kind=str)
    views, names = [], set()
    for i, v in enumerate(raw):
        if not isinstance(v, dict):
            raise MifOpError("views[%d] is {name, reference, camera}, got %r. %s" % (i, v, tail))
        bad = sorted(k for k in v if k not in _VIEW_KEYS)
        if bad:
            raise MifOpError("views[%d] takes %s; %s is not one. %s" % (i, ", ".join(sorted(_VIEW_KEYS)), ", ".join(bad),
                                                                       tail))
        name = str(v.get("name") or "view%d" % i)
        if name in names or not _NAME.match(name):
            raise MifOpError("view name %r is used twice or is not a plain file name (letters, digits, . _ -). %s"
                             % (name, tail))
        names.add(name)
        ref = v.get("reference")
        if not isinstance(ref, str) or not ref.strip():
            raise MifOpError("view '%s' has no reference picture, so nothing could say whether it matches. Give each view "
                             "one, or leave the view out. %s" % (name, tail))
        path = bpy.path.abspath(ref)
        if not os.path.isfile(path):
            raise MifOpError("view '%s': the reference %s does not exist. %s" % (name, path, tail))
        cam_name = v.get("camera") or top_cam or (sc.camera.name if sc.camera else None)
        cam = sc.objects.get(str(cam_name)) if cam_name else None
        if cam is None or cam.type != "CAMERA":
            raise MifOpError("view '%s': camera %r is not a camera in this scene%s. %s"
                             % (name, cam_name, "" if cam_name else " (none is given and the scene has none)", tail))
        views.append(dict(v, name=name, reference=path, camera=cam.name))
    return views


def _write_sheet(path, rows, number):
    """One row per view: the reference, the last round's render when there is one, this one, and the difference with the
    worst places boxed. Returns [w, h]."""
    from .ops_render import _cg_over, _cg_text, _load_scaled, _rs_write_png   # noqa: PLC0415
    grey, gap = (0.18, 0.18, 0.18), 6
    any_before = any(r["before"] for r in rows)
    out = []
    for r in rows:
        w, h = r["size"]
        pics = []
        for p in [r["reference"]] + ([r["before"]] if any_before else []) + [r["render"]]:
            if p is None:
                pics.append(np.full((h, w, 3), 0.5))
                continue
            px, _pw, _ph = _load_scaled(p, max(w, h), enlarge=True)
            flat = _cg_over(np, px[::-1], grey)
            cell = np.full((h, w, 3), 0.18)
            hh, ww = min(h, flat.shape[0]), min(w, flat.shape[1])
            cell[:hh, :ww] = flat[:hh, :ww]
            pics.append(cell)
        a, b = pics[-1], pics[0]
        diff = np.clip(np.abs(a - b).mean(axis=2) / 0.35, 0.0, 1.0)
        heat = np.stack([diff, diff * diff * 0.75, 0.08 + 0.0 * diff], axis=2)
        for box in r["boxes"]:
            x0, y0 = int(box[0] * (w - 1)), int(box[1] * (h - 1))
            x1, y1 = int(box[2] * (w - 1)), int(box[3] * (h - 1))
            for t in (0, 1):
                heat[min(y0 + t, h - 1), x0:x1 + 1] = heat[max(y1 - t, 0), x0:x1 + 1] = (0.2, 0.9, 1.0)
                heat[y0:y1 + 1, min(x0 + t, w - 1)] = heat[y0:y1 + 1, max(x1 - t, 0)] = (0.2, 0.9, 1.0)
        line = []
        for k, pic in enumerate(pics + [heat]):
            if k:
                line.append(np.full((h, gap, 3), 0.5))
            line.append(pic)
        out.append(np.concatenate(line, axis=1))
    width = max(r.shape[1] for r in out)
    scale = max(2, width // 320)
    txt = _cg_text(np, str(number), scale)
    band = np.full((txt.shape[0] + 2 * gap, width, 3), 0.08)
    band[gap:gap + txt.shape[0], gap:gap + txt.shape[1]][txt] = 1.0
    stack = [band]
    for r in out:
        if r.shape[1] < width:
            r = np.concatenate([r, np.full((r.shape[0], width - r.shape[1], 3), 0.5)], axis=1)
        stack += [np.full((gap, width, 3), 0.5), r]
    pic = np.concatenate(stack, axis=0)
    _rs_write_png(np, path, np.concatenate([pic, np.ones(pic.shape[:2] + (1,))], axis=2))
    return [int(pic.shape[1]), int(pic.shape[0])], any_before


def op_fidelity_pass(params):
    """Render every view, compare each with its reference region by region, and answer what is still off - largest first,
    each beside its value in the last round.

    params:
      views (list)       [{name, reference, camera, weight, regions, threshold, subjectKey, referenceMask,
                         referenceSubjectKey, normalize}] (1-12). The keys past camera are compare_to_reference's. Left out:
                         the last round's views, which the scene keeps
      out (str)          the sheet's .png path; '{round}' in it is the round's number, else '_round<N>' goes before .png.
                         The renders are kept beside it in <sheet>_renders
      camera (str)       the camera of a view that names none; default the scene's
      resolution (int)   the render's longest edge, default 512; the shape is the reference's
      samples (int)      default 16
      mode (str)         render_still's mode ('clay' to judge the form alone); default the scene's look
      regions (list)     compare_to_reference's [{name, box}], for every view that has none of its own
      grid (int)         without regions: the frame cut into grid x grid boxes, 1-8, default 3 ("top left" ...)
      misses (int)       how many to list, default 12
      minChange (float)  a value that moved less than this since the last round is unchanged, default 0.01
      comparePx, threshold, subjectKey, normalize   compare_to_reference's, for every view
      transparent (bool) default true: render on a transparent film, so the outline is the model's own. false for a room or a
                         scene that fills the frame
      restart (bool)     forget the earlier rounds and count from 1
      overwrite (bool)   default true

    A miss is one region of one view and one metric: "shape" (1 less the overlap of the two outlines) or "colour" (the mean
    difference per channel where both have subject). size is the share of the view's subject it spoils, times the view's
    weight, and the list is ranked by it: a small corner that is all wrong stands below a large one that is half wrong.
    """
    from .ops_render import _parse_regions, op_compare_to_reference, op_render_still    # noqa: PLC0415
    reject_unknown(params, _KEYS, "fidelity_pass")
    tail = "NOTHING was rendered, and the last round's numbers stand."
    sc = bpy.context.scene
    last = None if take_bool(params, "restart", default=False) else _state(sc)

    def whole(key, default, lo, hi):
        v = finite_int(take_float(params, key, default=default), key)
        if not lo <= v <= hi:
            raise MifOpError("%s is %d-%d, got %d. %s" % (key, lo, hi, v, tail))
        return v
    res, samples = whole("resolution", 512, 64, 4096), whole("samples", 16, 1, 4096)
    grid, limit = whole("grid", 3, 1, 8), whole("misses", 12, 1, 200)
    compare_px = whole("comparePx", 256, 16, 512)
    min_change = finite_float(take_float(params, "minChange", default=0.01), "minChange")
    if not 0.0 <= min_change <= 1.0:
        raise MifOpError("minChange is 0-1, got %g. %s" % (min_change, tail))
    transparent = take_bool(params, "transparent", default=True)
    overwrite = take_bool(params, "overwrite", default=True)
    _parse_regions(params.get("regions"), tail)
    views = _plan_views(params, sc, last, tail)
    for v in views:
        _parse_regions(v.get("regions"), tail, "view '%s' regions" % v["name"])
    number = (last["round"] + 1) if last else 1
    raw_out = take(params, "out", required=True, kind=str)
    if not raw_out.lower().endswith(".png"):
        raise MifOpError("out is a .png path, got %r. %s" % (raw_out, tail))
    out = abs_output_path(raw_out.replace("{round}", str(number)) if "{round}" in raw_out
                          else "%s_round%d%s" % (os.path.splitext(raw_out)[0], number, raw_out[-4:]))
    check_output_path(raw_out, out, "rendered")
    if os.path.exists(out) and not overwrite:
        raise MifOpError("%s already exists and overwrite is false. %s" % (out, tail))
    sizes = {}
    for v in views:
        w, h = _size_of(v["reference"])
        if min(w, h) < 1:
            raise MifOpError("view '%s': the reference %s is not a picture Blender can read. %s"
                             % (v["name"], v["reference"], tail))
        k = res / float(max(w, h))
        sizes[v["name"]] = [max(4, int(round(w * k))), max(4, int(round(h * k)))]
    rdir = os.path.splitext(out)[0] + "_renders"
    os.makedirs(rdir, exist_ok=True)

    img = sc.render.image_settings
    was = (sc.render.film_transparent, img.file_format, img.color_mode)
    renders = {}
    try:
        sc.render.film_transparent = transparent
        img.file_format, img.color_mode = "PNG", "RGBA"
        for v in views:
            path = os.path.join(rdir, v["name"] + ".png")
            call = {"filePath": path, "camera": v["camera"], "resolutionX": sizes[v["name"]][0],
                    "resolutionY": sizes[v["name"]][1], "percentage": 100, "samples": samples}
            if params.get("mode") is not None:
                call["mode"] = params["mode"]
            r = op_render_still(call)
            if not os.path.isfile(path):
                raise MifOpError("the render of view '%s' wrote no file (%s). No round was counted, and the last one's "
                                 "numbers stand." % (v["name"], str(r)[:200]))
            empty = _blank(path)
            if empty:
                raise MifOpError("the render of view '%s' through %s came back blank: %s. A blank picture matches nothing, so "
                                 "no round was counted and the last one's numbers stand. Its file is %s."
                                 % (v["name"], v["camera"], empty, path))
            renders[v["name"]] = path
    finally:
        sc.render.film_transparent, img.file_format, img.color_mode = was

    compare = {"comparePx": compare_px, "edgeBand": False, "views": [
        dict({k: v[k] for k in _COMPARE_VIEW_KEYS if v.get(k) is not None}, name=v["name"], image=renders[v["name"]],
             reference=v["reference"], regions=v.get("regions") or params.get("regions") or _grid(grid)) for v in views]}
    for k in ("threshold", "subjectKey", "normalize"):
        if params.get(k) is not None:
            compare[k] = params[k]
    got = op_compare_to_reference(compare)
    nothing = [r["name"] for r in got["views"] if r["silhouetteIoU"] is None]
    if nothing:
        raise MifOpError("in view %s neither the render nor the reference has a subject that can be told from its "
                         "background, so there is nothing to compare. No round was counted. Give subjectKey or "
                         "referenceMask, or lower threshold." % ", ".join("'%s'" % n for n in nothing))

    before = (last or {}).get("values") or {}
    values, rows, not_compared = {}, [], set()
    for v, r in zip(views, got["views"]):
        name = v["name"]
        # A value is set against the last round's only where the same picture was asked of the same camera: a new reference or
        # another camera is another question
        setup = [v["reference"], round(os.path.getmtime(v["reference"]), 1), v["camera"], params.get("mode") or "", transparent]
        old = before.get(name) or {}
        same = old.get("setup") == setup
        if old and not same:
            not_compared.add(name)
        weight = float(v.get("weight") or 1.0)
        subject = max(1, sum(q["subjectPixels"]["reference"] for q in r["regions"]))
        kept = {}
        for q in r["regions"]:
            wrong = q["missingPixels"] + q["extraPixels"]
            found = {}
            if q["silhouetteIoU"] is not None:
                found["shape"] = (1.0 - q["silhouetteIoU"], wrong / subject)
            if q.get("sharedPixels") and q.get("meanAbsDiffRgb") is not None:
                found["colour"] = (float(q["meanAbsDiffRgb"]), float(q["meanAbsDiffRgb"]) * q["sharedPixels"] / subject)
            kept[q["name"]] = {"box": q["box"]}
            for metric, (value, size) in found.items():
                kept[q["name"]][metric] = round(value, 4)
                past = (old.get("regions") or {}).get(q["name"]) or {}
                prev = past.get(metric) if same and past.get("box") == q["box"] else None
                row = {"view": name, "region": q["name"], "metric": metric, "value": round(value, 4),
                       "size": round(size * weight, 4), "last": prev,
                       "change": "new" if prev is None else "unchanged" if abs(value - prev) < max(min_change, 1e-9)
                       else "better" if value < prev else "worse", "box": q["box"]}
                if metric == "shape":
                    row["missingPixels"], row["extraPixels"] = q["missingPixels"], q["extraPixels"]
                rows.append(row)
        values[name] = {"setup": setup, "regions": kept, "render": renders[name], "iou": r["silhouetteIoU"]}
    rows.sort(key=lambda m: -m["size"])
    off = [m for m in rows if m["value"] >= max(min_change, 1e-9)]

    before_file = file_before(out)
    size, has_before = _write_sheet(out, [
        {"reference": v["reference"], "render": renders[v["name"]], "size": sizes[v["name"]],
         "before": next((p for p in [(before.get(v["name"]) or {}).get("render")] if p and os.path.isfile(p)
                         and p != renders[v["name"]]), None),
         "boxes": [m["box"] for m in off if m["view"] == v["name"]][:2] if all(
             max(m["box"]) <= 1.0 for m in off if m["view"] == v["name"]) else []} for v in views], number)
    keep = {"round": number, "values": values, "views": [{k: x for k, x in v.items() if x is not None} for v in views]}
    sc[_STATE] = json.dumps(keep)

    def moved(kind):
        return [{k: m[k] for k in ("view", "region", "metric", "value", "last")} for m in rows if m["change"] == kind]
    reply = {"round": number, "misses": off[:limit], "missCount": len(off),
             "views": [{"name": v["name"], "camera": v["camera"], "render": renders[v["name"]], "reference": v["reference"],
                        "overlap": values[v["name"]]["iou"],
                        "overlapLast": (before.get(v["name"]) or {}).get("iou") if v["name"] not in not_compared else None}
                       for v in views],
             "better": moved("better"), "worse": moved("worse"),
             "unchangedCount": sum(1 for m in rows if m["change"] == "unchanged"),
             "sheet": dict({"path": out, "size": size, "columns": "reference | " + ("last round | " if has_before else "")
                            + "this round | difference (brighter is further off, the two largest misses boxed)"},
                           **replaced_fields(before_file)),
             "readBack": {"round": (_state(sc) or {}).get("round"), "matches": _state(sc) == json.loads(json.dumps(keep))},
             "note": "size is the share of the view's subject a miss spoils, times its weight. The numbers find places to look "
                     "at; look at the sheet before calling it done"}
    left_out = sorted(set(before) - set(values))
    if left_out:
        reply["viewsLeftOut"] = left_out
        reply["viewsLeftOutNote"] = "the last round had these views and this one did not, so nothing here speaks for them"
    if not_compared:
        reply["notComparedWithLast"] = sorted(not_compared)
        reply["notComparedNote"] = "the reference, camera, mode or film of these views changed since the last round"
    return reply


OPS = {"fidelity_pass": op_fidelity_pass}
