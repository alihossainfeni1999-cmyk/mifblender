"""A batch run once for each of several value sets: {ops, variants} (2026-12-25).

Twenty sizes of one table were twenty batches, each with its own full reply. A batch given `variants`, a list of value
sets, runs its ops once for each: a string that is exactly "{width}" becomes that set's value with its type, one that
contains it gets the value as text. Each variant's new objects go into a collection of its name, and it answers one short
row. A variant that fails takes its own objects back and the rest run on.

server._run_batch still runs the ops, so a variant's rules are a batch's.
"""
import re
import time

import bpy

from .ops_common import MifOpError, finite_float, remove_objects

MAX_VARIANTS = 100
MAX_OPS = 2000
KEYS = ("ops", "variants", "into", "budgetSeconds")
_HOLE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_FILE_KEYS = ("file", "filepath", "path", "output", "outputPath", "zip")


def _text(v):
    return "%g" % v if isinstance(v, float) else str(v)


def fill(value, values, missing, code=False):
    """value with every {name} replaced from values; a name values does not hold goes to `missing`. In run_python code an
    unknown {name} is left alone: Python has braces of its own."""
    if isinstance(value, str):
        whole = _HOLE.fullmatch(value)
        if whole and whole.group(1) in values:
            return values[whole.group(1)]

        def put(m):
            if m.group(1) in values:
                return _text(values[m.group(1)])
            if not code:
                missing.add(m.group(1))
            return m.group(0)
        return _HOLE.sub(put, value)
    if isinstance(value, list):
        return [fill(v, values, missing, code) for v in value]
    if isinstance(value, dict):
        return {k: fill(v, values, missing, code or k in ("code", "script")) for k, v in value.items()}
    return value


def plan(params):
    """[(name, ops, error or None)] for a batch with variants. Raises for a request that is wrong as a whole."""
    unknown = sorted(k for k in params if k not in KEYS)
    if unknown:
        raise MifOpError("batch with variants: unknown param(s) %s. It takes %s; a variant stops at its first failed op and "
                         "the others run on. NOTHING was run." % (", ".join(unknown), ", ".join(KEYS)))
    ops, sets = params.get("ops"), params.get("variants")
    if not isinstance(ops, list) or not ops:
        raise MifOpError("batch with variants needs 'ops', the list of {op, params} each variant runs. NOTHING was run.")
    if not isinstance(sets, list) or not sets or not all(isinstance(s, dict) for s in sets):
        raise MifOpError("'variants' must be a list of value sets, like [{\"name\": \"small\", \"width\": 0.8}]. NOTHING was run.")
    if len(sets) > MAX_VARIANTS or len(sets) * len(ops) > MAX_OPS:
        raise MifOpError("%d variants of %d op(s) is past the limit of %d variants or %d ops in all. Send two calls. NOTHING "
                         "was run." % (len(sets), len(ops), MAX_VARIANTS, MAX_OPS))
    if params.get("into", "collection") not in ("collection", "none"):
        raise MifOpError("into must be 'collection' (each variant's new objects in a collection of its name) or 'none', got "
                         "%r. NOTHING was run." % (params.get("into"),))
    out, names = [], set()
    for i, values in enumerate(sets):
        name = values.get("name", "v%d" % (i + 1))
        if not isinstance(name, str) or not name.strip() or len(name) > 60:
            raise MifOpError("variants[%d].name must be 1 to 60 characters of text, got %r. NOTHING was run." % (i, name))
        if name in names:
            raise MifOpError("two variants are named '%s'. NOTHING was run." % name)
        names.add(name)
        missing = set()
        filled = fill(ops, dict({"i": i}, **dict(values, name=name)), missing)
        out.append((name, filled, None if not missing else "no value for %s" % ", ".join("{%s}" % m for m in sorted(missing))))
    if all(e for _n, _o, e in out):
        raise MifOpError("the ops ask for values no variant has: %s. NOTHING was run." % out[0][2])
    return out


def flat_ops(params):
    """Every op of every variant, for the change cap's count and the reads-only test."""
    return [op for _name, ops, bad in plan(params) if bad is None for op in ops]


def _files(results):
    found = []
    for row in results:
        res = row.get("result")
        if not str(row.get("op")).startswith(("export_", "save_", "render_", "bake_")) or not isinstance(res, dict):
            continue
        for key in _FILE_KEYS:
            if isinstance(res.get(key), str) and res[key] and res[key] not in found:
                found.append(res[key])
                break
    return found


def run(params, table, started, run_batch):
    planned = plan(params)
    into = params.get("into", "collection")
    budget = finite_float(params.get("budgetSeconds", 0.0), "budgetSeconds")
    from . import mesh_check                                             # noqa: PLC0415
    rows, failed, skipped = [], [], []
    for name, ops, bad in planned:
        if budget > 0 and rows and time.perf_counter() - started >= budget:
            skipped.append(name)
            continue
        t0, row = time.perf_counter(), {"name": name}
        had = {o.as_pointer() for o in bpy.data.objects}
        had_colls = {c.as_pointer(): c.name for c in bpy.data.collections}
        was = mesh_check.before()
        reply = {}
        if bad is None and into == "collection" and name in set(had_colls.values()):
            bad = "a collection '%s' exists already: delete it or name the variant otherwise" % name
        if bad is None:
            try:
                reply = run_batch({"ops": ops, "budgetSeconds": 0}, table, t0)
                bad = None if reply.get("ok") else str(reply.get("error"))
            except MifOpError as exc:
                bad = str(exc)
        new = [o for o in bpy.data.objects if o.as_pointer() not in had]
        if bad is not None:
            row.update(ok=False, error=bad[:400])
            if new:
                row["removedAgain"] = len(remove_objects(new))
            for c in [c for c in bpy.data.collections if c.as_pointer() not in had_colls]:
                bpy.data.collections.remove(c)
            failed.append(name)
        else:
            row["ok"] = True
            if into == "collection" and new:
                own = bpy.data.collections.new(name)
                bpy.context.scene.collection.children.link(own)
                for o in new:
                    old = [c for c in o.users_collection if c != own]
                    if any(c.as_pointer() not in had_colls and c != bpy.context.scene.collection for c in old):
                        continue                                          # in a collection the recipe made
                    own.objects.link(o)
                    for c in old:
                        c.objects.unlink(o)
                roots = {c.as_pointer() for c in bpy.context.scene.collection.children}
                for c in [c for c in bpy.data.collections if c.as_pointer() not in had_colls and c != own]:
                    if c.as_pointer() in roots:
                        bpy.context.scene.collection.children.unlink(c)
                        own.children.link(c)
                bpy.context.view_layer.update()
                row["collection"] = own.name
            row["objects"] = [o.name for o in new[:4]]
            if len(new) > 4:
                row["objectsTotal"] = len(new)
            if mesh_check.STATE["on"]:
                try:
                    check, more = mesh_check.rows(was, limit=2)
                    if check:
                        row["check"] = check
                    if more:
                        row["checkMore"] = more
                except Exception as exc:                                  # noqa: BLE001
                    row["checkError"] = str(exc)
            files = _files(reply.get("results") or [])
            if files:
                row["files"] = files[:4]
        row["ms"] = int((time.perf_counter() - t0) * 1000)
        rows.append(row)
    out = {"ok": not failed, "variants": rows, "built": len(rows) - len(failed), "failed": failed, "opsEach": len(params["ops"])}
    if skipped:
        out["skipped"] = skipped
        out["stoppedBecause"] = "the %.1fs budget was reached; the skipped variants were not started" % budget
    if failed:
        first = next(r for r in rows if not r["ok"])
        out["error"] = "%d of %d variants failed, the others stand; the first, '%s': %s" % (
            len(failed), len(planned), first["name"], first["error"])
    return out
