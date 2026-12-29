# Copyright 2026 Mifsopo. All Rights Reserved.
"""long_job: work that takes minutes or hours, in rounds that are each saved (2026-12-25).

THE GAP. A long job - an iterative fit, a series of bakes, a cleanup in passes - had no time box, no end condition and
nothing saved on the way: batch's budgetSeconds caps one batch, and a background bake or render writes only its own files.
A stop, a crash or a closed window lost everything since the start.

HOW IT RUNS. A second Blender opens a copy of this session (or a given file) and runs the same ops once a round. After each
round it writes <name>_r001.blend and <name>_r001.json, the round's record, in that order and each whole: a record on disk
means its round is finished and its file is good. This session goes on and is never changed. Status, stop and resume read
those files, so they work from another Blender too, after this one has closed.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time

import bpy

from . import childproc, ops_common
from .ops_common import (MifOpError, finite_float, refuse_outside_write_roots, reject_unknown, take, take_bool, take_float,
                         take_int)

_KEYS = ("action", "ops", "rounds", "maxMinutes", "saveDir", "name", "until", "jobId", "file", "continueOnError",
         "overwrite", "threads", "maxMemoryGB", "atRoundEnd", "results")
_ACTION_KEYS = {"status": {"jobId", "saveDir", "name", "results"}, "list": set(),
                "stop": {"jobId", "saveDir", "name", "atRoundEnd"},
                "resume": {"jobId", "saveDir", "name", "rounds", "maxMinutes"}}
_MAX_ROUNDS = 9999
_TESTS = ("atLeast", "atMost", "equals")
_TAIL = "NOTHING was started."
_INDEX = os.path.join(tempfile.gettempdir(), "MifBridge", "long_jobs")
_POPEN = {}                       # job id -> (Popen, Watch) of the jobs this Blender started
_NOT_INSIDE = ("long_job", "batch", "open_file", "new_file", "save_file", "undo", "redo")

# The child: the .blend is on its command line; it runs the rounds and writes a state file at every step.
_CHILD = r'''
import json, os, shutil, sys
sys.path.insert(0, @@ADDON@@)
import bpy
from MifBlender import ops_common, ops_longjob, ops_scene, server
spec = json.load(open(@@JOB@@, encoding="utf-8"))
ops_common.PROJECT_ROOT_OVERRIDE = spec.get("projectRoot")
if spec.get("runPython"):          # the switch of the Blender that started the job, not this child's factory settings
    ops_scene.run_python_state = lambda: "on"
ops_longjob.child_run(spec, server)
# Every file is written and the state file says how it ended. Blender taking a loaded scene apart can last many seconds, and the
# heavy-job slot is held until the process is gone: a job started right after this one was refused.
sys.stdout.flush()
shutil.rmtree(bpy.app.tempdir, ignore_errors=True)
os._exit(0)
'''


def _write(path, data):
    """Whole or not at all, so a reader never meets half a file."""
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                  # Windows: a reader has it open for a moment
            if attempt == 19:
                raise
            time.sleep(0.05)


def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _paths(folder, name):
    base = os.path.join(folder, name)
    return {"job": base + "_job.json", "state": base + "_state.json", "stop": base + "_stop.json",
            "log": base + "_job.log", "start": base + "_start.blend", "script": base + "_job.py"}


def _round_paths(folder, name, n):
    base = os.path.join(folder, "%s_r%03d" % (name, n))
    return base + ".blend", base + ".json"


def _good_rounds(folder, name):
    """The finished rounds from the first on, without a gap: [(number, record)]. A record whose .blend is gone, or that
    says its round failed, ends the row."""
    out = []
    for n in range(1, _MAX_ROUNDS + 1):
        blend, rec = _round_paths(folder, name, n)
        data = _read(rec)
        if not data or not data.get("ok") or not os.path.isfile(blend):
            break
        out.append((n, data))
    return out


def _fill(value, n):
    """A round's number into its ops: the whole value "$round" becomes the number, "{round}" inside text becomes 001."""
    if isinstance(value, str):
        return n if value == "$round" else value.replace("{round}", "%03d" % n)
    if isinstance(value, list):
        return [_fill(v, n) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, n) for k, v in value.items()}
    return value


def _dig(data, path):
    """The value at "a.b.0.c" in a reply, or KeyError naming the step that is missing."""
    cur = data
    for step in [p for p in str(path).split(".") if p]:
        if isinstance(cur, list) and re.fullmatch(r"-?\d+", step) and -len(cur) <= int(step) < len(cur):
            cur = cur[int(step)]
        elif isinstance(cur, dict) and step in cur:
            cur = cur[step]
        else:
            there = ", ".join(sorted(map(str, cur))[:12]) if isinstance(cur, dict) else type(cur).__name__
            raise KeyError("no %r (there is %s)" % (step, there))
    return cur


def _until_met(until, value):
    if "equals" in until:
        return value == until["equals"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("until read %r, which is no number to compare" % (value,))
    return value >= until["atLeast"] if "atLeast" in until else value <= until["atMost"]


def _short(result, whole):
    """What a round's record keeps of an op's reply: all of it when asked, else its plain values and short lists."""
    if whole or not isinstance(result, dict):
        return result
    return {k: v for k, v in result.items() if len(json.dumps(v, default=str)) <= 400}


def child_run(spec, server):
    """Inside the job's own Blender: the rounds, until one of the ends."""
    folder, name, n = spec["saveDir"], spec["name"], spec["nextRound"]
    paths = _paths(folder, name)
    began = time.time()
    state = {"jobId": spec["jobId"], "pid": os.getpid(), "pidTag": childproc._holder_tag(os.getpid()),   # noqa: SLF001
             "state": "running", "began": began, "firstRound": n}

    def end(kind, why, reason=None):
        state.update(state=kind, why=why, reason=reason, ended=time.time())
        _write(paths["state"], state)

    def call(op, params):
        res = server._dispatch({"endpoint": op, "params": _fill(params, n)}, time.perf_counter())      # noqa: SLF001
        return res if isinstance(res, dict) else {"result": res}

    try:
        while True:
            state.update(round=n, roundBegan=time.time())
            _write(paths["state"], state)
            until = spec.get("until")
            blend, rec_path = _round_paths(folder, name, n)
            rows, failed, met = [], None, False
            for i, entry in enumerate(spec["ops"]):
                res = call(entry["op"], entry["params"])
                bad = res.get("error")
                if not bad and res.get("jobId") and res.get("outOfProcess"):
                    bad = "it started a job of its own, which a round cannot wait for - pass outOfProcess false"
                rows.append({"index": i, "op": entry["op"], "ok": not bad, "error": bad,
                             "result": _short(res, spec.get("wholeResults"))})
                if bad and not spec.get("continueOnError"):
                    failed = "op %d (%s) of round %d failed: %s" % (i, entry["op"], n, bad)
                    break
            record = {"round": n, "ok": False, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ops": rows}
            if failed is None and until:
                res = call(until["op"], until["params"])
                try:
                    if res.get("error"):
                        raise ValueError(res["error"])
                    value = _dig(res, until["path"])
                    met = _until_met(until, value)
                    record["until"] = {"value": value, "met": met}
                except (KeyError, ValueError) as exc:
                    failed = "the end condition could not be read after round %d: %s" % (n, exc.args[0])
            if failed is not None:
                record["error"] = failed
                _write(rec_path, record)
                return end("failed", failed)
            # AN IMAGE BAKED OR PAINTED THIS ROUND LIVES ONLY IN MEMORY: packed, or the saved file opens without it
            packed = []
            for img in bpy.data.images:
                if img.is_dirty and img.source in ("GENERATED", "FILE") and img.has_data:
                    try:
                        img.pack()
                        packed.append(img.name)
                    except RuntimeError as exc:
                        record.setdefault("notPacked", []).append("%s: %s" % (img.name, exc))
            part = os.path.join(folder, "%s_r%03d_part.blend" % (name, n))
            bpy.ops.wm.save_as_mainfile(filepath=part, copy=True, check_existing=False)
            os.replace(part, blend)
            record.update(ok=True, file=blend, bytes=os.path.getsize(blend), packedImages=packed,
                          seconds=round(time.time() - state["roundBegan"], 2))
            _write(rec_path, record)
            minutes = (time.time() - began) / 60.0
            if met:
                return end("done", "the end condition was met in round %d: %s is %s" % (n, until["path"], value), "until")
            if spec["rounds"] and n >= spec["rounds"]:
                return end("done", "all %d rounds are done" % spec["rounds"], "rounds")
            if os.path.exists(paths["stop"]):
                return end("stopped", "stopped after round %d, as asked" % n, "stop")
            if spec["maxMinutes"] and minutes >= spec["maxMinutes"]:
                return end("done", "the time box of %g minutes was used up: stopped at the end of round %d, after %.1f "
                           "minutes" % (spec["maxMinutes"], n, minutes), "maxMinutes")
            n += 1
    except BaseException as exc:                                       # noqa: BLE001 - the state file must say why it ended
        end("failed", "%s: %s" % (type(exc).__name__, exc))
        raise


# --------------------------------------------------------------------------------------------------- the caller's side
def _check_ops(ops, table, what="ops"):
    if not isinstance(ops, list) or not 1 <= len(ops) <= 200:
        raise MifOpError("%s is one round's work: a list of 1 to 200 {op, params} entries, as batch takes them. %s"
                         % (what, _TAIL))
    out = []
    for i, entry in enumerate(ops):
        op = entry.get("op", entry.get("endpoint")) if isinstance(entry, dict) else None
        if not isinstance(op, str) or not isinstance(entry.get("params") or {}, dict):
            raise MifOpError("%s[%d] must be {op, params}, got %r. %s" % (what, i, entry, _TAIL))
        if op not in table:
            from .server import _closest_ops                          # noqa: PLC0415
            raise MifOpError("%s[%d] names unknown op '%s' (closest: %s). %s"
                             % (what, i, op, ", ".join(_closest_ops(op, table)) or "none", _TAIL))
        if op in _NOT_INSIDE:
            raise MifOpError("%s[%d]: %s has no place in a round - a round is already a batch, and the job saves it. %s"
                             % (what, i, op, _TAIL))
        out.append({"op": op, "params": entry.get("params") or {}})
    return out


def _check_until(raw, table):
    if raw is None:
        return None
    tests = [t for t in _TESTS if isinstance(raw, dict) and raw.get(t) is not None]
    if len(tests) != 1 or set(raw) - {"op", "params", "path"} - set(_TESTS) or not isinstance(raw.get("path"), str) \
            or not raw["path"]:
        raise MifOpError("until is {op, params, path, and one of %s}: after each round the op is run and the value at path "
                         "(\"counts.tris\") in its reply is compared; got %r. %s" % (" | ".join(_TESTS), raw, _TAIL))
    out = dict(_check_ops([{"op": raw.get("op"), "params": raw.get("params")}], table, "until")[0], path=raw["path"])
    out[tests[0]] = raw[tests[0]] if tests[0] == "equals" else finite_float(raw[tests[0]], "until.%s" % tests[0])
    return out


def _job_find(params):
    """The job a call means: by jobId (this computer's index), else by saveDir and name. (folder, name)."""
    jid = take(params, "jobId", default=None, kind=str)
    if jid:
        row = _read(os.path.join(_INDEX, re.sub(r"[^A-Za-z0-9_]", "", jid) + ".json"))
        if not row:
            raise MifOpError("no long job '%s' is known on this computer. Pass saveDir and name instead: the job's own files "
                             "are read there." % jid)
        return row["saveDir"], row["name"]
    folder, name = take(params, "saveDir", default=None, kind=str), take(params, "name", default="job", kind=str)
    if not folder:
        raise MifOpError("which job? Pass jobId, or saveDir (and name, default 'job').")
    folder = os.path.abspath(bpy.path.abspath(folder))
    if not os.path.isfile(_paths(folder, name)["job"]):
        raise MifOpError("there is no long job '%s' in %s." % (name, folder))
    return folder, name


def _alive(state):
    return state.get("state") == "running" and childproc._holder_alive(state.get("pidTag"))                # noqa: SLF001


def _log_tail(path, lines=6):
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(path) - 4000))
            return [x for x in fh.read().decode("utf-8", "replace").splitlines() if x.strip()][-lines:]
    except OSError:
        return []


def _job_status(folder, name, whole=False):
    paths = _paths(folder, name)
    spec, state = _read(paths["job"]) or {}, _read(paths["state"])
    good = _good_rounds(folder, name)
    rows = []
    for n, rec in good:
        row = {"round": n, "file": _round_paths(folder, name, n)[0], "seconds": rec.get("seconds"), "at": rec.get("at")}
        if rec.get("until"):
            row["until"] = rec["until"]
        fails = [{"op": o["op"], "error": o["error"]} for o in rec["ops"] if not o["ok"]]
        if fails:
            row["failedOps"] = fails
        if whole or n == len(good):
            row["results"] = rec["ops"]
        rows.append(row)
    jid = spec.get("jobId")
    out = {"jobId": jid, "name": name, "saveDir": folder, "roundsDone": len(good), "roundsAsked": spec.get("rounds"),
           "maxMinutes": spec.get("maxMinutes"), "rounds": rows, "lastFile": rows[-1]["file"] if rows else None,
           "log": paths["log"], "running": False}
    handle = _POPEN.get(jid)
    stop = _read(paths["stop"]) or {}
    if state is None:                                     # its Blender has not reached the first round
        up = handle[0].poll() is None if handle is not None else time.time() - spec.get("startedAt", 0) < 60
        if up:
            out.update(state="starting", running=True)
        elif stop.get("now"):
            out.update(state="stopped", why="stopped before its first round began, as asked")
        else:
            out.update(state="crashed", why="its Blender ended before the first round began", logTail=_log_tail(paths["log"]))
    elif _alive(state):
        out.update(state="running", running=True, round=state["round"],
                   roundSeconds=round(time.time() - state["roundBegan"], 1),
                   minutes=round((time.time() - state["began"]) / 60.0, 2))
    elif state["state"] != "running":
        out.update(state=state["state"], why=state.get("why"), reason=state.get("reason"),
                   minutes=round((state["ended"] - state["began"]) / 60.0, 2))
    elif stop.get("now"):
        out.update(state="stopped", reason="stop", why="stopped during round %d, as asked; that round is not kept"
                   % state["round"])
    else:
        mem = handle[1].report().get("killedForMemory") if handle is not None else None
        out.update(state="crashed", logTail=_log_tail(paths["log"]), why="its Blender ended during round %d%s"
                   % (state["round"], " for memory: %s" % mem if mem else " without a word"))
    if out["running"]:
        out["next"] = "ask again with long_job {action: 'status', jobId: '%s'}; action 'stop' ends it" % jid
    elif out["state"] != "done":
        out["next"] = "long_job {action: 'resume', jobId: '%s'} goes on from %s" % (
            jid, "round %d's file" % len(good) if good else "the start")
    return out


def _launch(spec, blend):
    """Start the job's Blender on `blend`. The slot is one of the machine's heavy jobs, its memory watched."""
    paths = _paths(spec["saveDir"], spec["name"])
    for stale in (paths["stop"], paths["state"]):
        if os.path.exists(stale):
            os.remove(stale)
    spec["startedAt"] = time.time()
    _write(paths["job"], spec)
    addon = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(paths["script"], "w", encoding="utf-8") as fh:
        fh.write(_CHILD.replace("@@ADDON@@", repr(addon)).replace("@@JOB@@", repr(paths["job"])))
    os.makedirs(_INDEX, exist_ok=True)
    _write(os.path.join(_INDEX, spec["jobId"] + ".json"), {"saveDir": spec["saveDir"], "name": spec["name"]})
    # ITS OWN HEAVY SLOTS, AND NO CHANGE CAP: the job holds the machine's slot, so a bake inside it must not wait for that
    # same slot; and the cap asks a person before many things of an open file change, while a job works on a copy.
    env = dict(os.environ, MIF_CHILD_JOBS_DIR=os.path.join(spec["saveDir"], spec["name"] + "_slots"), MIF_CHANGE_CAP="0")
    args = [bpy.app.binary_path, "-b", blend, "--factory-startup"]
    if spec.get("threads"):
        args += ["-t", str(spec["threads"])]
    args += ["--python-exit-code", "1", "--python", paths["script"]]
    with open(paths["log"], "ab") as log:
        proc, watch, refusal = childproc.start(args, "blender long job", spec["name"], spec.get("maxMemoryGB"), stdout=log,
                                               stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=spec["saveDir"],
                                               env=env)
    if proc is None:
        raise MifOpError("%s %s" % (refusal, _TAIL))
    _POPEN[spec["jobId"]] = (proc, watch)
    return {"jobId": spec["jobId"], "name": spec["name"], "saveDir": spec["saveDir"], "pid": proc.pid, "state": "starting",
            "running": True, "startedFrom": blend, "nextRound": spec["nextRound"], "rounds": spec["rounds"],
            "maxMinutes": spec["maxMinutes"],
            "note": "runs in a second Blender on a copy: this session is free and stays as it is. Ask with long_job "
                    "{action: 'status', jobId: '%s'}; every finished round is a .blend you can open." % spec["jobId"]}


def _limits(params, spec):
    """rounds and maxMinutes of a start, or of a resume, which keeps the ones it does not name."""
    rounds = take_int(params, "rounds", default=spec.get("rounds"))
    minutes = take_float(params, "maxMinutes", default=spec.get("maxMinutes"))
    if rounds is None and minutes is None:
        raise MifOpError("a long job needs an end: rounds (how many), maxMinutes (a time box, read after each round), or "
                         "both. until may end it sooner. %s" % _TAIL)
    if rounds is not None and not 1 <= rounds <= _MAX_ROUNDS:
        raise MifOpError("rounds is 1 to %d, got %d. %s" % (_MAX_ROUNDS, rounds, _TAIL))
    if minutes is not None and not 0.0 < minutes <= 10080.0:
        raise MifOpError("maxMinutes is above 0 and at most 10080 (a week), got %g. %s" % (minutes, _TAIL))
    return rounds, minutes


def _allow(ops):
    """The two switches a person holds count for a job's ops too."""
    from . import ops_gen, ops_scene                                  # noqa: PLC0415
    if any(e["op"].startswith("gen_") for e in ops) and not ops_gen.generative_allowed():
        raise MifOpError("a generative op is in ops, and generation is switched off here. %s" % _TAIL)
    if any(e["op"] == "run_python" for e in ops) and not ops_scene.run_python_allowed():
        raise MifOpError("run_python is in ops. %s %s" % (ops_scene.run_python_help(), _TAIL))
    return ops_scene.run_python_allowed()


def _job_whole(params):
    raw = str(take(params, "results", default="short", kind=str)).lower()
    if raw not in ("short", "all"):
        raise MifOpError("results is short (plain values, the default) or all (every op's whole reply), got %r." % raw)
    return raw == "all"


def _job_start(params):
    from .server import _op_table                                     # noqa: PLC0415 - the dispatcher imports this module
    table = _op_table()
    ops = _check_ops(params.get("ops"), table)
    until = _check_until(params.get("until"), table)
    python_on = _allow(ops + ([until] if until else []))
    rounds, minutes = _limits(params, {})
    folder = os.path.abspath(bpy.path.abspath(take(params, "saveDir", required=True, kind=str)))
    name = take(params, "name", default="job", kind=str)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}", name):
        raise MifOpError("name goes into file names: letters, digits, _ and -, at most 61, got %r. %s" % (name, _TAIL))
    refuse_outside_write_roots(os.path.join(folder, name + "_job.json"), "started")
    source = take(params, "file", default=None, kind=str)
    if source is not None:
        source = os.path.abspath(bpy.path.abspath(source))
        if not os.path.isfile(source) or not source.lower().endswith(".blend"):
            raise MifOpError("file is the .blend to start from, and %s is none. %s" % (source, _TAIL))
    threads = take_int(params, "threads", default=None)
    if threads is not None and not 1 <= threads <= 1024:
        raise MifOpError("threads is 1 to 1024, got %d. %s" % (threads, _TAIL))
    memory = take_float(params, "maxMemoryGB", default=None)
    go_on, whole = take_bool(params, "continueOnError", default=False), _job_whole(params)
    paths = _paths(folder, name)
    if os.path.isfile(paths["job"]):
        old = _job_status(folder, name)
        if old["running"]:
            raise MifOpError("the long job '%s' is still running in %s (jobId %s): stop it, or pass another name. %s"
                             % (name, folder, old["jobId"], _TAIL))
        if not take_bool(params, "overwrite", default=False):
            raise MifOpError("%s already holds a long job '%s' with %d finished round(s): resume goes on with it, another "
                             "name starts beside it, overwrite true replaces it. %s"
                             % (folder, name, old["roundsDone"], _TAIL))
        if source and os.path.dirname(source) == folder and re.fullmatch(re.escape(name) + r"_(r\d+|start)\.blend",
                                                                        os.path.basename(source)):
            raise MifOpError("file is one of the rounds overwrite would replace; pass another name. %s" % _TAIL)
    held = childproc.running()
    if len(held) >= childproc.max_jobs():
        raise MifOpError(childproc.busy_message("long_job", held) + " " + _TAIL)
    os.makedirs(folder, exist_ok=True)
    # A REPLACED JOB'S ROUNDS WOULD BE READ AS THIS ONE'S, so they go first: only files this op names itself
    for n in range(1, _MAX_ROUNDS + 1):
        old_files = [p for p in _round_paths(folder, name, n) if os.path.isfile(p)]
        if not old_files:
            break
        for p in old_files:
            os.remove(p)
    if source is None:
        source = paths["start"]
        try:
            bpy.ops.wm.save_as_mainfile(filepath=source, copy=True, check_existing=False)
        except RuntimeError as exc:
            raise MifOpError("could not write the copy of this session the job starts from (%s). %s" % (exc, _TAIL))
    here = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else folder
    stamp = "%s_%d_%03d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid(), int(time.time() * 1000) % 1000)
    out = _launch({"jobId": "longjob_" + stamp, "name": name, "saveDir": folder, "ops": ops, "until": until,
                   "rounds": rounds, "maxMinutes": minutes, "continueOnError": go_on, "startFile": source, "nextRound": 1,
                   "projectRoot": ops_common.PROJECT_ROOT_OVERRIDE or here, "threads": threads, "maxMemoryGB": memory,
                   "wholeResults": whole, "runPython": python_on}, source)
    out["files"] = dict(zip(("blend", "record"), _round_paths(folder, name, 1)))
    return out


def _job_resume(params):
    folder, name = _job_find(params)
    refuse_outside_write_roots(os.path.join(folder, name + "_job.json"), "started")
    old = _job_status(folder, name)
    if old["running"]:
        raise MifOpError("the job is still running (round %s). %s" % (old.get("round"), _TAIL))
    spec, done = _read(_paths(folder, name)["job"]), old["roundsDone"]
    rounds, minutes = _limits(params, spec)
    if rounds is not None and done >= rounds:
        raise MifOpError("all %d rounds are done already; pass a higher rounds to go on. %s" % (done, _TAIL))
    python_on = _allow(spec["ops"] + ([spec["until"]] if spec.get("until") else []))
    blend = _round_paths(folder, name, done)[0] if done else spec["startFile"]
    if not os.path.isfile(blend):
        raise MifOpError("%s is gone, so there is nothing to go on from. %s" % (blend, _TAIL))
    spec.update(rounds=rounds, maxMinutes=minutes, nextRound=done + 1, runPython=python_on)
    return dict(_launch(spec, blend), roundsDone=done)


def _job_stop(params):
    folder, name = _job_find(params)
    before = _job_status(folder, name)
    if not before["running"]:
        return dict(before, note="it was not running; nothing was stopped")
    paths, later = _paths(folder, name), take_bool(params, "atRoundEnd", default=False)
    if later:
        _write(paths["stop"], {"now": False})
        return dict(_job_status(folder, name), note="it ends when the round it is in is finished and saved")
    state, handle = _read(paths["state"]) or {}, _POPEN.get(before["jobId"])
    if _alive(state):
        pid = state["pid"]
    elif handle is not None and handle[0].poll() is None:
        pid = handle[0].pid
    else:
        _write(paths["stop"], {"now": False})
        raise MifOpError("the job is still starting and its process is not known to this Blender: it was asked to stop after "
                         "its first round. Ask again in a moment to end it at once.")
    _write(paths["stop"], {"now": True})
    childproc.kill_tree(pid)
    for _ in range(100):
        if handle[0].poll() is not None if handle is not None else not childproc.alive(pid):
            break
        time.sleep(0.1)
    return _job_status(folder, name)


def _job_list():
    rows = []
    for f in sorted(os.listdir(_INDEX)) if os.path.isdir(_INDEX) else []:
        row = _read(os.path.join(_INDEX, f)) if f.endswith(".json") else None
        if row and os.path.isfile(_paths(row["saveDir"], row["name"])["job"]):
            st = _job_status(row["saveDir"], row["name"])
            if st["jobId"] == f[:-5]:                     # not one a later job of the same name has replaced
                rows.append({k: st.get(k) for k in ("jobId", "name", "saveDir", "state", "roundsDone", "roundsAsked", "why")})
    return {"jobs": rows[-50:], "count": len(rows)}


def op_long_job(params):
    """Run the same ops again and again in a second Blender, saving the scene and a record after every round, so a long job
    can be stopped, or crash, and go on from its last saved round.

    action: start (default when ops is given) | status | stop | resume | list.
    start:
      ops (list)            one round's work, as batch takes it: [{op, params}]. "$round" as a whole value is the round's
                            number, "{round}" inside text its three digits (001) - a seed or a file name per round
      rounds (int), maxMinutes (float)   the end: how many rounds, a time box read after each round, or both
      until {op, params, path, atLeast | atMost | equals}   run after each round; the job ends when the value at path fits
      saveDir (str)         where the files go: <name>_r001.blend and <name>_r001.json for each round
      name (str)            default "job"
      file (str)            a .blend to start from; default a copy of this session as it is now
      continueOnError       keep a round in which an op failed (default: the job ends there and that round is not kept)
      results               short (each reply's plain values in the record, default) | all
      threads, maxMemoryGB  for the second Blender
      overwrite             replace a finished job of the same name
    status, stop, resume: jobId, or saveDir and name (another Blender can ask later too). stop ends it at once and loses only
    the round it is in; atRoundEnd true lets that round finish. resume goes on after the last saved round, and may raise
    rounds or maxMinutes (its clock starts again). This session is never changed: open a round's file to go on with it.
    An op that would start a background job of its own (bake_texture_set) needs outOfProcess false in a round.
    """
    reject_unknown(params, _KEYS, "long_job", {
        "budgetSeconds": "maxMinutes is the time box here", "previewId": "a long job has no preview: it works on a copy"})
    action = str(take(params, "action", default="start" if params.get("ops") is not None else "status", kind=str)).lower()
    if action == "start":
        return _job_start(params)
    if action not in _ACTION_KEYS:
        raise MifOpError("action is start, status, stop, resume or list, got %r. %s" % (params.get("action"), _TAIL))
    stray = sorted({k for k in params if params[k] is not None} - {"action"} - _ACTION_KEYS[action])
    if stray:
        raise MifOpError("%s takes no %s. Nothing was changed." % (action, ", ".join(stray)))
    if action == "list":
        return _job_list()
    if action == "status":
        return _job_status(*_job_find(params), whole=_job_whole(params))
    return _job_resume(params) if action == "resume" else _job_stop(params)


OPS = {"long_job": op_long_job}
