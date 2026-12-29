# Copyright 2026 Mifsopo. All Rights Reserved.
"""Compare two play readings per side. A hard limit needs no estimate of run-to-run noise."""
import json
import math
import os
import time

SIDES = ("server", "client")
NOTE = ("Desktop Studio is not a phone. Compare runs in the same window state. "
        "A missing margin leaves that comparison unjudged. A missing reading never passes.")


def _number(v):
    return type(v) is int or (type(v) is float and math.isfinite(v))


def _map(v):
    return v if isinstance(v, dict) else {}


def compare(figures, budget, baseline, margins):
    """Pure comparison. Each side has first and last maps. Limits and baselines apply to the higher reading."""
    rows = []
    for side in SIDES:
        pair = figures.get(side, {})
        first, last = pair.get("first", {}), pair.get("last", {})
        limits, previous, allowance = (d.get(side, {}) for d in (budget, baseline, margins))
        for name in sorted(set(first) | set(last) | set(limits) | set(previous) | set(allowance)):
            a, b = first.get(name), last.get(name)
            a = a if _number(a) and a >= 0 else None
            b = b if _number(b) and b >= 0 else None
            limit, old = limits.get(name), previous.get(name)
            m = allowance.get(name, {})
            regression, growth = m.get("regression"), m.get("growth")
            value = max((x for x in (a, b) if x is not None), default=None)
            delta = b - a if a is not None and b is not None else None
            why, checked = [], []
            if delta is None:
                why.append("not read")
            if value is not None and limit is not None:
                checked.append("budget")
                if value > limit:
                    why.append("over budget")
            if old is not None and regression is None:
                why.append("no regression margin")
            elif value is not None and old is not None:
                checked.append("regression")
                if value - old > regression:
                    why.append("regression")
            if growth is None:
                why.append("no growth margin")
            elif delta is not None:
                checked.append("growth")
                if delta > growth:
                    why.append("growth")
            failed = any(reason in why for reason in ("over budget", "regression", "growth"))
            rows.append({"figure": name, "side": side, "first": a, "last": b, "value": value,
                         "limit": limit, "baseline": old, "growth": delta, "growthMargin": growth,
                         "regressionMargin": regression, "checked": checked,
                         "over": True if failed else (False if checked and delta is not None else None), "why": why})
    return rows


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError("check the JSON file %s: %s" % (path, exc)) from exc
    if not isinstance(data, dict):
        raise ValueError("use a JSON object in %s" % path)
    return data


def _check(data, label, margins=False):
    if not isinstance(data, dict) or set(data) - set(SIDES):
        raise ValueError("%s needs server or client maps of figure names" % label)
    for side, values in data.items():
        if not isinstance(values, dict):
            raise ValueError("%s.%s needs a map of figure names" % (label, side))
        for name, v in values.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("give each figure in %s a name" % label)
            if margins:
                if not isinstance(v, dict) or not v or set(v) - {"regression", "growth"}:
                    raise ValueError("%s.%s.%s needs regression or growth margins" % (label, side, name))
                numbers = v.values()
            else:
                numbers = [v]
            if not all(_number(x) and x >= 0 for x in numbers):
                raise ValueError("use finite nonnegative numbers for %s.%s.%s" % (label, side, name))
    return data


def _merge(base, extra):
    result = {}
    for side in SIDES:
        result[side] = {k: dict(v) for k, v in base.get(side, {}).items()}
        for name, values in extra.get(side, {}).items():
            result[side].setdefault(name, {}).update(values)
    return result


def prepare(options, ping, seconds):
    options = {} if options is None else options
    keys = {"file", "baseline", "write_baseline", "margins", "calibrate"}
    if not isinstance(options, dict) or set(options) - keys:
        raise ValueError("budget takes file, baseline, write_baseline, margins and calibrate")
    for key in ("write_baseline", "calibrate"):
        if type(options.get(key, False)) is not bool:
            raise ValueError("budget.%s is true or false" % key)
    for key in ("file", "baseline"):
        if key in options and (not isinstance(options[key], str) or not options[key].strip()
                               or "\0" in options[key]):
            raise ValueError("give budget.%s a JSON file path" % key)
    path, write = options.get("baseline"), options.get("write_baseline", False)
    if write and not path:
        raise ValueError("give budget.baseline a path to write the baseline")
    place = {k: ping.get(k) for k in ("placeId", "placeName", "studioVersion")}
    if (type(place["placeId"]) is not int or place["placeId"] < 0
            or any(not isinstance(place[k], str) or not place[k].strip() for k in ("placeName", "studioVersion"))):
        raise ValueError("reconnect Studio to read the place and Studio version before measuring")
    limits = {}
    if "file" in options:
        limits = _check(_load(options["file"]), options["file"])
        if not any(limits.values()):
            raise ValueError("put at least one figure limit in %s" % options["file"])
        if path and os.path.normcase(os.path.realpath(path)) == os.path.normcase(os.path.realpath(options["file"])):
            raise ValueError("use separate files for the budget and baseline")
    saved = {}
    if path and (not write or os.path.lexists(path)):
        saved = _load(path)
        if (type(saved.get("placeId")) is not int or saved["placeId"] != place["placeId"]
                or saved.get("placeName") != place["placeName"]):
            raise ValueError("baseline %s belongs to another place or lacks its identity. Choose this place's baseline" % path)
        if not all(isinstance(saved.get(k), str) and saved[k] for k in ("studioVersion", "date")):
            raise ValueError("baseline %s needs its Studio version and date. Record a new baseline" % path)
        previous = _check(saved.get("figures"), path)
        if not all(previous.get(side) for side in SIDES):
            raise ValueError("baseline %s needs readings from both server and client" % path)
        if not _number(saved.get("seconds", seconds)) or saved.get("seconds", seconds) != seconds:
            raise ValueError("use the baseline's %s seconds between readings" % saved.get("seconds"))
    elif path and not os.path.isdir(os.path.dirname(os.path.abspath(path))):
        raise ValueError("create the baseline folder before measuring: %s" % os.path.dirname(os.path.abspath(path)))
    stored = _check(saved.get("margins", {}), "baseline margins", True)
    supplied = _check(options.get("margins", {}), "budget.margins", True)
    return {"place": place, "limits": limits, "baseline": saved.get("figures", {}), "saved": saved,
            "margins": _merge(stored, supplied), "supplied": supplied, "path": path, "write": write,
            "seconds": seconds, "calibrate": options.get("calibrate", False)}


def readings(r, nonce):
    """Take the two sides before the members judge replaces their raw answers."""
    clients = [c for c in r.get("clients") or [] if isinstance(c, dict) and c.get("nonce") == nonce
               and not c.get("partial")]
    client = clients[0] if len(clients) == 1 else {}
    figures = {}
    for side, report in (("server", r if r.get("nonce") == nonce else {}), ("client", client)):
        pair = _map(_map(report.get("members")).get("budget"))
        figures[side] = {"elapsed": pair.get("elapsed"), "complete": True}
        for key in ("first", "last"):
            values = dict(_map(pair.get(key)))
            if not any(_number(v) and v >= 0 for v in values.values()):
                figures[side]["complete"] = False
            if side == "client":
                frames = _map(_map(_map(client.get("frames")).get("budget")).get(key))
                for name in ("medianMs", "p95Ms", "maxMs", "meanMs"):
                    values[name] = frames.get(name) if frames.get("count") else None
            figures[side][key] = values
    return figures


def _fail(r, message):
    return dict(r, ok=False, error="%s; %s" % (r["error"], message) if r.get("error") else message)


def _write(r, settings, values, margins, runs):
    if not settings["write"] or not r.get("ok"):
        return r
    path = settings["path"]
    if not all(values.get(side) for side in SIDES):
        return _fail(r, "no complete readings on both sides. Run the scenario again before saving")
    doc = dict(settings["place"], date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               seconds=settings["seconds"], figures=values, margins=margins, runs=runs)
    try:
        # A queued test may have waited while somebody replaced the reference.
        if (os.path.lexists(path) and _load(path) != settings["saved"]) or (
                settings["saved"] and not os.path.lexists(path)):
            return _fail(r, "the baseline changed during play. Read it again before writing")
        from mif_roblox import domain_release
        domain_release._replace(path, doc)
        if _load(path) != doc:
            return _fail(r, "baseline read-back differs. Check %s before comparing again" % path)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        return _fail(r, "could not verify the baseline at %s. Check the file and folder: %s" % (path, exc))
    r["budget"]["baselineWritten"] = path
    return r


def finish(r, figures, settings):
    rows = compare(figures, settings["limits"], settings["baseline"], settings["margins"])
    failed = ["%s.%s (%s)" % (x["side"], x["figure"], ", ".join(
        w for w in x["why"] if w in ("over budget", "regression", "growth"))) for x in rows if x["over"]]
    unread = ["%s.%s" % (x["side"], x["figure"]) for x in rows if "not read" in x["why"]]
    judged = sum(x["over"] is not None for x in rows)
    report = {"rows": rows, "failed": failed, "notRead": unread, "judged": judged, "note": NOTE,
              "seconds": settings["seconds"], "elapsed": {s: figures[s]["elapsed"] for s in SIDES},
              "place": settings["place"], "passed": None}
    out = dict(r, budget=report)
    if failed:
        report["passed"] = False
        out = _fail(out, "over budget or margin: " + ", ".join(failed))
    if r.get("budgetPlace") != settings["place"]:
        return _fail(out, "the measured place or Studio version changed or was missing. Reconnect and rerun the probe")
    members = r.get("members") or {}
    bad = [x.get("i") for key in ("steps", "watches", "causes") for x in members.get(key) or []
           if x.get("ok") is not True]
    if bad or members.get("missing") or not members.get("trusted"):
        return _fail(out, "check the plan and rerun it. Failed steps %s, missing %s, trusted %s" % (
            bad, members.get("missing"), members.get("trusted")))
    values = {s: {} for s in SIDES}
    for x in rows:
        if x["growth"] is not None:
            values[x["side"]][x["figure"]] = x["value"]
    for side in SIDES:
        elapsed = figures[side]["elapsed"]
        if (not figures[side]["complete"] or not values[side] or not _number(elapsed)
                or elapsed < settings["seconds"]):
            out = _fail(out, "%s did not report two complete readings far enough apart. "
                        "Install the current plugin, restart Studio and rerun the probe" % side)
    if not out.get("ok"):
        return out
    requested_missing = [x for x in rows if "not read" in x["why"] and (
        x["limit"] is not None or x["baseline"] is not None or x["growthMargin"] is not None)]
    if requested_missing:
        return _fail(out, "requested figures were not read: %s. Check availability on each side" %
                     ", ".join("%s.%s" % (x["side"], x["figure"]) for x in requested_missing))
    if judged:
        report["passed"] = True
    return _write(out, settings, values, settings["margins"], 1)


def calibrate(settings, probe):
    """Measure five unchanged runs. Only a complete series can supply a margin."""
    series, runs = {}, []
    for _ in range(5):
        result = probe()
        report = result.get("budget") or {}
        runs.append({"run": result.get("run"), "ok": result.get("ok"), "error": result.get("error"),
                     "windowState": (result.get("frameWindow") or {}).get("windowState")})
        if not result.get("ok"):
            return dict(result, calibrationRuns=runs)
        if report.get("place") != settings["place"] or runs[-1]["windowState"] != runs[0]["windowState"]:
            return _fail(dict(result, calibrationRuns=runs), "place, Studio or window state changed. Repeat the five runs")
        for row in report.get("rows") or []:
            if row["growth"] is not None:
                series.setdefault((row["side"], row["figure"]), []).append((row["value"], row["growth"]))
    spread, values = {s: {} for s in SIDES}, {s: {} for s in SIDES}
    for (side, name), samples in series.items():
        if len(samples) == 5:
            peaks, changes = zip(*samples)
            spread[side][name] = {"regression": max(peaks) - min(peaks), "growth": max(map(abs, changes))}
            values[side][name] = peaks[-1]
    out = dict(result, calibrationRuns=runs)
    out["budget"]["spread"] = spread
    if not all(values.values()):
        return _fail(out, "no complete five-run series on both sides. Check the readings and repeat calibration")
    margins = _merge(spread, settings["supplied"])
    return _write(out, settings, values, margins, 5)
