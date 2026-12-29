# Copyright 2026 Mifsopo. All Rights Reserved.
"""ComfyUI on the person's own machine: no key, no charge (github.com/comfyanonymous/ComfyUI, server.py, execution.py and
comfy_extras/nodes_save_3d.py of 0.50.0, read 2026-12-25).

The person names a WORKFLOW: a graph saved with ComfyUI's File > Export (API), which makes a model from a prompt or an
image and ends in a node that saves a mesh (Save 3D Model). This adapter puts the prompt, the image and the seed into it
and changes nothing else; which model runs, its size, texture and face count are the workflow's own.
  GET  /system_stats         asked first, so a server that is not running is refused before anything is recorded.
  POST /upload/image         multipart: image, overwrite true. {"name", "subfolder", "type"}.
  POST /prompt               {"prompt": graph, "client_id"}. {"prompt_id", "number", "node_errors"}; a graph it will not run
                             answers 400 {"error": {"type", "message", "details"}, "node_errors"}.
  GET  /history/{prompt_id}  {} until it ended, then {id: {"outputs": {node: {key: [{"filename", "subfolder", "type"}]}},
                             "status": {"status_str": success | error, "completed", "messages": [[event, data], ...]}}}.
  GET  /queue                {"queue_running": [[number, id, ...]], "queue_pending": [...]}.
  GET  /view?filename=&subfolder=&type=     the file.

WHERE. MIF_GEN3D_COMFYUI_URL (default http://127.0.0.1:8188). A server that is not on this machine is refused unless the
person also sets MIF_GEN3D_COMFYUI_REMOTE=1: the prompt and the image go there. MIF_GEN3D_COMFYUI_WORKFLOW names the
workflow used when a request names none.

WHERE THE PROMPT GOES. In order: the node option prompt_node names ("6", or "6.text" for one input); every input that holds
the text %prompt%; the only node titled prompt or positive prompt; the only CLIPTextEncode node. The image: image_node,
%image%, the only node titled image, the only LoadImage node. Two candidates are refused by name, never guessed between.
A seed goes in every seed or noise_seed input that holds a number.

ComfyUI's paid API nodes need a Comfy account token in the request; none is ever sent, so such a node fails there and
charges nothing.
"""
import hashlib
import ipaddress
import json
import os
import urllib.parse
import uuid

from .. import core
from .base import Provider, Refused, answer_error

DEFAULT_URL = "http://127.0.0.1:8188"
URL_ENV, REMOTE_ENV, WORKFLOW_ENV = ("MIF_GEN3D_COMFYUI_URL", "MIF_GEN3D_COMFYUI_REMOTE", "MIF_GEN3D_COMFYUI_WORKFLOW")
MESHES = (".glb", ".gltf", ".fbx")            # what gen3d_import takes
OTHER_MODELS = (".obj", ".stl", ".ply", ".usdz", ".splat", ".spz", ".ksplat")
MAX_WORKFLOW = 8 * 1024 * 1024
_SLOTS = {"prompt": ("text", ("prompt", "positive prompt"), "CLIPTextEncode"),
          "image": ("image", ("image", "input image"), "LoadImage")}


def is_local(host):
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def base_url():
    """The server's address without a trailing slash. Raises Refused for one this adapter will not talk to."""
    raw = (os.environ.get(URL_ENV) or DEFAULT_URL).strip().rstrip("/")
    try:
        p = urllib.parse.urlsplit(raw)
        host, _port = p.hostname, p.port
    except ValueError:
        p, host = None, None
    if p is None or p.scheme not in ("http", "https") or not host or p.username or p.password or p.query or p.fragment:
        raise Refused("%s must be an address like %s (no user name, password or query)" % (URL_ENV, DEFAULT_URL))
    if not is_local(host) and (os.environ.get(REMOTE_ENV) or "").strip().lower() not in ("1", "true", "yes", "on"):
        raise Refused("%s names %s, which is not this machine: the prompt and the image would be sent there. The person "
                      "allows it by setting %s=1" % (URL_ENV, host, REMOTE_ENV))
    return raw


def read_workflow(path):
    """(graph, absolute path, sha256 of the file). Raises Refused."""
    p = os.path.abspath(os.path.expanduser(path.strip()))
    try:
        if os.path.getsize(p) > MAX_WORKFLOW:
            raise Refused("the workflow %s is over %d MB" % (p, MAX_WORKFLOW // 1048576))
        with open(p, "rb") as fh:
            raw = fh.read()
    except OSError:
        raise Refused("no such workflow file: %s" % p) from None
    try:
        graph = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError):
        raise Refused("the workflow %s is not JSON" % p) from None
    if isinstance(graph, dict) and isinstance(graph.get("nodes"), list):
        raise Refused("the workflow %s is the editor's own format, which the server does not run: save it again with "
                      "File > Export (API) in ComfyUI" % p)
    if isinstance(graph, dict) and set(graph) == {"prompt"} and isinstance(graph["prompt"], dict):
        graph = graph["prompt"]
    if not isinstance(graph, dict) or not graph or not all(
            isinstance(n, dict) and isinstance(n.get("class_type"), str) and isinstance(n.get("inputs"), dict)
            for n in graph.values()):
        raise Refused("the workflow %s is not an API-format graph (node id: {class_type, inputs})" % p)
    return graph, p, hashlib.sha256(raw).hexdigest()


def _label(graph, nid):
    title = (graph[nid].get("_meta") or {}).get("title") if isinstance(graph[nid].get("_meta"), dict) else None
    return "%s (%s%s)" % (nid, graph[nid]["class_type"], ", %r" % title if title else "")


def place(graph, what, value, named=None):
    """Put value where the graph takes its prompt or image. Returns the inputs written, as "node.input"."""
    field, titles, kind = _SLOTS[what]
    if named:
        nid, _, key = str(named).partition(".")
        key = key or field
        if nid not in graph:
            raise Refused("%s_node names node %r; the workflow has %s" % (what, nid, ", ".join(
                _label(graph, n) for n in list(graph)[:20])))
        if key not in graph[nid]["inputs"]:
            raise Refused("node %s has no input %r; its inputs are %s (name one as %s.<input>)"
                          % (_label(graph, nid), key, sorted(graph[nid]["inputs"]), nid))
        graph[nid]["inputs"][key] = value
        return ["%s.%s" % (nid, key)]
    mark, wrote = "%%%s%%" % what, []
    for nid, node in graph.items():
        for key, v in node["inputs"].items():
            if isinstance(v, str) and mark in v:
                node["inputs"][key] = v.replace(mark, value)
                wrote.append("%s.%s" % (nid, key))
    if wrote:
        return wrote
    can = [n for n in graph if isinstance(graph[n]["inputs"].get(field), str)]
    titled = [n for n in can if str((graph[n].get("_meta") or {}).get("title", "")).strip().lower() in titles]
    typed = [n for n in can if graph[n]["class_type"] == kind]
    for found in (titled, typed):
        if len(found) == 1:
            graph[found[0]]["inputs"][field] = value
            return ["%s.%s" % (found[0], field)]
        if found:
            raise Refused("the workflow has %d places for the %s: %s. Name one with option %s_node, or write %s into the "
                          "right one" % (len(found), what, ", ".join(_label(graph, n) for n in found), what, mark))
    raise Refused("the workflow has no place for the %s: no input holds %s and it has no %s node with its own text. Name "
                  "the node with option %s_node" % (what, mark, kind, what))


def place_seed(graph, seed):
    wrote = []
    for nid, node in graph.items():
        for key in ("seed", "noise_seed"):
            if isinstance(node["inputs"].get(key), int) and not isinstance(node["inputs"][key], bool):
                node["inputs"][key] = seed
                wrote.append("%s.%s" % (nid, key))
    if not wrote:
        raise Refused("the workflow has no seed input that holds a number")
    return wrote


def result_files(outputs, base):
    """([{name, url, kind}], [other model names]) of every file the graph's nodes answered, meshes first."""
    rows, others, seen = [], [], set()

    def add(name, sub, kind):
        ext = os.path.splitext(name)[1].lower()
        if ext in OTHER_MODELS:
            others.append(name)
        if ext not in MESHES + tuple(core.IMAGE_TYPES) or (name, sub, kind) in seen:
            return
        seen.add((name, sub, kind))
        rows.append({"name": os.path.basename(name), "kind": "mesh" if ext in MESHES else "image", "url": "%s/view?%s" % (
            base, urllib.parse.urlencode({"filename": name, "subfolder": sub, "type": kind}))})

    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get("filename"), str):
                add(v["filename"], str(v.get("subfolder") or ""), str(v.get("type") or "output"))
            return
        if isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str) and os.path.splitext(v)[1].lower() in MESHES and "://" not in v:
            sub, name = os.path.split(v.replace("\\", "/"))        # an older preview node answers a path under output
            if not os.path.isabs(v) and ":" not in v:
                add(name, sub, "output")

    for node in (outputs or {}).values():
        for v in (node or {}).values() if isinstance(node, dict) else ():
            walk(v)
    rows.sort(key=lambda r: (r["kind"] != "mesh", not r["name"].lower().endswith(".glb")))
    used = set()
    for r in rows:                                                  # two nodes may save the same file name
        stem, ext = os.path.splitext(r["name"])
        n = 2
        while r["name"].lower() in used:
            r["name"], n = "%s_%d%s" % (stem, n, ext), n + 1
        used.add(r["name"].lower())
    return rows, others


class ComfyUI(Provider):
    name = "comfyui"
    title = "ComfyUI (your own server)"
    key_lines = 0
    local = True
    docs = "https://github.com/comfyanonymous/ComfyUI"
    read_on = "2026-12-25"
    usd_basis = "it runs on your own machine: no key and no charge"
    modes = ("text", "image")
    max_image_bytes = 50 * 1024 * 1024
    options = {
        "workflow": ("str", None, "path to the workflow, saved in ComfyUI with File > Export (API); default "
                                  "MIF_GEN3D_COMFYUI_WORKFLOW"),
        "prompt_node": ("str", None, "the node that takes the prompt: its id, or id.input"),
        "image_node": ("str", None, "the node that takes the image: its id, or id.input"),
    }
    licence = {"any": {"owner": "set by the models the workflow loads", "attribution": None,
                       "says": "ComfyUI sets no terms for what it makes. The licence is that of the models the workflow "
                               "loads, and some limit commercial use or a region (Tencent's Hunyuan3D community licence "
                               "does): read each model's own licence before selling anything made here.",
                       "url": None}}
    training = "Nothing is sent to a service: the prompt and the image go to your own ComfyUI server only."
    result_expiry = "none: the file stays in ComfyUI's output folder"

    def licence_for(self, tier):
        return dict(self.licence["any"], tier="any", provider=self.name, readOn=self.read_on)

    def server(self):
        """What gen3d_status shows beside the row: the address, or why it is refused."""
        try:
            return {"server": base_url(), "workflow": (os.environ.get(WORKFLOW_ENV) or "").strip() or None}
        except Refused as exc:
            return {"server": None, "serverProblem": str(exc)}

    def _graph(self, canon, image_name):
        opts = canon["options"]
        graph, _p, sha = read_workflow(opts["workflow"])
        if canon.get("workflowSha256") not in (None, sha):
            raise Refused("the workflow %s changed since the estimate; estimate again" % opts["workflow"])
        wrote = {}
        if "prompt" in canon:
            wrote["prompt"] = place(graph, "prompt", canon["prompt"], opts.get("prompt_node"))
        if canon["mode"] == "image":
            wrote["image"] = place(graph, "image", image_name, opts.get("image_node"))
        if "seed" in canon:
            wrote["seed"] = place_seed(graph, canon["seed"])
        return graph, sha, wrote

    def finish(self, canon):
        base_url()
        opts = canon["options"]
        for k, v in opts.items():
            if not isinstance(v, str) or not v.strip():
                raise Refused("option %s is text" % k)
        for k in ("faceTarget", "topology"):
            if k in canon:
                raise Refused("the workflow decides the %s; set it in the workflow" % k)
        if canon["pbr"] or not canon["texture"]:
            raise Refused("the workflow decides the texture and its maps; leave texture and pbr out")
        path = (opts.get("workflow") or os.environ.get(WORKFLOW_ENV) or "").strip()
        if not path:
            raise Refused("name the workflow in options.workflow (or %s): a graph saved in ComfyUI with File > Export "
                          "(API) that ends in a node saving a mesh" % WORKFLOW_ENV)
        opts["workflow"] = os.path.abspath(os.path.expanduser(path))
        _g, sha, wrote = self._graph(canon, "image.png")           # every place is found now, not after the confirm
        canon["workflowSha256"], canon["placed"] = sha, wrote

    def stages(self, canon):
        return [{"stage": "workflow", "credits": 0, "what": "runs %s on your own ComfyUI server at %s: no charge"
                 % (os.path.basename(canon["options"]["workflow"]), base_url())}]

    def headers(self, key, json_body=True):
        return {"Content-Type": "application/json"} if json_body else {}

    def ready(self, canon):
        """None when the server answers, else why not. Asked by gen3d_submit before the job is recorded."""
        try:
            base = base_url()
            status, _h, raw = core.call("GET", base + "/system_stats", {}, timeout=10.0)
        except Refused as exc:
            return str(exc)
        except core.SendLost as exc:
            return "no ComfyUI server answers at %s (%s): start ComfyUI, or name its address in %s" % (base, exc, URL_ENV)
        doc = core.json_body(raw)
        if status != 200 or not isinstance(doc, dict) or not isinstance(doc.get("system"), dict):
            return "%s answers, but not as ComfyUI does (HTTP %s on /system_stats)" % (base, status)
        return None

    def submit(self, canon, stage_index, image, prior, key):
        base, name = base_url(), "image.png"
        if canon["mode"] == "image":
            data, ctype = image
            ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[ctype]
            up = "mifbridge_%s.%s" % (hashlib.sha256(data).hexdigest()[:20], ext)
            body, mp = core.multipart({"overwrite": "true"}, [("image", up, ctype, data)])
            status, _h, raw = core.call("POST", base + "/upload/image", {"Content-Type": mp}, body)
            doc = core.json_body(raw)
            if status != 200 or not isinstance(doc, dict) or not isinstance(doc.get("name"), str):
                raise Refused(answer_error("ComfyUI's image upload", status, doc, raw))
            name = "%s/%s" % (doc["subfolder"], doc["name"]) if doc.get("subfolder") else doc["name"]
        graph, _sha, _wrote = self._graph(canon, name)
        status, _h, raw = core.call("POST", base + "/prompt", self.headers(key), json.dumps(
            {"prompt": graph, "client_id": uuid.uuid4().hex}).encode("utf-8"))
        doc = core.json_body(raw)
        if status != 200 or not isinstance(doc, dict) or not isinstance(doc.get("prompt_id"), str):
            raise Refused(answer_error("ComfyUI", status, doc, raw))
        return {"providerJob": doc["prompt_id"]}

    def poll(self, stage, provider_job, key):
        base = base_url()
        status, _h, raw = core.call("GET", "%s/history/%s" % (base, provider_job), {})
        doc = core.json_body(raw)
        if status != 200 or not isinstance(doc, dict):
            return {"state": None, "error": answer_error("ComfyUI", status, doc, raw), "readFailed": True}
        row = doc.get(provider_job)
        if not isinstance(row, dict):
            return self._waiting(base, provider_job)
        st = row.get("status") if isinstance(row.get("status"), dict) else {}
        word = st.get("status_str")
        out = {"providerState": word, "charged": False, "creditsCharged": 0}
        events = [m for m in st.get("messages") or [] if isinstance(m, list) and len(m) == 2 and isinstance(m[1], dict)]
        if word != "success":
            stopped = any(m[0] == "execution_interrupted" for m in events)
            err = next((m[1] for m in events if m[0] == "execution_error"), {})
            why = "node %s (%s): %s: %s" % (err.get("node_id"), err.get("node_type"), err.get("exception_type"), str(
                err.get("exception_message") or "").strip()) if err else "the run ended as %r" % (word,)
            return dict(out, state="canceled" if stopped else "failed",
                        error="the run was stopped in ComfyUI" if stopped else core.redact(why)[:600])
        files, others = result_files(row.get("outputs"), base)
        if not any(f["kind"] == "mesh" for f in files):
            return dict(out, state="failed", error="the workflow ran and saved no .glb, .gltf or .fbx%s: end it in a node "
                        "that saves one (Save 3D Model)" % (" (it saved %s)" % ", ".join(others[:5]) if others else ""))
        return dict(out, state="succeeded", files=files)

    def _waiting(self, base, provider_job):
        status, _h, raw = core.call("GET", base + "/queue", {})
        doc = core.json_body(raw)
        if status != 200 or not isinstance(doc, dict):
            return {"state": None, "error": answer_error("ComfyUI", status, doc, raw), "readFailed": True}
        for key, state in (("queue_running", "running"), ("queue_pending", "queued")):
            if any(isinstance(q, list) and provider_job in q[:2] for q in doc.get(key) or []):
                return {"state": state, "providerState": key}
        # It may have ended between the two reads: the history is asked once more before saying it is gone.
        status, _h, raw = core.call("GET", "%s/history/%s" % (base, provider_job), {})
        if isinstance(core.json_body(raw), dict) and provider_job in core.json_body(raw):
            return {"state": "running", "providerState": "ended just now"}
        return {"state": "failed", "providerState": "gone", "charged": False,
                "error": "ComfyUI at %s knows no run %s: it was restarted or its history was cleared" % (base, provider_job)}


PROVIDER = ComfyUI()
