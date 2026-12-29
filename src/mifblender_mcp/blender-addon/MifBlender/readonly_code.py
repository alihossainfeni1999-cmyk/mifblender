"""Does a run_python script only READ the scene? Judged from its source, before it runs.

WHY. Every run_python call pushed an undo step, so `undo {steps: 1}` after an edit and a measurement took back the
measurement and left the edit (found 2026-12-07). Blender offers Python no way to ask "did this change anything" - its
undo step is pushed whatever happened, a custom property written from Python tags nothing, and comparing the whole file
costs more than the call. So the code itself is read, and only a script whose EVERY statement is known to write nothing
counts as a read.

THE BIAS IS ONE WAY. "Not known to be a read" pushes a step, as always: a step too many costs one undo, a step missing
loses a write at the next undo. So this is a list of what is allowed - names, methods, modules - and everything else (an
unknown function, an attribute written, bpy.ops, setattr, exec, a class) answers False. No attempt is made to be clever:
a read it does not recognise is only listed as a step, as before.
"""
import ast

# Builtins that write nothing they are handed. map and filter are not here: they call what they are given.
_BUILTINS = frozenset(
    "abs all any ascii bin bool bytes bytearray callable chr complex dict dir divmod enumerate float format frozenset "
    "getattr hasattr hash hex id int isinstance issubclass iter len list max min next oct ord print range repr "
    "reversed round set slice sorted str sum tuple type vars zip "
    "Exception ValueError TypeError RuntimeError KeyError IndexError AttributeError StopIteration AssertionError".split())
# Builtins whose result is a new object holding nothing of the scene's memory, so writing INTO that object is private.
_FRESH_BUILTINS = frozenset("abs bool bytes bytearray dict float frozenset int len list range round set sorted str sum "
                            "tuple".split())
# Modules whose functions leave the scene alone, whatever they are called with (a file they write is not the scene).
_MODULES = frozenset(("math", "cmath", "json", "re", "time", "datetime", "collections", "itertools", "functools",
                      "operator", "statistics", "random", "string", "textwrap", "fractions", "decimal", "hashlib",
                      "numpy", "mathutils", "os", "os.path", "sys", "io", "copy", "struct", "bisect", "heapq",
                      "mathutils.geometry", "mathutils.kdtree", "mathutils.bvhtree", "mathutils.noise", "bmesh", "bpy"))
# Every function of these; the rest by name in _CALLS. operator has setitem and iadd, functools has reduce.
_OPEN_MODULES = _MODULES - {"bpy", "bmesh", "os", "sys", "functools", "operator"}
# Functions that call a function handed to them by position.
_CALLERS = frozenset(("itertools.starmap", "itertools.accumulate", "itertools.takewhile", "itertools.dropwhile",
                      "itertools.filterfalse", "itertools.groupby", "numpy.vectorize", "numpy.apply_along_axis",
                      "numpy.frompyfunc", "numpy.fromfunction", "numpy.piecewise", "numpy.apply_over_axes",
                      "collections.defaultdict", "re.sub", "re.subn"))
_CALLS = frozenset(("bpy.path.abspath", "bpy.path.basename", "bpy.path.relpath", "bpy.context.evaluated_depsgraph_get",
                    "bpy.context.view_layer.update", "bmesh.new", "bmesh.from_edit_mesh", "os.getcwd", "os.getpid",
                    "os.listdir", "os.stat", "os.walk", "os.environ.get", "os.getenv", "sys.getsizeof",
                    "bpy.context.temp_override", "operator.itemgetter", "operator.attrgetter"))
_NOT_FRESH = frozenset(("numpy.asarray", "numpy.frombuffer", "numpy.ndarray", "numpy.asanyarray", "copy.copy",
                        "random.choice"))
# Methods that read, on anything: dict and bpy collection reads, string methods, mathutils' pure ones, Blender's queries.
_METHODS = frozenset(
    "get keys values items find index count split rsplit strip lstrip rstrip lower upper title replace startswith "
    "endswith join format zfill ljust rjust center partition splitlines encode decode isdigit isalpha "
    "to_translation to_quaternion to_euler to_scale to_matrix to_3x3 to_4x4 to_2d to_3d to_tuple to_axis_angle "
    "to_track_quat decompose inverted inverted_safe transposed adjugated determinant normalized conjugated dot cross "
    "lerp slerp angle angle_signed rotation_difference project reflect orthogonal "
    "foreach_get evaluated_get evaluated_depsgraph_get to_mesh_clear visible_get hide_get select_get indirect_only_get "
    "ray_cast closest_point_on_mesh find_nearest find_nearest_range find_n find_range overlap user_map is_property_set "
    "as_pointer evaluate evaluate_position range calc_area calc_perimeter calc_center_median calc_center_bounds "
    "calc_length calc_face_angle calc_volume weight path_from_id path_resolve "
    "tolist astype reshape ravel flatten mean std min max sum argmin argmax argsort any all round nonzero item "
    "isoformat strftime total_seconds group groups most_common elements union intersection difference issubset "
    "issuperset isdisjoint hexdigest digest read readline readlines close free ensure_lookup_table".split())
# Methods that change the thing they are called on - allowed only on an object this script made itself.
_LOCAL_METHODS = frozenset("append extend insert add update setdefault pop popitem remove discard clear sort reverse "
                           "appendleft popleft fill put balance write writelines".split())
# Scene values that are math types, whose .copy() is a new vector or matrix - an ID's .copy() is a new data-block.
_MATH_ATTRS = frozenset("matrix_world matrix_local matrix_basis matrix_parent_inverse matrix matrix_rest location scale "
                        "rotation_euler rotation_quaternion co co_local normal head tail head_local tail_local center "
                        "dimensions vector translation color uv no".split())


class _Writes(Exception):
    """Something here is not known to be a read."""


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None, None
    return node.id, ".".join(reversed(parts))


class _Reader:
    def __init__(self, tree, carried):
        self.tree, self.carried = tree, set(carried)
        self.modules, self.imported, self.functions, self.bindings = {}, {}, set(), {}
        self._collect()

    # ---- what every name is bound to, over the whole script (scopes are not told apart: that only refuses more)
    def _bind(self, target, value):
        if isinstance(target, ast.Name):
            self.bindings.setdefault(target.id, []).append(value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            same = isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts)
            for i, t in enumerate(target.elts):
                self._bind(t, value.elts[i] if same else None)
        elif isinstance(target, ast.Starred):
            self._bind(target.value, ast.List(elts=[], ctx=ast.Load()))

    def _collect(self):
        for mod in ("bpy", "bmesh", "mathutils", "math", "json", "os", "sys"):
            self.modules[mod] = mod                              # what run_python's namespace starts with
        for name in ("Vector", "Matrix", "Euler", "Quaternion", "Color"):
            self.imported[name] = "mathutils." + name
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.name not in _MODULES:
                        raise _Writes("import %s" % a.name)
                    self.modules[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(n, ast.ImportFrom):
                if n.level or n.module not in _MODULES:
                    raise _Writes("from %s import" % n.module)
                for a in n.names:
                    full = "%s.%s" % (n.module, a.name)
                    if a.name == "*":
                        raise _Writes("import *")
                    if full in _MODULES:
                        self.modules[a.asname or a.name] = full
                    else:
                        self.imported[a.asname or a.name] = full
            elif isinstance(n, (ast.FunctionDef, ast.Lambda)):
                args = n.args
                for a in args.posonlyargs + args.args + args.kwonlyargs + [x for x in (args.vararg, args.kwarg) if x]:
                    self.bindings.setdefault(a.arg, []).append(None)
                if isinstance(n, ast.FunctionDef):
                    if n.decorator_list:
                        raise _Writes("a decorator")
                    self.functions.add(n.name)
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    self._bind(t, n.value)
            elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)):
                self._bind(n.target, n.value)
            elif isinstance(n, (ast.For, ast.comprehension)):
                self._bind(n.target, None)
            elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                self._bind(n.optional_vars, None)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                self.bindings.setdefault(n.name, []).append(None)
        for name in list(self.modules) + list(self.imported) + list(self.functions):
            if name in self.bindings or name in self.carried:
                self.modules.pop(name, None)                     # rebound: no longer known
                self.imported.pop(name, None)
                self.functions.discard(name)

    def _full(self, node):
        """'bpy.context.view_layer.update' for a chain that starts at a known module or an imported name, else None."""
        root, rest = _dotted(node)
        if root is None:
            return None
        base = self.modules.get(root) or self.imported.get(root)
        return None if base is None else (base + "." + rest if rest else base)

    def _fresh(self, name):
        """Every binding of `name` is an object this script made."""
        values = self.bindings.get(name)
        return bool(values) and name not in self.carried and all(self._makes_new(v) for v in values)

    def _makes_new(self, v):
        if isinstance(v, (ast.Constant, ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp,
                          ast.GeneratorExp, ast.JoinedStr, ast.BinOp, ast.Compare)):
            return True                                          # an operator on two values answers a new one
        if isinstance(v, ast.IfExp):
            return self._makes_new(v.body) and self._makes_new(v.orelse)
        if isinstance(v, ast.Call):
            if isinstance(v.func, ast.Name) and v.func.id in _FRESH_BUILTINS and v.func.id not in self.bindings:
                return True
            if isinstance(v.func, ast.Attribute) and v.func.attr == "copy" and self._is_math(v.func.value):
                return True
            full = self._full(v.func)
            return (full is not None and full not in _NOT_FRESH
                    and (full == "bmesh.new" or full.rsplit(".", 1)[0] in _OPEN_MODULES
                         or full.split(".")[0] in ("mathutils", "numpy")))
        return False

    @staticmethod
    def _is_math(node):
        return isinstance(node, ast.Attribute) and node.attr in _MATH_ATTRS

    def _is_bmesh(self, node):
        """A chain rooted at a name bound only by bmesh.new(): geometry no data-block holds until to_mesh."""
        root = node
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        if not isinstance(root, ast.Name) or root.id in self.carried:
            return False
        values = self.bindings.get(root.id) or []
        return bool(values) and all(isinstance(v, ast.Call) and self._full(v.func) == "bmesh.new" for v in values)

    def _private(self, node):
        """An object this script made, or an entry of one of its own containers made by setdefault or defaultdict."""
        if isinstance(node, ast.Name):
            return self._fresh(node.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setdefault":
            return self._private(node.func.value) and len(node.args) == 2 and self._makes_new(node.args[1])
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and self._fresh(node.value.id):
            return all(isinstance(v, ast.Call) and self._full(v.func) == "collections.defaultdict"
                       for v in self.bindings[node.value.id])
        return False

    # ---- the walk
    def check(self):
        for n in ast.walk(self.tree):
            if isinstance(n, (ast.ClassDef, ast.AsyncFunctionDef, ast.Await)):
                raise _Writes(type(n).__name__)
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    self._target(t)
            elif isinstance(n, (ast.AnnAssign, ast.For, ast.comprehension)):
                self._target(n.target)
            elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                self._target(n.optional_vars)
            elif isinstance(n, ast.AugAssign):
                self._aug(n)
            elif isinstance(n, ast.Delete):
                for t in n.targets:
                    if not (isinstance(t, ast.Name) or (isinstance(t, ast.Subscript) and self._private(t.value))):
                        raise _Writes("del")
            elif isinstance(n, ast.Call):
                self._call(n)

    def _target(self, t):
        if isinstance(t, ast.Name):
            return
        if isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                self._target(e)
            return
        if isinstance(t, ast.Starred):
            return self._target(t.value)
        if isinstance(t, (ast.Subscript, ast.Attribute)) and self._private(t.value):
            return
        raise _Writes("an assignment to something this script did not make")

    def _aug(self, n):
        if isinstance(n.target, ast.Name):
            # `loc = obj.location; loc += v` WRITES THE OBJECT: a vector read off the scene adds in place
            if self._fresh(n.target.id):
                return
        elif isinstance(n.target, ast.Subscript) and self._private(n.target.value):
            number = isinstance(n.value, ast.Constant) or (
                isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == "len")
            if number and isinstance(n.op, (ast.Add, ast.Sub)):   # a vector takes no scalar + or -, so this is a count
                return
        raise _Writes("an in-place change")

    def _known_function(self, v):
        """A function handed over is called by somebody else (sorted(key=f) runs f), so it has to be one known here."""
        if isinstance(v, ast.Name):
            return v.id in self.functions or (v.id in _BUILTINS and v.id not in self.bindings and v.id not in self.carried)
        if isinstance(v, ast.Attribute):
            return v.attr in _METHODS                            # sorted(d, key=d.get)
        return isinstance(v, (ast.Lambda, ast.Constant)) or (
            isinstance(v, ast.Call) and self._full(v.func) in ("operator.itemgetter", "operator.attrgetter"))

    def _call(self, n):
        for kw in n.keywords:
            if (kw.arg in ("key", "default_factory", "func", "predicate", "default") or kw.arg is None) \
                    and not self._known_function(kw.value):
                raise _Writes("a function handed over that is not known")
        f = n.func
        if self._full(f) in _CALLERS:
            for a in n.args:
                if isinstance(a, ast.Attribute) and not self._known_function(a) or (
                        isinstance(a, ast.Name) and a.id not in self.bindings and not self._known_function(a)):
                    raise _Writes("a function handed over that is not known")
        if isinstance(f, ast.Name):
            if f.id in self.functions:
                return
            if f.id in _BUILTINS and f.id not in self.bindings and f.id not in self.carried:
                return
            full = self.imported.get(f.id)
            if full is not None and (full in _CALLS or full.rsplit(".", 1)[0] in _OPEN_MODULES):
                return
            raise _Writes("a call of %s" % f.id)
        if not isinstance(f, ast.Attribute):
            raise _Writes("a call of an expression")
        full = self._full(f)
        if full is not None:
            if full in _CALLS or full.startswith("os.path."):
                return
            if full.rsplit(".", 1)[0] in _OPEN_MODULES or full.split(".")[0] in ("mathutils", "numpy"):
                return
            if full.startswith("bmesh.ops."):
                if n.args and self._is_bmesh(n.args[0]):
                    return
                raise _Writes(full)
            if full.startswith("bpy.ops."):
                raise _Writes(full)
        if f.attr in _METHODS:
            return
        if f.attr == "copy" and (self._is_math(f.value) or self._private(f.value)):
            return
        if f.attr == "to_mesh" and not n.args and not self._is_bmesh(f.value):
            return                                               # Object.to_mesh(): a temporary; BMesh.to_mesh(me) writes
        if f.attr in _LOCAL_METHODS and self._private(f.value):
            return
        if f.attr != "to_mesh" and self._is_bmesh(f.value):
            return
        raise _Writes("a call of .%s" % f.attr)


def why_not_read(code, carried=()):
    """None when every statement of `code` is known to write nothing in the scene, else what is not."""
    try:
        reader = _Reader(ast.parse(code), carried)
        reader.check()
    except _Writes as exc:
        return str(exc) or "something not known to be a read"
    except (SyntaxError, ValueError, RecursionError) as exc:
        return "it does not parse (%s)" % type(exc).__name__
    return None


def only_reads(code, carried=()):
    return why_not_read(code, carried) is None
