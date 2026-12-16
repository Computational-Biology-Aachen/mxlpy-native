# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""mxl-solvers' op-tree conformance vectors through the compiled binding (MxlPy #296).

The vectors in tests/vendor/conformance are vendored from mxl-solvers (its
scripts/vendor.sh); their models (decay, conserved, growth, isomer) are written out here as
ctypes callbacks: a right-hand side, its Jacobian, the augmented sensitivity system and SET's
value functions with their gradients [d/dx, d/dp] per output. A vector with `models` uses
several structures at once (each with its own directions): a node starts in its `model`, a
`switch` op moves it to another, and every name resolves in the model current at its op,
as tests/test_op_tree.c does.
"""

from __future__ import annotations

import ctypes as ct
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import mxlpy_native

if TYPE_CHECKING:
    from collections.abc import Callable

VECTORS = sorted((Path(__file__).parent / "vendor" / "conformance").glob("*.json"))

_DP = ct.POINTER(ct.c_double)
_FN = ct.CFUNCTYPE(None, ct.c_int, ct.c_double, _DP, _DP, _DP)

OT = {"set": 0, "restart": 1, "integrate": 2, "steady": 3, "push": 4, "pop": 5, "emit": 6,
      "emit_state": 7, "discard": 8, "switch": 9}  # fmt: skip
OT_OK, OT_SKIPPED = 0, 1
OT_BAD_TREE = -102
OT_NODE_RECORD, OT_NODE_CHECKPOINT = 1, 2

Fn = "Callable[[int, float, Any, Any, Any], None]"


@dataclass
class Model:
    variables: list[str]
    parameters: list[str]
    rhs: Callable[..., None]
    jac: Callable[..., None] | None
    # d(rhs)/dp per direction parameter index -> list over states of fn(t, y, p)
    dfdp: dict[int, Callable[[float, Any, Any], list[float]]]
    jac_rows: Callable[[float, Any, Any], list[list[float]]]  # J[i][j] = df_i/dx_j
    fns: dict[str, tuple[Callable[..., None], Callable[..., None]]]
    link: list[float] = field(default_factory=list)
    # derived values by name, and all of them as (values, gradients [d/dx, d/dp], d/dt)
    derived: list[str] = field(default_factory=list)
    derived_fns: tuple[Callable[..., None], ...] = ()


def _decay() -> Model:
    def rhs(n: int, t: float, y: Any, f: Any, p: Any) -> None:  # noqa: ARG001
        f[0] = -p[0] * y[0]

    def jac(n: int, t: float, y: Any, j: Any, p: Any) -> None:  # noqa: ARG001
        j[0] = -p[0]

    def value(expr: Callable[[Any, Any], float], grad: list[float]) -> tuple[Any, Any]:
        def fn(n: int, t: float, y: Any, o: Any, p: Any) -> None:  # noqa: ARG001
            o[0] = expr(y, p)

        def g(n: int, t: float, y: Any, out: Any, p: Any) -> None:  # noqa: ARG001
            for i, v in enumerate(grad):
                out[i] = v

        return fn, g

    return Model(
        ["x"],
        ["k", "x0", "a"],
        rhs,
        jac,
        {0: lambda t, y, p: [-y[0]]},  # noqa: ARG005
        lambda t, y, p: [[-p[0]]],  # noqa: ARG005
        {
            "init": value(lambda y, p: p[1], [0, 0, 1, 0]),  # noqa: ARG005
            "double_k": value(lambda y, p: 2 * p[0], [0, 2, 0, 0]),  # noqa: ARG005
            "double_x": value(lambda y, p: 2 * y[0], [2, 0, 0, 0]),  # noqa: ARG005
            "a_from_k": value(lambda y, p: 3 * p[0], [0, 3, 0, 0]),  # noqa: ARG005
            "k_from_x": value(lambda y, p: y[0] / 4, [0.25, 0, 0, 0]),  # noqa: ARG005
        },
    )


def _conserved() -> Model:
    def rhs(n: int, t: float, y: Any, f: Any, p: Any) -> None:  # noqa: ARG001
        v = p[0] * y[0] - p[1] * y[1]
        f[0] = -v
        f[1] = v

    def jac(n: int, t: float, y: Any, j: Any, p: Any) -> None:  # noqa: ARG001
        j[0], j[1], j[2], j[3] = -p[0], p[0], p[1], -p[1]

    def init(n: int, t: float, y: Any, o: Any, p: Any) -> None:  # noqa: ARG001
        o[0], o[1] = p[2], p[3]

    def init_g(n: int, t: float, y: Any, out: Any, p: Any) -> None:  # noqa: ARG001
        for i, v in enumerate([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1]):
            out[i] = v

    return Model(
        ["A", "B"],
        ["kf", "kr", "A0", "B0"],
        rhs,
        jac,
        {0: lambda t, y, p: [-y[0], y[0]], 1: lambda t, y, p: [y[1], -y[1]]},  # noqa: ARG005
        lambda t, y, p: [[-p[0], p[1]], [p[0], -p[1]]],  # noqa: ARG005
        {"init": (init, init_g)},
        link=[1.0, 1.0],
    )


def _growth() -> Model:
    def rhs(n: int, t: float, y: Any, f: Any, p: Any) -> None:  # noqa: ARG001
        f[0] = p[0]

    return Model(["x"], ["r"], rhs, None, {0: lambda t, y, p: [1.0]}, lambda t, y, p: [[0.0]], {})  # noqa: ARG005


def _isomer() -> Model:
    # x <-> y, v = k x - r y; variables [y, x] (y first), p = [r, k, x0]; y + x is conserved
    def rhs(n: int, t: float, y: Any, f: Any, p: Any) -> None:  # noqa: ARG001
        v = p[1] * y[1] - p[0] * y[0]
        f[0] = v
        f[1] = -v

    def jac(n: int, t: float, y: Any, j: Any, p: Any) -> None:  # noqa: ARG001
        j[0], j[1], j[2], j[3] = -p[0], p[0], p[1], -p[1]

    def r_from_k(n: int, t: float, y: Any, o: Any, p: Any) -> None:  # noqa: ARG001
        o[0] = p[1] / 2

    def r_from_k_g(n: int, t: float, y: Any, out: Any, p: Any) -> None:  # noqa: ARG001
        for i, v in enumerate([0, 0, 0, 0.5, 0]):  # [dy, dx, dr, dk, dx0]
            out[i] = v

    return Model(
        ["y", "x"],
        ["r", "k", "x0"],
        rhs,
        jac,
        {0: lambda t, y, p: [-y[0], y[0]], 1: lambda t, y, p: [y[1], -y[1]]},  # noqa: ARG005
        lambda t, y, p: [[-p[0], p[1]], [p[0], -p[1]]],  # noqa: ARG005
        {"r_from_k": (r_from_k, r_from_k_g)},
        link=[1.0, 1.0],
    )


def _driven() -> Model:
    # x' = b cos(w t) - k x: reads time; derived drive = b cos(w t), drive_x = drive x
    def rhs(n: int, t: float, y: Any, f: Any, p: Any) -> None:  # noqa: ARG001
        f[0] = p[1] * math.cos(p[2] * t) - p[0] * y[0]

    def jac(n: int, t: float, y: Any, j: Any, p: Any) -> None:  # noqa: ARG001
        j[0] = -p[0]

    def derived(n: int, t: float, y: Any, o: Any, p: Any) -> None:  # noqa: ARG001
        o[0] = p[1] * math.cos(p[2] * t)
        o[1] = o[0] * y[0]

    def derived_g(n: int, t: float, y: Any, g: Any, p: Any) -> None:  # noqa: ARG001
        c, dw = math.cos(p[2] * t), -p[1] * t * math.sin(p[2] * t)
        # [dx, dk, db, dw] per output
        for i, v in enumerate([0, 0, c, dw, p[1] * c, 0, c * y[0], dw * y[0]]):
            g[i] = v

    def derived_dt(n: int, t: float, y: Any, o: Any, p: Any) -> None:  # noqa: ARG001
        o[0] = -p[1] * p[2] * math.sin(p[2] * t)
        o[1] = o[0] * y[0]

    return Model(
        ["x"],
        ["k", "b", "w"],
        rhs,
        jac,
        {
            0: lambda t, y, p: [-y[0]],  # noqa: ARG005
            1: lambda t, y, p: [math.cos(p[2] * t)],  # noqa: ARG005
            2: lambda t, y, p: [-p[1] * t * math.sin(p[2] * t)],  # noqa: ARG005
        },
        lambda t, y, p: [[-p[0]]],  # noqa: ARG005
        {},
        derived=["drive", "drive_x"],
        derived_fns=(derived, derived_g, derived_dt),
    )


def _separable() -> Model:
    # x' = -k x^2 (1 + b sin(w t))
    def rhs(n: int, t: float, y: Any, f: Any, p: Any) -> None:  # noqa: ARG001
        f[0] = -p[0] * y[0] ** 2 * (1 + p[1] * math.sin(p[2] * t))

    return Model(
        ["x"],
        ["k", "b", "w"],
        rhs,
        None,
        {
            0: lambda t, y, p: [-(y[0] ** 2) * (1 + p[1] * math.sin(p[2] * t))],
            1: lambda t, y, p: [-p[0] * y[0] ** 2 * math.sin(p[2] * t)],
            2: lambda t, y, p: [-p[0] * y[0] ** 2 * p[1] * t * math.cos(p[2] * t)],
        },
        lambda t, y, p: [[-2 * p[0] * y[0] * (1 + p[1] * math.sin(p[2] * t))]],
        {},
    )


MODELS = {
    "decay": _decay,
    "conserved": _conserved,
    "growth": _growth,
    "isomer": _isomer,
    "driven": _driven,
    "separable": _separable,
}


def _augmented(m: Model, dir_par: list[int]) -> Callable[..., None]:
    """Sensitivity RHS: direction j carries d/d(dir_par[j]) (S(0) = 0) or, past them, a
    state-seeded direction (no parameter term)."""
    n_y = len(m.variables)

    def aug(n_total: int, t: float, z: Any, out: Any, p: Any) -> None:
        m.rhs(n_y, t, z, out, p)
        jrows = m.jac_rows(t, z, p)
        for j in range(n_total // n_y - 1):
            s = [z[n_y * (1 + j) + i] for i in range(n_y)]
            extra = (
                m.dfdp[dir_par[j]](t, z, p) if j < len(dir_par) and dir_par[j] in m.dfdp else None
            )
            for i in range(n_y):
                v = sum(jrows[i][a] * s[a] for a in range(n_y))
                if extra is not None:
                    v += extra[i]
                out[n_y * (1 + j) + i] = v

    return aug


def _ints(values: list[int]) -> ct.Array:
    return (ct.c_int * max(len(values), 1))(*values)


def _doubles(values: list[float]) -> ct.Array:
    return (ct.c_double * max(len(values), 1))(*values)


@dataclass
class Wire:
    parent: list[int] = field(default_factory=list)
    node_model: list[int] = field(default_factory=list)  # start model of each node
    end_model: list[int] = field(default_factory=list)
    flags: list[int] = field(default_factory=list)
    op_start: list[int] = field(default_factory=list)
    op_count: list[int] = field(default_factory=list)
    op_code: list[int] = field(default_factory=list)
    op_model: list[int] = field(default_factory=list)  # the model each op runs in
    op_iarg: list[int] = field(default_factory=list)
    op_darg: list[int] = field(default_factory=list)
    iargs: list[int] = field(default_factory=list)
    dargs: list[float] = field(default_factory=list)


def _names(m: Model) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    return (
        {n: i for i, n in enumerate(m.variables)},
        {n: i for i, n in enumerate(m.parameters)},
        {n: i for i, n in enumerate(m.fns)},
    )


def _encode_op(w: Wire, op: dict[str, Any], m: Model, model_idx: dict[str, int]) -> int | None:
    """Lowers one op in model m; returns the model index a switch moves to (else None)."""
    var, par, fn_idx = _names(m)
    kind = op["op"]
    w.op_code.append(OT[kind])
    w.op_iarg.append(len(w.iargs))
    w.op_darg.append(len(w.dargs))
    if kind == "set":
        w.iargs += [fn_idx.get(op["pre"], -1), fn_idx.get(op["post"], -1)]
        for key, table in (("pre_params", par), ("pre_variables", var)):
            w.iargs += [len(op[key]), *(table[n] for n in op[key])]
        for key, table in (("params", par), ("variables", var)):
            w.iargs += [len(op[key]), *(table[n] for n in op[key])]
        for key, table in (("post_params", par), ("post_variables", var)):
            w.iargs += [len(op[key]), *(table[n] for n in op[key])]
        w.dargs += [*op["params"].values(), *op["variables"].values()]
    elif kind == "integrate":
        w.iargs.append(len(op["grid"]))
        w.dargs += [op["t_end"], *op["grid"]]
    elif kind == "steady":
        w.iargs += [
            0 if op["criterion"] == "windows" else 1,
            int(op.get("rel_norm", 0)),
            0 if op["sens"] == "ift" else 1,
            int(op.get("rows", 1)),
            int(op.get("at_end", 0)),
        ]
        w.dargs += [op.get("tol", 1e-6), op.get("t_max", 0.0)]
    elif kind == "emit":
        shift = op.get("shift")
        w.dargs.append(math.nan if shift is None else shift)
    elif kind == "switch":
        # iargs [target, src_x..., src_p...], dargs [defaults..., default_rows flattened]
        target = model_idx[op["model"]]
        w.iargs += [target, *op["src_x"], *op["src_p"]]
        w.dargs += [*op["defaults"], *(v for row in op.get("default_rows") or [] for v in row)]
        return target
    return None


def _encode(vec: dict[str, Any], models: list[Model], model_idx: dict[str, int]) -> Wire:
    w = Wire()
    for node in vec["nodes"]:
        cur = model_idx[node.get("model", vec["model"])]
        w.parent.append(node["parent"])
        w.node_model.append(cur)
        w.flags.append(
            (OT_NODE_RECORD if node.get("record", True) else 0)
            | (OT_NODE_CHECKPOINT if node.get("checkpoint", False) else 0)
        )
        w.op_start.append(len(w.op_code))
        w.op_count.append(len(node["ops"]))
        for op in node["ops"]:
            w.op_model.append(cur)
            target = _encode_op(w, op, models[cur], model_idx)
            if target is not None:
                cur = target
        w.end_model.append(cur)
    return w


def _close(got: float, want: float, rtol: float, atol: float) -> bool:
    return abs(got - want) <= rtol * abs(want) + atol


def _addr(f: Any) -> int:
    return ct.cast(f, ct.c_void_p).value or 0


def _register(m: Model, dir_par: list[int], keep: list[Any]) -> int:
    """Registers model m with its directions as a model handle (its callbacks kept alive)."""
    lib = mxlpy_native.load()
    rhs, aug = _FN(m.rhs), _FN(_augmented(m, dir_par))
    jac = _FN(m.jac) if m.jac else None
    fns = [_FN(f) for f, _ in m.fns.values()]
    grads = [_FN(g) for _, g in m.fns.values()]
    keep += [rhs, aug, jac, *fns, *grads]
    fn_arr = (ct.c_ssize_t * max(len(fns), 1))(*(_addr(f) for f in fns))
    grad_arr = (ct.c_ssize_t * max(len(grads), 1))(*(_addr(g) for g in grads))
    keep += [fn_arr, grad_arr]
    derived = [_FN(f) for f in m.derived_fns]
    keep += derived
    d_fn, d_grad = (_addr(f) for f in derived[:2]) if derived else (0, 0)
    n_y = len(m.variables)
    lib.mxn_model_add.restype = ct.c_int
    lib.mxn_model_add.argtypes = [ct.c_int, ct.c_int, ct.c_ssize_t, ct.c_ssize_t, ct.c_int,
        ct.c_void_p, ct.c_ssize_t, ct.c_ssize_t, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p,
        ct.c_void_p, ct.c_int, ct.c_ssize_t, ct.c_ssize_t]  # fmt: skip
    h = lib.mxn_model_add(
        n_y, len(m.parameters), _addr(rhs), _addr(jac), len(dir_par), _ints(dir_par),
        _addr(aug), _addr(aug), len(m.link) // n_y if m.link else 0, _doubles(m.link),
        len(fns), fn_arr, grad_arr, len(m.derived), d_fn, d_grad,
    )  # fmt: skip
    if derived:
        lib.mxn_model_set_derived_dt.argtypes = [ct.c_int, ct.c_ssize_t]
        assert lib.mxn_model_set_derived_dt(h, _addr(derived[2])) == 0
    return h


def _tau_rows(vec: dict[str, Any], w: Any) -> list[int]:
    """Op_tau of the encoded tree: an integrate's `tau` rows appended to its dargs."""
    tau = [-1] * len(w.op_code)
    ops = [op for node in vec["nodes"] for op in node["ops"]]
    for o, op in enumerate(ops):
        if "tau" in op:
            tau[o] = len(w.dargs)
            for end in ("start", "end", "offset"):
                w.dargs += [op["tau"][end].get(name, 0.0) for name in vec["wrt"]]
    return tau


def _run(vec: dict[str, Any], solver: int) -> None:  # noqa: C901, PLR0912, PLR0915
    lib = mxlpy_native.load()
    # every model the tree uses, with its own directions
    spec = vec.get("models") or {vec["model"]: {"directions": vec["directions"]}}
    names = list(spec)
    model_idx = {n: i for i, n in enumerate(names)}
    models = [MODELS[n]() for n in names]
    wrt = vec["wrt"]  # by name: the columns are model independent
    n_wrt = len(wrt)
    keep: list[Any] = []  # ctypes callbacks must outlive the run
    handles: list[int] = []
    try:
        for n, m in zip(names, models, strict=True):
            par = _names(m)[1]
            handles.append(_register(m, [par[d] for d in spec[n]["directions"]], keep))
            assert handles[-1] >= 0
        w = _encode(vec, models, model_idx)
        tau = _tau_rows(vec, w)
        # roots: the i-th root node's start model; P seeded with the wrt selection
        root_nodes = [k for k, p in enumerate(w.parent) if p < 0]
        root_x, root_p, root_s, root_dp, offs = [], [], [], [], []
        for r, k in zip(vec["roots"], root_nodes, strict=False):
            m = models[w.node_model[k]]
            var, par, _ = _names(m)
            n_y, n_p = len(m.variables), len(m.parameters)
            x = [0.0] * n_y
            p = [0.0] * n_p
            for name, v in r["x"].items():
                x[var[name]] = v
            for name, v in r["p"].items():
                p[par[name]] = v
            pp = [0.0] * (n_wrt * n_p)
            for q, name in enumerate(wrt):
                if name in par:
                    pp[q * n_p + par[name]] = 1.0
            root_x += x
            root_p += p
            root_s += [0.0] * (n_wrt * n_y)
            root_dp += pp
            offs.append(r.get("offset", 0.0))
        n_nodes = len(w.parent)
        lib.mxn_run_tree.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, *[ct.c_void_p] * 5,
            ct.c_int, *[ct.c_void_p] * 5, ct.c_int, ct.c_void_p, ct.c_int, *[ct.c_void_p] * 6,
            ct.c_int, ct.c_double, ct.c_double, ct.c_int, ct.c_int]  # fmt: skip
        rc = lib.mxn_run_tree(
            len(handles), _ints(handles), n_nodes, _ints(w.parent), _ints(w.node_model),
            _ints(w.flags), _ints(w.op_start), _ints(w.op_count), len(w.op_code),
            _ints(w.op_code), None, _ints(tau), _ints(w.op_iarg), _ints(w.op_darg), len(w.iargs),
            _ints(w.iargs), len(w.dargs), _doubles(w.dargs), _doubles(root_x), _doubles(root_p),
            _doubles(root_s), _doubles(root_dp), _doubles(offs), solver, vec["solver_rtol"],
            vec["solver_atol"], 0, n_wrt,
        )  # fmt: skip
        exp = vec["expected"]
        if exp.get("rc") is not None:
            # a rejected tree: no status or rows to compare
            assert exp["rc"] == "bad_tree", f"unknown expected rc {exp['rc']}"
            assert rc == OT_BAD_TREE, f"rc {rc}, expected OT_BAD_TREE"
            return
        assert rc == 0
        rtol, atol = vec["rtol"], vec["atol"]
        status = (ct.c_int * n_nodes)()
        lib.mxn_tree_status(status)
        for k, s in enumerate(exp["status"]):
            want_ok = {"ok": status[k] == OT_OK, "skipped": status[k] == OT_SKIPPED}
            assert want_ok.get(s, status[k] < 0), f"node {k}: status {status[k]}, expected {s}"
        n_rows = lib.mxn_tree_rows()
        assert n_rows == len(exp["rows"])
        x_len = lib.mxn_tree_x_len()  # each row has its op's model's n_y values
        node = (ct.c_int * max(n_rows, 1))()
        op = (ct.c_int * max(n_rows, 1))()
        t_out = (ct.c_double * max(n_rows, 1))()
        x_all = (ct.c_double * max(x_len, 1))()
        s_all = (ct.c_double * max(x_len * n_wrt, 1))()
        lib.mxn_tree_get_rows(node, op, t_out, None, x_all, None, s_all if n_wrt else None, None)
        off = 0
        for r, row in enumerate(exp["rows"]):
            # x and S by name in the model of the op that recorded the row
            m = models[w.op_model[op[r]]]
            var = _names(m)[0]
            n_y = len(m.variables)
            assert node[r] == row["node"]
            assert _close(t_out[r], row["t"], 1e-12, 1e-12)
            for k, v in row["x"].items():
                assert _close(x_all[off + var[k]], v, rtol, atol), f"row {r} {k}"
            for pk, sv in (row.get("S") or {}).items():
                col = wrt.index(pk)
                for k, v in sv.items():
                    got = s_all[off * n_wrt + col * n_y + var[k]]
                    assert _close(got, v, rtol, atol), f"row {r} d{k}/d{pk}"
            off += n_y
        assert off == x_len
        for cp in exp["checkpoints"]:
            k = cp["node"]
            m = models[w.end_model[k]]  # a checkpoint is in its node's end model
            var, par, _ = _names(m)
            n_y, n_p = len(m.variables), len(m.parameters)
            cx = (ct.c_double * n_y)()
            cpp = (ct.c_double * n_p)()
            cs = (ct.c_double * max(n_wrt * n_y, 1))()
            cdp = (ct.c_double * max(n_wrt * n_p, 1))()
            oc = (ct.c_double * 2)()
            assert lib.mxn_tree_checkpoint(k, cx, cpp, cs, cdp, oc) == 0, f"no checkpoint {k}"
            for name, v in cp["x"].items():
                assert _close(cx[var[name]], v, rtol, atol)
            for name, v in (cp.get("p") or {}).items():
                assert _close(cpp[par[name]], v, rtol, atol)
            for pk, sv in (cp.get("S") or {}).items():
                col = wrt.index(pk)
                for name, v in sv.items():
                    assert _close(cs[col * n_y + var[name]], v, rtol, atol)
            for pk, sv in (cp.get("P") or {}).items():
                col = wrt.index(pk)
                for name, v in sv.items():
                    assert _close(cdp[col * n_p + par[name]], v, rtol, atol)
            assert _close(oc[0], cp["offset"], 1e-12, 1e-12)
    finally:
        lib.mxn_tree_free()
        for h in handles:
            lib.mxn_model_remove(h)
        del keep


CASES = [
    pytest.param(path, solver, id=f"{path.stem}-{solver}")
    for path in VECTORS
    for solver in json.loads(path.read_text())["solvers"]
]


def test_vectors_vendored() -> None:
    assert len(VECTORS) >= 20


@pytest.mark.parametrize(("path", "solver"), CASES)
def test_conformance(path: Path, solver: int) -> None:
    _run(json.loads(path.read_text()), solver)


# Adjoints (ot_run_tree_taped / mxn_tree_backward, ABI 12) ######################

ADJOINTS = sorted((Path(__file__).parent / "vendor" / "conformance" / "adjoint").glob("*.json"))
_VJP = ct.CFUNCTYPE(None, ct.c_int, ct.c_double, _DP, _DP, _DP, _DP, _DP)


def _vjp(m: Model) -> Callable[..., None]:
    """dlam = -J^T lam, dtheta = -lam^T df/dp over all parameters (from jac_rows, dfdp)."""
    n_y, n_p = len(m.variables), len(m.parameters)

    def vjp(n: int, t: float, y: Any, lam: Any, p: Any, dlam: Any, dth: Any) -> None:  # noqa: ARG001, PLR0913, PLR0917
        j = m.jac_rows(t, y, p)
        for a in range(n_y):
            dlam[a] = -sum(j[i][a] * lam[i] for i in range(n_y))
        for q in range(n_p):
            d = m.dfdp[q](t, y, p) if q in m.dfdp else [0.0] * n_y
            dth[q] = -sum(lam[i] * d[i] for i in range(n_y))

    return vjp


def _jac_of(m: Model) -> Callable[..., None]:
    n_y = len(m.variables)

    def jac(n: int, t: float, y: Any, out: Any, p: Any) -> None:  # noqa: ARG001
        j = m.jac_rows(t, y, p)
        for a in range(n_y):
            for i in range(n_y):
                out[a * n_y + i] = j[i][a]

    return jac


def _usable(vec: dict[str, Any]) -> bool:
    """Vectors over this file's models and their derived values (MxlPy runs the rest)."""
    models = vec.get("models") or {vec["model"]: {}}
    known = {
        v for n in models if n in MODELS for v in (*MODELS[n]().variables, *MODELS[n]().derived)
    }
    return all(n in MODELS for n in models) and all(
        k in known for c in vec["cotangents"] for k in c
    )


def _run_adjoint(vec: dict[str, Any], solver: int) -> None:  # noqa: C901, PLR0912, PLR0915
    lib = mxlpy_native.load()
    names = list(vec["models"])
    model_idx = {n: i for i, n in enumerate(names)}
    models = [MODELS[n]() for n in names]
    for m in models:
        if m.jac is None:
            m.jac = _jac_of(m)
    wrt = vec["wrt"]
    n_wrt = len(wrt)
    keep: list[Any] = []
    handles: list[int] = []
    tape = ct.c_int(-1)
    lib.mxn_model_set_vjp.argtypes = [ct.c_int, ct.c_ssize_t]
    try:
        for n, m in zip(names, models, strict=True):
            par = _names(m)[1]
            h = _register(m, [par[d] for d in vec["models"][n]["directions"]], keep)
            v = _VJP(_vjp(m))
            keep.append(v)
            assert h >= 0
            assert lib.mxn_model_set_vjp(h, _addr(v)) == 0
            handles.append(h)
        w = _encode(vec, models, model_idx)
        # OT_FLAG_TAPE on every INTEGRATE / STEADY; tau rows after an integrate's dargs
        flags = [1 if c in (OT["integrate"], OT["steady"]) else 0 for c in w.op_code]
        tau = _tau_rows(vec, w)
        root_nodes = [k for k, p in enumerate(w.parent) if p < 0]
        root_x, root_p, root_dp, root_m = [], [], [], []
        for r, k in zip(vec["roots"], root_nodes, strict=True):
            m = models[w.node_model[k]]
            var, par, _ = _names(m)
            x = [0.0] * len(m.variables)
            p = [0.0] * len(m.parameters)
            for name, v in r["x"].items():
                x[var[name]] = v
            for name, v in r["p"].items():
                p[par[name]] = v
            pp = [0.0] * (n_wrt * len(p))
            for q, name in enumerate(wrt):
                if name in par:
                    pp[q * len(p) + par[name]] = 1.0
            root_x += x
            root_p += p
            root_dp += pp
            root_m.append(m)
        lib.mxn_run_tree_taped.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, *[ct.c_void_p] * 5,
            ct.c_int, *[ct.c_void_p] * 5, ct.c_int, ct.c_void_p, ct.c_int, *[ct.c_void_p] * 5,
            ct.c_int, ct.c_double, ct.c_double, ct.c_int, ct.c_int, ct.c_double,
            ct.c_void_p]  # fmt: skip
        rc = lib.mxn_run_tree_taped(
            len(handles), _ints(handles), len(w.parent), _ints(w.parent), _ints(w.node_model),
            _ints(w.flags), _ints(w.op_start), _ints(w.op_count), len(w.op_code),
            _ints(w.op_code), _ints(flags), _ints(tau), _ints(w.op_iarg), _ints(w.op_darg),
            len(w.iargs), _ints(w.iargs), len(w.dargs), _doubles(w.dargs), _doubles(root_x),
            _doubles(root_p), _doubles(root_dp), None, solver, vec["solver_rtol"],
            vec["solver_atol"], 0, n_wrt, 0.0, ct.byref(tape),
        )  # fmt: skip
        assert rc == 0
        assert tape.value >= 0
        exp = vec["expected"]
        n_rows = lib.mxn_tree_rows()
        assert n_rows == len(exp["rows"])
        op = (ct.c_int * max(n_rows, 1))()
        lib.mxn_tree_get_rows(None, op, None, None, None, None, None, None)
        cot: list[float] = []
        for r, c in enumerate(vec["cotangents"]):
            mo = models[w.op_model[op[r]]]
            slots = [*mo.variables, *mo.derived]
            cot += [c.get(k, 0.0) for k in slots]
        assert lib.mxn_tape_cot_len(tape) == len(cot)
        grad = (ct.c_double * max(n_wrt, 1))()
        lam = (ct.c_double * max(len(root_x), 1))()
        lib.mxn_tree_backward.argtypes = [ct.c_int, *[ct.c_void_p] * 3]
        rc = lib.mxn_tree_backward(tape, _doubles(cot), grad, lam)
        if "backward" in exp:
            assert rc < 0
            assert lib.mxn_tape_failed_node(tape) == exp["backward"]["node"]
            return
        assert rc == 0
        rtol, atol = vec["rtol"], vec["atol"]
        for q, name in enumerate(wrt):
            assert _close(grad[q], exp["gradient"][name], rtol, atol), f"dL/d{name}"
        off = 0
        for m, want in zip(root_m, exp["root_lambda"], strict=True):
            var = _names(m)[0]
            for name, v in want.items():
                assert _close(lam[off + var[name]], v, rtol, atol), f"λ {name}"
            off += len(m.variables)
    finally:
        lib.mxn_tape_free(tape)
        lib.mxn_tree_free()
        for h in handles:
            lib.mxn_model_remove(h)
        del keep


ADJOINT_CASES = [
    pytest.param(path, solver, id=f"{path.stem}-{solver}")
    for path in ADJOINTS
    if _usable(json.loads(path.read_text()))
    for solver in json.loads(path.read_text())["solvers"]
]


def test_adjoint_vectors_vendored() -> None:
    assert len(ADJOINTS) >= 10
    assert len(ADJOINT_CASES) >= 20


@pytest.mark.parametrize(("path", "solver"), ADJOINT_CASES)
def test_adjoint_conformance(path: Path, solver: int) -> None:
    _run_adjoint(json.loads(path.read_text()), solver)
