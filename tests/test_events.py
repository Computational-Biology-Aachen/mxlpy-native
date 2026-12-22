# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""mxl-solvers' event vectors through the compiled binding (MxlPy #314).

`mxn_run_tree` runs every vector, `mxn_integrate_events` those that are one run of time
courses, with each of its methods. The models are the vectors' expressions as ctypes
callbacks. The rules themselves are tested in mxl-solvers; here it is the binding's own
drivers (their step hook, Jacobian and stop codes) and the flat arguments.
"""

from __future__ import annotations

import ctypes as ct
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import mxlpy_native

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# event_limit makes 100 000 restarts, too slow through Python callbacks (mxl-solvers runs it)
VECTORS = [
    json.loads(p.read_text())
    for p in sorted((Path(__file__).parent / "vendor/conformance/events").glob("*.json"))
    if p.stem != "event_limit"
]
# Values only here: a vector whose derivatives fail has no values to compare
VECTORS = [v for v in VECTORS if not {"grazing", "tied"} & set(v["expected"]["codes"].values())]
_DP = ct.POINTER(ct.c_double)
_FN = ct.CFUNCTYPE(None, ct.c_int, ct.c_double, _DP, _DP, _DP)
_P = ct.c_void_p

OT = {"set": 0, "restart": 1, "integrate": 2, "steady": 3, "push": 4, "pop": 5, "emit": 6,
      "discard": 8}  # fmt: skip
CODES = {"cascade": -110, "limit": -111, "value": -112, "not_converged": -100, "unsupported": -103}
RISING, FALLING, ONCE, INITIAL, NOT_PERSISTENT, AT_EXECUTION, PRIORITY, DELAYED = (
    1 << k for k in range(8)
)
ROOT_KIND = {"state": 0, "time": 1, "step": 2}
RADAU, LSODA, BDF, ADAMS = range(4)


def _ints(v: list[int]) -> Any:
    return (ct.c_int * max(len(v), 1))(*v)


def _doubles(v: list[float]) -> Any:
    return (ct.c_double * max(len(v), 1))(*v)


def _function(exprs: list[str | None], names: list[str], n_y: int) -> Any:
    """Compile expressions of the names (x slots, then p slots) and `time` to one ModelFn."""
    body = ", ".join(f"({e})" if e is not None else "0" for e in exprs)
    evaluate: Callable[..., tuple[float, ...]] = eval(  # noqa: S307 our own vectors
        f"lambda time, {', '.join(names)}: ({body}{',' if body else ''})",
        {"min": min, "max": max},
    )

    def fn(n: int, t: float, y: Any, out: Any, p: Any) -> None:  # noqa: ARG001
        args = [*(y[i] for i in range(n_y)), *(p[i] for i in range(len(names) - n_y))]
        try:
            values = evaluate(t, *args)
        except ZeroDivisionError:
            values = (math.inf,) * len(exprs)
        for i, v in enumerate(values):
            out[i] = v

    return _FN(fn)


def _address(fn: Any) -> int:
    return ct.cast(fn, _P).value or 0


class _Model:
    """A vector's model behind a handle."""

    def __init__(
        self, lib: ct.CDLL, definition: dict[str, Any], jac: list[str] | None = None
    ) -> None:
        self.lib = lib
        self.variables = list(definition["variables"])
        self.parameters = list(definition["parameters"])
        self.x0 = [v["initial"] for v in definition["variables"].values()]
        self.p0 = list(definition["parameters"].values())
        names, n_y = self.variables + self.parameters, len(self.variables)
        self.slot = {k: i for i, k in enumerate(names)}
        events = definition["events"]

        def fn(exprs: list[str | None]) -> Any:
            return _function(exprs, names, n_y)

        roots = [(e, r) for e, ev in enumerate(events) for r in ev["roots"]]
        assign = [(k, v) for ev in events for k, v in ev["assign"].items()]
        start = [0]
        flags = []
        for ev in events:
            start.append(start[-1] + len(ev["assign"]))
            flags.append(
                (RISING if ev["direction"] != "falling" else 0)
                | (FALLING if ev["direction"] != "rising" else 0)
                | (ONCE if ev["once"] else 0)
                | (INITIAL if ev["initial"] else 0)
                | (0 if ev["persistent"] else NOT_PERSISTENT)
                | (AT_EXECUTION if ev["values_at"] == "execution" else 0)
                | (PRIORITY if ev["priority"] is not None else 0)
                | (DELAYED if ev["delay"] is not None else 0)
            )
        f = {
            "rhs": fn([v["rhs"] for v in definition["variables"].values()]),
            "root": fn([r["expr"] for _, r in roots]),
            **{
                k: fn([ev[k] for ev in events])
                for k in ("trigger", "condition", "delay", "priority")
            },
            "assign": fn([v for _, v in assign]),
        }
        if jac is not None:
            f["jac"] = fn(jac)
        self.keep = f
        a = {k: _address(v) for k, v in f.items()}
        fns = [a["root"], 0, 0, a["trigger"], 0, 0, a["condition"], a["delay"], 0, 0,
               a["priority"], a["assign"], 0, 0]  # fmt: skip
        lib.mxn_model_add.argtypes = [ct.c_int, ct.c_int, _P, _P, ct.c_int, _P, _P, _P, ct.c_int,
                                      _P, ct.c_int, _P, _P, ct.c_int, _P, _P]  # fmt: skip
        self.handle = lib.mxn_model_add(
            n_y, len(self.parameters), a["rhs"], a.get("jac"), 0, None, None, None, 0, None, 0,
            None, None, 0, None, None,
        )  # fmt: skip
        assert self.handle >= 0
        lib.mxn_model_set_events.argtypes = [ct.c_int, ct.c_int, _P, ct.c_int, *[_P] * 7]
        rc = lib.mxn_model_set_events(
            self.handle, len(events), _ints(flags), len(roots), _ints([e for e, _ in roots]),
            _ints([ROOT_KIND[r["kind"]] for _, r in roots]), _ints(start),
            _ints([self.slot[k] for k, _ in assign]), None, None, (ct.c_ssize_t * 14)(*fns),
        )  # fmt: skip
        assert rc == 0

    def check(
        self, want: dict[str, float], x: Any, p: Any, vec: dict[str, Any], where: str
    ) -> None:
        n_y = len(self.variables)
        for k, v in want.items():
            i = self.slot[k]
            got = x[i] if i < n_y else p[i - n_y]
            assert abs(got - v) <= vec["rtol"] * abs(v) + vec["atol"], f"{where} {k}: {got} != {v}"


@pytest.fixture
def lib() -> Iterator[ct.CDLL]:
    lib = mxlpy_native.load()
    lib.mxn_event_state_new.restype = ct.c_ssize_t
    lib.mxn_event_state_free.argtypes = [ct.c_ssize_t]
    lib.mxn_event_state_get.argtypes = [ct.c_ssize_t, _P]
    lib.mxn_event_state_set.argtypes = [ct.c_ssize_t, _P, ct.c_int]
    lib.mxn_integrate_events.argtypes = [
        ct.c_int, ct.c_ssize_t, ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_int, _P, _P,
        ct.c_int, _P, ct.c_int,
    ]  # fmt: skip
    yield lib
    lib.mxn_tree_free()
    lib.mxn_event_rows_free()
    lib.mxn_model_clear()


def test_vectors_vendored() -> None:
    assert len(VECTORS) >= 40


def _wire(m: _Model, vec: dict[str, Any]) -> tuple[list[Any], int]:
    code: list[int] = []
    ia: list[int] = []
    da: list[int] = []
    iargs: list[int] = []
    dargs: list[float] = []
    start, count, flags = [], [], []
    n_y = len(m.variables)
    for node in vec["nodes"]:
        start.append(len(code))
        count.append(len(node["ops"]))
        flags.append(int(node["record"]) | 2 * int(node["checkpoint"]))
        for op in node["ops"]:
            kind = op["op"]
            code.append(OT[kind])
            ia.append(len(iargs))
            da.append(len(dargs))
            if kind == "set":
                p, x = op["params"], op["variables"]
                iargs += [-1, -1, 0, 0, len(p), *(m.slot[k] - n_y for k in p)]
                iargs += [len(x), *(m.slot[k] for k in x), 0, 0]
                dargs += [*p.values(), *x.values()]
            elif kind == "integrate":
                iargs.append(len(op["grid"]))
                dargs += [op["t_end"], *op["grid"]]
            elif kind == "steady":
                iargs += [int(op["criterion"] == "rhs"), 0, 0, op["rows"], 0]
                dargs += [op["tol"], op["t_max"]]
            elif kind == "emit":
                dargs.append(math.nan)
    n = len(vec["nodes"])
    args = [
        n, _ints([v["parent"] for v in vec["nodes"]]), _ints([0] * n), _ints(flags), _ints(start),
        _ints(count), len(code), _ints(code), None, None, _ints(ia), _ints(da), len(iargs),
        _ints(iargs), len(dargs), _doubles(dargs), _doubles(m.x0), _doubles(m.p0), None, None, None,
    ]  # fmt: skip
    return args, n


@pytest.mark.parametrize(
    ("vec", "solver"),
    [pytest.param(v, s, id=f"{v['name']}-{s}") for v in VECTORS for s in v["solvers"]],
)
def test_tree(lib: ct.CDLL, vec: dict[str, Any], solver: int) -> None:
    m = _Model(lib, vec["definition"])
    args, n = _wire(m, vec)
    lib.mxn_run_tree.argtypes = [ct.c_int, _P, ct.c_int, *[_P] * 5, ct.c_int, *[_P] * 5, ct.c_int,
                                 _P, ct.c_int, *[_P] * 6, ct.c_int, ct.c_double, ct.c_double,
                                 ct.c_int, ct.c_int]  # fmt: skip
    rc = lib.mxn_run_tree(
        1, _ints([m.handle]), *args, solver, vec["solver_rtol"], vec["solver_atol"], 0, 0
    )
    assert rc == 0
    exp = vec["expected"]
    status = _ints([0] * n)
    lib.mxn_tree_status(status)
    codes = {int(k): CODES[c] for k, c in exp["codes"].items()}
    assert list(status) == [codes.get(k, 0) for k in range(n)]
    n_rows, n_y, n_p = lib.mxn_tree_rows(), len(m.variables), len(m.parameters)
    assert n_rows == len(exp["rows"])
    t, x, p = (_doubles([0.0] * (n_rows * k)) for k in (1, n_y, n_p))
    lib.mxn_tree_get_rows(None, None, t, None, x, p, None, None)
    for r, row in enumerate(exp["rows"]):
        assert t[r] == pytest.approx(row["t"], abs=1e-12)
        want = row["x"] | row.get("p", {})
        m.check(want, x[r * n_y : (r + 1) * n_y], p[r * n_p : (r + 1) * n_p], vec, f"row {r}")


def _integrate(  # noqa: PLR0913, PLR0917
    lib: ct.CDLL, m: _Model, state: int, y: Any, times: list[float], method: int, **kw: Any
) -> tuple[int, Any, Any, Any]:
    n_y, n_p = len(m.variables), len(m.parameters)
    n = lib.mxn_integrate_events(
        m.handle, state, method, kw.get("reuse", 0), 1e-10, 1e-12, 0, y, _doubles(m.p0),
        len(times), _doubles(times), kw.get("both", 0),
    )  # fmt: skip
    rows = max(n, 0)
    t, x, p = (_doubles([0.0] * (rows * k)) for k in (1, n_y, n_p))
    lib.mxn_event_rows_get(t, x, p)
    return n, t, x, p


RUNS = [
    v
    for v in VECTORS
    if len(v["nodes"]) == 1
    and {o["op"] for o in v["nodes"][0]["ops"]} == {"restart", "integrate", "emit"}
]


@pytest.mark.parametrize("method", [RADAU, LSODA, BDF, ADAMS])
@pytest.mark.parametrize("vec", RUNS, ids=lambda v: v["name"])
def test_single_integrations(lib: ct.CDLL, vec: dict[str, Any], method: int) -> None:
    """The run's steps one by one, its event state copied through doubles in between."""
    if method == ADAMS and vec["name"] == "event_fast_transient":
        pytest.skip("stiff")
    m = _Model(lib, vec["definition"])
    n_y, n_p = len(m.variables), len(m.parameters)
    y, clock, n = _doubles(m.x0), 0.0, 0
    state = lib.mxn_event_state_new(m.handle)
    expected = iter(vec["expected"]["rows"])
    for op in vec["nodes"][0]["ops"][1:-1]:
        times = [clock, *op["grid"], op["t_end"]]
        n, t, x, p = _integrate(lib, m, state, y, times, method, reuse=1)
        if n < 0:
            break
        assert n == len(times)
        for r in range(1, n - 1):
            row = next(expected)
            assert t[r] == row["t"]
            want = row["x"] | row.get("p", {})
            m.check(want, x[r * n_y : (r + 1) * n_y], p[r * n_p : (r + 1) * n_p], vec, f"t={t[r]}")
        clock = op["t_end"]
        buf = _doubles([0.0] * lib.mxn_event_state_get(state, None))
        lib.mxn_event_state_get(state, buf)
        lib.mxn_event_state_free(state)
        state = lib.mxn_event_state_new(m.handle)
        assert lib.mxn_event_state_set(state, buf, len(buf)) == 0
    lib.mxn_event_state_free(state)
    code = vec["expected"]["codes"].get("0")
    assert (n < 0) == (code is not None)
    if code is not None:
        assert n == CODES[code]


DECAY = {
    "variables": {"x": {"rhs": "-k * x", "initial": 2.0}},
    "parameters": {"k": 0.5},
    "events": [
        {
            "trigger": "x - 1", "roots": [{"expr": "x - 1", "kind": "state"}],
            "condition": "x < 1", "direction": "falling", "once": False, "initial": False,
            "persistent": True, "values_at": "trigger", "priority": None, "delay": None,
            "assign": {"x": "3", "k": "1"},
        }
    ],
}  # fmt: skip


# LSODA only asks for the Jacobian once it has switched to BDF, which this model never needs
@pytest.mark.parametrize("method", [RADAU, BDF])
def test_jacobian_and_both_rows(lib: ct.CDLL, method: int) -> None:
    """The handle's Jacobian reaches the solver; `both` adds the row after the event."""
    calls = 0
    m = _Model(lib, DECAY, jac=["-k"])
    inner = m.keep["jac"]
    first = 2 * math.log(2)
    grid = [0.0, 1.0, 2.0]
    y, state = _doubles([2.0]), lib.mxn_event_state_new(m.handle)

    def count(*args: Any) -> None:
        nonlocal calls
        calls += 1
        inner(*args)

    counted = _FN(count)
    lib.mxn_model_clear()
    lib.mxn_event_state_free(state)
    m.handle = lib.mxn_model_add(1, 1, _address(m.keep["rhs"]), _address(counted), 0, None, None,
                                 None, 0, None, 0, None, None, 0, None, None)  # fmt: skip
    a = {k: _address(v) for k, v in m.keep.items()}
    fns = [a["root"], 0, 0, a["trigger"], 0, 0, a["condition"], *[0] * 4, a["assign"], 0, 0]
    assert lib.mxn_model_set_events(
        m.handle, 1, _ints([FALLING]), 1, _ints([0]), _ints([0]), _ints([0, 2]), _ints([0, 1]),
        None, None, (ct.c_ssize_t * 14)(*fns),
    ) == 0  # fmt: skip
    state = lib.mxn_event_state_new(m.handle)
    n, t, x, p = _integrate(lib, m, state, y, grid, method, both=1)
    lib.mxn_event_state_free(state)
    assert calls > 0
    assert list(t) == pytest.approx([0.0, 1.0, first, 2.0], abs=1e-8)
    after = 3 * math.exp(-(2 - first))
    assert n == 4
    assert list(x) == pytest.approx([2.0, 2 * math.exp(-0.5), 3.0, after], rel=1e-7)
    assert list(p) == [0.5, 0.5, 1.0, 1.0]
    assert y[0] == x[3]


def test_no_rows_after_a_failure(lib: ct.CDLL) -> None:
    vec = next(v for v in VECTORS if v["name"] == "event_value_not_finite")
    m = _Model(lib, vec["definition"])
    state = lib.mxn_event_state_new(m.handle)
    times = [k / 10 for k in range(10)] + [2.0]
    assert _integrate(lib, m, state, _doubles(m.x0), times, RADAU)[0] == CODES["value"]
    t = _doubles([-1.0] * 20)
    lib.mxn_event_rows_get(t, None, None)
    assert list(t) == [-1.0] * 20
    lib.mxn_event_state_free(state)


def test_invalid(lib: ct.CDLL) -> None:
    m = _Model(lib, DECAY)
    state = lib.mxn_event_state_new(m.handle)
    y = _doubles([2.0])
    for times in ([1.0, 0.0], [0.0, math.nan], [0.0, 2.0, 1.0]):
        assert _integrate(lib, m, state, y, times, RADAU)[0] == -102
    assert _integrate(lib, m, state, y, [0.0, 1.0], 4)[0] == -102
    assert lib.mxn_model_set_events(m.handle, 0, None, 0, *[None] * 7) == 0
    assert _integrate(lib, m, state, y, [0.0, 1.0], RADAU)[0] == -102
    lib.mxn_event_state_free(state)
    assert lib.mxn_event_state_new(m.handle + 1) == 0


def test_interrupt(lib: ct.CDLL) -> None:
    lib.mxn_interrupt_flag.restype = ct.POINTER(ct.c_int)
    flag = lib.mxn_interrupt_flag()
    m = _Model(lib, DECAY)
    state = lib.mxn_event_state_new(m.handle)
    flag[0] = 1
    try:
        assert _integrate(lib, m, state, _doubles([2.0]), [0.0, 5.0], LSODA)[0] == -97
    finally:
        flag[0] = 0
        lib.mxn_event_state_free(state)
