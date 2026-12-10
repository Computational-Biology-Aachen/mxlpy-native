# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Levenberg-Marquardt fits with forward sensitivities (mxn_fit_*) find known optima."""

from __future__ import annotations

import ctypes as ct
import math
from typing import Any

import pytest

import mxlpy_native

_DP = ct.POINTER(ct.c_double)
_MODEL_FN = ct.CFUNCTYPE(None, ct.c_int, ct.c_double, _DP, _DP, _DP)
_RADAU5, _LSODA = 0, 3
_TIME_COURSE = 0


@_MODEL_FN
def _decay(n: int, t: float, y: _DP, dydt: _DP, pars: _DP) -> None:  # noqa: ARG001
    dydt[0] = -pars[0] * y[0]


@_MODEL_FN
def _decay_aug(n: int, t: float, y: _DP, dydt: _DP, pars: _DP) -> None:  # noqa: ARG001
    # The state x, then its sensitivity dx/dk
    dydt[0] = -pars[0] * y[0]
    dydt[1] = -pars[0] * y[1] - y[0]


def _doubles(*values: float) -> ct.Array:
    return (ct.c_double * max(len(values), 1))(*values)


def _ints(*values: int) -> ct.Array:
    return (ct.c_int * max(len(values), 1))(*values)


def _setup(lib: ct.CDLL) -> None:
    lib.mxn_fit_set_fns.argtypes = [ct.c_void_p] * 4
    lib.mxn_fit_residual_norm.restype = ct.c_double
    d = ct.c_double
    lib.mxn_fit_init.argtypes = [
        *[ct.c_int, _DP, ct.c_int, _DP, ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)],
        *[ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), _DP],
        *[ct.c_int, ct.POINTER(ct.c_int), ct.c_int, ct.POINTER(ct.c_int)],
        *[ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.c_int, _DP, _DP],
        *[ct.c_int, _DP, _DP, ct.c_int, ct.c_int, d, d, d, d],
    ]


@pytest.mark.parametrize("solver", [_RADAU5, _LSODA])
@pytest.mark.parametrize("log", [0, 1])
def test_fit_exponential_decay(solver: int, log: int) -> None:
    lib = mxlpy_native.load()
    _setup(lib)
    k_true = 0.7
    t = [0.5 * (j + 1) for j in range(6)]
    data = [2.0 * math.exp(-k_true * tj) for tj in t]
    lib.mxn_fit_set_fns(ct.cast(_decay, ct.c_void_p), ct.cast(_decay_aug, ct.c_void_p), None, None)
    rc = lib.mxn_fit_init(
        1, _doubles(2.0), 1, _doubles(1.5), 1, _ints(0), _ints(log),
        1, _ints(0), _ints(0), _doubles(1.0),
        0, _ints(), 1, _ints(_TIME_COURSE),
        _ints(1), _ints(len(t)), 1, _doubles(t[-1]), _doubles(),
        len(t), _doubles(*t), _doubles(*data), 0, solver, 1e-10, 1e-12, 1e-10, 1e6,
    )  # fmt: skip
    assert rc == 0
    try:
        info = 0
        for _ in range(20):
            info = lib.mxn_fit_chunk(50)
            if info != 5:
                break
        assert 1 <= info <= 4
        out = _doubles(0.0)
        lib.mxn_fit_params(out)
        assert out[0] == pytest.approx(k_true, rel=1e-8)
        assert lib.mxn_fit_residual_norm() < 1e-8
        assert lib.mxn_fit_nfev() > 0
        predictions = _doubles(*[0.0] * len(t))
        assert lib.mxn_fit_predictions(predictions) == 0
        assert list(predictions) == pytest.approx(data, rel=1e-8)
        jac = _doubles(*[0.0] * len(t))
        assert lib.mxn_fit_jacobian(jac) == 0
        # d/dk 2 exp(-k t) = -2 t exp(-k t), times k for log parameters
        for j, tj in enumerate(t):
            expected = -2 * tj * math.exp(-k_true * tj) * (k_true if log else 1.0)
            assert jac[j] == pytest.approx(expected, rel=1e-6)
    finally:
        lib.mxn_fit_free()


def test_fit_rejects_non_positive_log_parameter() -> None:
    lib = mxlpy_native.load()
    _setup(lib)
    lib.mxn_fit_set_fns(ct.cast(_decay, ct.c_void_p), ct.cast(_decay_aug, ct.c_void_p), None, None)
    rc = lib.mxn_fit_init(
        1, _doubles(2.0), 1, _doubles(-1.0), 1, _ints(0), _ints(1),
        1, _ints(0), _ints(0), _doubles(1.0),
        0, _ints(), 1, _ints(_TIME_COURSE),
        _ints(1), _ints(1), 1, _doubles(1.0), _doubles(),
        1, _doubles(1.0), _doubles(1.0), 0, _RADAU5, 1e-8, 1e-10, 1e-10, 1e6,
    )  # fmt: skip
    assert rc == -2
    lib.mxn_fit_free()


_CANCEL_FN = ct.CFUNCTYPE(ct.c_int)


def test_cancel_fn_stops_the_fit_at_an_accepted_point() -> None:
    lib = mxlpy_native.load()
    _setup(lib)
    lib.mxn_fit_set_cancel_fn.argtypes = [ct.c_void_p]
    t = [0.5 * (j + 1) for j in range(6)]
    data = [2.0 * math.exp(-0.7 * tj) for tj in t]
    polls = []

    @_CANCEL_FN
    def cancel() -> int:
        polls.append(1)
        return int(len(polls) >= 6)

    lib.mxn_fit_set_fns(ct.cast(_decay, ct.c_void_p), ct.cast(_decay_aug, ct.c_void_p), None, None)
    lib.mxn_fit_set_cancel_fn(ct.cast(cancel, ct.c_void_p))
    try:
        rc = lib.mxn_fit_init(
            1, _doubles(2.0), 1, _doubles(1.5), 1, _ints(0), _ints(0),
            1, _ints(0), _ints(0), _doubles(1.0),
            0, _ints(), 1, _ints(_TIME_COURSE),
            _ints(1), _ints(len(t)), 1, _doubles(t[-1]), _doubles(),
            len(t), _doubles(*t), _doubles(*data), 0, _RADAU5, 1e-10, 1e-12, 1e-10, 1e6,
        )  # fmt: skip
        assert rc == 0
        start = lib.mxn_fit_residual_norm()
        assert lib.mxn_fit_chunk(100) == -3
        # One poll per evaluation, the first by mxn_fit_init's residual
        assert len(polls) == 6
        out = _doubles(0.0)
        lib.mxn_fit_params(out)
        # Moved towards the optimum, and the norm reported is that of these parameters
        assert abs(out[0] - 0.7) < abs(1.5 - 0.7)
        assert lib.mxn_fit_residual_norm() < start
    finally:
        lib.mxn_fit_set_cancel_fn(None)
        lib.mxn_fit_free()


def _init_decay(lib: ct.CDLL, k0: float) -> int:
    t = [0.5 * (j + 1) for j in range(6)]
    data = [2.0 * math.exp(-0.7 * tj) for tj in t]
    lib.mxn_fit_set_fns(ct.cast(_decay, ct.c_void_p), ct.cast(_decay_aug, ct.c_void_p), None, None)
    return lib.mxn_fit_init(
        1, _doubles(2.0), 1, _doubles(k0), 1, _ints(0), _ints(0),
        1, _ints(0), _ints(0), _doubles(1.0),
        0, _ints(), 1, _ints(_TIME_COURSE),
        _ints(1), _ints(len(t)), 1, _doubles(t[-1]), _doubles(),
        len(t), _doubles(*t), _doubles(*data), 0, _RADAU5, 1e-10, 1e-12, 1e-10, 1e6,
    )  # fmt: skip


def _set_normal_prior(lib: ct.CDLL, loc: float, scale: float, mult: float) -> int:
    lib.mxn_fit_set_priors.argtypes = [
        ct.c_int,
        ct.POINTER(ct.c_int),
        ct.POINTER(ct.c_int),
        _DP,
        _DP,
        _DP,
        _DP,
    ]
    return lib.mxn_fit_set_priors(
        1, _ints(0), _ints(0), _doubles(loc), _doubles(loc), _doubles(scale), _doubles(mult)
    )


def _run_fit(lib: ct.CDLL) -> int:
    info = 0
    for _ in range(20):
        info = lib.mxn_fit_chunk(50)
        if info != 5:
            break
    return info


def test_normal_prior_is_a_residual_row_after_the_data() -> None:
    lib = mxlpy_native.load()
    _setup(lib)
    assert _set_normal_prior(lib, loc=0.7, scale=0.5, mult=2.0) == 0
    try:
        assert _init_decay(lib, 1.5) == 0
        assert 1 <= _run_fit(lib) <= 4
        out = _doubles(0.0)
        lib.mxn_fit_params(out)
        assert out[0] == pytest.approx(0.7, rel=1e-8)
        # 6 data rows, then the prior row d/dk 2 (k - 0.7) / 0.5 = 4
        jac = _doubles(*[0.0] * 7)
        assert lib.mxn_fit_jacobian(jac) == 0
        assert jac[6] == pytest.approx(4.0, rel=1e-12)
    finally:
        lib.mxn_fit_free()


def test_conflicting_prior_moves_the_optimum_and_does_not_carry_over() -> None:
    lib = mxlpy_native.load()
    _setup(lib)
    _set_normal_prior(lib, loc=1.2, scale=1.0, mult=1e3)
    try:
        assert _init_decay(lib, 1.5) == 0
        with_prior = lib.mxn_fit_residual_norm()
        assert 1 <= _run_fit(lib) <= 4
        out = _doubles(0.0)
        lib.mxn_fit_params(out)
        assert abs(out[0] - 1.2) < 1e-3 < abs(out[0] - 0.7)
        lib.mxn_fit_free()
        # The table went with the previous init
        assert _init_decay(lib, 1.5) == 0
        assert lib.mxn_fit_residual_norm() < with_prior
        assert 1 <= _run_fit(lib) <= 4
        lib.mxn_fit_params(out)
        assert out[0] == pytest.approx(0.7, rel=1e-8)
    finally:
        lib.mxn_fit_free()


@_MODEL_FN
def _nan_model(n: int, t: float, y: _DP, dydt: _DP, pars: _DP) -> None:  # noqa: ARG001
    dydt[0] = math.nan


def test_failing_start_is_an_error_naming_the_experiment() -> None:
    # A start whose evaluation fails has no accepted point to fall back on: -9, not a
    # penalty residual (failed evaluations later in the fit are rejected steps).
    lib = mxlpy_native.load()
    _setup(lib)
    lib.mxn_fit_set_fns(
        ct.cast(_nan_model, ct.c_void_p), ct.cast(_nan_model, ct.c_void_p), None, None
    )
    rc = lib.mxn_fit_init(
        1, _doubles(2.0), 1, _doubles(1.0), 1, _ints(0), _ints(0),
        1, _ints(0), _ints(0), _doubles(1.0),
        0, _ints(), 1, _ints(_TIME_COURSE),
        _ints(1), _ints(1), 1, _doubles(1.0), _doubles(),
        1, _doubles(1.0), _doubles(1.0), 0, _RADAU5, 1e-8, 1e-10, 1e-10, 1e6,
    )  # fmt: skip
    assert rc == -9
    assert lib.mxn_fit_failed_experiment() == 0
    lib.mxn_fit_free()


def test_fit_init_tree_fits_a_from_continuation() -> None:
    # One op tree, two nodes: x = 2 decays to t = 1 (data at 1), then a `from`
    # continuation integrates one more unit (data at 1 + 1). k is fitted once over both.
    lib = mxlpy_native.load()
    lib.mxn_model_add.argtypes = [ct.c_int, ct.c_int, ct.c_ssize_t, ct.c_ssize_t, ct.c_int,
        ct.c_void_p, ct.c_ssize_t, ct.c_ssize_t, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p,
        ct.c_void_p, ct.c_int, ct.c_ssize_t, ct.c_ssize_t]  # fmt: skip
    plain = ct.cast(_decay, ct.c_void_p).value
    aug = ct.cast(_decay_aug, ct.c_void_p).value
    h = lib.mxn_model_add(1, 1, plain, 0, 1, _ints(0), aug, 0, 0, None, 0, None, None, 0, 0, 0)
    assert h >= 0
    k_true = 0.7
    # ops: RESTART, INTEGRATE(1; [1]), EMIT | RESTART, INTEGRATE(1; [1]), EMIT
    op_code = _ints(1, 2, 6, 1, 2, 6)
    op_iarg = _ints(0, 0, 1, 1, 1, 2)
    op_darg = _ints(0, 0, 2, 3, 3, 5)
    iargs = _ints(1, 1)
    dargs = _doubles(1.0, 1.0, math.nan, 1.0, 1.0, math.nan)
    data = _doubles(2 * math.exp(-k_true), 2 * math.exp(-2 * k_true))
    d = ct.c_double
    i, p = ct.c_int, ct.c_void_p
    lib.mxn_fit_init_tree.argtypes = [i, p, i, *[p] * 4, i, *[p] * 5, i, p, i, *[p] * 3, i,
        *[p] * 3, i, *[p] * 5, i, p, i, d, d]  # fmt: skip
    rc = lib.mxn_fit_init_tree(
        1, _ints(h), 2, _ints(-1, 0), _ints(0, 0), _ints(0, 3), _ints(3, 3),
        6, op_code, None, None, op_iarg, op_darg, 2, iargs, 6, dargs,
        _doubles(2.0), _doubles(0.2), 1, _doubles(0.2), _ints(0), _ints(1),
        1, _ints(0), _ints(0), _doubles(1.0), _ints(0, 1), _ints(1, 1), 2, data,
        _RADAU5, 1e-10, 1e-12,
    )  # fmt: skip
    try:
        assert rc == 0
        info = 5
        for _ in range(20):
            info = lib.mxn_fit_chunk(50)
            if info != 5:
                break
        assert 1 <= info <= 4
        out = _doubles(0.0)
        lib.mxn_fit_params(out)
        assert out[0] == pytest.approx(k_true, rel=1e-7)
    finally:
        lib.mxn_fit_free()
        lib.mxn_model_remove(h)


_HOST_FN = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int, _DP, ct.c_int, _DP, _DP)


def test_fit_init_tree_with_a_host_experiment() -> None:
    # One op-tree node (decay from x = 2, data at 1) and one host condition (ABI 10)
    # whose residual is 3 (k - 0.7): its row follows the data row, and a failing host
    # condition at the start is experiment n_nodes + h.
    lib = mxlpy_native.load()
    lib.mxn_model_add.argtypes = [ct.c_int, ct.c_int, ct.c_ssize_t, ct.c_ssize_t, ct.c_int,
        ct.c_void_p, ct.c_ssize_t, ct.c_ssize_t, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p,
        ct.c_void_p, ct.c_int, ct.c_ssize_t, ct.c_ssize_t]  # fmt: skip
    plain = ct.cast(_decay, ct.c_void_p).value
    aug = ct.cast(_decay_aug, ct.c_void_p).value
    h = lib.mxn_model_add(1, 1, plain, 0, 1, _ints(0), aug, 0, 0, None, 0, None, None, 0, 0, 0)
    assert h >= 0
    k_true = 0.7
    calls: list[int] = []
    fail = [False]

    def host(  # noqa: PLR0913, PLR0917 (the C signature)
        exp: int, n_theta: int, theta: Any, want_jac: int, res: Any, jac: Any
    ) -> int:
        calls.append(want_jac)
        if exp != 0 or n_theta != 1 or fail[0]:
            return 1
        res[0] = 3.0 * (theta[0] - k_true)
        if want_jac:
            jac[0] = 3.0
        return 0

    host_fn = _HOST_FN(host)
    lib.mxn_fit_tree_host.argtypes = [ct.c_int, ct.c_void_p, ct.c_ssize_t]
    d = ct.c_double
    i, p = ct.c_int, ct.c_void_p
    lib.mxn_fit_init_tree.argtypes = [i, p, i, *[p] * 4, i, *[p] * 5, i, p, i, *[p] * 3, i,
        *[p] * 3, i, *[p] * 5, i, p, i, d, d]  # fmt: skip

    def init() -> int:
        return lib.mxn_fit_init_tree(
            1, _ints(h), 1, _ints(-1), _ints(0), _ints(0), _ints(3),
            3, _ints(1, 2, 6), None, None, _ints(0, 0, 1), _ints(0, 0, 2), 1, _ints(1),
            3, _doubles(1.0, 1.0, math.nan),
            _doubles(2.0), _doubles(0.2), 1, _doubles(0.2), _ints(0), _ints(1),
            1, _ints(0), _ints(0), _doubles(1.0), _ints(0), _ints(1), 1,
            _doubles(2 * math.exp(-k_true)), _RADAU5, 1e-10, 1e-12,
        )  # fmt: skip

    try:
        assert lib.mxn_fit_tree_host(1, _ints(1), ct.cast(host_fn, ct.c_void_p).value) == 0
        assert init() == 0
        jac = _doubles(0.0, 0.0)
        lib.mxn_fit_jacobian(jac)
        # the host row, d res / d ln k = 3 k
        assert jac[1] == pytest.approx(3 * 0.2, rel=1e-12)
        info = 5
        for _ in range(20):
            info = lib.mxn_fit_chunk(50)
            if info != 5:
                break
        assert 1 <= info <= 4
        out = _doubles(0.0)
        lib.mxn_fit_params(out)
        assert out[0] == pytest.approx(k_true, rel=1e-7)
        assert 1 in calls
        lib.mxn_fit_free()
        fail[0] = True
        lib.mxn_fit_tree_host(1, _ints(1), ct.cast(host_fn, ct.c_void_p).value)
        assert init() == -9
        assert lib.mxn_fit_failed_experiment() == 1
    finally:
        lib.mxn_fit_free()
        lib.mxn_model_remove(h)
