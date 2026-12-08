# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""The compiled solvers load, match the Python package and solve dy/dt = -k y."""

from __future__ import annotations

import ctypes as ct
import math

import pytest

import mxlpy_native

_DP = ct.POINTER(ct.c_double)
_MODEL_FN = ct.CFUNCTYPE(None, ct.c_int, ct.c_double, _DP, _DP, _DP)


@_MODEL_FN
def _decay(n: int, t: float, y: _DP, dydt: _DP, pars: _DP) -> None:  # noqa: ARG001
    for i in range(n):
        dydt[i] = -pars[0] * y[i]


@_MODEL_FN
def _decay_jac(n: int, t: float, y: _DP, jac: _DP, pars: _DP) -> None:  # noqa: ARG001
    # Column-major n x n: -k on the diagonal
    for i in range(n * n):
        jac[i] = 0.0
    for i in range(n):
        jac[i + i * n] = -pars[0]


def _arr(*values: float) -> ct.Array:
    return (ct.c_double * len(values))(*values)


def test_abi_matches() -> None:
    assert mxlpy_native.load().mxn_abi_version() == mxlpy_native.ABI_VERSION


@pytest.mark.parametrize("jacobian", ["finite_difference", "analytic"])
@pytest.mark.parametrize("method", ["radau", "lsoda", "cvode-bdf", "cvode-adams"])
def test_solve_exponential_decay(method: str, jacobian: str) -> None:
    lib = mxlpy_native.load()
    t_out = [0.0, 0.5, 1.0, 2.0]
    y, pars, t, out = _arr(1.0, 2.0), _arr(0.7), _arr(*t_out), _arr(*[0.0] * 8)
    lib.mxn_set_model.argtypes = [ct.c_void_p]
    lib.mxn_set_model(ct.cast(_decay, ct.c_void_p))
    jac = ct.cast(_decay_jac, ct.c_void_p) if jacobian == "analytic" else ct.c_void_p(0)
    head = (2, y, pars, jac, ct.c_double(1e-10), ct.c_double(1e-10), 100_000)
    if method == "radau":
        rc = lib.mxn_radau(*head, 0, len(t_out), t, out)
        assert rc == 1
    elif method == "lsoda":
        rc = lib.mxn_lsoda(*head, len(t_out), t, out)
        assert rc == 2
    else:
        rc = lib.mxn_cvode(*head, int(method == "cvode-adams"), len(t_out), t, out)
        assert rc == 1
    for i, ti in enumerate(t_out):
        assert out[2 * i] == pytest.approx(math.exp(-0.7 * ti), rel=1e-7)
        assert out[2 * i + 1] == pytest.approx(2 * math.exp(-0.7 * ti), rel=1e-7)


def test_missing_library_explains_reinstall(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mxlpy_native, "EXTENSION_SUFFIXES", [".nope"])
    with pytest.raises(mxlpy_native.NativeInstallError, match="force-reinstall"):
        mxlpy_native.library_path()


def test_diagnostics_pass() -> None:
    from mxlpy_native.__main__ import main  # noqa: PLC0415

    assert main() == 0


@_MODEL_FN
def _decay_aug(n: int, t: float, y: _DP, dydt: _DP, pars: _DP) -> None:  # noqa: ARG001
    # [x, S_k, S_x0]: S_k' = -k S_k - x, S_x0' = -k S_x0
    k = pars[0]
    dydt[0] = -k * y[0]
    dydt[1] = -k * y[1] - y[0]
    dydt[2] = -k * y[2]


@pytest.mark.parametrize("ism", [1, 2])
@pytest.mark.parametrize("adams", [0, 1])
def test_cvode_sens_exponential_decay(adams: int, ism: int) -> None:
    """mxn_cvode_sens: d x / d k = -t x0 e^(-k t) and d x / d x0 = e^(-k t), by CVODES."""
    lib = mxlpy_native.load()
    lib.mxn_cvode_sens.restype = ct.c_int
    lib.mxn_cvode_sens.argtypes = [ct.c_void_p] * 3 + [
        ct.c_int, ct.c_int, _DP, _DP, ct.c_double, ct.c_double,
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, _DP, _DP, _DP,
    ]  # fmt: skip
    k, x0, t_out = 0.7, 2.0, [0.0, 0.5, 1.0, 2.0, 4.0]
    y, pars, t = _arr(x0, 0.0, 1.0), _arr(k), _arr(*t_out)
    out, stats = _arr(*[0.0] * (3 * len(t_out))), _arr(*[0.0] * 6)
    rc = lib.mxn_cvode_sens(
        ct.cast(_decay, ct.c_void_p), None, ct.cast(_decay_aug, ct.c_void_p),
        1, 2, y, pars, 1e-10, 1e-12, 0, adams, ism, len(t_out), t, out, stats,
    )  # fmt: skip
    assert rc == 1
    assert stats[2] > 0  # sensitivity RHS evaluations
    for i, ti in enumerate(t_out):
        e = math.exp(-k * ti)
        assert out[3 * i] == pytest.approx(x0 * e, rel=1e-7, abs=1e-12)
        assert out[3 * i + 1] == pytest.approx(-ti * x0 * e, rel=1e-7, abs=1e-12)
        assert out[3 * i + 2] == pytest.approx(e, rel=1e-7, abs=1e-12)
    assert list(y) == out[-3:]
