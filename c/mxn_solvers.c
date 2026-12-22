/* RADAU5, LSODA and CVODE for MxlPy's Native integrator, returning values at requested
 * time points, and CVODES' forward sensitivities. The same source builds the native wheel
 * and solvers.wasm. The solvers themselves are vendored from mxl-solvers (see
 * vendor/VENDORED); CVODES is SUNDIALS' (vendor/sundials, BSD-3-Clause, see
 * vendor/SUNDIALS-LICENCE.txt). RADAU5 and this file keep global state, so only one solve
 * can run at a time in a process. */
#include "discrete_adjoint.h"
#include "events.h"
#include "f2c.h"
#include "finite_jacobian.h"
#include "interrupt.h"
#include "lsoda.h"
#include "op_tree.h"
#include "solver_common.h"
#include <cvodes/cvodes.h>
#include <nvector/nvector_serial.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sunnonlinsol/sunnonlinsol_fixedpoint.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define MXN_API __declspec(dllexport)
#else
#define MXN_API
#endif

/* Bump whenever an exported signature or its meaning changes, together with ABI_VERSION
 * in mxlpy_native/__init__.py and the version MxlPy's Native integrator expects. */
#define MXN_ABI_VERSION 17
MXN_API int mxn_abi_version(void) { return MXN_ABI_VERSION; }

/* The address of the interrupt flag (ABI 16, interrupt.h): writing a nonzero value from another
 * thread stops the running solve within about one step, and any new one at once, until it is
 * set back to 0. mxn_radau, mxn_lsoda, mxn_cvode, mxn_cvode_sens and mxn_da_* then return -97,
 * mxn_adjoint_vjp -1097, op trees have the node status -97; a fit sees a failed evaluation, so
 * stop it with mxn_fit_set_cancel_fn too. */
MXN_API volatile int *mxn_interrupt_flag(void) { return &mxs_interrupt; }

extern int radau5_(integer *n, U_fp fcn, doublereal *x, doublereal *y, doublereal *xend, doublereal *h,
                   doublereal *rtol, doublereal *atol, integer *itol, U_fp jac, integer *ijac, integer *mljac,
                   integer *mujac, U_fp mas, integer *imas, integer *mlmas, integer *mumas, U_fp solout,
                   integer *iout, doublereal *work, integer *lwork, integer *iwork, integer *liwork,
                   doublereal *rpar, integer *ipar, integer *idid);
extern doublereal contr5_(integer *i, doublereal *x, doublereal *cont, integer *lrc);
extern double radau5_jac_growth;

static ModelFn g_model;
/* The model's Jacobian df/dy (ModelFn signature, n x n column-major), NULL = the solvers'
 * finite differences. Called through finite_jacobian, which differences its non-finite columns. */
static ModelFn g_jac;
static double *g_pars; /* LSODA's right-hand side takes no parameter array. */
static const double *g_t_out;
static double *g_y_out;
static int g_n_out, g_next;

/* Shared by mxn_radau, mxn_lsoda and mxn_cvode: 1 if the request is unusable — no output time,
 * a non-finite time, state or tolerance, a negative tolerance, or output times that aren't
 * monotone (repeats are fine) — so the solvers refuse it with their bad-input code instead of
 * reading out of bounds or integrating nonsense. */
static int bad_request(int n, const double *y, double rtol, double atol, int n_out, const double *t_out) {
    if (n < 0 || n_out < 1 || !isfinite(rtol) || !isfinite(atol) || rtol < 0 || atol < 0) return 1;
    for (int i = 0; i < n; i++)
        if (!isfinite(y[i])) return 1;
    const double dir = t_out[n_out - 1] >= t_out[0] ? 1.0 : -1.0;
    for (int k = 0; k < n_out; k++) {
        if (!isfinite(t_out[k])) return 1;
        if (k > 0 && (t_out[k] - t_out[k - 1]) * dir < 0) return 1;
    }
    return 0;
}

/* Nothing to integrate (no state, or all output times equal): every row is y. */
static int trivial_request(int n, const double *y, int n_out, const double *t_out, double *y_out) {
    if (n > 0 && t_out[n_out - 1] != t_out[0]) return 0;
    for (int k = 0; k < n_out; k++) memcpy(y_out + (size_t)k * (size_t)n, y, (size_t)n * sizeof(double));
    return 1;
}

#define DEFAULT_NMAX 100000

/* A function pointer natively, a table index in wasm. */
MXN_API void mxn_set_model(intptr_t model) { g_model = (ModelFn)model; }

static int fcn_dispatch(integer *n, doublereal *x, doublereal *y, doublereal *f, doublereal *rpar, integer *ipar) {
    (void)ipar;
    g_model((int)*n, *x, y, f, rpar);
    return 0;
}

static int radau_jac(integer *n, doublereal *x, doublereal *y, doublereal *dfy, integer *ldfy,
                     doublereal *rpar, integer *ipar) {
    (void)ldfy; /* full Jacobian: ldfy == n */
    (void)ipar;
    finite_jacobian(g_model, g_jac, (int)*n, *x, y, dfy, rpar);
    return 0;
}
static int no_mas(void) { return 0; }

static double g_dir; /* direction of integration, +1 or -1 */

/* The solvers' continuous output as the step hook's (solver_common.h, set by
 * mxn_integrate_events only). */
typedef struct {
    doublereal *cont;
    integer *lrc, n;
} RadauDense;
static void radau_dense(double t, double *out, void *ctx) {
    RadauDense *d = ctx;
    for (integer i = 1; i <= d->n; i++) out[i - 1] = contr5_(&i, &t, d->cont, d->lrc);
}

static int solout(integer *nr, doublereal *xold, doublereal *x, doublereal *y, doublereal *cont, integer *lrc,
                  integer *n, doublereal *rpar, integer *ipar, integer *irtrn) {
    (void)rpar; (void)ipar;
    *irtrn = mxs_interrupt ? -1 : 1; /* < 0 stops RADAU5 with IDID = 2 */
    while (g_next < g_n_out && (g_t_out[g_next] - *x) * g_dir <= 0) {
        double *row = g_y_out + (size_t)g_next * (size_t)*n;
        doublereal s = g_t_out[g_next];
        /* CONTR5 only exists from the second call on (nr == 1 comes before any step). */
        if (s == *x || *nr < 2) {
            memcpy(row, y, (size_t)*n * sizeof(double));
        } else {
            for (integer i = 1; i <= *n; i++) row[i - 1] = contr5_(&i, &s, cont, lrc);
        }
        g_next++;
    }
    if (step_hook && *nr >= 2) {
        RadauDense d = {cont, lrc, *n};
        if (call_step_hook(*xold, *x, y, radau_dense, &d)) *irtrn = -1;
    }
    return 0;
}

/* Integrates from t_out[0] to t_out[n_out - 1], writing rows of n values into y_out. The
 * output times are monotone in either direction (t_out[n_out - 1] < t_out[0] integrates
 * backward) and may repeat. y holds the initial state on entry and the final state on
 * return. jac is the model's Jacobian (see g_jac), 0 for finite differences. nmax <= 0 means
 * 100000 steps. Returns RADAU5's IDID: positive on success, -1 bad input (also no output
 * time, non-finite values, unsorted output times), -2 too many steps, -3 step too small
 * (also a non-finite right-hand side), -4 singular matrix. Returns -5 if allocation fails
 * or the result isn't finite, -97 if interrupted (mxn_interrupt_flag). */
MXN_API int mxn_radau(int n, double *y, double *pars, intptr_t jac, double rtol, double atol, int nmax,
                      int reuse_jacobian, int n_out, const double *t_out, double *y_out) {
    if (bad_request(n, y, rtol, atol, n_out, t_out)) return -1;
    if (trivial_request(n, y, n_out, t_out, y_out)) return 1;
    if (nmax <= 0) nmax = DEFAULT_NMAX;
    g_jac = (ModelFn)jac;
    integer N = n, itol = 0, ijac = jac ? 1 : 0, mljac = n, mujac = n, imas = 0, mlmas = n, mumas = n, iout = 1, idid = 0, ipar = 0;
    integer lwork = 4 * N * N + 12 * N + 20, liwork = 3 * N + 20;
    doublereal *work = calloc((size_t)lwork, sizeof(doublereal));
    integer *iwork = calloc((size_t)liwork, sizeof(integer));
    if (!work || !iwork) {
        free(work);
        free(iwork);
        return -5;
    }
    doublereal x = t_out[0], xend = t_out[n_out - 1], h = 0.0, rt = rtol, at = atol;
    iwork[0] = 1;    /* IWORK(1): Hessenberg form */
    iwork[1] = nmax; /* IWORK(2): maximal number of steps */
    radau5_jac_growth = 0.0;
    if (reuse_jacobian) {
        /* Faster on larger stiff models, less accurate on some small ones, and too
         * rough for finite differences across parameters. See misc/mxl-perf. */
        iwork[2] = 10;
        work[2] = 0.05;
        work[5] = 1.5;
        radau5_jac_growth = 8.0;
    }
    g_t_out = t_out;
    g_y_out = y_out;
    g_n_out = n_out;
    g_next = 0;
    g_dir = xend >= x ? 1.0 : -1.0;
    radau5_(&N, (U_fp)fcn_dispatch, &x, y, &xend, &h, &rt, &at, &itol, (U_fp)radau_jac, &ijac, &mljac, &mujac,
            (U_fp)no_mas, &imas, &mlmas, &mumas, (U_fp)solout, &iout, work, &lwork, iwork, &liwork, pars, &ipar, &idid);
    free(work);
    free(iwork);
    if (idid == 2) return hook_stopped() ? MXS_HOOK_STOP : MXS_INTERRUPTED;
    /* the last step's x + (xend - x) can round to an ulp short of xend: y is the state there */
    for (; idid == 1 && g_next < n_out; g_next++)
        memcpy(y_out + (size_t)g_next * (size_t)n, y, (size_t)n * sizeof(double));
    if (idid > 0) {
        for (int i = 0; i < n; i++) {
            if (!isfinite(y[i])) return -5;
        }
    }
    return (int)idid;
}

static void lsoda_fcn(int *n, double *t, double *y, double *dydt) { g_model(*n, *t, y, dydt, g_pars); }

typedef struct {
    double *rwork;
    lsoda_common_struct_t *S;
} LsodaDense;
static void lsoda_dense(double t, double *out, void *ctx) {
    LsodaDense *d = ctx;
    int iflag = 0;
    lsoda_intdy(t, 0, d->rwork, out, &iflag, d->S);
}

static void lsoda_jac(int *n, double *t, double *y, int *ml, int *mu, double *pd, int *nrowpd) {
    (void)ml; (void)mu; (void)nrowpd; /* full Jacobian: nrowpd == n */
    finite_jacobian(g_model, g_jac, *n, *t, y, pd, g_pars);
}

/* Same contract as mxn_radau, with LSODA (SciPy's C translation), using jac or its
 * internal finite-difference Jacobian. nmax caps the total number of steps (<= 0: 100000).
 * Returns 2 on success, or LSODA's negative ISTATE: -1 too many steps, -2 too much accuracy
 * requested, -3 bad input, -4 repeated error test failures, -5 repeated convergence
 * failures, -6 an error weight became zero. Returns -7 if the step size became negligible
 * (a singularity or a non-finite right-hand side), -9 if allocation fails or the result
 * isn't finite, -97 if interrupted (mxn_interrupt_flag). */
MXN_API int mxn_lsoda(int n, double *y, double *pars, intptr_t jac, double rtol, double atol, int nmax,
                      int n_out, const double *t_out, double *y_out) {
    if (bad_request(n, y, rtol, atol, n_out, t_out)) return -3;
    if (trivial_request(n, y, n_out, t_out, y_out)) return 2;
    if (nmax <= 0) nmax = DEFAULT_NMAX;
    g_jac = (ModelFn)jac;
    /* Work array sizes as in SciPy's odepack: Adams up to order 12, BDF up to 5. */
    const int lrn = 20 + n * 13 + 3 * n, lrs = 20 + n * 6 + 3 * n + n * n + 2;
    const int lrw = lrn > lrs ? lrn : lrs, liw = 20 + n;
    double *rwork = calloc((size_t)lrw, sizeof(double));
    int *iwork = calloc((size_t)liw, sizeof(int));
    if (!rwork || !iwork) {
        free(rwork);
        free(iwork);
        return -9;
    }
    /* One step at a time (ITASK = 5) and never past the last output time (TCRIT): models
     * needn't be defined beyond it. Rows come from LSODA's interpolant over each step. */
    const double t_end = t_out[n_out - 1], dir = t_end >= t_out[0] ? 1.0 : -1.0;
    int itask = 5, istate = 1, iopt = 1, k = 0;
    rwork[0] = t_end; /* RWORK(1): TCRIT */
    iwork[5] = nmax;  /* IWORK(6): steps allowed per call */
    lsoda_common_struct_t S = {0};
    double t = t_out[0];
    g_pars = pars;
    for (; k < n_out && t_out[k] == t; k++) memcpy(y_out + (size_t)k * (size_t)n, y, (size_t)n * sizeof(double));
    while (k < n_out && istate > 0) {
        if (mxs_interrupt) {
            istate = MXS_INTERRUPTED;
            break;
        }
        double tout = t_end;
        const double t_old = t;
        lsoda(lsoda_fcn, n, y, &t, &tout, 1, &rtol, &atol, &itask, &istate, &iopt, rwork, lrw, iwork, liw,
              jac ? lsoda_jac : NULL, jac ? 1 : 2, &S);
        if (istate < 0) break;
        for (; k < n_out && (t_out[k] - t) * dir <= 0; k++) {
            double *row = y_out + (size_t)k * (size_t)n;
            int iflag = 0;
            if (t_out[k] == t) memcpy(row, y, (size_t)n * sizeof(double));
            else lsoda_intdy(t_out[k], 0, rwork, row, &iflag, &S);
        }
        LsodaDense d = {rwork, &S};
        if (call_step_hook(t_old, t, y, lsoda_dense, &d)) break;
        if (iwork[10] > nmax) istate = -1; /* IWORK(11): steps so far */
        /* |h| below the spacing of doubles at t: LSODA only warns (MXHNIL = 10 times). */
        else if (S.nhnil >= 10) istate = -7;
    }
    free(rwork);
    free(iwork);
    if (istate < 0) return istate;
    for (int i = 0; i < n; i++) {
        if (!isfinite(y[i])) return -9;
    }
    return 2;
}

static int cvode_jac(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix J, void *user_data, N_Vector tmp1,
                     N_Vector tmp2, N_Vector tmp3) {
    (void)fy; (void)user_data; (void)tmp1; (void)tmp2; (void)tmp3;
    finite_jacobian(g_model, g_jac, (int)N_VGetLength(y), t, N_VGetArrayPointer(y), SM_DATA_D(J),
                    g_pars); /* column-major */
    return 0;
}

typedef struct {
    void *mem;
    N_Vector tmp;
} CvodeDense;
static void cvode_dense(double t, double *out, void *ctx) {
    CvodeDense *d = ctx;
    CVodeGetDky(d->mem, t, 0, d->tmp);
    memcpy(out, N_VGetArrayPointer(d->tmp), (size_t)N_VGetLength(d->tmp) * sizeof(double));
}

static int cvode_rhs(sunrealtype t, N_Vector y, N_Vector dydt, void *user_data) {
    (void)user_data;
    int n = (int)N_VGetLength(y);
    double *f = N_VGetArrayPointer(dydt);
    g_model(n, t, N_VGetArrayPointer(y), f, g_pars);
    for (int i = 0; i < n; i++) {
        if (!isfinite(f[i])) return 1; /* recoverable: CVODE retries with a smaller step */
    }
    return 0;
}

/* mxn_cvode: the step size became negligible (see there). */
#define MXN_CVODE_STALLED (-98)

/* Same contract as mxn_lsoda, with SUNDIALS' CVODE: BDF with Newton iteration and jac or a
 * dense difference-quotient Jacobian, or with adams != 0, Adams-Moulton with fixed-point
 * iteration. nmax caps the total number of steps (<= 0: 100000). Returns 1 on success, or
 * CVODE's negative flag: -1 too many steps, -2 too much accuracy requested, -3 repeated
 * error test failures, -4 repeated convergence failures, -8 the right-hand side kept
 * failing (non-finite), -22 bad input (also no output time, non-finite values, unsorted
 * output times), ... (see cvode.h). Returns -98 if the step size became negligible (a
 * singularity, or a right-hand side that stays non-finite). Returns -99 if allocation fails or the
 * result isn't finite, -97 if interrupted (mxn_interrupt_flag). */
MXN_API int mxn_cvode(int n, double *y, double *pars, intptr_t jac, double rtol, double atol, int nmax,
                      int adams, int n_out, const double *t_out, double *y_out) {
    if (bad_request(n, y, rtol, atol, n_out, t_out)) return CV_ILL_INPUT;
    if (trivial_request(n, y, n_out, t_out, y_out)) return 1;
    if (nmax <= 0) nmax = DEFAULT_NMAX;
    g_jac = (ModelFn)jac;
    SUNContext ctx = NULL;
    if (SUNContext_Create(SUN_COMM_NULL, &ctx) != 0) return -99;
    N_Vector v = N_VMake_Serial(n, y, ctx); /* works on y in place */
    void *mem = CVodeCreate(adams ? CV_ADAMS : CV_BDF, ctx);
    SUNMatrix A = NULL;
    SUNLinearSolver ls = NULL;
    SUNNonlinearSolver nls = NULL;
    int flag = (v && mem) ? CV_SUCCESS : -99;
    g_pars = pars;
    if (flag == CV_SUCCESS) flag = CVodeInit(mem, cvode_rhs, t_out[0], v);
    if (flag == CV_SUCCESS) flag = CVodeSStolerances(mem, rtol, atol);
    /* Never step past the last output time: models needn't be defined beyond it. */
    if (flag == CV_SUCCESS) flag = CVodeSetStopTime(mem, t_out[n_out - 1]);
    if (flag == CV_SUCCESS && adams) {
        nls = SUNNonlinSol_FixedPoint(v, 0, ctx);
        flag = nls ? CVodeSetNonlinearSolver(mem, nls) : -99;
    } else if (flag == CV_SUCCESS) {
        A = SUNDenseMatrix(n, n, ctx);
        ls = A ? SUNLinSol_Dense(v, A, ctx) : NULL;
        flag = ls ? CVodeSetLinearSolver(mem, ls, A) : -99;
        if (flag == CV_SUCCESS && jac) flag = CVodeSetJacFn(mem, cvode_jac);
    }
    /* One step at a time (CV_ONE_STEP, never past the stop time), rows from CVODE's
     * interpolant: the same steps as CV_NORMAL, but a step that no longer moves t (a
     * singularity, or a right-hand side that is non-finite beyond some t, which CVODE retries
     * with ever smaller steps) is caught after MXHNIL = 10 such steps instead of using up
     * nmax. */
    const double t_end = t_out[n_out - 1], dir = t_end >= t_out[0] ? 1.0 : -1.0;
    N_Vector row = flag == CV_SUCCESS ? N_VNew_Serial(n, ctx) : NULL;
    if (flag == CV_SUCCESS && !row) flag = -99;
    double t = t_out[0];
    int k = 0, tiny_steps = 0;
    for (; k < n_out && t_out[k] == t; k++) memcpy(y_out + (size_t)k * (size_t)n, y, (size_t)n * sizeof(double));
    while (k < n_out && flag >= 0) {
        if (mxs_interrupt) {
            flag = MXS_INTERRUPTED;
            break;
        }
        long int steps = 0;
        CVodeGetNumSteps(mem, &steps);
        if (steps >= nmax) {
            flag = CV_TOO_MUCH_WORK;
            break;
        }
        const double t_old = t;
        flag = CVode(mem, t_end, v, &t, CV_ONE_STEP);
        if (flag < 0) break;
        for (; k < n_out && (t_out[k] - t) * dir <= 0; k++) {
            double *dst = y_out + (size_t)k * (size_t)n;
            if (t_out[k] == t) {
                memcpy(dst, y, (size_t)n * sizeof(double));
            } else {
                CVodeGetDky(mem, t_out[k], 0, row);
                memcpy(dst, N_VGetArrayPointer(row), (size_t)n * sizeof(double));
            }
        }
        CvodeDense d = {mem, row};
        if (call_step_hook(t_old, t, y, cvode_dense, &d)) break;
        double h = 0;
        CVodeGetLastStep(mem, &h);
        if (fabs(h) <= 4 * DBL_EPSILON * fabs(t) && ++tiny_steps >= 10) flag = MXN_CVODE_STALLED;
    }
    if (row) N_VDestroy(row);
    CVodeFree(&mem);
    SUNNonlinSolFree(nls);
    SUNLinSolFree(ls);
    SUNMatDestroy(A);
    N_VDestroy(v);
    SUNContext_Free(&ctx);
    if (flag < 0) return flag;
    for (int i = 0; i < n; i++) {
        if (!isfinite(y[i])) return -99;
    }
    return 1;
}

/* Same contract as mxn_cvode, for the states and n_s forward sensitivities by CVODES' own
 * corrector (mxl-solvers' run_cvode_sens, see cvodes_wrapper.c): y_aug = [y, S_0, ...,
 * S_{n_s-1}] (n_y (1 + n_s) values, parameter-major; S_j(t_out[0]) as given), model the
 * states' RHS (n_y outputs), jac its compiled Jacobian (0: difference quotients), augmented
 * the augmented RHS (n_y (1 + n_s) outputs), the sensitivity RHS of all directions at once.
 * ism: 1 simultaneous, 2 staggered corrector. y_out receives n_out rows of y_aug's layout;
 * y_aug the values at t_out[n_out - 1]. stats (6 values, see cvodes_wrapper.h): steps,
 * f evaluations, sensitivity-RHS evaluations, sensitivity error-test failures, steps whose
 * sensitivity solve failed, sensitivity convergence failures, also on failure. Returns 1, or
 * CVODES' negative flag (as mxn_cvode, plus -41 .. -44 for a failing sensitivity RHS), -98
 * stalled, -99 out of memory or a non-finite result. */
/* mxl-solvers' cvodes_wrapper.c */
int run_cvode_sens(int n_y, int n_s, ModelFn f, ModelFn jac, ModelFn aug, int ism, int adams, double t_start,
                   double t_end, double *y_aug, double *rpar, double rtol, double atol, double h_init, int nmax,
                   double *stats);

MXN_API int mxn_cvode_sens(intptr_t model, intptr_t jac, intptr_t augmented, int n_y, int n_s, double *y_aug,
                           double *pars, double rtol, double atol, int nmax, int adams, int ism, int n_out,
                           const double *t_out, double *y_out, double *stats) {
    if (n_s < 0 || n_out < 1) return CV_ILL_INPUT;
    const int n_aug = n_y * (1 + n_s);
    if (bad_request(n_aug, y_aug, rtol, atol, n_out, t_out)) return CV_ILL_INPUT;
    init_output(n_out, n_aug);
    set_output_grid(t_out, n_out);
    int flag = run_cvode_sens(n_y, n_s, (ModelFn)model, (ModelFn)jac, (ModelFn)augmented, ism, adams, t_out[0],
                              t_out[n_out - 1], y_aug, pars, rtol, atol, 0.0, nmax, stats);
    if (flag == 1 && get_out_n() != n_out) flag = -99;
    if (flag == 1) memcpy(y_out, get_out_y(), (size_t)n_out * (size_t)n_aug * sizeof(double));
    free_output();
    return flag;
}

/* Evaluates fn once per row of y, writing n_out values per row into out. */
MXN_API void mxn_eval_rows(intptr_t fn, int n, int n_out, int rows, const double *t, double *y, double *out,
                           double *pars) {
    ModelFn f = (ModelFn)fn;
    for (int r = 0; r < rows; r++) {
        f(n, t[r], y + (size_t)r * (size_t)n, out + (size_t)r * (size_t)n_out, pars);
    }
}

/* ------------------------------------------------------------------ */
/* Levenberg-Marquardt fits with forward sensitivities                 */
/* ------------------------------------------------------------------ */
/* Exported wrappers around mxl-solvers' jacobian_wrapper.c (lmder over an augmented system of
 * states and sensitivities, see its header comment) and fit_experiments.h, which defines the
 * experiment layout. Like the solvers above, a fit keeps global state, so only one runs at a
 * time. Functions are function pointers natively and table indices in wasm. */
void set_derived_fn(intptr_t fn);
void set_derived_grad_fn(intptr_t fn);
void jacobian_set_plain_fn(intptr_t fn);
void jacobian_set_augmented_fn(intptr_t fn);
void jacobian_set_cancel_fn(intptr_t fn);
int jacobian_set_priors(int n, int *col, int *transform, double *lo, double *hi, double *scale, double *mult);
int jacobian_init(int n_y, double *y0, int n_pars, double *pars, int n_theta, int *theta_idx,
                  int *log_flags, int n_targets, int *target_kind, int *target_index, double *target_scale,
                  int n_ovr, int *ovr_idx, int n_exp, int *exp_kind, int *exp_n_seg, int *exp_n_points,
                  int n_seg_total, double *seg_t_end, double *seg_ovr, int n_points, double *data_t,
                  double *data_y, int n_derived, int solver_id, double rtol, double atol, double ss_tol,
                  double ss_t_max, double target_residual_norm, int progress_interval);
int jacobian_chunk(int maxfev);
int jacobian_get_nfev(void);
double jacobian_get_residual_norm(void);
void jacobian_get_params(double *out);
int jacobian_get_predictions(double *out);
int jacobian_get_jacobian(double *out);
void jacobian_free(void);
int jacobian_failed_experiment(void);
int jacobian_init_tree(int n_handles, int *handles, int n_nodes, int *parent, int *node_model,
                       int *op_start, int *op_count, int n_ops, int *op_code, int *op_flags,
                       int *op_tau, int *op_iarg, int *op_darg, int n_iargs, int *iargs, int n_dargs, double *dargs,
                       double *root_x, double *root_p, int n_theta, double *theta0,
                       int *theta_idx, int *log_flags, int n_targets, int *target_kind,
                       int *target_index, double *target_scale, int *obs_off, int *obs_n,
                       int n_points, double *data_y, int solver_id, double rtol, double atol,
                       double target_residual_norm, int progress_interval);
int jacobian_tree_host(int n_host, int *host_m, intptr_t fn);

/* plain: the model (n_y outputs); augmented: states then sensitivities, parameter-major
 * (n_y * (1 + n_theta) outputs); derived / derived_grad: derived targets and their gradients
 * [d/dy, d/dtheta] per target, 0 if there are none. */
MXN_API void mxn_fit_set_fns(intptr_t plain, intptr_t augmented, intptr_t derived,
                             intptr_t derived_grad) {
    jacobian_set_plain_fn(plain);
    jacobian_set_augmented_fn(augmented);
    set_derived_fn(derived);
    set_derived_grad_fn(derived_grad);
}

/* int cancel(void), polled after every residual and Jacobian evaluation of mxn_fit_chunk:
 * non-zero stops it with -3, the parameters at the last accepted point. 0 never cancels.
 * Global, like mxn_fit_set_fns: reset it to 0 when the function's owner goes away. */
MXN_API void mxn_fit_set_cancel_fn(intptr_t cancel) { jacobian_set_cancel_fn(cancel); }

/* Prior rows of the next mxn_fit_init (copied; that init takes them over, so a fit without
 * this call has none). Row i: r = mult * f(T(theta[col])), T = identity (0), ln (1) or log10
 * (2) of the fitted parameter col (an index into theta_idx), f(u) = (u - hi) / scale above hi,
 * (u - lo) / scale below lo and 0 in between (inclusive). lo = hi gives a Normal prior. The
 * rows follow the data rows in the residual vector and count towards m >= n. scale = 0 is a
 * hard box: no row, but bounds of lmder_bc on the fitted value (on ln theta if log-fitted),
 * which every trial point stays within. n = 0 clears. Returns 0, -1 out of memory. */
MXN_API int mxn_fit_set_priors(int n, int *col, int *transform, double *lo, double *hi, double *scale,
                               double *mult) {
    return jacobian_set_priors(n, col, transform, lo, hi, scale, mult);
}

/* Arguments as jacobian_init (fit_experiments.h): returns 0, -1 out of memory, -2 a fitted
 * parameter is non-finite, a log parameter isn't positive or a start lies outside the support
 * of a prior or a hard box (or a box is empty), -3 inconsistent experiments, -4 a fitted parameter is overridden, -5 derived
 * targets without derived functions, -6 a bad theta index, -7 fewer residuals than fitted
 * parameters, -8 an invalid prior table, -9 the start's evaluation fails (a failed solve or a
 * non-finite model value; mxn_fit_failed_experiment names the experiment). solver_id: 0 RADAU5, 1 DOP853, 2 DOPRI5, 3 LSODA,
 * 4 CVODE BDF, 5 CVODE Adams; with 4 and 5 the Jacobians' sensitivities come from CVODES'
 * corrector (augmented as their RHS), with the others from the augmented system. */
MXN_API int mxn_fit_init(int n_y, double *y0, int n_pars, double *pars, int n_theta, int *theta_idx,
                         int *log_flags, int n_targets, int *target_kind, int *target_index,
                         double *target_scale, int n_ovr, int *ovr_idx, int n_exp, int *exp_kind,
                         int *exp_n_seg, int *exp_n_points, int n_seg_total, double *seg_t_end,
                         double *seg_ovr, int n_points, double *data_t, double *data_y, int n_derived,
                         int solver_id, double rtol, double atol, double ss_tol, double ss_t_max) {
    return jacobian_init(n_y, y0, n_pars, pars, n_theta, theta_idx, log_flags, n_targets, target_kind,
                         target_index, target_scale, n_ovr, ovr_idx, n_exp, exp_kind, exp_n_seg,
                         exp_n_points, n_seg_total, seg_t_end, seg_ovr, n_points, data_t, data_y,
                         n_derived, solver_id, rtol, atol, ss_tol, ss_t_max, -1.0, 0);
}

/* mxn_fit_init for op-tree experiments (jacobian_init_tree, fit_tree.h): fit conditions as
 * one scenario tree over model handles (mxn_model_add), shared `from` prefixes run once per
 * evaluation. theta0 holds the start of the n_theta fitted values, theta_idx[model * n_theta
 * + r] their index in each model's parameters (-1: none), target_index[model * n_targets +
 * t] each target's state or derived output (-1: none), read in the model of the op that
 * recorded the row (ABI 11: an OT_SWITCH changes it within a node); observations per node (obs_off /
 * obs_n, data_y target-major per node), op_flags / op_tau as mxn_run_tree's (op_tau rows are
 * exact at theta0 only: the tree's t_end don't follow theta; their dO is refused, -3, with
 * derived targets). Returns 0, -1 out of memory, -2 / -7 / -8 / -9 as
 * mxn_fit_init, -3 inconsistent, -5 derived targets of a model without derived functions.
 * mxn_fit_params then writes the n_theta fitted values. */
MXN_API int mxn_fit_init_tree(int n_handles, int *handles, int n_nodes, int *parent, int *node_model,
                              int *op_start, int *op_count, int n_ops, int *op_code, int *op_flags,
                              int *op_tau, int *op_iarg, int *op_darg, int n_iargs, int *iargs, int n_dargs, double *dargs,
                              double *root_x, double *root_p, int n_theta, double *theta0,
                              int *theta_idx, int *log_flags, int n_targets, int *target_kind,
                              int *target_index, double *target_scale, int *obs_off, int *obs_n,
                              int n_points, double *data_y, int solver_id, double rtol, double atol) {
    return jacobian_init_tree(n_handles, handles, n_nodes, parent, node_model, op_start, op_count,
                              n_ops, op_code, op_flags, op_tau, op_iarg, op_darg, n_iargs, iargs, n_dargs, dargs, root_x,
                              root_p, n_theta, theta0, theta_idx, log_flags, n_targets, target_kind,
                              target_index, target_scale, obs_off, obs_n, n_points, data_y, solver_id,
                              rtol, atol, -1.0, 0);
}

/* Host experiments of the next mxn_fit_init_tree (fit_tree.h, ABI 10): n_host fit conditions
 * the executor can't run, host_m[h] residual rows each after the data rows, evaluated by
 * int fn(int exp, int n_theta, const double *theta, int want_jac, double *res, double *jac)
 * (residuals, and with want_jac their Jacobian d res / d θ, host_m[h] x n_theta column-major
 * at natural θ; nonzero: the condition failed, a rejected step). The next mxn_fit_init_tree
 * consumes them; mxn_fit_failed_experiment names host experiment h as n_nodes + h. Returns
 * 0, -1 out of memory, -3 invalid arguments. */
MXN_API int mxn_fit_tree_host(int n_host, int *host_m, intptr_t fn) {
    return jacobian_tree_host(n_host, host_m, fn);
}

/* Runs lmder_bc (lmder without hard boxes) for at most maxfev residual evaluations. Returns MINPACK's info: 1-4 converged,
 * 5 out of evaluations (call again to continue), -3 cancelled (mxn_fit_set_cancel_fn), -4 too
 * many failed evaluations in a row (each is a rejected step; mxn_fit_failed_experiment names
 * the last failed experiment), others failed. */
MXN_API int mxn_fit_chunk(int maxfev) { return jacobian_chunk(maxfev); }
/* The experiment (op-tree fits: node, host experiment h: n_nodes + h) whose evaluation
 * failed last, -1 if none. */
MXN_API int mxn_fit_failed_experiment(void) { return jacobian_failed_experiment(); }
MXN_API int mxn_fit_nfev(void) { return jacobian_get_nfev(); }
MXN_API double mxn_fit_residual_norm(void) { return jacobian_get_residual_norm(); }
/* All n_pars parameters, with the fitted ones at their current values (op-tree fits: the
 * n_theta fitted values). */
MXN_API void mxn_fit_params(double *out) { jacobian_get_params(out); }
/* Model values at the data points (n_targets * n_points, NaN for failed experiments). */
MXN_API int mxn_fit_predictions(double *out) { return jacobian_get_predictions(out); }
/* Residual Jacobian at the current parameters, column-major (n_targets * n_points + n_priors,
 * n_theta; the prior rows last, hard boxes have none), with respect to the natural logarithm of log-fitted
 * parameters. */
MXN_API int mxn_fit_jacobian(double *out) { return jacobian_get_jacobian(out); }
MXN_API void mxn_fit_free(void) { jacobian_free(); }

/* ------------------------------------------------------------------ */
/* Op trees (op_tree.h, MxlPy #296)                                    */
/* ------------------------------------------------------------------ */
/* A compiled model structure, registered once: rhs / jac / augmented RHSs as for mxn_cvode_sens
 * (aug_direct: parameter-major sensitivities of the dir_par parameters; aug_general: the
 * general layout, 0 if unused), link: n_link conservation rows of n_y (steady-state IFT), fns
 * / grads: SET's value functions and their gradients [d/dx, d/dp] per output (grads may be
 * NULL), derived / derived_grad: the fit targets' derived values. Returns the handle (>= 0),
 * -1 out of memory, -2 invalid. */
MXN_API int mxn_model_add(int n_y, int n_pars, intptr_t rhs, intptr_t jac, int n_dir_p, int *dir_par,
                          intptr_t aug_direct, intptr_t aug_general, int n_link, double *link, int n_fns,
                          intptr_t *fns, intptr_t *grads, int n_derived, intptr_t derived,
                          intptr_t derived_grad) {
    return ot_model_add(n_y, n_pars, rhs, jac, n_dir_p, dir_par, aug_direct, aug_general, n_link, link,
                        n_fns, fns, grads, n_derived, derived, derived_grad);
}
/* The adjoint RHS of a handle for taped runs (ABI 12): the discrete adjoint's
 * adjoint(n, t, y, lam, p, dlam, dtheta) over all n_pars parameters. 0, or -1 if it isn't one. */
MXN_API int mxn_model_set_vjp(int handle, intptr_t vjp) { return ot_model_set_vjp(handle, vjp); }
/* d(derived)/dt of a handle for taped runs (ABI 14), n_derived outputs; 0: no derived value
 * reads time. The backward adds -dO sum(cotangent * d(derived)/dt) where op_tau has a moving
 * output offset. 0, or -1 if it isn't a handle. */
MXN_API int mxn_model_set_derived_dt(int handle, intptr_t derived_dt) {
    return ot_model_set_derived_dt(handle, derived_dt);
}
/* The events of a handle (ABI 17, OtEvents in op_tree.h; events.h has the rules): op trees and
 * mxn_integrate_events run them. fns: 14 functions, 0 for one that is missing: roots, d roots,
 * roots_dt, trigger, d trigger, trigger_dt, condition, delay, d delay, delay_dt, priority,
 * assignments, d assignments, assignments_dt (d: the gradient [d/dx, d/dp] per output, needed,
 * with the _dt ones, by sensitivities only; those of the trigger are unused). reads_start / reads may be NULL. n_events
 * = 0 removes them. 0, -1 for no handle or out of memory, -2 invalid. */
MXN_API int mxn_model_set_events(int handle, int n_events, const int *flags, int n_roots,
                                 const int *root_event, const int *root_flags, const int *assign_start,
                                 const int *target, const int *reads_start, const int *reads,
                                 const intptr_t *fns) {
    if (n_events == 0) return ot_model_set_events(handle, NULL);
    DerivedFn f[14];
    for (int i = 0; i < 14; i++) f[i] = (DerivedFn)fns[i];
    const OtEvents ev = {n_events, flags, n_roots, root_event, root_flags, {f[0], f[1]}, f[2],
                         {f[3], f[4]}, f[5], f[6], {f[7], f[8]}, f[9], f[10],
                         assign_start, target, {f[11], f[12]}, f[13], reads_start, reads};
    return ot_model_set_events(handle, &ev);
}
MXN_API int mxn_model_remove(int handle) { return ot_model_remove(handle); }
MXN_API void mxn_model_clear(void) { ot_model_clear(); }

/* Runs one scenario tree (ot_run_tree): 0, or an OT_* failure of the whole tree (-101 out of
 * memory, -102 a bad tree, -103 unsupported); per-node failures are in mxn_tree_status.
 * node_model[k] is node k's start model (ABI 11): an OT_SWITCH op moves a node to another
 * handle, so each row has its op's model's n_y / n_pars and a checkpoint its node's end
 * model's (op_tree.h ot_models_of). op_flags NULL; op_tau NULL or, per INTEGRATE, an
 * offset into dargs of 3 n_wrt doubles (ABI 14): its moving step boundary's dτ_start/dθ and
 * dτ_end/dθ on the run's clock, and dO/dθ of the run's start on the output clock. */
MXN_API int mxn_run_tree(int n_handles, int *handles, int n_nodes, int *parent, int *node_model, int *flags,
                         int *op_start, int *op_count, int n_ops, int *op_code, int *op_flags, int *op_tau,
                         int *op_iarg, int *op_darg, int n_iargs, int *iargs, int n_dargs, double *dargs,
                         double *root_x, double *root_p, double *root_S, double *root_P,
                         double *root_offset, int solver_id, double rtol, double atol, int nmax,
                         int n_wrt) {
    return ot_run_tree(n_handles, handles, n_nodes, parent, node_model, flags, op_start, op_count, n_ops,
                       op_code, op_flags, op_tau, op_iarg, op_darg, n_iargs, iargs, n_dargs, dargs, root_x,
                       root_p, root_S, root_P, root_offset, solver_id, rtol, atol, nmax, n_wrt);
}
/* A taped values-only run (ot_run_tree_taped, ABI 13): rows as mxn_run_tree's (S = P = 0),
 * plus a tape whose id lands in *out_tape (-1: none; a run with failed nodes keeps it) for
 * mxn_tree_backward until mxn_tape_free(id) or the removal of a handle it uses. Several
 * tapes live at once; max_tape_bytes is the budget of all of them together. op_flags
 * carries OT_FLAG_TAPE (1) on every INTEGRATE / STEADY, op_tau moving-boundary rows. */
MXN_API int mxn_run_tree_taped(int n_handles, int *handles, int n_nodes, int *parent, int *node_model,
                               int *flags, int *op_start, int *op_count, int n_ops, int *op_code,
                               int *op_flags, int *op_tau, int *op_iarg, int *op_darg, int n_iargs,
                               int *iargs, int n_dargs, double *dargs, double *root_x, double *root_p,
                               double *root_P, double *root_offset, int solver_id, double rtol,
                               double atol, int nmax, int n_wrt, double max_tape_bytes,
                               int *out_tape) {
    return ot_run_tree_taped(n_handles, handles, n_nodes, parent, node_model, flags, op_start, op_count,
                             n_ops, op_code, op_flags, op_tau, op_iarg, op_darg, n_iargs, iargs, n_dargs,
                             dargs, root_x, root_p, root_P, root_offset, solver_id, rtol, atol, nmax,
                             n_wrt, max_tape_bytes, out_tape);
}
/* The gradient of sum(row_cot * rows) of taped run `tape`: dθ (n_wrt) and λ per root
 * (ot_backward). 0 or an OT_* / solver code (a failed node: mxn_tape_failed_node); an
 * unknown or freed id: OT_BAD_TREE (and -1 / 0 / 0 below; freeing it does nothing). */
MXN_API int mxn_tree_backward(int tape, const double *row_cot, double *out_grad, double *out_root_lam) {
    return ot_backward_flat(tape, row_cot, out_grad, out_root_lam);
}
MXN_API int mxn_tape_failed_node(int tape) { return ot_tape_failed_node_flat(tape); }
MXN_API double mxn_tape_bytes(int tape) { return ot_tape_bytes_flat(tape); }
MXN_API int mxn_tape_cot_len(int tape) { return ot_tape_cot_len_flat(tape); }
MXN_API void mxn_tape_free(int tape) { ot_tape_free_flat(tape); }
MXN_API int mxn_tree_rows(void) { return ot_result_rows(); }
MXN_API int mxn_tree_x_len(void) { return ot_result_x_len(); }
MXN_API int mxn_tree_p_len(void) { return ot_result_p_len(); }
MXN_API void mxn_tree_get_rows(int *node, int *op, double *t_out, double *t_local, double *x, double *p,
                               double *S, double *P) {
    ot_result_get_rows(node, op, t_out, t_local, x, p, S, P);
}
MXN_API void mxn_tree_status(int *status) { ot_result_get_status(status); }
MXN_API int mxn_tree_checkpoint(int k, double *x, double *p, double *S, double *P, double *offset_clock) {
    return ot_result_get_checkpoint(k, x, p, S, P, offset_clock);
}
MXN_API void mxn_tree_free(void) { ot_result_free(); }

/* ------------------------------------------------------------------ */
/* Adjoint gradients                                                   */
/* ------------------------------------------------------------------ */
/* Exported wrappers around mxl-solvers' adjoint_wrapper.c: one forward and one backward solve
 * per experiment give the gradient of sum(cotangent * model values) w.r.t. the parameters and
 * the initial state. Global state like the fits, so only one runs at a time. */
void set_forward_model_fn(intptr_t fn);
void set_adjoint_fn(intptr_t fn);
int adjoint_vjp(int n_y, double *y0, int n_pars, double *pars, int n_theta, int *theta_idx,
                int n_targets, int *target_kind, int *target_index, int n_ovr, int *ovr_idx,
                int n_exp, int *exp_kind, int *exp_n_seg, int *exp_n_points, int n_seg_total,
                double *seg_t_end, double *seg_ovr, int n_points, double *data_t,
                double *cotangent, int n_derived, int solver_id, double rtol, double atol,
                double ss_tol, double ss_t_max, double *out_pred, double *out_grad,
                double *out_lambda0);

/* model: the model; adjoint: void(n, t, y, lambda, pars, dlambda, dtheta) writing
 * -(df/dy)^T lambda and -lambda^T df/dtheta; derived / derived_grad as for mxn_fit_set_fns. */
MXN_API void mxn_adjoint_set_fns(intptr_t model, intptr_t adjoint, intptr_t derived,
                                 intptr_t derived_grad) {
    set_forward_model_fn(model);
    set_adjoint_fn(adjoint);
    set_derived_fn(derived);
    set_derived_grad_fn(derived_grad);
}

/* Arguments as adjoint_vjp (adjoint_wrapper.c, fit_experiments.h's experiment layout), with the
 * cotangent in data_y's layout. Returns 0, -1 out of memory, -3 inconsistent experiments, -4 a
 * differentiated parameter is overridden, -5 derived targets without derived functions, -7
 * functions not set, or for a failed forward or backward solve -1000 plus the solver's negative
 * code. */
MXN_API int mxn_adjoint_vjp(int n_y, double *y0, int n_pars, double *pars, int n_theta,
                            int *theta_idx, int n_targets, int *target_kind, int *target_index,
                            int n_ovr, int *ovr_idx, int n_exp, int *exp_kind, int *exp_n_seg,
                            int *exp_n_points, int n_seg_total, double *seg_t_end, double *seg_ovr,
                            int n_points, double *data_t, double *cotangent, int n_derived,
                            int solver_id, double rtol, double atol, double ss_tol, double ss_t_max,
                            double *out_pred, double *out_grad, double *out_lambda0) {
    return adjoint_vjp(n_y, y0, n_pars, pars, n_theta, theta_idx, n_targets, target_kind,
                       target_index, n_ovr, ovr_idx, n_exp, exp_kind, exp_n_seg, exp_n_points,
                       n_seg_total, seg_t_end, seg_ovr, n_points, data_t, cotangent, n_derived,
                       solver_id, rtol, atol, ss_tol, ss_t_max, out_pred, out_grad, out_lambda0);
}

/* ------------------------------------------------------------------ */
/* Discrete adjoint gradients                                          */
/* ------------------------------------------------------------------ */
/* Exported wrappers around mxl-solvers' discrete_adjoint.c (see its header for the
 * arguments): mxn_da_forward integrates a protocol time course with RADAU5, LSODA or CVODE
 * and records it on a tape (*out_tape, an opaque handle), mxn_da_backward returns the exact
 * gradient of sum(cotangent * predictions) of that solution for any number of cotangents,
 * mxn_da_free releases the tape. Tapes are independent, but a forward solve uses the
 * solvers' global state, so only one runs at a time. */
MXN_API int mxn_da_forward(intptr_t model, intptr_t jac, intptr_t derived, int method, int n_y,
                           double t0, const double *y0, int n_pars, int n_seg, const double *seg_t_end,
                           const double *seg_pars, int n_points, const double *t_points,
                           int n_targets, const int *target_kind, const int *target_index,
                           int n_derived, double rtol, double atol, int nmax, int options,
                           double newton_scale, double max_tape_bytes, double *out_pred,
                           DaTape **out_tape) {
    return da_forward(model, jac, derived, method, n_y, t0, y0, n_pars, n_seg, seg_t_end, seg_pars,
                      n_points, t_points, n_targets, target_kind, target_index, n_derived, rtol,
                      atol, nmax, options, newton_scale, max_tape_bytes, out_pred, out_tape);
}

MXN_API int mxn_da_backward(DaTape *tape, intptr_t adjoint, intptr_t derived_grad, int n_theta,
                            const double *cotangent, double *out_grad, double *out_lambda0) {
    return da_backward(tape, adjoint, derived_grad, n_theta, cotangent, out_grad, out_lambda0);
}

MXN_API int mxn_da_replay(const DaTape *tape, const double *seg_pars, const double *y0,
                          double *out_pred) {
    return da_replay(tape, seg_pars, y0, out_pred);
}

MXN_API void mxn_da_free(DaTape *tape) { da_free(tape); }
MXN_API int mxn_da_tape_steps(const DaTape *tape) { return da_tape_steps(tape); }
MXN_API double mxn_da_tape_bytes(const DaTape *tape) { return da_tape_bytes(tape); }

#ifdef MXN_WASM
/* Model math stays inside wasm, rather than calling back into Python. */
#define F1(name) double mxn_##name(double x) { return name(x); }
F1(exp) F1(log) F1(sin) F1(cos) F1(tan) F1(asin) F1(acos) F1(atan)
F1(sinh) F1(cosh) F1(tanh) F1(asinh) F1(acosh) F1(atanh)
double mxn_pow(double a, double b) { return pow(a, b); }
#else
/* Loaded with ctypes, but setuptools builds it as an extension and Windows linkers
 * insist on this symbol. It's never imported. */
MXN_API void PyInit__solvers(void) {}
#endif

/* ------------------------------------------------------------------ */
/* One integration with events (events.h, ABI 17)                      */
/* ------------------------------------------------------------------ */
/* What carries over between the integrations of one simulation: pending executions, fired
 * `once` events, parameters the events assigned. Belongs to the handle's events; free it
 * yourself. 0 if out of memory or handle isn't one. */
MXN_API intptr_t mxn_event_state_new(int handle) {
    const OtModel *M = ot_model_get(handle);
    return M ? (intptr_t)ot_event_state_new(M, 0) : 0;
}
MXN_API void mxn_event_state_free(intptr_t state) { ot_event_state_free((OtEventState *)state); }
/* The state as doubles (ot_event_state_get / _set in events.h have the layout). */
MXN_API int mxn_event_state_get(intptr_t state, double *buf) {
    return ot_event_state_get((const OtEventState *)state, buf);
}
MXN_API int mxn_event_state_set(intptr_t state, const double *buf, int len) {
    return ot_event_state_set((OtEventState *)state, buf, len);
}

typedef struct {
    const OtModel *M;
    int method, reuse_jacobian, nmax;
    double rtol, atol, *rows; /* rows: 2 n_y scratch */
} EventSolve;

static int solve_stretch(void *ctx, double t0, double t1, double *x, double *p) {
    const EventSolve *S = ctx;
    const int n = S->M->n_y;
    const intptr_t jac = (intptr_t)S->M->jac;
    const double t[2] = {t0, t1};
    reset_hook_stopped();
    g_model = S->M->rhs;
    int rc;
    if (S->method == 0)
        rc = mxn_radau(n, x, p, jac, S->rtol, S->atol, S->nmax, S->reuse_jacobian, 2, t, S->rows);
    else if (S->method == 1)
        rc = mxn_lsoda(n, x, p, jac, S->rtol, S->atol, S->nmax, 2, t, S->rows);
    else
        rc = mxn_cvode(n, x, p, jac, S->rtol, S->atol, S->nmax, S->method == 3, 2, t, S->rows);
    return rc >= 0 && hook_stopped() ? MXS_HOOK_STOP : rc < 0 ? rc : 1;
}

static OtEventRows g_event_rows;
static int g_event_n_y, g_event_n_pars;

/* Integrates a handle's model with its events from t_out[0] to t_out[n_out - 1] (ascending) with
 * mxn_radau (method 0), mxn_lsoda (1) or mxn_cvode (2: BDF, 3: Adams) and the handle's Jacobian;
 * nmax holds between two events. y: the state, updated; pars: the caller's parameters, not
 * changed (the events' are in state). Rows, kept until the next call or mxn_event_rows_free: one
 * per output time, where a time on an event has the state after it; with both != 0 the state
 * before it, and one more row after every event that assigned something. Returns the number of rows
 * or, without any rows, the solver's negative code, -101 out of memory, -102 invalid, -110 .. -112 (OT_EVENT_*:
 * endless cascade, too many events, invalid delay or value), -97 interrupted. */
MXN_API int mxn_integrate_events(int handle, intptr_t state, int method, int reuse_jacobian, double rtol,
                                 double atol, int nmax, double *y, const double *pars, int n_out,
                                 const double *t_out, int both) {
    const OtModel *M = ot_model_get(handle);
    ot_event_rows_free(&g_event_rows);
    if (!M || !M->events || !state || method < 0 || method > 3 ||
        bad_request(M->n_y, y, rtol, atol, n_out, t_out) || t_out[n_out - 1] < t_out[0])
        return OT_BAD_TREE;
    EventSolve S = {M, method, reuse_jacobian, nmax, rtol, atol, NULL};
    S.rows = malloc((size_t)(M->n_y > 0 ? 2 * M->n_y : 1) * sizeof(double));
    if (!S.rows) return OT_NO_MEMORY;
    g_event_rows.both = both != 0;
    g_event_n_y = M->n_y;
    g_event_n_pars = M->n_pars;
    const int rc = ot_integrate_events(M, (OtEventState *)state, solve_stretch, &S, rtol, t_out[0],
                                       t_out[n_out - 1], y, pars, n_out, t_out, &g_event_rows,
                                       NULL);
    free(S.rows);
    if (rc < 0) {
        ot_event_rows_free(&g_event_rows);
        return rc;
    }
    return g_event_rows.n;
}
/* The rows of the last mxn_integrate_events: time, state (n_y) and the parameters in force (n_pars)
 * per row. Any pointer may be NULL. */
MXN_API void mxn_event_rows_get(double *t, double *y, double *pars) {
    const OtEventRows *r = &g_event_rows;
    const size_t n = (size_t)g_event_n_y, np = (size_t)g_event_n_pars;
    if (t && r->n > 0) memcpy(t, r->t, (size_t)r->n * sizeof(double));
    if (y && r->n > 0) memcpy(y, r->x, (size_t)r->n * n * sizeof(double));
    for (int k = 0; pars && k < r->n; k++)
        memcpy(pars + (size_t)k * np, r->p + (size_t)r->snap[k] * np, np * sizeof(double));
}
MXN_API void mxn_event_rows_free(void) { ot_event_rows_free(&g_event_rows); }
