# RCAIDE/Framework/Optimization/Packages/scipy/parallel_fd.py
#
# Created:  Nov 2026, H. Hussien

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize._numdiff import _adjust_scheme_to_bounds, _eps_for_method

# ----------------------------------------------------------------------------------------------------------------------
#  ParallelFDBatch
# ----------------------------------------------------------------------------------------------------------------------
class ParallelFDBatch:
    """Parallel finite-difference evaluator for one Segment_Problem's SLSQP solve.

    SciPy's own SLSQP (scipy.optimize.fmin_slsqp) finite-differences the objective and the
    constraints serially, one perturbed point at a time, even though those n+1 points (x0 and
    x0 + eps*e_i for every unknown i) are mutually independent evaluations of the same mission
    segment -- the segment's own evaluation can dominate cost (e.g. a free_wake/Biot-Savart-heavy
    rotor fidelity), so this serial sweep dominates the whole SLSQP solve's wall time whenever the
    segment has many free design variables.

    A small pool of independent nexus clones (Segment_Problem.clone(); see also
    Segment_Layout.clone_for) is built ONCE and reused for every major iteration of the solve, so
    the one real cost of cloning -- deep-copying a segment's analyses/vehicle graph -- is paid a
    handful of times, not once per finite-difference point. Each clone owns its own deep-copied
    segment and state, with no shared mutable state with any other clone or with the original
    nexus, so dispatching different clones' evaluations across threads is safe even though a
    single nexus's own evaluate() mutates its segment's state in place.

    One instance is good for exactly one SLSQP solve (its clones' internal result caches are
    keyed by x, which is only meaningful within that one solve).
    """

    def __init__(self, nexus, n_workers=None, bounds=None):
        n_unknowns     = len(nexus.optimization_problem.inputs)
        cpu_count      = os.cpu_count() or 1
        self.n_workers = max(1, min(n_workers or cpu_count, n_unknowns + 1))
        self.pool      = [nexus] + [nexus.clone() for _ in range(self.n_workers - 1)]
        # scaled (lb, ub) per unknown, shape (n,2), or None for unbounded -- see
        # _bounds_aware_step's docstring for why this must match scipy's own stepping exactly.
        self.bounds      = None if bounds is None else np.asarray(bounds, dtype=float)
        self._last_key   = None
        self._last_batch = None
        self._last_h     = None

    @staticmethod
    def _bounds_aware_step(x0, eps, lb, ub):
        """The exact per-component absolute finite-difference step that
        scipy.optimize._numdiff.approx_derivative computes for method='2-point' with an
        explicit abs_step and `bounds` -- replicated here (not re-derived) via scipy's own
        internal helpers, so a perturbed point this class evaluates is identical to the one
        scipy's own serial FD (used by both fmin_slsqp and minimize(method='SLSQP'), which
        delegate to the same internal routine) would have used for the same x0/eps/bounds.

        Without this, a naive x0 + eps*e_i can step a near-bound unknown out of its feasible
        region; scipy's own FD instead steps backward or clips the step to stay feasible
        (see approx_derivative's abs_step branch and _adjust_scheme_to_bounds,
        scipy/optimize/_numdiff.py lines ~565-582), so skipping this produces a different
        gradient component -- confirmed tonight to be the cause of a real (666/1644-array)
        trajectory divergence between this class's parallel FD and scipy's serial FD on a real
        capped climb_1 SLSQP run, even after fixing the separate pool[0]-contamination bug.
        """
        sign_x0 = (x0 >= 0).astype(float) * 2 - 1
        h       = np.full_like(x0, float(eps))
        dx      = (x0 + h) - x0
        # Same dtype assumption approx_derivative makes for RCAIDE's float64 problem/outputs.
        rel_eps = _eps_for_method(x0.dtype, np.dtype(np.float64), '2-point')
        h       = np.where(dx == 0, rel_eps * sign_x0 * np.maximum(1.0, np.abs(x0)), h)
        h, _    = _adjust_scheme_to_bounds(x0, h, 1, '1-sided', lb, ub)
        return h

    def _evaluate_batch(self, x0, eps):
        n = x0.size
        if self.bounds is not None:
            h = self._bounds_aware_step(x0, eps, self.bounds[:, 0], self.bounds[:, 1])
        else:
            h = np.full(n, float(eps))
        # scipy's _dense_difference divides by dx[i] = (x0[i] + h[i]) - x0[i], the actual
        # rounded perturbation, NOT the nominal h[i] -- those differ in the last bit whenever
        # x0[i] is large enough relative to h[i] for the addition to round. Matching dx (not
        # h) exactly here is required for bit-exactness with scipy's own serial FD; verified in
        # scratchpad/test_bounds_aware_step.py (dividing by h alone gave ~1e-8..1e-13 mismatches
        # against scipy ground truth; dividing by this dx is bit-exact).
        self._last_h = np.array([(x0[i] + h[i]) - x0[i] for i in range(n)])
        perturbed = [x0 + h[i] * np.eye(n)[i] for i in range(n)]

        def run_worker(worker_nexus, xs):
            return [worker_nexus.cached_outputs(x) for x in xs]

        # x0 always goes to pool[0], the live original nexus -- scipy also evaluates the
        # real/accepted point directly on `nexus`, so this keeps that point's state exactly
        # where today's serial path would leave it. Every perturbed point goes exclusively to
        # the clones (pool[1:]), round-robin: pool[0] must never evaluate a perturbed point,
        # since cached_outputs()/evaluate() mutates the segment's state in place (warm-starting
        # e.g. the CT outer loop's next call from whatever point was last evaluated) -- handing
        # pool[0] a perturbed point would leave `nexus` warm-started from throwaway FD-probe
        # state instead of from x0, corrupting whatever real evaluation scipy makes next
        # directly on `nexus` and diverging from the serial path's trajectory.
        clones = self.pool[1:]
        if not clones:
            # single-worker pool: no parallelism possible, evaluate everything on pool[0] in
            # order, exactly like the serial path would.
            return run_worker(self.pool[0], [x0] + perturbed)

        assigned = [[] for _ in clones]
        for i, x in enumerate(perturbed):
            assigned[i % len(clones)].append(x)

        with ThreadPoolExecutor(max_workers=1 + len(clones)) as ex:
            x0_future         = ex.submit(run_worker, self.pool[0], [x0])
            results_by_clone  = list(ex.map(run_worker, clones, assigned))
            result_x0         = x0_future.result()[0]

        results  = [result_x0] + [None] * n
        counters = [0] * len(clones)
        for i in range(n):
            w = i % len(clones)
            results[1 + i] = results_by_clone[w][counters[w]]
            counters[w] += 1
        return results   # [(obj, ineq, eq) at x0, then at x0+eps*e_1, x0+eps*e_2, ...]

    def _batch(self, x0, eps):
        x0  = np.asarray(x0, dtype=float)
        key = (x0.tobytes(), float(eps))
        if key != self._last_key:
            self._last_batch = self._evaluate_batch(x0, eps)
            self._last_key   = key
        return self._last_batch

    @staticmethod
    def _forward_diff_jac(values0, values_pert, h):
        """Forward-difference Jacobian from values at x0 and at x0+h[i]*e_i for each i, as
        scipy's own approx_derivative(method='2-point', abs_step=eps, bounds=...) computes it
        -- dividing by each component's actual (possibly bounds-adjusted) step h[i], not the
        nominal eps, since those can differ near a bound."""
        m = np.atleast_1d(values0).size
        if m == 0:
            return np.zeros((0, len(values_pert)))
        rows = [(np.atleast_1d(v) - np.atleast_1d(values0)) / h[i] for i, v in enumerate(values_pert)]
        return np.array(rows).T   # (m, n)

    def objective_grad(self, x0, eps):
        results = self._batch(x0, eps)
        grad = self._forward_diff_jac(results[0][0], [r[0] for r in results[1:]], self._last_h)
        return grad[0]   # fmin_slsqp's func returns a scalar -> (1, n) -> (n,)

    def inequality_jac(self, x0, eps):
        results = self._batch(x0, eps)
        return self._forward_diff_jac(results[0][1], [r[1] for r in results[1:]], self._last_h)

    def equality_jac(self, x0, eps):
        results = self._batch(x0, eps)
        return self._forward_diff_jac(results[0][2], [r[2] for r in results[1:]], self._last_h)
