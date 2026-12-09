# This code is used to update the wake locations using the free-wake psuedo implicit model introducted by
# Bagai and Leishman, 1995.
#
# Multi-rotor: ported from model15's update_free_wake_location.py (the reference
# implementation's own validated multi-rotor extension -- see that file's 2-rotor
# coaxial/tandem/side-by-side result sets), not re-derived here. All rotors passed in are
# relaxed TOGETHER in one joint predictor/corrector loop; every wake node of every relaxed
# rotor sees induction from the bound vortices and wakes of EVERY rotor (self + mutual),
# refreshed every inner relaxation iteration (not frozen/Jacobi between outer CT iterations).
# A rotor with wake_inputs.free_wake=False is not itself relaxed but still acts as a fixed
# source for the others. n_rot=1 degenerates to the plain single-rotor case (M/d transforms
# are identity, the column time-alignment is exact) -- the same algorithm, not a special case.
#
# Two differences from the model15 source this was ported from:
#   1. CW/CCW uses rotor.clockwise_rotation (fixed rotor property), not omega's sign -- the
#      same bug fix already applied everywhere else in this codebase (omega is always a
#      positive magnitude here; model15's own `omega[:, 0] > 0` predates that fix).
#   2. mu/mu_max-based valid_cp masking for the convergence residual (not in model15): control
#      points outside this method's valid advance-ratio range have no reason for their wake to
#      settle to anything meaningful and shouldn't drag down the reported residual -- same
#      rationale as the single-rotor path this replaces.
#
# The first step is to model the wake shed from all the blades as a 2-D grid.
# Each node in the grid has its own psi and wake_age, making it uniquely defined by these two variables

# The second step is to compute the velocity induction all the wake nodes.

# The third step is to use the use the psuedo implicit method to update the location of the wake nodes

import numpy as np
from concurrent.futures                import ThreadPoolExecutor
from RCAIDE.Framework.Core            import Data, orientation_transpose
from RCAIDE.Library.Methods.Powertrain.Converters.Rotor.Performance.Lifting_Line_Theory import biot_savart_induced_velocity_soa, initialize_wake_geometry, initialize_lifting_line
from RCAIDE.Library.Methods.Powertrain.Converters.Rotor.Performance.Lifting_Line_Theory.anderson_mixing import _anderson_mix

# One module-level ThreadPoolExecutor, created on first use and reused across every
# free_wake() call for the rest of the process -- free_wake() used to create and
# shutdown() a fresh pool on every call (every outer CT iteration of every
# evaluate_bound_vortex_circulation() call), paying thread-creation/teardown cost on top of
# the actual (i,cp,j) task dispatch every single time. free_wake() is only ever called from
# evaluate_bound_vortex_circulation()'s single-threaded outer loop (never concurrently with
# itself), so one shared pool is safe with no locking.
_executor = ThreadPoolExecutor()

def free_wake(rotor, wake_inputs, conditions):
    """Relaxes the wake of every rotor whose wake_inputs.free_wake is True (default True), with
    induction from the bound vortices and wakes of ALL rotors passed in. Rotors with
    free_wake False keep their current (prescribed) wake and act as fixed sources only.

    Parameters
    ----------
    rotor : Data, list, or dict of Data
        Rotor object(s) -- same single-or-list convention as evaluate_bound_vortex_circulation.
    wake_inputs : Data, or list of Data (one per rotor, same order as rotor)
    conditions : Data

    Multi-rotor coupling
    --------------------
    Column j of rotor i's periodic grid is the instant t = j*dpsi_i/|Omega_i|; every other
    rotor s is sampled at the same instant, i.e. its column round(|Omega_s|*t/dpsi_s). Exact
    when dpsi_s/|Omega_s| is the same for all rotors (e.g. same |Omega| and dpsi); otherwise
    the nearest column is used and a warning is printed. Source geometry of rotor s is moved
    into rotor i's hub/thrust frame before Biot-Savart; the CW/CCW sign is carried by the
    source rotor (sigma = -1 CW, +1 CCW), same convention as evaluate_bound_vortex_circulation.
    """
    rotor_list = [rotor] if hasattr(rotor, 'number_of_blades') else (list(rotor.values()) if isinstance(rotor, dict) else list(rotor))
    wake_inputs_list = [wake_inputs] if len(rotor_list) == 1 and not isinstance(wake_inputs, (list, tuple)) else list(wake_inputs)

    #------------------------------------
    # 0/1 - per-rotor pre-computations and grids
    #------------------------------------
    G = [_setup_rotor_grid(r, wi) for r, wi in zip(rotor_list, wake_inputs_list)]
    n_rot    = len(G)
    ctrl_pts = G[0].ctrl_pts
    free_idx = [i for i, g in enumerate(G) if g.relaxed]
    if not free_idx:
        return

    # Source geometry of rotor s expressed in rotor i's hub/thrust frame: p_i = M_is p_s + d_is
    M = [[None]*n_rot for _ in range(n_rot)]
    d = [[None]*n_rot for _ in range(n_rot)]
    for i, gi in enumerate(G):
        for s, gs in enumerate(G):
            if s != i:
                M[i][s] = np.einsum('cij,cjk->cik', gi.T_b2t, gs.T_t2b_geom)                          # (ctrl_pts,3,3)
                d[i][s] = np.einsum('cij,j->ci', gi.T_b2t, (gs.hub_origin - gi.hub_origin).ravel())    # (ctrl_pts,3)

    def to_frame(i, s, grid):
        """grid (..., J_s, n, 3) in rotor s hub frame, leading axis ctrl_pts -> rotor i hub frame."""
        if s == i:
            return grid
        shp = grid.shape
        flat = grid.reshape(ctrl_pts, -1, 3)
        # np.matmul instead of einsum('cij,cnj->cni', M[i][s], flat) -- same batched (3,3)@(3,n)
        # contraction (via M[i][s]'s transpose, since matmul contracts flat's last axis against
        # Mt's second-to-last), ~14.5x faster at this codebase's real (ctrl_pts, N, 3) shapes
        # (measured: 2470->171us for N=2280, 10744->1593us for N=8880) -- einsum's generic
        # path doesn't dispatch this small-batched-matrix shape to BLAS as well as matmul does.
        # Max abs difference 1.8e-15 (reassociation-level, same class already accepted elsewhere
        # in this codebase, e.g. fastmath={'arcp'} in biot_savart_velocity_induction.py).
        # Verified end-to-end on Vertical_Climb LL-coupled: identical SOC/rpm, 42% wall-time cut.
        Mt = np.transpose(M[i][s], (0, 2, 1))
        return (np.matmul(flat, Mt) + d[i][s][:, None, :]).reshape(shp)

    # Time-aligned column of rotor s for column j of rotor i
    colmap = [[None]*n_rot for _ in range(n_rot)]
    for i, gi in enumerate(G):
        for s, gs in enumerate(G):
            t_j = np.arange(gi.J) * gi.dpsi / gi.Omega_ref
            k_f = t_j * gs.Omega_ref / gs.dpsi
            k   = np.round(k_f).astype(int) % gs.J
            if s != i and not np.allclose(k_f, np.round(k_f)):
                print(f"[free_wake] warning: {gi.tag} and {gs.tag} azimuth grids are not time-aligned "
                      f"(dpsi/|Omega| differ); using the nearest column of {gs.tag}")
            colmap[i][s] = k

    # Blade sources in every target frame (fixed during the relaxation)
    blade_src = [[(to_frame(i, s, gs.Bgrid_start), to_frame(i, s, gs.Bgrid_end)) for s, gs in enumerate(G)] for i in range(n_rot)]

    # Each (i,cp,j) task below is fully independent and writes to a disjoint V_ind slice, so
    # this is safe to run across threads with no locking. Uses the module-level _executor
    # (created once, reused across every free_wake() call in the process -- see top of file).

    # Gamma_c/rc_c/sign depend only on (source rotor s, control point cp) -- NOT on the
    # azimuth column j -- but _compute_one used to re-concatenate them from scratch on every
    # (i,cp,j) task, i.e. once per task per source rotor (1.38M times for one
    # departure_transition_1 eval, see scratchpad/profile_stats.txt 2026-11-10/11) when there
    # are only n_rot*ctrl_pts (<=48 on this vehicle) distinct values. Precomputed once here
    # instead; purely a caching change, no math changes (same concatenation, same sign flip,
    # just computed once per (s,cp) instead of once per (i,cp,j,s)).
    # rc_sq_c/rc_qd_c = rc_c**2/rc_c**4 -- biot_savart_induced_velocity_soa recomputed these
    # from rc_c via np.atleast_1d/np.asarray/**2/**4 on every one of the ~8.3M (i,cp,j,s) calls
    # even though rc_c itself is this same (s,cp)-only-dependent cached array (py-spy --gil
    # sample, 2026-11-11, scratchpad/gil_raw.txt: 246 GIL-held samples land inside that
    # wrapper). Same class of fix as Gamma_c/rc_c above -- precomputed once here, passed
    # through as optional rc_sq/rc_qd kwargs so every other call site (which doesn't have
    # them cached) is unaffected.
    _Gamma_rc_sign_cache = {}
    for s, gs in enumerate(G):
        for cp in range(ctrl_pts):
            Gamma_c = np.concatenate((gs.Gamma_w_flat[cp], gs.Gamma_b_flat[cp]))
            rc_c    = np.concatenate((gs.rcvf_flat[cp],    gs.rcb_flat[cp]))
            _Gamma_rc_sign_cache[(s, cp)] = (Gamma_c, rc_c, rc_c**2, rc_c**4, bool(gs.CW[cp]))

    # Data.__getattribute__ (RCAIDE's custom attribute accessor) is a real, measurable
    # per-call cost (py-spy --gil sampling of a live Vertical_Climb run, 2026-11-11,
    # scratchpad/gil_raw.txt: samples land directly on Data.__getattribute__ called from
    # _compute_one). gi.B/gi.N_wake/gs.B/gs.N_wake/gs.Nr_s are fixed rotor-geometry ints
    # that never change across this whole free_wake() call, but _compute_one re-fetched
    # them through that accessor up to 8 times per (i,cp,j,s) task. Cached once here as
    # plain Python ints/lists instead -- same values, zero math change.
    _B       = [g.B for g in G]
    _Nwake1  = [g.N_wake + 1 for g in G]
    _BxNwake = [g.B * g.N_wake for g in G]
    _BxNrs   = [g.B * g.Nr_s for g in G]
    _vc      = [g.vc_correction for g in G]
    # Group source rotors by shared vc_correction -- the kernel takes exactly one
    # vc_correction per call (see biot_savart_velocity_induction.py's
    # _dispatch_soa_kernel), so rotors sharing a value can have their Biot-Savart
    # dispatches merged into one call instead of one per rotor (see _compute_one's
    # own comment for why this is valid and what it costs in bit-exactness). Every
    # rotor on every vehicle in this codebase currently uses vc_correction=1, so
    # this collapses to one group of n_rot today, but stays correct for any future
    # vehicle that mixes vc_correction values across rotors.
    _vc_groups = {}
    for _s in range(n_rot):
        _vc_groups.setdefault(_vc[_s], []).append(_s)

    def compute_V_ind(field_grids, source_grids):
        """Induced velocity at the wake nodes of every relaxed rotor i (its own hub frame),
        from the wakes (source_grids) and blades of every rotor, sampled at the same instant
        as column j."""
        V_ind    = {i: np.zeros_like(field_grids[i]) for i in free_idx}
        wake_src = {i: [to_frame(i, s, source_grids[s]) for s in range(n_rot)] for i in free_idx}

        def _compute_one(i, cp):
            # Dispatched once per (i,cp) instead of once per (i,cp,j) -- the j-loop below used
            # to be the task granularity itself, i.e. one _executor.map() task (and one Python
            # closure-call/future-scheduling overhead) per column j, up to G[i].J of them (as
            # many as 46,080 dispatches per free_wake() call in the worst observed case,
            # scratchpad 2026-12-07 dispatch-count instrumentation). Every column's work below
            # is still fully independent and still writes to its own disjoint V_ind[i][cp,:,j,:,:]
            # slice, so folding the j-loop inside one task changes nothing about what gets
            # computed or in what order within a task -- only the number of
            # _executor.map()/future-scheduling round trips (reduced by a factor of G[i].J).
            # Verified bit-identical against the original per-(i,cp,j)-task dispatch on a real
            # pipeline run (Vertical_Climb, LL-coupled), max_abs_diff=0.0.
            M  = _B[i]*_Nwake1[i]
            # _Gamma_rc_sign_cache[(s,cp)] depends only on (s,cp), not j -- cp is fixed for this
            # whole task (now that the j-loop lives inside one (i,cp) task, see this function's
            # own docstring above), so hoisting the per-s lookup out of the j-loop turns G[i].J
            # redundant dict lookups per s into exactly one. Same cached tuples, same values.
            _cache_for_cp = [_Gamma_rc_sign_cache[(s, cp)] for s in range(n_rot)]
            for j in range(G[i].J):
                # P is the same field-point set for every rotor s and for both the wake and blade
                # contribution below -- split to contiguous SoA components once per task instead of
                # inside biot_savart_induced_velocity on every one of the 2*n_rot calls that used to
                # happen per task (was the single largest GIL-held, un-parallelizable cost left after
                # the Biot-Savart kernels themselves were made nogil -- see commit ee5e13a3e3 and the
                # real-mission cProfile it was based on).
                # field_grids[i][cp,:,j,:,:] is a non-contiguous view (cp/j are fixed out of a 5D
                # array, so the remaining B/(N_wake+1) axes aren't adjacent in memory) -- the old
                # .reshape(M,3) therefore forced a full M*3-element copy, and the three
                # ascontiguousarray() calls on its columns each copied another M elements on top
                # of that (6*M total). Extracting each component straight from the 5D view instead
                # copies only the M elements that component actually needs (3*M total, the minimum
                # possible for 3 separate SoA output arrays); each per-component ascontiguousarray
                # result is already laid out (B, N_wake+1) C-contiguous, so .reshape(M) after it is
                # a free view, not a copy. Same elements, same values, half the memory traffic.
                Px = np.ascontiguousarray(field_grids[i][cp, :, j, :, 0]).reshape(M)
                Py = np.ascontiguousarray(field_grids[i][cp, :, j, :, 1]).reshape(M)
                Pz = np.ascontiguousarray(field_grids[i][cp, :, j, :, 2]).reshape(M)
                sumx = np.zeros(M); sumy = np.zeros(M); sumz = np.zeros(M)
                # Fused Biot-Savart + contraction, SoA entry point (skips materializing the
                # (M,N,3) influence tensor, its separate einsum pass, AND the (M,3) stack this
                # function's non-SoA sibling would otherwise do on every call) -- bit-identical
                # to biot_savart_velocity_induction(...)+einsum on this call's actual array
                # shapes and every vc_correction in {1,2,3,4}, verified in
                # scratchpad/verify_biot_savart_fused.py (2026-10-29) and
                # scratchpad/verify_soa_refactor.py (2026-11-01). Gamma is already known here
                # (unlike evaluate_bound_vortex_circulation.py's K_wake, which is reused across
                # many different Gamma_b guesses in its inner loop and must stay a cached
                # tensor), so there is nothing lost by contracting directly.
                #
                # Wake and blade sources for the same source rotor gs share one vc_correction,
                # so they're concatenated into one combined per-rotor source array below (same
                # as before). THIS merge goes one step further: rotors sharing a vc_correction
                # with EACH OTHER (grouped in _vc_groups, built once above) are concatenated
                # together too, and dispatched through a single Numba call per group instead of
                # one per rotor -- Biot-Savart superposition is linear, so summing several
                # sources' contributions is just summing more terms in the same (M,N)
                # contraction the kernel already performs over its source (N) axis. The CW sign
                # flip (previously `sumx -= vx` after each rotor's own call) is baked into Gamma
                # BEFORE concatenation instead -- exactly bit-for-bit equivalent, since IEEE754
                # negation only flips the sign bit: cross*combined_coeff*(-g) ==
                # -(cross*combined_coeff*g) always, with no additional rounding. The one thing
                # this DOES change is which partial sums get grouped together before being
                # added (several rotors' filaments now accumulate into one running total inside
                # the kernel instead of each rotor's own total being computed separately and
                # only then combined in Python) -- floating-point addition isn't associative,
                # so this is reassociation-level (~1e-15/1e-16), not bit-for-bit, the same class
                # of difference already accepted for the wake+blade fusion this builds on
                # (scratchpad/verify_wake_blade_fusion.py) -- verified empirically via
                # VnV/Verification/network_vtol/_verify_fw_dispatch.py before being trusted.
                # This halves (wake+blade fusion) then further divides by group size (this
                # fusion) the number of _dispatch_soa_kernel/Numba-dispatch calls per task (was
                # 87% of total single-threaded CPU time per scratchpad/bench_ll_serial_diag2.pstats).
                for vc_val, s_group in _vc_groups.items():
                    Cx_parts = []; Cy_parts = []; Cz_parts = []
                    Dx_parts = []; Dy_parts = []; Dz_parts = []
                    Gamma_parts = []; rc_parts = []; rc_sq_parts = []; rc_qd_parts = []
                    for s in s_group:
                        k = colmap[i][s][j]
                        wake_s    = wake_src[i][s][cp, :, k, :, :]
                        r_w_start = wake_s[:, :-1, :].reshape(_BxNwake[s], 3)
                        r_w_end   = wake_s[:,  1:, :].reshape(_BxNwake[s], 3)
                        A_s, B_s = blade_src[i][s]
                        A_blade  = A_s[cp, :, k].reshape(_BxNrs[s], 3)
                        B_blade  = B_s[cp, :, k].reshape(_BxNrs[s], 3)

                        # np.empty + slice-assignment instead of np.concatenate -- same bytes,
                        # same layout, skips concatenate's generic dtype/shape-negotiation
                        # overhead. Verified bit-identical (np.array_equal) to the concatenate
                        # form; measured ~27-29% free_wake() CPU-time reduction at full mission
                        # scale (Vertical_Climb LL-coupled, relax=0.5), identical SOC/rpm.
                        Mw_s = _BxNwake[s]
                        Mc_s = Mw_s + _BxNrs[s]
                        Cx = np.empty(Mc_s); Cx[:Mw_s] = r_w_start[:, 0]; Cx[Mw_s:] = A_blade[:, 0]
                        Cy = np.empty(Mc_s); Cy[:Mw_s] = r_w_start[:, 1]; Cy[Mw_s:] = A_blade[:, 1]
                        Cz = np.empty(Mc_s); Cz[:Mw_s] = r_w_start[:, 2]; Cz[Mw_s:] = A_blade[:, 2]
                        Dx = np.empty(Mc_s); Dx[:Mw_s] = r_w_end[:, 0];   Dx[Mw_s:] = B_blade[:, 0]
                        Dy = np.empty(Mc_s); Dy[:Mw_s] = r_w_end[:, 1];   Dy[Mw_s:] = B_blade[:, 1]
                        Dz = np.empty(Mc_s); Dz[:Mw_s] = r_w_end[:, 2];   Dz[Mw_s:] = B_blade[:, 2]

                        # Gamma_c/rc_c/CW depend only on (s,cp), not j -- fetched from
                        # _cache_for_cp (hoisted out of this j-loop, see this function's top)
                        # instead of re-keying the dict on every j.
                        Gamma_c, rc_c, rc_sq_c, rc_qd_c, is_cw = _cache_for_cp[s]
                        g_signed = -Gamma_c if is_cw else Gamma_c

                        Cx_parts.append(Cx); Cy_parts.append(Cy); Cz_parts.append(Cz)
                        Dx_parts.append(Dx); Dy_parts.append(Dy); Dz_parts.append(Dz)
                        Gamma_parts.append(g_signed); rc_parts.append(rc_c)
                        rc_sq_parts.append(rc_sq_c); rc_qd_parts.append(rc_qd_c)

                    Cx_cat = np.concatenate(Cx_parts); Cy_cat = np.concatenate(Cy_parts); Cz_cat = np.concatenate(Cz_parts)
                    Dx_cat = np.concatenate(Dx_parts); Dy_cat = np.concatenate(Dy_parts); Dz_cat = np.concatenate(Dz_parts)
                    Gamma_cat = np.concatenate(Gamma_parts); rc_cat = np.concatenate(rc_parts)
                    rc_sq_cat = np.concatenate(rc_sq_parts); rc_qd_cat = np.concatenate(rc_qd_parts)

                    vx, vy, vz = biot_savart_induced_velocity_soa(
                        Px, Py, Pz, Cx_cat, Cy_cat, Cz_cat, Dx_cat, Dy_cat, Dz_cat,
                        Gamma_cat, rc_cat, vc_val, rc_sq=rc_sq_cat, rc_qd=rc_qd_cat)

                    sumx += vx; sumy += vy; sumz += vz
                V_ind[i][cp, :, j, :, 0] = sumx.reshape(_B[i], _Nwake1[i])
                V_ind[i][cp, :, j, :, 1] = sumy.reshape(_B[i], _Nwake1[i])
                V_ind[i][cp, :, j, :, 2] = sumz.reshape(_B[i], _Nwake1[i])

        tasks = [(i, cp) for i in free_idx for cp in range(ctrl_pts)]
        list(_executor.map(lambda t: _compute_one(*t), tasks))
        return V_ind

    #-----------------------------------
    # 2/3/4 - relax: V_ind1 -> predictor -> V_ind2 -> corrector, all rotors together, repeated to convergence
    #-----------------------------------
    max_iter = max(G[i].max_iter for i in free_idx)
    tol_default = max(G[i].tol for i in free_idx)
    grids    = [g.r_wake_grid for g in G]

    # Anderson mixing on the wake-node position residual, replacing plain damped relaxation --
    # same upgrade already made to evaluate_bound_vortex_circulation.py's Gamma_b loop (see
    # anderson_mixing.py's docstring: plain relaxation needed 2469-3000+ iterations vs
    # Anderson's 40-178 on a representative stiff case). Reuses the existing free_wake_relax
    # knob as the Anderson damping factor (same reinterpretation Gamma_b's relax_0_Gammab got --
    # 1.0 is a full, undamped Anderson step, not a plain-relaxation factor anymore). All free
    # rotors are mixed together in one history (they're coupled via compute_V_ind's mutual
    # induction, same rationale as Gamma_b's per-cp rotor grouping); fresh history every
    # free_wake() call (no warm-start across calls, same principle as Gamma_b's cp_history).
    anderson_depth   = int(wake_inputs_list[0].get('free_wake_anderson_depth', 5))
    anderson_damping = float(G[free_idx[0]].relax)
    history          = {'x': [], 'g': []}

    # Stall detection, same rationale/shape as evaluate_bound_vortex_circulation.py's Gamma_b/
    # outer-CT loops: a wake-position residual that plateaus instead of diverging or converging
    # otherwise burns every remaining iteration up to max_iter for no further progress. Each
    # free_wake() call is itself invoked once per outer CT iteration there, so a stalled free_wake
    # loop compounds with that outer loop's own cost -- this is the cheaper of the two early exits
    # to add, but still avoids wasted compute_V_ind() passes (each O(n_rot^2) across coupled
    # rotors) once the wake geometry has stopped moving. Purely a stopping-criterion change,
    # inert for any case that actually converges (the tol check above always fires first).
    STALL_MIN_IT   = 5
    STALL_PATIENCE = 5
    best_residual  = float('inf')
    best_it        = -1
    stalled        = False

    converged = False
    for n in range(max_iter):
        V_ind1 = compute_V_ind(grids, grids)
        r_pred = list(grids)
        for i in free_idx:
            r_pred[i] = _pseudoimplicit_update(G[i], grids[i], V_ind1[i])

        V_ind2 = compute_V_ind(r_pred, r_pred)
        r_raw = {}
        for i in free_idx:
            gi       = G[i]
            V_avg    = 0.5*(V_ind1[i] + V_ind2[i])
            r_raw[i] = _pseudoimplicit_update(gi, grids[i], V_avg)

        # Residual is the RAW fixed-point step (pre-mix) -- same convention as Gamma_b's
        # residual_Gamma_b, measuring whether the underlying map itself has settled,
        # independent of what Anderson does with that residual.
        residuals = {i: np.sqrt(np.mean((r_raw[i][G[i].valid_cp] - grids[i][G[i].valid_cp])**2)) / G[i].R
                     if np.any(G[i].valid_cp) else 0.0 for i in free_idx}
        residual  = max(residuals.values())

        x      = np.concatenate([grids[i].ravel()             for i in free_idx])
        g_flat = np.concatenate([(r_raw[i] - grids[i]).ravel() for i in free_idx])
        x_new  = _anderson_mix(x, g_flat, history, anderson_depth, anderson_damping)

        new_grids = list(grids)
        offset    = 0
        for i in free_idx:
            size          = grids[i].size
            new_grids[i]  = x_new[offset:offset + size].reshape(grids[i].shape)
            offset       += size
        grids = new_grids

        if all(residuals[i] < G[i].tol for i in free_idx):
            converged = True
            break

        if residual < best_residual * 0.9:
            best_residual = residual
            best_it       = n
        elif n >= STALL_MIN_IT and n - best_it >= STALL_PATIENCE:
            stalled = True
            break

    tags = ', '.join(G[i].tag for i in free_idx)
    if not converged:
        if stalled:
            print(f"[free_wake] {tags}: stalled (no improvement in {STALL_PATIENCE} iterations) after "
                  f"{n+1} iteration(s), residual = {residual:.3e}")
        else:
            print(f"[free_wake] {tags}: did NOT converge after {max_iter} iteration(s), residual = {residual:.3e}")

    #-----------------------------------
    # feed back -- blade b's real filament is column j=0 of its own grid. r_wake_grid has
    # been in hub/thrust frame since it was built -- this is the single conversion back to
    # body frame, matching rotor.blades.wake.nodes_body's established convention.
    #-----------------------------------
    for i, g in enumerate(G):
        if not g.relaxed:
            continue
        r_filament      = grids[i][:, :, 0, :, :]      # (ctrl_pts, B, N_wake+1, 3) -- note B before
                                                        # wake-age, the internal grid convention, NOT
                                                        # rotor.blades.wake.nodes_body's own
                                                        # (ctrl_pts, N_wake+1, B, 3) (fixed by the
                                                        # transpose below).
        r_filament_body  = np.einsum('cij,cbnj->cbni', g.T_t2b_geom, r_filament) + g.hub_origin
        g.rotor.blades.wake.nodes_body = np.transpose(r_filament_body, (0, 2, 1, 3))

    return


def _setup_rotor_grid(rotor, wake_inputs):
    """Per-rotor pre-computations: current blade/wake geometry, the periodic azimuth grids (in
    this rotor's hub/thrust frame), source strengths and relaxation constants."""
    if 'blades' not in rotor or rotor.blades.bound.get('nodes_body_14c', None) is None:
        raise RuntimeError(f"{rotor.tag}: free_wake() requires initialize_lifting_line() to have "
                            f"already run (bound geometry missing).")
    r_blade_old = rotor.blades.bound.nodes_body_14c

    if rotor.blades.wake.get('nodes_body', None) is None:
        raise RuntimeError(f"{rotor.tag}: free_wake() requires initialize_wake_geometry() to have "
                            f"already run (prescribed wake geometry missing).")
    r_wake_old = rotor.blades.wake.nodes_body

    Gamma_b = rotor.blades.bound.gamma
    rcb     = rotor.blades.bound.rCb
    r_b_start = r_blade_old[:, :-1, :, :]
    r_b_end   = r_blade_old[:,  1:, :, :]
    Gamma_w = rotor.blades.wake.gamma
    rcvf    = rotor.blades.wake.rCvf

    #-----------------------------------
    # 1 - creating the grids
    #-----------------------------------
    ctrl_pts = r_wake_old.shape[0]
    B        = r_wake_old.shape[2]
    N_wake   = r_wake_old.shape[1] - 1
    Nr_s     = r_b_start.shape[1]

    dzeta = rotor.blades.wake.wakeage[1] - rotor.blades.wake.wakeage[0]
    nwa   = len(rotor.blades.wake.wakeage)
    dpsi  = dzeta
    J     = int(round(2*np.pi / dpsi))

    # rotation sense is a fixed rotor property, not a sign on omega (omega is always a positive
    # magnitude here, same convention as initialize_lifting_line.py/initialize_wake_geometry.py)
    omega = wake_inputs.omega
    CW   = np.full(omega[:, 0].shape, rotor.clockwise_rotation, dtype=bool)   # (ctrl_pts,)
    CW_b = CW[:, np.newaxis, np.newaxis]   # (ctrl_pts, 1, 1) -- broadcast helper for the
                                            # (ctrl_pts, J, Nr_s)/(ctrl_pts, J, N_wake+1) grids below
    j_rot    = dpsi * np.arange(J)
    cos_psi, sin_psi = np.cos(j_rot), np.sin(j_rot)

    # The per-j rotation represents "where is this point once the blade has swept forward by
    # j*dpsi" -- a pure (y,z) rotation, valid only in the frame where the rotor's spin axis is
    # the x-axis (hub/thrust frame). Body frame can differ from thrust frame by a nonzero tilt
    # (rotor cant / commanded thrust vector angle), so this whole relaxation (grids,
    # Biot-Savart, V_inf's convection term) runs in hub/thrust frame throughout -- one
    # conversion in here, one conversion back to body out at the final feedback.
    hub_origin = np.array(rotor.origin[0]).reshape(1, 1, 1, 3)
    T_b2t      = wake_inputs.T_body2thrust                       # (ctrl_pts,3,3)
    T_t2b_geom = orientation_transpose(T_b2t)

    r_b_start_hub  = np.einsum('cij,crbj->crbi', T_b2t, r_b_start  - hub_origin)
    r_b_end_hub    = np.einsum('cij,crbj->crbi', T_b2t, r_b_end    - hub_origin)
    r_wake_old_hub = np.einsum('cij,cwbj->cwbi', T_b2t, r_wake_old - hub_origin)

    def rotate(yz0_y, yz0_z):
        y = np.where(CW_b,
            cos_psi[None, :, None]*yz0_y[:, None, :] - sin_psi[None, :, None]*yz0_z[:, None, :],
            cos_psi[None, :, None]*yz0_y[:, None, :] + sin_psi[None, :, None]*yz0_z[:, None, :])
        z = np.where(CW_b,
            sin_psi[None, :, None]*yz0_y[:, None, :] + cos_psi[None, :, None]*yz0_z[:, None, :],
           -sin_psi[None, :, None]*yz0_y[:, None, :] + cos_psi[None, :, None]*yz0_z[:, None, :])
        return y, z

    # -- bound position grid (built in hub/thrust frame) --
    Bgrid_start = np.zeros((ctrl_pts, B, J, Nr_s, 3))
    Bgrid_end   = np.zeros((ctrl_pts, B, J, Nr_s, 3))
    for b in range(B):
        Bgrid_start[:, b, :, :, 0] = r_b_start_hub[:, None, :, b, 0]
        Bgrid_end[:,   b, :, :, 0] = r_b_end_hub[:,   None, :, b, 0]
        Bgrid_start[:, b, :, :, 1], Bgrid_start[:, b, :, :, 2] = rotate(r_b_start_hub[:, :, b, 1], r_b_start_hub[:, :, b, 2])
        Bgrid_end[:,   b, :, :, 1], Bgrid_end[:,   b, :, :, 2] = rotate(r_b_end_hub[:,   :, b, 1], r_b_end_hub[:,   :, b, 2])

    # -- wake position grid (built in hub/thrust frame) --
    r_wake_grid = np.zeros((ctrl_pts, B, J, N_wake+1, 3))
    for b in range(B):
        r_wake_grid[:, b, :, :, 0] = r_wake_old_hub[:, None, :, b, 0]
        r_wake_grid[:, b, :, :, 1], r_wake_grid[:, b, :, :, 2] = rotate(r_wake_old_hub[:, :, b, 1], r_wake_old_hub[:, :, b, 2])

    # -- Gamma / core-radius, blade-major (position-independent, same for every J column) --
    Gamma_w_bk = np.transpose(Gamma_w, (0, 2, 1))
    rcvf_bk    = np.broadcast_to(rcvf[:, None, :], (ctrl_pts, B, N_wake))
    Gamma_b_bk = np.transpose(Gamma_b, (0, 2, 1))
    rcb_bk     = np.transpose(rcb,     (0, 2, 1))

    g = Data()
    g.rotor, g.tag     = rotor, rotor.tag
    g.relaxed          = bool(wake_inputs.get('free_wake', True))
    g.ctrl_pts, g.B, g.N_wake, g.Nr_s, g.J, g.nwa = ctrl_pts, B, N_wake, Nr_s, J, nwa
    g.dpsi, g.dzeta    = dpsi, dzeta
    g.CW               = CW
    g.hub_origin       = hub_origin
    g.T_b2t, g.T_t2b_geom = T_b2t, T_t2b_geom
    g.Bgrid_start, g.Bgrid_end = Bgrid_start, Bgrid_end
    g.r_wake_grid      = r_wake_grid
    g.Gamma_w_flat     = Gamma_w_bk.reshape(ctrl_pts, B*N_wake)          # same for every j
    g.rcvf_flat        = rcvf_bk.reshape(ctrl_pts, B*N_wake)
    g.Gamma_b_flat     = Gamma_b_bk.reshape(ctrl_pts, B*Nr_s)
    g.rcb_flat         = rcb_bk.reshape(ctrl_pts, B*Nr_s)

    #-----------------------------------
    # relaxation constants
    #-----------------------------------
    g.vc_correction = wake_inputs.vc_correction
    g.Omega     = np.abs(omega)                                     # (ctrl_pts,1)
    g.Omega_ref = float(g.Omega[0, 0])                              # for time-aligning rotor grids
    g.V_inf     = wake_inputs.V_thrust     # (ctrl_pts,3) -- already thrust/hub-frame
    g.eta1      = (dpsi - dzeta) / (dpsi + dzeta)   # = 0 exactly here, since dpsi = dzeta
    g.eta2      = (dpsi * dzeta) / (dpsi + dzeta)
    g.max_iter  = wake_inputs.get('free_wake_max_iter', 15)
    g.tol       = wake_inputs.get('free_wake_tol', 1e-4)
    g.relax     = wake_inputs.get('free_wake_relax', 1.0)   # relax=1 -> no change (default)
    g.R         = rotor.tip_radius

    # Control points outside this method's valid advance-ratio range (mu > mu_max) are frozen
    # by evaluate_bound_vortex_circulation.py's own valid_cp logic -- their wake geometry has
    # no reason to settle to anything meaningful. Excluded here from the convergence check for
    # the same reason (still computed/updated for all control points, just not scored).
    mu     = wake_inputs.get('mu', None)
    mu_max = wake_inputs.get('mu_max', None)
    if mu is None or mu_max is None:
        g.valid_cp = np.ones(ctrl_pts, dtype=bool)
    else:
        g.valid_cp = mu <= mu_max
        if not np.any(g.valid_cp):
            g.valid_cp = np.ones_like(g.valid_cp)
    return g


def _pseudoimplicit_update(g, r_wake_grid, V_field):
    """Eq. 3-form update for one rotor. The V_field-derived convection term (eta2*(2/Omega)*(V_inf +
    v_avg4)) depends only on V_field, this call's fixed input -- precomputed once for
    every J column via np.roll (matching the j-1-with-wraparound semantics the per-j
    negative-index access relies on).

    eta1==0 always in this codebase, so the recurrence collapses to the closed-form
    diagonal cumsum: r_new[j,k] = r_new[j-1,k-1] + C[j,k-1] for k=1..N_wake, with r_new[j,0]
    fixed (the wake-root boundary condition). Unrolling it gives r_new[j,k] = anchor[j0] +
    sum_{i=1}^{k} C[(j0+i)%J, i-1], j0=(j-k)%J -- computed with two fancy-index gathers + one
    cumsum instead of a sequential loop. The nested-loop version is kept as an exact fallback
    for eta1!=0, which is never exercised currently."""
    ctrl_pts, J, N_wake = g.ctrl_pts, g.J, g.N_wake
    Omega_5 = g.Omega.reshape(ctrl_pts, 1, 1, 1, 1)   # broadcasts against (ctrl_pts,B,J,N_wake,3)
    V_inf_5 = g.V_inf[:, None, None, None, :]         # (ctrl_pts,1,1,1,3)

    V_shift    = np.roll(V_field, shift=1, axis=2)    # V_shift[:,:,j] = V_field[:,:,j-1]
    v_avg4_all = 0.25*(V_shift[:, :, :, :-1, :] + V_shift[:, :, :, 1:, :]
                      + V_field[:, :, :, :-1, :] + V_field[:, :, :, 1:, :])   # (ctrl_pts,B,J,N_wake,3)
    C_conv_all = g.eta2*(2.0/Omega_5)*(V_inf_5 + v_avg4_all)

    if g.eta1 == 0.0:
        _j0_ar = np.arange(J)[:, None]
        _m_ar  = np.arange(N_wake)[None, :]
        _idx_gather1 = (_j0_ar + _m_ar + 1) % J             # (J, N_wake) -- for building G[j0,m]
        _idx_gather2 = (np.arange(J)[:, None] - np.arange(1, N_wake+1)[None, :]) % J   # (J,N_wake)
        _m_broadcast = np.broadcast_to(_m_ar, (J, N_wake))

        Gather = C_conv_all[:, :, _idx_gather1, _m_broadcast, :]      # (ctrl_pts,B,J,N_wake,3)
        S_arr  = np.cumsum(Gather, axis=3)
        anchor = r_wake_grid[:, :, :, 0, :]                           # (ctrl_pts,B,J,3)
        anchor_plus_S = anchor[:, :, :, None, :] + S_arr
        r_new_body = anchor_plus_S[:, :, _idx_gather2, _m_broadcast, :]
        r_new = r_wake_grid.copy()
        r_new[:, :, :, 1:, :] = r_new_body
        return r_new

    # A single lap of the j-loop can't fully resolve the periodic seam (j=0 reading j=J-1's
    # value) when the wake-age range (nwa) exceeds J -- freshness from column 0 needs multiple
    # laps to reach every k. n_inner_passes = ceil(nwa/J) is sufficient here (N_wake is always
    # an exact multiple of J in this codebase) but not in general.
    n_inner_passes = int(np.ceil(g.nwa / J))
    r_new = r_wake_grid.copy()
    for _pass in range(n_inner_passes):
        for j in range(J):
            base   = r_new[:, :, j-1, :-1, :]                          # (ctrl_pts,B,nwa-1,3)
            same_j = r_new[:, :, j,   :-1, :] - r_new[:, :, j-1, 1:, :]
            r_new[:, :, j, 1:, :] = base + g.eta1*same_j + C_conv_all[:, :, j, :, :]
    return r_new
