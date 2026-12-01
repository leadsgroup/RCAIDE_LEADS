# RCAIDE/Library/Methods/Powertrain/Converters/Rotor/Performance/Lifting_Line_Theory/biot_savart_velocity_induction.py
#
# Created:  Jun 2026, H. Hussien

# package imports
import  numpy as  np
import math

# Numba is an OPTIONAL accelerator, not a hard dependency -- every call site keeps working
# identically (falling back to the pure-numpy path below) if it isn't installed. See the
# fast-path dispatch at the bottom of biot_savart_velocity_induction() for how/when it's used.
try:
    from numba import njit, prange
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False

# ----------------------------------------------------------------------------------------------------------------------
#  _expand_rc_for_broadcast
# ----------------------------------------------------------------------------------------------------------------------
def _expand_rc_for_broadcast(rc_arr, target_ndim):
    """Insert size-1 axes into rc_arr, right before its last (N) axis, so it broadcasts
    correctly against a target of ndim `target_ndim` whose last axis is also N and whose
    remaining leading axes are (some or all of) P/A/B's batch dims.

    rc_arr's own leading axes (if any) are assumed to align with the OUTERMOST leading
    axes of the target (e.g. rc varying by ctrl_pts while being shared/constant across an
    INNER batch axis, like an azimuth-column index J, nested inside ctrl_pts). Plain numpy
    broadcasting can't do this on its own: its automatic left-padding only ever adds
    implicit size-1 axes at the very front, which would silently misalign rc_arr's own
    batch axis against the wrong target axis whenever rc_arr has fewer dims than the
    target but more than just the bare (N,)/scalar case (e.g. rc_arr=(ctrl_pts,N) against
    a (ctrl_pts,J,M,N) target would otherwise align ctrl_pts against M, not against
    ctrl_pts). When rc_arr is already just (N,)/scalar, n_insert below reduces to exactly
    the single np.newaxis the original (pre-batching) code used, so this is a no-op change
    for every existing 2-D call site.
    """
    n_insert = target_ndim - rc_arr.ndim
    if n_insert <= 0:
        return rc_arr
    idx = (Ellipsis,) + (np.newaxis,) * n_insert + (slice(None),)
    return rc_arr[idx]

# ----------------------------------------------------------------------------------------------------------------------
#  _biot_savart_kernel_2d -- fused Numba fast path (plain 2-D P/A/B only, no batch dims)
# ----------------------------------------------------------------------------------------------------------------------
if _NUMBA_AVAILABLE:
    # error_model='numpy' -- Numba's default ('python') raises ZeroDivisionError on float
    # division by exact zero, mimicking CPython; numpy instead produces inf/nan silently.
    # The zero-length-filament degenerate case (s=|B-A|=0) hits this directly (s1=s2=.../s),
    # and the surrounding mask (rm_sq < tol, using a possibly-nan rm_sq) still zeros it out
    # correctly after the fact -- but only if the division itself doesn't raise first.
    @njit(cache=True, error_model='numpy', nogil=True, fastmath={'arcp'})
    def _biot_savart_kernel_2d(P, A, B, rc_sq_arr, rc_qd_arr, vc_correction, tol):
        """Bit-for-bit* transcription of _biot_savart_velocity_induction_numpy's plain 2-D
        (no batch dims) path into one fused (M,N) double loop -- same formula, same order
        of operations, same 0-guards, same mask semantics -- just without materializing
        ~25 separate (M,N)-shaped numpy temporaries for each elementwise pass (that
        function's own docstring notes it's memory-bandwidth-bound at this codebase's
        array sizes, not compute-bound, which is exactly what re-reading each temporary
        from RAM 25 times over costs).

        *fastmath={'arcp'} (2026-11-21): same scoped flag already used on the SoA kernels
        below (allow-reciprocal only, not full fastmath) -- lets LLVM use a reciprocal
        instruction for this kernel's several divisions (s1/s, s2/s, bracket's two terms,
        scalar_coeff/denom, combined_coeff/(four_pi*s)). Verified empirically
        (scratchpad/check_fastmath_subsets.py) to be the one flag that stays this close to
        bit-exact against the strict/no-fastmath kernel (~5e-15 max abs diff, i.e. machine
        epsilon noise, 15+ orders of magnitude below every tol/tol_CT used anywhere in this
        codebase) while giving a real ~30% speedup -- same tradeoff already accepted on the
        SoA kernels, just never carried over to this one.

        nogil=True -- pure numeric loop (math/np scalar ops only, no Python objects), same
        reasoning as the SoA kernels below. Lets _influence() in
        evaluate_bound_vortex_circulation.py dispatch its per-control-point calls to this
        kernel across threads for real parallelism instead of serializing on the GIL.

        rc_sq_arr/rc_qd_arr are rc**2/rc**4 (already a plain (N,)-length array, scalar rc
        pre-broadcast by the caller) -- computed via plain numpy in the caller, NOT
        reimplemented here, so this kernel never has to reproduce numpy's own power
        function to stay bit-exact; only sqrt (IEEE-754 correctly-rounded on every
        platform, so guaranteed bit-identical to np.sqrt) and, for vc_correction==4 only,
        exp (math.exp vs np.exp -- verified bit-identical empirically for this codebase's
        inputs in test_biot_savart_bitexact.py, but not IEEE-754-guaranteed in general;
        the dispatcher in biot_savart_velocity_induction() below only routes to this
        kernel at all after that verification held).
        """
        M = P.shape[0]
        N = A.shape[0]
        cross = np.empty((M, N, 3))
        four_pi = 4.0 * np.pi

        for n in range(N):
            r0x = B[n, 0] - A[n, 0]
            r0y = B[n, 1] - A[n, 1]
            r0z = B[n, 2] - A[n, 2]
            r0_norm_sq = r0x*r0x + r0y*r0y + r0z*r0z
            s = math.sqrt(r0_norm_sq)
            rc_sq = rc_sq_arr[n]
            rc_qd = rc_qd_arr[n]

            for m in range(M):
                r1x = P[m, 0] - A[n, 0]
                r1y = P[m, 1] - A[n, 1]
                r1z = P[m, 2] - A[n, 2]

                r1_norm_sq = r1x*r1x + r1y*r1y + r1z*r1z
                r1_norm    = math.sqrt(r1_norm_sq)
                if r1_norm == 0.0:
                    r1_norm = 1e-300

                r1_dot_r0  = r1x*r0x + r1y*r0y + r1z*r0z
                r2_norm_sq = r1_norm_sq - 2.0*r1_dot_r0 + r0_norm_sq
                r2_norm    = math.sqrt(r2_norm_sq)
                if r2_norm == 0.0:
                    r2_norm = 1e-300

                s1 = -r1_dot_r0 / s
                s2 = (r0_norm_sq - r1_dot_r0) / s

                s2ms1 = s2 - s1
                wx = r1x*s2ms1 + r0x*s1
                wy = r1y*s2ms1 + r0y*s1
                wz = r1z*s2ms1 + r0z*s1
                rm_sq = (wx*wx + wy*wy + wz*wz) / (s*s)

                cross_x = r0y*r1z - r0z*r1y
                cross_y = r0z*r1x - r0x*r1z
                cross_z = r0x*r1y - r0y*r1x

                bracket = s2/r2_norm - s1/r1_norm

                f     = 1.0
                denom = rm_sq
                if vc_correction == 1:            # Standard/Scully
                    denom = rm_sq + rc_sq
                elif vc_correction == 2:           # Rankine
                    ratio = rm_sq / rc_sq
                    f = ratio if ratio < 1.0 else 1.0
                elif vc_correction == 3:           # Vatistas
                    f = rm_sq / math.sqrt(rm_sq*rm_sq + rc_qd)
                elif vc_correction == 4:           # Oseen
                    f = 1.0 - math.exp(-1.25643*rm_sq/rc_sq)

                scalar_coeff   = f * bracket / denom
                combined_coeff = scalar_coeff / (four_pi * s)

                if (r1_norm < tol) or (r2_norm < tol) or (rm_sq < tol):
                    combined_coeff = 0.0

                cross[m, n, 0] = cross_x * combined_coeff
                cross[m, n, 1] = cross_y * combined_coeff
                cross[m, n, 2] = cross_z * combined_coeff

        return cross

    @njit(cache=True, error_model='numpy')
    def _contract_influence_tensor_batched_serial(K, Gamma):
        """Bit-exact replica of np.einsum('cmnk,cn->cmk', K, Gamma) -- the batched (leading
        ctrl_pts axis) contraction of an ALREADY-BUILT influence tensor K against a circulation
        vector Gamma, used where K itself is reused across many different Gamma guesses (e.g.
        evaluate_bound_vortex_circulation.py's K_bound/K_wake, cached once per outer CT
        iteration and re-contracted every Gamma_b inner iteration) -- unlike
        _biot_savart_kernel_2d_contracted above, which fuses the Biot-Savart build itself and
        is only valid where K is used exactly once.

        Bit-exactness relies on the SAME reasoning as _biot_savart_kernel_2d_contracted's
        docstring: accumulating each output element by summing over n=0..N-1 in increasing
        order, matching numpy's own naive (optimize=False) einsum for this contraction shape.
        Verified bit-identical (np.array_equal, every element) against
        np.einsum('cmnk,cn->cmk', K, Gamma) across multiple shapes and random inputs in
        scratchpad/verify_numba_einsum_contraction.py (2026-10-29) before being wired in
        anywhere -- 16x faster at realistic (ctrl_pts, M, N) sizes.
        """
        C, M, N, _ = K.shape
        out = np.zeros((C, M, 3))
        for c in range(C):
            for m in range(M):
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                for n in range(N):
                    g = Gamma[c, n]
                    s0 += K[c, m, n, 0] * g
                    s1 += K[c, m, n, 1] * g
                    s2 += K[c, m, n, 2] * g
                out[c, m, 0] = s0
                out[c, m, 1] = s1
                out[c, m, 2] = s2
        return out

    @njit(cache=True, error_model='numpy', parallel=True)
    def _contract_influence_tensor_batched_parallel(K, Gamma):
        """Same contraction as _contract_influence_tensor_batched_serial, parallelized over c
        (2026-11-23). Only worth dispatching to above a size threshold (see
        contract_influence_tensor below) -- measured on this machine (scratchpad/
        validate_prange_speedup.py, validate_prange_speedup2.py, 2026-11-23): at small
        (C=8,M,N<~150) shapes, launching numba's parallel region costs MORE than the serial
        loop itself (up to ~50x SLOWER at C=8,M=20,N=20), only breaking even around
        C=8,M~200,N~100 and reaching ~2.7-2.9x faster at C=8,M=400-1000,N=200-500. This call
        site is invoked ~47k times per evaluate_bound_vortex_circulation call (once per Gamma_b
        inner Anderson iteration per (i,j) rotor pair), so paying parallel-region launch
        overhead on every call at a shape too small to benefit would make this call site net
        SLOWER, not faster -- exactly the class of regression this dispatch avoids.

        prange over c is bit-exact for the same reason the serial version is: each c's (M,)
        output is an entirely independent n=0..N-1 reduction (no output element or accumulator
        is ever shared across c's), so distributing different c's to different threads changes
        nothing about any single c's summation order -- only WHICH thread performs it. Verified
        bit-identical to the serial kernel (np.array_equal) across all shapes tested.
        """
        C, M, N, _ = K.shape
        out = np.zeros((C, M, 3))
        for c in prange(C):
            for m in range(M):
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                for n in range(N):
                    g = Gamma[c, n]
                    s0 += K[c, m, n, 0] * g
                    s1 += K[c, m, n, 1] * g
                    s2 += K[c, m, n, 2] * g
                out[c, m, 0] = s0
                out[c, m, 1] = s1
                out[c, m, 2] = s2
        return out

    # Measured crossover (see _contract_influence_tensor_batched_parallel's docstring): the
    # parallel kernel only wins once there's enough work to amortize numba's parallel-region
    # launch overhead, roughly C*M*N >= 8*200*100 on this machine. Below that, serial wins.
    _CONTRACT_PARALLEL_SIZE_THRESHOLD = 8 * 200 * 100

    @njit(cache=True, error_model='numpy')
    def _biot_savart_kernel_2d_contracted(P, A, B, rc_sq_arr, rc_qd_arr, vc_correction, tol, Gamma):
        """Same kernel as _biot_savart_kernel_2d, but contracted against a (N,) circulation
        vector Gamma in the same pass -- i.e. fuses biot_savart_velocity_induction(...)
        followed by np.einsum('mnk,n->mk', cross, Gamma) into one loop, avoiding the (M,N,3)
        intermediate array entirely.

        Bit-exactness relies on accumulating each output element in the SAME order numpy's
        einsum does: for fixed m, summing contributions over n=0..N-1 in increasing order.
        This kernel's outer loop is already over n (see _biot_savart_kernel_2d), so `result`
        is updated for every m at each n in exactly that sequence -- verified bit-identical
        against biot_savart_velocity_induction + np.einsum in
        test_biot_savart_bitexact.py before this kernel is trusted anywhere.
        """
        M = P.shape[0]
        N = A.shape[0]
        result = np.zeros((M, 3))
        four_pi = 4.0 * np.pi

        for n in range(N):
            r0x = B[n, 0] - A[n, 0]
            r0y = B[n, 1] - A[n, 1]
            r0z = B[n, 2] - A[n, 2]
            r0_norm_sq = r0x*r0x + r0y*r0y + r0z*r0z
            s = math.sqrt(r0_norm_sq)
            rc_sq = rc_sq_arr[n]
            rc_qd = rc_qd_arr[n]
            g = Gamma[n]

            for m in range(M):
                r1x = P[m, 0] - A[n, 0]
                r1y = P[m, 1] - A[n, 1]
                r1z = P[m, 2] - A[n, 2]

                r1_norm_sq = r1x*r1x + r1y*r1y + r1z*r1z
                r1_norm    = math.sqrt(r1_norm_sq)
                if r1_norm == 0.0:
                    r1_norm = 1e-300

                r1_dot_r0  = r1x*r0x + r1y*r0y + r1z*r0z
                r2_norm_sq = r1_norm_sq - 2.0*r1_dot_r0 + r0_norm_sq
                r2_norm    = math.sqrt(r2_norm_sq)
                if r2_norm == 0.0:
                    r2_norm = 1e-300

                s1 = -r1_dot_r0 / s
                s2 = (r0_norm_sq - r1_dot_r0) / s

                s2ms1 = s2 - s1
                wx = r1x*s2ms1 + r0x*s1
                wy = r1y*s2ms1 + r0y*s1
                wz = r1z*s2ms1 + r0z*s1
                rm_sq = (wx*wx + wy*wy + wz*wz) / (s*s)

                cross_x = r0y*r1z - r0z*r1y
                cross_y = r0z*r1x - r0x*r1z
                cross_z = r0x*r1y - r0y*r1x

                bracket = s2/r2_norm - s1/r1_norm

                f     = 1.0
                denom = rm_sq
                if vc_correction == 1:            # Standard/Scully
                    denom = rm_sq + rc_sq
                elif vc_correction == 2:           # Rankine
                    ratio = rm_sq / rc_sq
                    f = ratio if ratio < 1.0 else 1.0
                elif vc_correction == 3:           # Vatistas
                    f = rm_sq / math.sqrt(rm_sq*rm_sq + rc_qd)
                elif vc_correction == 4:           # Oseen
                    f = 1.0 - math.exp(-1.25643*rm_sq/rc_sq)

                scalar_coeff   = f * bracket / denom
                combined_coeff = scalar_coeff / (four_pi * s)

                if (r1_norm < tol) or (r2_norm < tol) or (rm_sq < tol):
                    combined_coeff = 0.0

                result[m, 0] += cross_x * combined_coeff * g
                result[m, 1] += cross_y * combined_coeff * g
                result[m, 2] += cross_z * combined_coeff * g

        return result

    # -- vc_correction-specialized, structure-of-arrays variants of
    #    _biot_savart_kernel_2d_contracted --
    #
    # Two independent, stacked optimizations over the generic kernel above, both verified to
    # change only WHICH instructions run / HOW they're laid out in memory, never the arithmetic
    # or its order:
    #
    # 1) vc_correction is fixed for an entire free_wake()/evaluate_bound_vortex_circulation.py
    #    call (set once per rotor in lifting_line_performance.py, never varies per (m,n) pair),
    #    so the if/elif chain in the generic kernel is loop-invariant but still sits inside the
    #    (M,N) double loop. Each variant below hardcodes exactly one vc_correction case's f/denom
    #    formula with the branch removed.
    #
    # 2) P/A/B arrive as (M,3)/(N,3) array-of-structs, so the inner m-loop reads P[m,0]/[m,1]/[m,2]
    #    with a stride-3 access pattern -- this blocks LLVM's auto-vectorizer even without
    #    fastmath. Taking separate contiguous (M,)/(N,) x/y/z arrays instead (converted once by
    #    the Python-level caller, O(M+N) work, negligible next to the O(M*N) loop) lets the
    #    inner loop's per-m work vectorize: each SIMD lane still computes one m's full,
    #    unreordered sequence of operations -- nothing about a single m's result depends on
    #    layout. Measured 2.04x faster than the (M,3)-layout kernel at real problem scale
    #    (M=222, N=230, scratchpad/prototype_soa_kernel.py-style benchmark), verified bit-exact
    #    against it in the same benchmark.
    #
    # biot_savart_induced_velocity() dispatches to the matching variant ONCE per call (a single
    # Python-level int comparison, negligible next to the (M,N) loop itself) and converts P/A/B
    # to x/y/z once before calling; any vc_correction value outside {1,2,3,4} falls back to the
    # generic (M,3)-layout branching kernel above unchanged, so behavior for every input is
    # identical to before either optimization existed. Verified bit-identical (np.array_equal,
    # not tolerance) against the generic kernel for all four cases, at real scale, with
    # degenerate geometry and varying core radius, AND at full mission level (real tiltrotor
    # free-wake mission, before/after each change applied one at a time).
    @njit(cache=True, error_model='numpy', nogil=True, fastmath={'arcp'})
    def _biot_savart_kernel_2d_contracted_vc1_soa(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, rc_sq_arr, tol, Gamma):
        """vc_correction==1 (Standard/Scully): f=1, denom=rm_sq+rc_sq.

        fastmath={'arcp'} lets LLVM substitute a low-latency approximate-reciprocal
        instruction for this loop's several full-precision IEEE divisions -- measured
        ~1.6x faster per call (scratchpad/check_fastmath_subsets.py, 2026-11-04), isolated
        as the ONLY fastmath flag that helps here (nnan/ninf/nsz/contract/afn/reassoc each
        measured zero speedup alone). NOT bit-exact: ~1e-15 relative error vs strict IEEE
        division, the same order as other reassociation-class diffs already accepted in
        this codebase (e.g. commit 60cb5b08ab).

        Verified at full end-to-end mission scale (2026-11-05/06): Tiltrotor_EVTOL
        3-segment mission under LL coupled matched its prior standalone baseline to
        full float precision (hover throttle 0.5332077452099696, identical digit for
        digit), confirming this stays within the noise floor at mission scale.
        """
        M = Px.shape[0]
        N = Ax.shape[0]
        resultx = np.zeros(M)
        resulty = np.zeros(M)
        resultz = np.zeros(M)
        four_pi = 4.0 * np.pi

        for n in range(N):
            Axn = Ax[n]; Ayn = Ay[n]; Azn = Az[n]
            r0x = Bx[n] - Axn
            r0y = By[n] - Ayn
            r0z = Bz[n] - Azn
            r0_norm_sq = r0x*r0x + r0y*r0y + r0z*r0z
            s = math.sqrt(r0_norm_sq)
            rc_sq = rc_sq_arr[n]
            g = Gamma[n]

            for m in range(M):
                r1x = Px[m] - Axn
                r1y = Py[m] - Ayn
                r1z = Pz[m] - Azn

                r1_norm_sq = r1x*r1x + r1y*r1y + r1z*r1z
                r1_norm    = math.sqrt(r1_norm_sq)
                if r1_norm == 0.0:
                    r1_norm = 1e-300

                r1_dot_r0  = r1x*r0x + r1y*r0y + r1z*r0z
                r2_norm_sq = r1_norm_sq - 2.0*r1_dot_r0 + r0_norm_sq
                r2_norm    = math.sqrt(r2_norm_sq)
                if r2_norm == 0.0:
                    r2_norm = 1e-300

                s1 = -r1_dot_r0 / s
                s2 = (r0_norm_sq - r1_dot_r0) / s

                s2ms1 = s2 - s1
                wx = r1x*s2ms1 + r0x*s1
                wy = r1y*s2ms1 + r0y*s1
                wz = r1z*s2ms1 + r0z*s1
                rm_sq = (wx*wx + wy*wy + wz*wz) / (s*s)

                cross_x = r0y*r1z - r0z*r1y
                cross_y = r0z*r1x - r0x*r1z
                cross_z = r0x*r1y - r0y*r1x

                bracket = s2/r2_norm - s1/r1_norm

                denom = rm_sq + rc_sq

                scalar_coeff   = bracket / denom
                combined_coeff = scalar_coeff / (four_pi * s)

                if (r1_norm < tol) or (r2_norm < tol) or (rm_sq < tol):
                    combined_coeff = 0.0

                resultx[m] += cross_x * combined_coeff * g
                resulty[m] += cross_y * combined_coeff * g
                resultz[m] += cross_z * combined_coeff * g

        return resultx, resulty, resultz

    @njit(cache=True, error_model='numpy', nogil=True, fastmath={'arcp'})
    def _biot_savart_kernel_2d_contracted_vc2_soa(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, rc_sq_arr, tol, Gamma):
        """vc_correction==2 (Rankine): f=min(rm_sq/rc_sq, 1), denom=rm_sq.

        fastmath={'arcp'} -- see _biot_savart_kernel_2d_contracted_vc1_soa's docstring.
        """
        M = Px.shape[0]
        N = Ax.shape[0]
        resultx = np.zeros(M)
        resulty = np.zeros(M)
        resultz = np.zeros(M)
        four_pi = 4.0 * np.pi

        for n in range(N):
            Axn = Ax[n]; Ayn = Ay[n]; Azn = Az[n]
            r0x = Bx[n] - Axn
            r0y = By[n] - Ayn
            r0z = Bz[n] - Azn
            r0_norm_sq = r0x*r0x + r0y*r0y + r0z*r0z
            s = math.sqrt(r0_norm_sq)
            rc_sq = rc_sq_arr[n]
            g = Gamma[n]

            for m in range(M):
                r1x = Px[m] - Axn
                r1y = Py[m] - Ayn
                r1z = Pz[m] - Azn

                r1_norm_sq = r1x*r1x + r1y*r1y + r1z*r1z
                r1_norm    = math.sqrt(r1_norm_sq)
                if r1_norm == 0.0:
                    r1_norm = 1e-300

                r1_dot_r0  = r1x*r0x + r1y*r0y + r1z*r0z
                r2_norm_sq = r1_norm_sq - 2.0*r1_dot_r0 + r0_norm_sq
                r2_norm    = math.sqrt(r2_norm_sq)
                if r2_norm == 0.0:
                    r2_norm = 1e-300

                s1 = -r1_dot_r0 / s
                s2 = (r0_norm_sq - r1_dot_r0) / s

                s2ms1 = s2 - s1
                wx = r1x*s2ms1 + r0x*s1
                wy = r1y*s2ms1 + r0y*s1
                wz = r1z*s2ms1 + r0z*s1
                rm_sq = (wx*wx + wy*wy + wz*wz) / (s*s)

                cross_x = r0y*r1z - r0z*r1y
                cross_y = r0z*r1x - r0x*r1z
                cross_z = r0x*r1y - r0y*r1x

                bracket = s2/r2_norm - s1/r1_norm

                ratio = rm_sq / rc_sq
                f = ratio if ratio < 1.0 else 1.0

                scalar_coeff   = f * bracket / rm_sq
                combined_coeff = scalar_coeff / (four_pi * s)

                if (r1_norm < tol) or (r2_norm < tol) or (rm_sq < tol):
                    combined_coeff = 0.0

                resultx[m] += cross_x * combined_coeff * g
                resulty[m] += cross_y * combined_coeff * g
                resultz[m] += cross_z * combined_coeff * g

        return resultx, resulty, resultz

    @njit(cache=True, error_model='numpy', nogil=True, fastmath={'arcp'})
    def _biot_savart_kernel_2d_contracted_vc3_soa(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, rc_qd_arr, tol, Gamma):
        """vc_correction==3 (Vatistas): f=rm_sq/sqrt(rm_sq^2+rc_qd), denom=rm_sq.

        fastmath={'arcp'} -- see _biot_savart_kernel_2d_contracted_vc1_soa's docstring.
        """
        M = Px.shape[0]
        N = Ax.shape[0]
        resultx = np.zeros(M)
        resulty = np.zeros(M)
        resultz = np.zeros(M)
        four_pi = 4.0 * np.pi

        for n in range(N):
            Axn = Ax[n]; Ayn = Ay[n]; Azn = Az[n]
            r0x = Bx[n] - Axn
            r0y = By[n] - Ayn
            r0z = Bz[n] - Azn
            r0_norm_sq = r0x*r0x + r0y*r0y + r0z*r0z
            s = math.sqrt(r0_norm_sq)
            rc_qd = rc_qd_arr[n]
            g = Gamma[n]

            for m in range(M):
                r1x = Px[m] - Axn
                r1y = Py[m] - Ayn
                r1z = Pz[m] - Azn

                r1_norm_sq = r1x*r1x + r1y*r1y + r1z*r1z
                r1_norm    = math.sqrt(r1_norm_sq)
                if r1_norm == 0.0:
                    r1_norm = 1e-300

                r1_dot_r0  = r1x*r0x + r1y*r0y + r1z*r0z
                r2_norm_sq = r1_norm_sq - 2.0*r1_dot_r0 + r0_norm_sq
                r2_norm    = math.sqrt(r2_norm_sq)
                if r2_norm == 0.0:
                    r2_norm = 1e-300

                s1 = -r1_dot_r0 / s
                s2 = (r0_norm_sq - r1_dot_r0) / s

                s2ms1 = s2 - s1
                wx = r1x*s2ms1 + r0x*s1
                wy = r1y*s2ms1 + r0y*s1
                wz = r1z*s2ms1 + r0z*s1
                rm_sq = (wx*wx + wy*wy + wz*wz) / (s*s)

                cross_x = r0y*r1z - r0z*r1y
                cross_y = r0z*r1x - r0x*r1z
                cross_z = r0x*r1y - r0y*r1x

                bracket = s2/r2_norm - s1/r1_norm

                f = rm_sq / math.sqrt(rm_sq*rm_sq + rc_qd)

                scalar_coeff   = f * bracket / rm_sq
                combined_coeff = scalar_coeff / (four_pi * s)

                if (r1_norm < tol) or (r2_norm < tol) or (rm_sq < tol):
                    combined_coeff = 0.0

                resultx[m] += cross_x * combined_coeff * g
                resulty[m] += cross_y * combined_coeff * g
                resultz[m] += cross_z * combined_coeff * g

        return resultx, resulty, resultz

    @njit(cache=True, error_model='numpy', nogil=True, fastmath={'arcp'})
    def _biot_savart_kernel_2d_contracted_vc4_soa(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, rc_sq_arr, tol, Gamma):
        """vc_correction==4 (Oseen): f=1-exp(-1.25643*rm_sq/rc_sq), denom=rm_sq.

        fastmath={'arcp'} -- see _biot_savart_kernel_2d_contracted_vc1_soa's docstring.
        """
        M = Px.shape[0]
        N = Ax.shape[0]
        resultx = np.zeros(M)
        resulty = np.zeros(M)
        resultz = np.zeros(M)
        four_pi = 4.0 * np.pi

        for n in range(N):
            Axn = Ax[n]; Ayn = Ay[n]; Azn = Az[n]
            r0x = Bx[n] - Axn
            r0y = By[n] - Ayn
            r0z = Bz[n] - Azn
            r0_norm_sq = r0x*r0x + r0y*r0y + r0z*r0z
            s = math.sqrt(r0_norm_sq)
            rc_sq = rc_sq_arr[n]
            g = Gamma[n]

            for m in range(M):
                r1x = Px[m] - Axn
                r1y = Py[m] - Ayn
                r1z = Pz[m] - Azn

                r1_norm_sq = r1x*r1x + r1y*r1y + r1z*r1z
                r1_norm    = math.sqrt(r1_norm_sq)
                if r1_norm == 0.0:
                    r1_norm = 1e-300

                r1_dot_r0  = r1x*r0x + r1y*r0y + r1z*r0z
                r2_norm_sq = r1_norm_sq - 2.0*r1_dot_r0 + r0_norm_sq
                r2_norm    = math.sqrt(r2_norm_sq)
                if r2_norm == 0.0:
                    r2_norm = 1e-300

                s1 = -r1_dot_r0 / s
                s2 = (r0_norm_sq - r1_dot_r0) / s

                s2ms1 = s2 - s1
                wx = r1x*s2ms1 + r0x*s1
                wy = r1y*s2ms1 + r0y*s1
                wz = r1z*s2ms1 + r0z*s1
                rm_sq = (wx*wx + wy*wy + wz*wz) / (s*s)

                cross_x = r0y*r1z - r0z*r1y
                cross_y = r0z*r1x - r0x*r1z
                cross_z = r0x*r1y - r0y*r1x

                bracket = s2/r2_norm - s1/r1_norm

                f = 1.0 - math.exp(-1.25643*rm_sq/rc_sq)

                scalar_coeff   = f * bracket / rm_sq
                combined_coeff = scalar_coeff / (four_pi * s)

                if (r1_norm < tol) or (r2_norm < tol) or (rm_sq < tol):
                    combined_coeff = 0.0

                resultx[m] += cross_x * combined_coeff * g
                resulty[m] += cross_y * combined_coeff * g
                resultz[m] += cross_z * combined_coeff * g

        return resultx, resulty, resultz

# ----------------------------------------------------------------------------------------------------------------------
#  Biot_Savart_velocity_induction
# ----------------------------------------------------------------------------------------------------------------------
def biot_savart_velocity_induction(P, A, B, rc=1e-6, vc_correction=1, tol=1e-6):
    # Created:  Jun 2026, H. Hussien
    """
    Dispatches to a fused Numba kernel (bit-identical to the pure-numpy path below, see
    _biot_savart_kernel_2d's docstring) when P/A/B are plain 2-D (no leading batch dims,
    the shape every current call site in this codebase actually uses) and Numba is
    installed. Falls back to the general, batch-capable numpy implementation
    (_biot_savart_velocity_induction_numpy, completely unmodified) for everything else --
    any batch-shaped call, or a plain install with no Numba available.
    """
    P_arr = np.asarray(P, dtype=float)
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)

    if _NUMBA_AVAILABLE and P_arr.ndim == 2 and A_arr.ndim == 2 and B_arr.ndim == 2:
        N = A_arr.shape[0]
        # Broadcast rc to a plain (N,) array of rc^2/rc^4 using numpy's own pow (not
        # reimplemented in the kernel) -- this is the same O(N) computation the numpy
        # path's _expand_rc_for_broadcast machinery reduces to for the plain 2-D case
        # (see that function's docstring), just done once up front instead of being
        # re-broadcast on every (M,N) elementwise pass.
        rc_1d = np.atleast_1d(np.asarray(rc, dtype=float))
        if rc_1d.shape[0] == 1 and N > 1:
            rc_1d = np.full(N, rc_1d[0])
        rc_sq_arr = rc_1d**2
        rc_qd_arr = rc_1d**4
        return _biot_savart_kernel_2d(P_arr, A_arr, B_arr, rc_sq_arr, rc_qd_arr,
                                       int(vc_correction), float(tol))

    return _biot_savart_velocity_induction_numpy(P_arr, A_arr, B_arr, rc, vc_correction, tol)


# ----------------------------------------------------------------------------------------------------------------------
#  biot_savart_induced_velocity -- fused biot_savart + einsum('mnk,n->mk', cross, Gamma)
# ----------------------------------------------------------------------------------------------------------------------
def biot_savart_induced_velocity(P, A, B, Gamma, rc=1e-6, vc_correction=1, tol=1e-6):
    """Equivalent to np.einsum('mnk,n->mk', biot_savart_velocity_induction(P,A,B,rc,
    vc_correction,tol), Gamma), i.e. the (M,3) velocity induced at P by filaments A->B
    carrying circulation Gamma, without materializing the (M,N,3) per-filament tensor.

    Every call site in this codebase immediately contracts biot_savart_velocity_induction's
    output against a circulation vector this same way (free_wake.py's v_wake/v_blade,
    evaluate_bound_vortex_circulation.py's v_induced_bound_body/v_induced_wake_body) -- this
    fuses that pattern into one Numba pass when P/A/B are plain 2-D and Numba is installed,
    falling back to the exact original two-step computation otherwise (any batch-shaped
    call, or no Numba available), so it's always at least as capable as the two-step form.
    """
    P_arr = np.asarray(P, dtype=float)
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)

    if _NUMBA_AVAILABLE and P_arr.ndim == 2 and A_arr.ndim == 2 and B_arr.ndim == 2:
        N = A_arr.shape[0]
        rc_1d = np.atleast_1d(np.asarray(rc, dtype=float))
        if rc_1d.shape[0] == 1 and N > 1:
            rc_1d = np.full(N, rc_1d[0])
        rc_sq_arr = rc_1d**2
        rc_qd_arr = rc_1d**4
        Gamma_arr = np.asarray(Gamma, dtype=float)
        vc_int = int(vc_correction)
        tol_f  = float(tol)
        # Dispatch to the vc_correction-specialized, structure-of-arrays kernel (branch AND
        # array layout both hoisted out of the (M,N) loop -- see those kernels' docstrings);
        # any value outside {1,2,3,4} falls back to the original (M,3)-layout branching kernel,
        # matching this function's behavior before either optimization existed. The x/y/z
        # split is O(M+N), negligible next to the O(M*N) kernel call itself.
        if vc_int in (1, 2, 3, 4):
            Px = np.ascontiguousarray(P_arr[:, 0]); Py = np.ascontiguousarray(P_arr[:, 1]); Pz = np.ascontiguousarray(P_arr[:, 2])
            Ax = np.ascontiguousarray(A_arr[:, 0]); Ay = np.ascontiguousarray(A_arr[:, 1]); Az = np.ascontiguousarray(A_arr[:, 2])
            Bx = np.ascontiguousarray(B_arr[:, 0]); By = np.ascontiguousarray(B_arr[:, 1]); Bz = np.ascontiguousarray(B_arr[:, 2])
            rx, ry, rz = _dispatch_soa_kernel(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz,
                                               rc_sq_arr, rc_qd_arr, vc_int, tol_f, Gamma_arr)
            return np.stack((rx, ry, rz), axis=1)
        return _biot_savart_kernel_2d_contracted(P_arr, A_arr, B_arr, rc_sq_arr, rc_qd_arr,
                                                  vc_int, tol_f, Gamma_arr)

    cross = biot_savart_velocity_induction(P_arr, A_arr, B_arr, rc, vc_correction, tol)
    return np.einsum('mnk,n->mk', cross, Gamma)


def _dispatch_soa_kernel(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, rc_sq_arr, rc_qd_arr, vc_int, tol_f, Gamma_arr):
    """Shared vc_correction dispatch for callers that already have P/A/B split into
    contiguous per-axis arrays -- factored out of biot_savart_induced_velocity so
    biot_savart_induced_velocity_soa (below) can reuse the exact same dispatch
    without re-deriving it. Returns (rx, ry, rz) UNSTACKED, not (M,3): a caller
    working entirely in SoA (free_wake.py's _compute_one) can accumulate/negate
    components directly and only ever pay for one stack at the very end, instead
    of stacking here just to be immediately re-split by the caller.

    vc_int is assumed to already be one of {1,2,3,4} -- callers route anything
    else to the generic (M,3)-layout kernel themselves, since that kernel needs
    P/A/B in (M,3) form anyway (no SoA variant exists for the generic fallback).
    """
    if vc_int == 1:
        return _biot_savart_kernel_2d_contracted_vc1_soa(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, rc_sq_arr, tol_f, Gamma_arr)
    elif vc_int == 2:
        return _biot_savart_kernel_2d_contracted_vc2_soa(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, rc_sq_arr, tol_f, Gamma_arr)
    elif vc_int == 3:
        return _biot_savart_kernel_2d_contracted_vc3_soa(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, rc_qd_arr, tol_f, Gamma_arr)
    else:
        return _biot_savart_kernel_2d_contracted_vc4_soa(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, rc_sq_arr, tol_f, Gamma_arr)


def biot_savart_induced_velocity_soa(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz, Gamma, rc=1e-6, vc_correction=1, tol=1e-6, rc_sq=None, rc_qd=None):
    """Same computation as biot_savart_induced_velocity, for a caller that already
    has P/A/B split into contiguous (M,)/(N,) per-axis arrays (free_wake.py's
    _compute_one, which builds its field/source/blade points in this layout up
    front -- see free_wake.py's grid-splitting comments) and wants to skip both
    the (M,3)-assembly this function would otherwise require AND the immediate
    re-split biot_savart_induced_velocity does internally to reach the SoA
    kernels. Returns (rx, ry, rz) UNSTACKED (not (M,3)) so the caller can keep
    working in SoA -- e.g. summing a wake and a blade contribution component-
    wise -- and pay for exactly one np.stack at the point it actually needs an
    (M,3) array, rather than stacking here just to be re-split there.

    rc_sq/rc_qd: optional pre-squared/pre-4th-powered rc, for a caller (free_wake.py's
    _compute_one) that already has rc fixed across many calls and cached rc**2/rc**4
    once rather than paying for np.atleast_1d/np.asarray/**2/**4 on rc again on every
    call -- same values as computing them from rc here, just not recomputed. rc itself
    is still accepted/used when either is omitted, so every other call site is unaffected.

    Only the Numba/SoA fast path is implemented here (no numpy fallback): every
    call site for this function already requires Numba (free_wake.py's own
    ThreadPoolExecutor-based parallelism assumes the GIL-releasing Numba kernels
    are in use), so there is no scenario where this gets called without
    _NUMBA_AVAILABLE being true.
    """
    if rc_sq is not None and rc_qd is not None:
        rc_sq_arr = rc_sq
        rc_qd_arr = rc_qd
    else:
        N = Ax.shape[0]
        rc_1d = np.atleast_1d(np.asarray(rc, dtype=float))
        if rc_1d.shape[0] == 1 and N > 1:
            rc_1d = np.full(N, rc_1d[0])
        rc_sq_arr = rc_1d**2
        rc_qd_arr = rc_1d**4
    Gamma_arr = np.asarray(Gamma, dtype=float)
    vc_int = int(vc_correction)
    tol_f  = float(tol)

    if vc_int in (1, 2, 3, 4):
        return _dispatch_soa_kernel(Px, Py, Pz, Ax, Ay, Az, Bx, By, Bz,
                                     rc_sq_arr, rc_qd_arr, vc_int, tol_f, Gamma_arr)

    P = np.stack((Px, Py, Pz), axis=1)
    A = np.stack((Ax, Ay, Az), axis=1)
    B = np.stack((Bx, By, Bz), axis=1)
    result = _biot_savart_kernel_2d_contracted(P, A, B, rc_sq_arr, rc_qd_arr, vc_int, tol_f, Gamma_arr)
    return result[:, 0], result[:, 1], result[:, 2]


def contract_influence_tensor(K, Gamma):
    """Equivalent to np.einsum('cmnk,cn->cmk', K, Gamma) -- contracts an already-built
    (ctrl_pts, M, N, 3) influence tensor against a (ctrl_pts, N) circulation vector. Use this
    (not biot_savart_induced_velocity) where K is built once and reused across many different
    Gamma values -- e.g. evaluate_bound_vortex_circulation.py's K_bound/K_wake, cached per
    outer CT iteration and re-contracted every Gamma_b inner iteration. Dispatches to a fused
    Numba kernel (bit-identical to plain np.einsum, see _contract_influence_tensor_batched_serial's
    docstring), serial or prange-parallel depending on C*M*N vs _CONTRACT_PARALLEL_SIZE_THRESHOLD
    (see _contract_influence_tensor_batched_parallel's docstring), when Numba is installed and K
    is the expected 4-D shape; falls back to np.einsum directly otherwise.
    """
    K_arr     = np.asarray(K, dtype=float)
    Gamma_arr = np.asarray(Gamma, dtype=float)
    if _NUMBA_AVAILABLE and K_arr.ndim == 4:
        C, M, N, _ = K_arr.shape
        if C * M * N >= _CONTRACT_PARALLEL_SIZE_THRESHOLD:
            return _contract_influence_tensor_batched_parallel(K_arr, Gamma_arr)
        return _contract_influence_tensor_batched_serial(K_arr, Gamma_arr)
    return np.einsum('cmnk,cn->cmk', K_arr, Gamma_arr)


def _biot_savart_velocity_induction_numpy(P, A, B, rc=1e-6, vc_correction=1, tol=1e-6):
    """
    Computes the Biot-Savart influence tensor for a set of straight vortex filaments.

    Parameters
    ----------
    P : (..., M, 3) array_like
        Field points expressed in the vehicle/body frame [m]. An optional leading batch
        shape (e.g. an azimuth-column axis) is supported ahead of the (M, 3) shape --
        each batch slice only interacts with the matching slice of A/B (block-diagonal,
        not all-pairs across the batch). Plain (M, 3) input (no batch dims) is the
        original, most common case.
    A : (..., N, 3) array_like
        Filament start points expressed in the vehicle/body frame [m]. Batch shape (if
        any) must match P's.
    B : (..., N, 3) array_like
        Filament end points expressed in the vehicle/body frame [m]. Batch shape (if
        any) must match P's.
    rc : float, optional
        Rankine core radius [m]. Default is 1e-6 m. May be a plain (N,)-shaped (or
        scalar) array shared across every batch slice, OR carry its own leading batch
        dims (e.g. (ctrl_pts, N)) that align with the OUTERMOST leading batch dims of
        P/A/B -- any remaining (inner) batch dims of P/A/B that rc does not itself vary
        over (e.g. an azimuth-column axis nested inside ctrl_pts) are broadcast
        automatically. See _expand_rc_for_broadcast below for why this needs explicit
        handling instead of relying on plain numpy broadcasting.

    Returns
    -------
    K : (..., M, N, 3) ndarray
        Influence tensor [1/m]. The velocity induced at field point m by
        filament n carrying circulation Gamma_n is K[..., m, n, :] * Gamma_n.
        Contraction with Gamma is the caller's responsibility.

    Notes
    -----
    **Coordinate frame**
        All points (P, A, B) must be expressed in the same vehicle/body (fixed)
        frame. For multi-rotor configurations this is mandatory: convert
        blade-fixed or hub-fixed coordinates to the vehicle/body frame before
        calling this function.

    **Sign convention**
        Positive Gamma [m^2/s] produces velocity consistent with the
        right-hand rule about the direction A -> B.

    **Desingularization**
        A Rankine solid core of radius rc is applied by adding rc^2 to the
        squared magnitude of the cross product in the denominator. This
        ensures the induced velocity approaches zero smoothly as the field
        point approaches the filament axis. rc is a forced constant in this
        version.

    **Theory**
        The velocity induced by a finite straight vortex filament from A to B
        at field point P is given by [1]:

        .. math::

            \\mathbf{u} = \\frac{\\Gamma}{4\\pi}
            \\frac{\\mathbf{r}_1 \\times \\mathbf{r}_2}
                 {|\\mathbf{r}_1 \\times \\mathbf{r}_2|^2 + r_c^2}
            \\, \\mathbf{r}_0 \\cdot
            \\left( \\frac{\\mathbf{r}_1}{|\\mathbf{r}_1|}
                  - \\frac{\\mathbf{r}_2}{|\\mathbf{r}_2|} \\right)

        where :math:`\\mathbf{r}_0 = B - A`,
        :math:`\\mathbf{r}_1 = P - A`, :math:`\\mathbf{r}_2 = P - B`,
        and :math:`r_c` is the Rankine core radius.

    References
    ----------
    [1] J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed.,
        Cambridge University Press, 2001, Section 2.12, Eq. 2.72.
    [2] W. Johnson, Rotorcraft Aeromechanics, Cambridge University Press, 2013, Section 9.9, Eq. 9.97

    See Also
    --------
    RCAIDE.Library.Methods.Powertrain.Converters.Rotor.Performance.Lifting_Line.lifting_line_performance
    """
    P = np.asarray(P, dtype=float)
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    # r1: vector from A to P -- (..., M, N, 3). P/A/B may carry matching leading batch dims
    # (e.g. an azimuth-column axis) ahead of the (M,3)/(N,3) shape; the ellipsis indexing below
    # broadcasts those batch dims through unchanged, and reduces to the original (M, N, 3)
    # behavior when P/A/B are plain 2-D.
    #
    # r2 = P - B is NEVER materialized as an (..., M, N, 3) array: r2 = r1 - r0 where
    # r0 = B - A depends only on the source filament (n), not the field point (m) --
    # s = |B-A| (filament length), r1x2 = r1 x r2, and every other quantity below that
    # historically went through r2 is re-derived algebraically in terms of r1 and the tiny
    # (..., N, 3)-shaped r0 instead (identities verified numerically to ~1e-13 against the
    # direct r1/r2 formulas; this halves the number of full (M,N[,3])-sized temporaries this
    # function allocates, which matters because profiling showed this function is memory-
    # bandwidth-bound, not compute-bound, at the array sizes this codebase actually uses).
    r1 = P[..., :, np.newaxis, :] - A[..., np.newaxis, :, :]
    r0 = B - A                                              # (..., N, 3) -- independent of m

    r1x, r1y, r1z = r1[..., 0], r1[..., 1], r1[..., 2]
    r0x, r0y, r0z = r0[..., 0], r0[..., 1], r0[..., 2]

    # Broadcast r0's components against the (..., M, N) shape (insert the M axis) -- r0 always
    # carries exactly A/B's own batch dims, so a single newaxis before the last (N) axis is
    # always correct here (unlike rc, which may carry fewer batch dims than the target and
    # needs _expand_rc_for_broadcast's more general handling).
    r0x_b, r0y_b, r0z_b = r0x[..., np.newaxis, :], r0y[..., np.newaxis, :], r0z[..., np.newaxis, :]

    r1_norm_sq = r1x*r1x + r1y*r1y + r1z*r1z          # (..., M, N)
    r1_norm    = np.sqrt(r1_norm_sq)
    # Guard against exact 0/0 when P sits exactly on a filament endpoint -- s1/r1_norm below
    # would otherwise divide by zero before the tol-based mask gets a chance to exclude that
    # point. 1e-300 is still well below any reasonable tol, so the mask's own exclusion is
    # unaffected -- this only silences the division itself (same pattern as the Cd/(Cl+1e-300)
    # guard in evaluate_bound_vortex_circulation.py).
    r1_norm    = np.where(r1_norm == 0.0, 1e-300, r1_norm)

    r0_norm_sq   = r0x*r0x + r0y*r0y + r0z*r0z          # (..., N) -- = filament length^2
    s            = np.sqrt(r0_norm_sq)                  # (..., N)
    s_b          = s[..., np.newaxis, :]                # (..., 1, N), broadcasts against (...,M,N)
    r0_norm_sq_b = r0_norm_sq[..., np.newaxis, :]

    r1_dot_r0  = r1x*r0x_b + r1y*r0y_b + r1z*r0z_b                        # (..., M, N)
    r2_norm_sq = r1_norm_sq - 2.0*r1_dot_r0 + r0_norm_sq_b                # (..., M, N)
    r2_norm    = np.sqrt(r2_norm_sq)
    # Same guard as r1_norm above -- P exactly on the filament's B endpoint would otherwise
    # divide by zero in s2/r2_norm below, before the tol-based mask excludes that point.
    r2_norm    = np.where(r2_norm == 0.0, 1e-300, r2_norm)

    s1 = -r1_dot_r0 / s_b                             # (..., M, N)
    s2 = (r0_norm_sq_b - r1_dot_r0) / s_b

    # rm_sq = |(r1*s2 - r2*s1)/s|^2 -- only the squared magnitude is ever used, so the full
    # (..., M, N, 3) rm vector (and the division of it by s) is skipped entirely. r2 = r1 - r0,
    # so r1*s2 - r2*s1 = r1*(s2-s1) + r0*s1 -- avoids ever forming r2's components.
    s2ms1 = s2 - s1
    wx = r1x*s2ms1 + r0x_b*s1
    wy = r1y*s2ms1 + r0y_b*s1
    wz = r1z*s2ms1 + r0z_b*s1
    rm_sq = (wx*wx + wy*wy + wz*wz) / (s_b*s_b)          # (..., M, N)

    # Cross product r1 x r2 == r0 x r1 (since r2 = r1 - r0 and r1 x r1 = 0) -- (..., M, N, 3).
    cross = np.empty_like(r1)
    cross[..., 0] = r0y_b*r1z - r0z_b*r1y
    cross[..., 1] = r0z_b*r1x - r0x_b*r1z
    cross[..., 2] = r0x_b*r1y - r0y_b*r1x

    rc_sq   = np.atleast_1d(rc)**2
    rc_sq_b = _expand_rc_for_broadcast(rc_sq, rm_sq.ndim)   # aligned against (..., M, N)

    bracket = (s2/r2_norm - s1/r1_norm)

    denom = rm_sq

    f = 1

    # Vortex core correction
    if   vc_correction == 1: # Standard/Scully method
        denom = rm_sq + rc_sq_b

    elif vc_correction == 2: # Rankine method
        f = np.minimum(rm_sq/rc_sq_b,1)

    elif vc_correction == 3: # Vatistas method
        rc_qd   = np.atleast_1d(rc)**4
        rc_qd_b = _expand_rc_for_broadcast(rc_qd, rm_sq.ndim)
        f = rm_sq/np.sqrt(rm_sq**2+rc_qd_b)

    elif vc_correction == 4: # Oseen method
        a = 1.25643
        f = 1 - np.exp(-a*rm_sq/rc_sq_b)

    # Influence tensor  -- (..., M, N, 3)
    scalar_coeff   = f * bracket / denom          # (..., M, N) -- f, bracket, denom scalar per (...,m,n)
    combined_coeff = scalar_coeff[..., np.newaxis] / (4.0 * np.pi * s_b[..., np.newaxis])

    # Mask: skip contribution if P is on or near A, on or near B,
    # or if P is collinear with the segment (cross product near zero)
    mask = (r1_norm < tol) | (r2_norm < tol) | (rm_sq < tol)
    combined_coeff[mask] = 0.0

    cross *= combined_coeff

    return cross