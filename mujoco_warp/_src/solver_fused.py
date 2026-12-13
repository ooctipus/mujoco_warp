# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Per-world fused Newton solve for small dense pyramidal models.

The batched solver launches every iteration's kernels over all worlds until the slowest world converges, so a batch
pays for its maximum iteration count. Here one block per world runs the same Newton iterations (the dense Hessian
rebuilt from 16-row tiles and Cholesky-factored per iteration, the same bracketing line search and termination tests)
and stops at its own convergence, so a batch pays roughly for its mean iteration count. Rebuilding the Hessian
replaces the batched solver's incremental updates, which are equal in exact arithmetic.
"""

import functools

import warp as wp

_ENABLED = [False]


def set_fused_solve(enabled: bool) -> None:
  """Select the fused per-world Newton solve for eligible models (see :func:`supports_fused_solve`)."""
  _ENABLED[0] = bool(enabled)

from . import math
from . import types
from .solver import _ALPHA_NOISE_EPS
from .solver import _active_check
from .solver import _state_check
from .solver import _compute_efc_eval_pt_pyramidal
from .solver import _eval_constraint
from .solver import _eval_pt
from .solver import _in_bracket
from .solver import _syncthreads
from .block_cholesky import solve_search_sums
from .warp_util import event_scope


def supports_fused_solve(m: types.Model, d: types.Data) -> bool:
  """Whether :func:`solve_fused` reproduces :func:`solver.solve` for this model and data."""
  return (
    _ENABLED[0]
    and
    m.opt.solver == types.SolverType.NEWTON
    and m.opt.cone == types.ConeType.PYRAMIDAL
    and not m.is_sparse
    and m.nv_pad <= 32
    and m.opt.iterations > 0
    and m.opt.integrator != types.IntegratorType.DISCRETE
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    and d.qacc.device.is_cuda
  )


# One warp per world: the rows and the factor of a small model fit in its lanes.
_BLOCK_DIM = 32


@functools.lru_cache
def _fused_newton_tiled_kernel(nv: int, nv_pad: int, njmax: int, warmstart: bool, run_qacc_smooth: bool):
  """One block per world: rows spread over the lanes, the Hessian accumulated and factored in tiles."""
  NV = nv
  NVP = nv_pad
  NJMAX = njmax
  TILE_K = min(16, njmax)
  WARMSTART = warmstart
  RUN_QACC_SMOOTH = run_qacc_smooth

  @wp.func
  def _rows_eval3(
    tid: int,
    a0: float,
    a1: float,
    a2: float,
    ne: int,
    nf: int,
    nefc: int,
    efc_D: wp.array[float],
    efc_frictionloss: wp.array[float],
    Jaref: wp.array[float],
    jv: wp.array[float],
  ) -> wp.mat33:
    """Row (cost, slope, curvature) sums at three step sizes, columns 0..2, reduced over the block."""
    local = wp.mat33(0.0)
    for efcid in range(ne + tid, nefc, wp.block_dim()):
      D = efc_D[efcid]
      r0 = _compute_efc_eval_pt_pyramidal(efcid, a0, ne, nf, D, efc_frictionloss, Jaref[efcid], jv[efcid])
      r1 = _compute_efc_eval_pt_pyramidal(efcid, a1, ne, nf, D, efc_frictionloss, Jaref[efcid], jv[efcid])
      r2 = _compute_efc_eval_pt_pyramidal(efcid, a2, ne, nf, D, efc_frictionloss, Jaref[efcid], jv[efcid])
      local += wp.mat33(r0[0], r1[0], r2[0], r0[1], r1[1], r2[1], r0[2], r1[2], r2[2])
    return wp.tile_reduce(wp.add, wp.tile(local, preserve_type=True))[0]

  @wp.func
  def _update(
    tid: int,
    ne: int,
    nf: int,
    nefc: int,
    efc_J: wp.array2d[float],
    efc_D: wp.array[float],
    efc_frictionloss: wp.array[float],
    Jaref: wp.array[float],
    Mf: wp.array2d[float],
    Ma: wp.array[float],
    qfrc_smooth: wp.array[float],
    H: wp.array2d[float],
    grad: wp.array[float],
    search: wp.array[float],
    qfrc_constraint: wp.array[float],
    efc_force: wp.array[float],
    efc_state: wp.array[int],
  ) -> wp.vec3:
    """Constraint forces and states, gradient, Hessian factor and Newton direction.

    Returns (grad_dot, search_dot, newton_decrement) on every lane.
    """
    for efcid in range(tid, nefc, wp.block_dim()):
      fsc = _eval_constraint(
        efcid < ne, efcid < ne + nf, False, Jaref[efcid], efc_D[efcid], efc_frictionloss[efcid],
        efcid, efcid, 0.0, 0.0, 0.0, 0.0, 0.0,
      )
      efc_force[efcid] = fsc[0]
      efc_state[efcid] = int(fsc[1])
    _syncthreads()
    local_grad_dot = float(0.0)
    for i in range(tid, NVP, wp.block_dim()):
      g = float(0.0)
      if i < NV:
        q = float(0.0)
        for efcid in range(nefc):
          q += efc_J[efcid, i] * efc_force[efcid]
        qfrc_constraint[i] = q
        g = Ma[i] - qfrc_smooth[i] - q
      grad[i] = g
      local_grad_dot += g * g
    grad_dot = wp.tile_reduce(wp.add, wp.tile(local_grad_dot))[0]
    _syncthreads()
    # H = M + J^T diag(D of quadratic rows) J, accumulated over row chunks as the batched solver's dense tiles do.
    h_tile = wp.tile_load(Mf, shape=(NVP, NVP))
    for k in range(0, NJMAX, TILE_K):
      if k >= nefc:
        break
      J_kj = wp.tile_load(efc_J, shape=(TILE_K, NVP), offset=(k, 0), bounds_check=False)
      D_k = wp.tile_load(efc_D, shape=TILE_K, offset=k, bounds_check=False)
      state = wp.tile_load(efc_state, shape=TILE_K, offset=k, bounds_check=False)
      D_k = wp.tile_map(_state_check, D_k, state)
      active = wp.tile_map(
        _active_check, wp.tile_arange(TILE_K, dtype=int), wp.tile_ones(shape=TILE_K, dtype=int) * (nefc - k)
      )
      D_k = wp.tile_map(wp.mul, active, D_k)
      J_ki = wp.tile_map(wp.mul, wp.tile_transpose(J_kj), wp.tile_broadcast(D_k, shape=(NVP, TILE_K)))
      h_tile += wp.tile_matmul(J_ki, J_kj)
    wp.tile_cholesky_inplace(h_tile, fill_mode="upper")
    grad_tile = wp.tile_load(grad, shape=NVP)
    sol_tile = wp.tile_cholesky_solve(h_tile, grad_tile, fill_mode="upper")
    sums = wp.tile_reduce(wp.add, wp.tile_map(solve_search_sums, grad_tile, sol_tile))[0]
    wp.tile_store(search, wp.tile_map(wp.mul, sol_tile, -1.0))
    _syncthreads()
    return wp.vec3(grad_dot, sums[0], sums[1])

  @wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_gemm": False})
  def kernel(
    # Model:
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    opt_iterations: int,
    opt_ls_iterations: int,
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    M_colind: wp.array[int],
    # Data in:
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nefc_in: wp.array[int],
    njmax: int,
    qacc_warmstart_in: wp.array2d[float],
    qacc_smooth_in: wp.array2d[float],
    qfrc_smooth_in: wp.array2d[float],
    M_in: wp.array2d[float],
    efc_J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_frictionloss_in: wp.array2d[float],
    # Scratch:
    Mf_scratch: wp.array3d[float],
    H_scratch: wp.array3d[float],
    vec_scratch: wp.array3d[float],
    Jaref_scratch: wp.array2d[float],
    jv_scratch: wp.array2d[float],
    # Data out:
    qacc_out: wp.array2d[float],
    efc_Ma_out: wp.array2d[float],
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    qfrc_constraint_out: wp.array2d[float],
    solver_niter_out: wp.array[int],
  ):
    worldid, tid = wp.tid()
    nefc = wp.min(nefc_in[worldid], njmax)
    ne = ne_in[worldid]
    nf = nf_in[worldid]
    tolerance = opt_tolerance[worldid % opt_tolerance.shape[0]]
    ls_tolerance = opt_ls_tolerance[worldid % opt_ls_tolerance.shape[0]]
    efc_J = efc_J_in[worldid]
    efc_D = efc_D_in[worldid]
    efc_frictionloss = efc_frictionloss_in[worldid]
    efc_force = efc_force_out[worldid]
    efc_state = efc_state_out[worldid]
    Jaref = Jaref_scratch[worldid]
    jv = jv_scratch[worldid]
    Mf = Mf_scratch[worldid]
    H = H_scratch[worldid]
    qacc = vec_scratch[worldid, 0]
    Ma = vec_scratch[worldid, 1]
    grad = vec_scratch[worldid, 2]
    search = vec_scratch[worldid, 3]
    mv = vec_scratch[worldid, 4]
    qfrc_smooth = vec_scratch[worldid, 5]
    qfrc_constraint = vec_scratch[worldid, 6]

    # Dense M from its CSR lower triangle; the scale is 1 / trace(M).
    for k in range(tid, NVP * NVP, wp.block_dim()):
      i = k / NVP
      j = k % NVP
      Mf[i, j] = wp.where(i == j and i >= NV, 1.0, 0.0)
    _syncthreads()
    local_trace = float(0.0)
    for i in range(tid, NV, wp.block_dim()):
      adr = M_rowadr[i]
      for k in range(M_rownnz[i]):
        c = M_colind[adr + k]
        v = M_in[worldid, adr + k]
        Mf[i, c] = v
        Mf[c, i] = v
      local_trace += M_in[worldid, adr + M_rownnz[i] - 1]
      qfrc_smooth[i] = qfrc_smooth_in[worldid, i]
      if wp.static(not RUN_QACC_SMOOTH):
        qacc[i] = qacc_warmstart_in[worldid, i]
      elif wp.static(WARMSTART):
        qacc[i] = wp.where(nefc > 0, qacc_warmstart_in[worldid, i], qacc_smooth_in[worldid, i])
      else:
        qacc[i] = qacc_smooth_in[worldid, i]
    inertia_scale = 1.0 / wp.max(types.MJ_MINVAL, wp.tile_reduce(wp.add, wp.tile(local_trace))[0])
    _syncthreads()
    for i in range(tid, NV, wp.block_dim()):
      t = float(0.0)
      for j in range(NV):
        t += Mf[i, j] * qacc[j]
      Ma[i] = t
    for efcid in range(tid, nefc, wp.block_dim()):
      t = -efc_aref_in[worldid, efcid]
      for i in range(NV):
        t += efc_J[efcid, i] * qacc[i]
      Jaref[efcid] = t
    _syncthreads()

    niter = int(0)
    if not (wp.static(RUN_QACC_SMOOTH) and nefc == 0):
      sums = _update(
        tid, ne, nf, nefc, efc_J, efc_D, efc_frictionloss, Jaref, Mf, Ma, qfrc_smooth, H, grad, search,
        qfrc_constraint, efc_force, efc_state,
      )
      search_dot = sums[1]
      newton_decrement = sums[2]
      while niter < opt_iterations:
        # Line search along the Newton direction (the batched iterative search with grad_scale = 1).
        local_gauss = wp.vec2(0.0)
        for i in range(tid, NV, wp.block_dim()):
          t = float(0.0)
          for j in range(NV):
            t += Mf[i, j] * search[j]
          mv[i] = t
          local_gauss += wp.vec2(search[i] * (Ma[i] - qfrc_smooth[i]), 0.5 * search[i] * t)
        for efcid in range(tid, nefc, wp.block_dim()):
          t = float(0.0)
          for i in range(NV):
            t += efc_J[efcid, i] * search[i]
          jv[efcid] = t
          if efcid < ne:
            jvD = t * efc_D[efcid]
            local_gauss += wp.vec2(jvD * Jaref[efcid], 0.5 * t * jvD)
        gauss = wp.tile_reduce(wp.add, wp.tile(local_gauss, preserve_type=True))[0]
        _syncthreads()
        quad_gauss = wp.vec3(0.0, gauss[0], gauss[1])
        local_in = wp.vec4(0.0)
        for efcid in range(ne + tid, nefc, wp.block_dim()):
          local_in += _compute_efc_eval_pt_pyramidal(efcid, 1.0, ne, nf, efc_D[efcid], efc_frictionloss, Jaref[efcid], jv[efcid])
        rows_in = wp.tile_reduce(wp.add, wp.tile(local_in, preserve_type=True))[0]
        gtol = tolerance * ls_tolerance * wp.sqrt(search_dot) / inertia_scale
        p0 = wp.vec3(0.0, -newton_decrement, newton_decrement)
        rows_hessian = p0[2] - 2.0 * quad_gauss[2]
        q1_abs = wp.sqrt(2.0 * wp.max(rows_in[3], 0.0) * wp.max(rows_hessian, 0.0)) + wp.abs(quad_gauss[1])
        gtol_accept = wp.max(gtol, _ALPHA_NOISE_EPS * q1_abs)
        alpha = float(0.0)
        improvement = float(0.0)
        ls_converged = wp.abs(p0[1]) < _ALPHA_NOISE_EPS * q1_abs
        lo_in = _eval_pt(quad_gauss, 1.0) + wp.vec3(rows_in[0], rows_in[1], rows_in[2])
        if not ls_converged:
          if wp.abs(lo_in[1]) < gtol_accept and lo_in[0] < 0.0:
            ls_converged = True
            alpha = 1.0
            improvement = -lo_in[0]
        if not ls_converged:
          lo_less = lo_in[1] < p0[1]
          p0_delta = wp.vec3(0.0, p0[1], p0[2])
          lo = wp.where(lo_less, lo_in, p0_delta)
          lo_alpha = wp.where(lo_less, 1.0, 0.0)
          hi = wp.where(lo_less, p0_delta, lo_in)
          hi_alpha = wp.where(lo_less, 0.0, 1.0)
          for _ in range(opt_ls_iterations):
            lo_next_alpha = lo_alpha - math.safe_div(lo[1], lo[2])
            hi_next_alpha = hi_alpha - math.safe_div(hi[1], hi[2])
            mid_alpha = 0.5 * (lo_alpha + hi_alpha)
            r = _rows_eval3(tid, lo_next_alpha, hi_next_alpha, mid_alpha, ne, nf, nefc, efc_D, efc_frictionloss, Jaref, jv)
            lo_next = _eval_pt(quad_gauss, lo_next_alpha) + wp.vec3(r[0, 0], r[1, 0], r[2, 0])
            hi_next = _eval_pt(quad_gauss, hi_next_alpha) + wp.vec3(r[0, 1], r[1, 1], r[2, 1])
            mid = _eval_pt(quad_gauss, mid_alpha) + wp.vec3(r[0, 2], r[1, 2], r[2, 2])
            conv_lo = wp.abs(lo_next[1]) < gtol_accept and lo_next[0] < 0.0
            conv_hi = wp.abs(hi_next[1]) < gtol_accept and hi_next[0] < 0.0
            conv_mid = wp.abs(mid[1]) < gtol_accept and mid[0] < 0.0
            converged = conv_lo or conv_hi or conv_mid
            swap_lo = False
            swap_hi = False
            if converged:
              conv_pt = wp.vec3(types.MJ_MAXVAL, 0.0, 0.0)
              conv_alpha = float(0.0)
              if conv_lo and lo_next[0] < conv_pt[0]:
                conv_pt = lo_next
                conv_alpha = lo_next_alpha
              if conv_hi and hi_next[0] < conv_pt[0]:
                conv_pt = hi_next
                conv_alpha = hi_next_alpha
              if conv_mid and mid[0] < conv_pt[0]:
                conv_pt = mid
                conv_alpha = mid_alpha
              lo = conv_pt
              lo_alpha = conv_alpha
              hi = conv_pt
              hi_alpha = conv_alpha
            else:
              swap_lo_lo_next = _in_bracket(lo, lo_next)
              lo = wp.where(swap_lo_lo_next, lo_next, lo)
              lo_alpha = wp.where(swap_lo_lo_next, lo_next_alpha, lo_alpha)
              swap_lo_mid = _in_bracket(lo, mid)
              lo = wp.where(swap_lo_mid, mid, lo)
              lo_alpha = wp.where(swap_lo_mid, mid_alpha, lo_alpha)
              swap_lo_hi_next = _in_bracket(lo, hi_next)
              lo = wp.where(swap_lo_hi_next, hi_next, lo)
              lo_alpha = wp.where(swap_lo_hi_next, hi_next_alpha, lo_alpha)
              swap_lo = swap_lo_lo_next or swap_lo_mid or swap_lo_hi_next
              swap_hi_hi_next = _in_bracket(hi, hi_next) or (hi[1] < 0.0 and hi_next[1] > 0.0)
              hi = wp.where(swap_hi_hi_next, hi_next, hi)
              hi_alpha = wp.where(swap_hi_hi_next, hi_next_alpha, hi_alpha)
              swap_hi_mid = _in_bracket(hi, mid)
              hi = wp.where(swap_hi_mid, mid, hi)
              hi_alpha = wp.where(swap_hi_mid, mid_alpha, hi_alpha)
              swap_hi_lo_next = _in_bracket(hi, lo_next)
              hi = wp.where(swap_hi_lo_next, lo_next, hi)
              hi_alpha = wp.where(swap_hi_lo_next, lo_next_alpha, hi_alpha)
              swap_hi = swap_hi_hi_next or swap_hi_mid or swap_hi_lo_next
            ls_done = converged or (not swap_lo and not swap_hi)
            improved = lo[0] < 0.0 or hi[0] < 0.0
            lo_better = lo[0] < hi[0]
            alpha = wp.where(improved, wp.where(lo_better, lo_alpha, hi_alpha), alpha)
            improvement = wp.where(improved, -wp.where(lo_better, lo[0], hi[0]), improvement)
            if ls_done:
              break

        for i in range(tid, NV, wp.block_dim()):
          qacc[i] = qacc[i] + alpha * search[i]
          Ma[i] = Ma[i] + alpha * mv[i]
        for efcid in range(tid, nefc, wp.block_dim()):
          Jaref[efcid] = Jaref[efcid] + alpha * jv[efcid]
        _syncthreads()

        sums = _update(
          tid, ne, nf, nefc, efc_J, efc_D, efc_frictionloss, Jaref, Mf, Ma, qfrc_smooth, H, grad, search,
          qfrc_constraint, efc_force, efc_state,
        )
        search_dot = sums[1]
        newton_decrement = sums[2]
        niter += 1
        # The batched solver's termination tests, on the scaled improvement, gradient and Newton decrement.
        scaled_improvement = inertia_scale * improvement
        gradient = inertia_scale * wp.sqrt(sums[0])
        model_improvement = inertia_scale * 0.5 * newton_decrement
        if alpha == 0.0 or (scaled_improvement > 0.0 and scaled_improvement < tolerance):
          break
        if gradient < tolerance or model_improvement < tolerance:
          break
    else:
      for i in range(tid, NV, wp.block_dim()):
        qfrc_constraint[i] = 0.0
      _syncthreads()

    for i in range(tid, NV, wp.block_dim()):
      qacc_out[worldid, i] = qacc[i]
      efc_Ma_out[worldid, i] = Ma[i]
      qfrc_constraint_out[worldid, i] = qfrc_constraint[i]
    if tid == 0:
      solver_niter_out[worldid] = niter

  return kernel


@event_scope
def solve_fused(m: types.Model, d: types.Data, block_dim: int = _BLOCK_DIM):
  """Run the Newton solve of :func:`solver.solve` with one fused block per world."""
  from . import smooth  # noqa: PLC0415

  nv_pad = m.nv_pad
  scratch = getattr(d, "_fused_solver_scratch", None)
  if scratch is None or scratch[3].shape != (d.nworld, d.njmax):
    scratch = (
      wp.empty((d.nworld, nv_pad, nv_pad), dtype=float),
      wp.empty((d.nworld, nv_pad, nv_pad), dtype=float),
      wp.zeros((d.nworld, 7, nv_pad), dtype=float),
      wp.empty((d.nworld, d.njmax), dtype=float),
      wp.empty((d.nworld, d.njmax), dtype=float),
    )
    d._fused_solver_scratch = scratch
  warmstart = not (m.opt.disableflags & types.DisableBit.WARMSTART)
  wp.launch_tiled(
    _fused_newton_tiled_kernel(m.nv, nv_pad, d.njmax, warmstart, not smooth.skip_qacc_smooth(m, d)),
    dim=d.nworld,
    inputs=[
      m.opt.tolerance,
      m.opt.ls_tolerance,
      m.opt.iterations,
      m.opt.ls_iterations,
      m.M_rownnz,
      m.M_rowadr,
      m.M_colind,
      d.ne,
      d.nf,
      d.nefc,
      d.njmax,
      d.qacc_warmstart,
      d.qacc_smooth,
      d.qfrc_smooth,
      d.M,
      d.efc.J,
      d.efc.D,
      d.efc.aref,
      d.efc.frictionloss,
      *scratch,
    ],
    outputs=[d.qacc, d.efc.Ma, d.efc.force, d.efc.state, d.qfrc_constraint, d.solver_niter],
    block_dim=block_dim,
  )
