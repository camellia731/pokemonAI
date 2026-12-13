"""Bayesian piKL-OMWU equilibrium and conversion to the Ninjask batch format."""
from __future__ import annotations

import math

import numpy as np


def _pack_payoff_solve_spec(
    world_matrices: list[np.ndarray],
    world_opp_priors: list[np.ndarray],
    me_prior: np.ndarray,
    *,
    n_iters: int = 120,
    me_kl: float = 0.0,
    opp_kl: float = 0.0,
    prior_eps: float = 0.01,
    world_weights: np.ndarray | list[float] | None = None,
) -> tuple[int, list[int], bytes, bytes, bytes, bytes | None, int, float, float, float]:
    """Pack matrices and priors into flat little-endian float64 buffers for Rust piKL-OMWU."""
    me_arr = np.ascontiguousarray(me_prior, dtype=np.float64).reshape(-1)
    k_me = int(me_arr.shape[0])
    k_opps: list[int] = []
    mat_parts: list[np.ndarray] = []
    opp_parts: list[np.ndarray] = []
    for w_i, (m_raw, op_raw) in enumerate(zip(world_matrices, world_opp_priors)):
        m_w = np.ascontiguousarray(m_raw, dtype=np.float64)
        k_o = int(m_w.shape[1])
        k_opps.append(k_o)
        if m_w.shape[0] != k_me:
            raise ValueError(f"world {w_i} rows {m_w.shape[0]} != k_me {k_me}")
        mat_parts.append(m_w.reshape(-1))
        op_arr = np.ascontiguousarray(op_raw, dtype=np.float64).reshape(-1)
        opp_parts.append(op_arr if len(op_arr) == k_o else np.zeros(k_o, dtype=np.float64))
    mats_b = (
        np.concatenate(mat_parts)
        if len(mat_parts) > 1
        else (mat_parts[0] if mat_parts else np.zeros(0, dtype=np.float64))
    ).tobytes()
    opps_b = (
        np.concatenate(opp_parts)
        if len(opp_parts) > 1
        else (opp_parts[0] if opp_parts else np.zeros(0, dtype=np.float64))
    ).tobytes()
    ww_b = (
        np.ascontiguousarray(world_weights, dtype=np.float64).reshape(-1).tobytes()
        if world_weights is not None
        else None
    )
    return (
        k_me,
        k_opps,
        mats_b,
        opps_b,
        me_arr.tobytes(),
        ww_b,
        int(n_iters),
        float(me_kl),
        float(opp_kl),
        float(prior_eps),
    )


def _unpack_payoff_solve_result(
    res: tuple[bytes, bytes, float, list[bytes], bytes],
) -> tuple[np.ndarray, np.ndarray, float, list[np.ndarray], np.ndarray]:
    """Unpack byte buffers returned by ``ninjask.solve_payoff_matrices_batch``."""
    pi_b, q_b, root_val, opp_bs, wv_b = res
    pi_nash = np.frombuffer(pi_b, dtype=np.float32).copy()
    q_nash = np.frombuffer(q_b, dtype=np.float32).copy()
    world_opp_eq = [np.frombuffer(ob, dtype=np.float32).copy() for ob in opp_bs]
    world_vals = np.frombuffer(wv_b, dtype=np.float64).copy()
    return pi_nash, q_nash, float(root_val), world_opp_eq, world_vals


def solve(
    world_matrices: list[np.ndarray],
    world_opp_priors: list[np.ndarray],
    me_prior: np.ndarray,
    n_iters: int = 120,
    me_kl: float = 0.0,
    opp_kl: float = 0.0,
    prior_eps: float = 0.01,
    world_weights: np.ndarray | list[float] | None = None,
    *, use_rust: bool,
) -> tuple[np.ndarray, np.ndarray, float, list[np.ndarray], np.ndarray]:
    """Solve a weighted Bayesian W-world 2-player zero-sum game via piKL-OMWU.

    Returns ``(pi_nash, q_nash, root_val, world_opp_eq, world_vals)``.
    """
    k_me = len(me_prior)
    w_count = len(world_matrices)
    if k_me == 0 or w_count == 0:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            0.0,
            [],
            np.zeros(0, dtype=np.float64),
        )

    if use_rust and len(world_opp_priors) == w_count:
        try:
            import ninjask

            if hasattr(ninjask, "solve_payoff_matrices_batch"):
                spec = _pack_payoff_solve_spec(
                    world_matrices,
                    world_opp_priors,
                    me_prior,
                    n_iters=n_iters,
                    me_kl=me_kl,
                    opp_kl=opp_kl,
                    prior_eps=prior_eps,
                    world_weights=world_weights,
                )
                return _unpack_payoff_solve_result(ninjask.solve_payoff_matrices_batch([spec])[0])
        except Exception:
            pass

    if world_weights is not None:
        alphas = np.clip(np.asarray(world_weights, dtype=np.float64), 0.0, None)
        if len(alphas) != w_count or not math.isfinite(float(alphas.sum())) or float(alphas.sum()) <= 0.0:
            alphas = np.full(w_count, 1.0 / w_count, dtype=np.float64)
        else:
            alphas = alphas / float(alphas.sum())
    else:
        alphas = np.full(w_count, 1.0 / w_count, dtype=np.float64)

    p_me_clean = np.clip(np.asarray(me_prior, dtype=np.float64), 0.0, None)
    p_sum = float(p_me_clean.sum())
    if math.isfinite(p_sum) and p_sum > 0.0:
        p_me_clean /= p_sum
    else:
        p_me_clean = np.full(k_me, 1.0 / k_me, dtype=np.float64)

    mats = [np.nan_to_num(np.asarray(m, dtype=np.float64), nan=0.0) for m in world_matrices]
    opp_ps: list[np.ndarray] = []
    for w_i, op in enumerate(world_opp_priors):
        k_o = mats[w_i].shape[1]
        arr = np.clip(np.asarray(op, dtype=np.float64), 0.0, None)
        s = float(arr.sum())
        if not math.isfinite(s) or s <= 0.0 or len(arr) != k_o:
            arr = np.full(k_o, 1.0 / max(1, k_o), dtype=np.float64)
        else:
            arr /= s
        opp_ps.append(arr)

    if k_me == 1:
        q_one = np.zeros(1, dtype=np.float64)
        w_vals = np.zeros(w_count, dtype=np.float64)
        for w_i, (m_w, p_w) in enumerate(zip(mats, opp_ps)):
            val_w = float((m_w @ p_w)[0]) if m_w.shape[1] > 0 else 0.0
            w_vals[w_i] = val_w
            q_one[0] += alphas[w_i] * val_w
        return (
            np.ones(1, dtype=np.float32),
            q_one.astype(np.float32),
            float(q_one[0]),
            [p_w.astype(np.float32) for p_w in opp_ps],
            w_vals,
        )

    eps = float(np.clip(prior_eps, 0.0, 0.2))
    if eps > 0.0:
        p_me_reg = (1.0 - eps) * p_me_clean + (eps / k_me)
        log_p_me = np.log(np.clip(p_me_reg, 1e-12, 1.0))
    else:
        p_me_reg = np.clip(p_me_clean, 1e-6, 1.0)
        p_me_reg /= float(p_me_reg.sum())
        log_p_me = np.log(p_me_reg)

    max_k_o = max(1, max(int(m.shape[1]) for m in mats))
    mats_pad = np.zeros((w_count, k_me, max_k_o), dtype=np.float64)
    opp_ps_pad = np.zeros((w_count, max_k_o), dtype=np.float64)
    log_p_opps = np.zeros((w_count, max_k_o), dtype=np.float64)
    opp_valid = np.zeros((w_count, max_k_o), dtype=bool)
    multi_opp = np.zeros((w_count, 1), dtype=bool)

    for w_i, (m_w, arr) in enumerate(zip(mats, opp_ps)):
        k_o = int(m_w.shape[1])
        if k_o <= 0:
            continue
        mats_pad[w_i, :, :k_o] = m_w
        opp_ps_pad[w_i, :k_o] = arr
        opp_valid[w_i, :k_o] = True
        if k_o > 1:
            multi_opp[w_i, 0] = True
        if eps > 0.0:
            log_p_opps[w_i, :k_o] = np.log(
                np.clip((1.0 - eps) * arr + (eps / max(1, k_o)), 1e-12, 1.0)
            )
        else:
            arr_reg = np.clip(arr, 1e-6, 1.0)
            arr_reg /= float(arr_reg.sum())
            log_p_opps[w_i, :k_o] = np.log(arr_reg)

    lam_me = max(0.0, float(me_kl))
    lam_opp = max(0.0, float(opp_kl))

    # Vectorized Bayesian two-player zero-sum Optimistic Hedge / piKL-OMWU across W worlds.
    is_reg = (lam_me > 0.0) or (lam_opp > 0.0)
    iters = max(16, int(n_iters))
    eta = 0.45 if is_reg else 0.35
    burn_in = min(iters - 1, (3 * iters) // 4) if is_reg else min(iters - 1, iters // 2)

    denom_me = 1.0 + eta * lam_me
    denom_opp = 1.0 + eta * lam_opp
    lam_me_lp = lam_me * log_p_me
    lam_opp_lp = lam_opp * log_p_opps
    multi_valid = multi_opp & opp_valid

    log_x = log_p_me.copy() if lam_me > 0.0 else np.zeros(k_me, dtype=np.float64)
    if lam_opp > 0.0:
        log_ys = log_p_opps.copy()
    else:
        safe_ps = np.where(opp_valid, opp_ps_pad, 1.0)
        log_ys = np.where(opp_valid, np.log(np.clip(safe_ps, 1e-4, 1.0)) * 0.1, 0.0)

    w_mats_flat = (alphas[:, None, None] * mats_pad).transpose(1, 0, 2).reshape(k_me, w_count * max_k_o)
    mats_2d = mats_pad.transpose(1, 0, 2).reshape(k_me, w_count * max_k_o)

    u_me_prev = np.zeros(k_me, dtype=np.float64)
    u_opp_prev = np.zeros((w_count, max_k_o), dtype=np.float64)
    x_sum = np.zeros(k_me, dtype=np.float64)
    y_sum = np.zeros((w_count, max_k_o), dtype=np.float64)
    w_total = 0.0

    for t in range(iters):
        if lam_me > 0.0:
            lx = (log_x + eta * (u_me_prev + lam_me_lp)) / denom_me
        else:
            lx = log_x + eta * u_me_prev
        lx -= float(lx.max())
        x = np.exp(np.clip(lx, -40.0, 0.0))
        x /= float(x.sum())

        if lam_opp > 0.0:
            ly_s = (log_ys + eta * (u_opp_prev + lam_opp_lp)) / denom_opp
        else:
            ly_s = log_ys + eta * u_opp_prev
        ly_max = np.where(opp_valid, ly_s, -np.inf).max(axis=1, keepdims=True)
        y = np.where(opp_valid, np.exp(np.clip(ly_s - ly_max, -40.0, 0.0)), 0.0)
        y /= np.maximum(y.sum(axis=1, keepdims=True), 1e-12)

        u_me = w_mats_flat @ y.reshape(-1)

        if lam_me > 0.0:
            log_x = (log_x + eta * (u_me + lam_me_lp)) / denom_me
            log_x -= float(log_x.max())
        else:
            log_x += eta * u_me
        u_me_prev = u_me

        u_opp = -(x @ mats_2d).reshape(w_count, max_k_o)
        if lam_opp > 0.0:
            new_ly = (log_ys + eta * (u_opp + lam_opp_lp)) / denom_opp
            new_ly -= np.where(opp_valid, new_ly, -np.inf).max(axis=1, keepdims=True)
        else:
            new_ly = log_ys + eta * u_opp
        log_ys = np.where(multi_valid, new_ly, log_ys)
        u_opp_prev = np.where(multi_valid, u_opp, 0.0)

        if t >= burn_in:
            x_sum += x
            y_sum += y
            w_total += 1.0

    w_denom = max(1.0, w_total)
    pi_nash = x_sum / w_denom
    pi_nash /= float(pi_nash.sum())
    y_bar = y_sum / w_denom
    y_bar /= np.maximum(y_bar.sum(axis=1, keepdims=True), 1e-12)
    q_nash = w_mats_flat @ y_bar.reshape(-1)
    world_vals = ((pi_nash @ mats_2d).reshape(w_count, max_k_o) * y_bar).sum(axis=1)
    world_opp_eq = [y_bar[w_i, : int(mats[w_i].shape[1])].astype(np.float32) for w_i in range(w_count)]

    return pi_nash.astype(np.float32), q_nash.astype(np.float32), float(pi_nash @ q_nash), world_opp_eq, world_vals


def _finalize_1ply_payoff_mats(
    sum_mats: list[np.ndarray],
    cnt_mats: list[np.ndarray],
    prior_value: float,
) -> tuple[list[np.ndarray], bool]:
    """Normalize per-world payoff matrices and fill rare refused cells cleanly."""
    payoff_mats: list[np.ndarray] = []
    any_valid = False
    for s_mat, c_mat in zip(sum_mats, cnt_mats):
        m_w = np.full_like(s_mat, prior_value, dtype=np.float64)
        mask = c_mat > 0
        if mask.any():
            any_valid = True
            m_w[mask] = s_mat[mask] / c_mat[mask]
            for ci in range(m_w.shape[0]):
                row_m = mask[ci]
                if row_m.any() and not row_m.all():
                    m_w[ci, ~row_m] = float(m_w[ci, row_m].mean())
        payoff_mats.append(m_w)
    return payoff_mats, any_valid
