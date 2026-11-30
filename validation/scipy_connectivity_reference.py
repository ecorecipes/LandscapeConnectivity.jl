#!/usr/bin/env python3
"""Independent Python (NumPy / SciPy) numerical validation reference for LandscapeConnectivity.jl.

Independently computes from published mathematical equations:
  1. Effective resistance via Laplacian pseudoinverse L^+, commute-time distance,
     Kirchhoff node voltages & current density, and Kron/Schur complement gluing (McRae 2008;
     Baez & Fong 2018).
  2. Saura & Pascual-Hortal (2007) & Saura & Rubio (2010) IIC, PC, dPC_intra, dPC_flux,
     and dPC_connector via scipy.sparse.csgraph.shortest_path.
  3. Cote et al. (2009) dendritic river DCI_d, DCI_p, single-barrier marginal gains, and
     exact budget-constrained optimal barrier removal subset.
  4. Hanski & Ovaskainen (2000) metapopulation capacity lambda_M, eigenvector v, patch
     values V_i = lambda_M * v_i^2, exact patch removal drops, and IFM equilibrium p*.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import scipy
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph


def build_conductance_matrix(
    res: np.ndarray, directions: int = 8, combine: str = "harmonic", dx: float = 1.0, dy: float = 1.0
) -> np.ndarray:
    """Column-major cell ordering (idx = c * ny + r) matching Julia LinearIndices."""
    ny, nx = res.shape
    n = ny * nx
    W = np.zeros((n, n), dtype=float)
    dd = math.hypot(dx, dy)
    offsets = [(1, 0, dy), (0, 1, dx)]
    if directions == 8:
        offsets += [(1, 1, dd), (-1, 1, dd)]
    for c in range(nx):
        for r in range(ny):
            ru = res[r, c]
            if not math.isfinite(ru):
                continue
            u = c * ny + r
            for dr, dc, dist in offsets:
                r2, c2 = r + dr, c + dc
                if 0 <= r2 < ny and 0 <= c2 < nx:
                    rv = res[r2, c2]
                    if not math.isfinite(rv):
                        continue
                    v = c2 * ny + r2
                    if combine == "harmonic":
                        w = 2.0 / (dist * (ru + rv))
                    else:
                        w = 0.5 * (1.0 / ru + 1.0 / rv) / dist
                    W[u, v] = w
                    W[v, u] = w
    return W


def effective_resistance_pinv(W: np.ndarray, nodes: list[int]) -> np.ndarray:
    """Compute pairwise effective resistance using component-wise Laplacian Moore-Penrose L^+."""
    n = W.shape[0]
    n_comp, labels = csgraph.connected_components(sp.csr_matrix(W > 0), directed=False)
    k = len(nodes)
    R = np.full((k, k), np.inf, dtype=float)
    np.fill_diagonal(R, 0.0)
    L = np.diag(W.sum(axis=1)) - W
    for cid in range(n_comp):
        c_nodes = np.where(labels == cid)[0]
        focal_in_c = [i for i, u in enumerate(nodes) if labels[u] == cid]
        if len(focal_in_c) <= 1:
            continue
        Lc = L[np.ix_(c_nodes, c_nodes)]
        Lpinv = la.pinv(Lc)
        loc = {int(u): idx for idx, u in enumerate(c_nodes)}
        for a in focal_in_c:
            la_i = loc[nodes[a]]
            for b in focal_in_c:
                lb_i = loc[nodes[b]]
                R[a, b] = 0.0 if a == b else max(0.0, Lpinv[la_i, la_i] + Lpinv[lb_i, lb_i] - 2.0 * Lpinv[la_i, lb_i])
    return R


def circuit_current_reference(W: np.ndarray, src: int, tgt: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve L v = e_src - e_tgt with v[tgt] = 0 and compute Kirchhoff node currents."""
    n = W.shape[0]
    L = np.diag(W.sum(axis=1)) - W
    keep = [i for i in range(n) if i != tgt]
    Lg = L[np.ix_(keep, keep)]
    rhs = np.zeros(len(keep), dtype=float)
    rhs[keep.index(src)] = 1.0
    vg = la.solve(Lg, rhs)
    v = np.zeros(n, dtype=float)
    for idx, u in enumerate(keep):
        v[u] = vg[idx]
    r_eff = float(v[src])
    curr = np.zeros(n, dtype=float)
    for u in range(n):
        i_ext = float(np.sum(W[u, :] * (v[u] - v)))
        s_abs = float(np.sum(W[u, :] * np.abs(v[u] - v)))
        if u == src or u == tgt:
            curr[u] = 0.5 * (abs(i_ext) + s_abs)
        else:
            curr[u] = 0.5 * s_abs
    return curr, v, r_eff


def kron_reduce(W: np.ndarray, keep_idx: list[int]) -> np.ndarray:
    """Exact Schur complement L_red = L_BB - L_BI L_II^{-1} L_IB."""
    n = W.shape[0]
    L = np.diag(W.sum(axis=1)) - W
    B = list(keep_idx)
    I = [u for u in range(n) if u not in set(B)]
    L_BB = L[np.ix_(B, B)]
    if len(I) == 0:
        L_red = L_BB.copy()
    else:
        L_BI = L[np.ix_(B, I)]
        L_II = L[np.ix_(I, I)]
        L_red = L_BB - L_BI @ la.solve(L_II, L_BI.T)
    W_red = -L_red
    np.fill_diagonal(W_red, 0.0)
    W_red[np.abs(W_red) < 1e-13] = 0.0
    return 0.5 * (W_red + W_red.T)


def run_circuit_and_kron() -> dict:
    # 5x5 pinch-point landscape: high-resistance middle column with a narrow gap at row 2 (0-based)
    res = np.array(
        [
            [1.0, 2.0, 40.0, 2.0, 1.0],
            [1.0, 1.5, 40.0, 1.5, 1.0],
            [1.0, 1.0,  1.0, 1.0, 1.0],
            [1.0, 1.5, 40.0, 1.5, 1.0],
            [1.0, 2.0, 40.0, 2.0, 1.0],
        ],
        dtype=float,
    )
    W = build_conductance_matrix(res, directions=8, combine="harmonic")
    # 0-based column-major indices matching Julia 1-based (r, c):
    # (1, 1) -> 0; (3, 1) -> 2; (3, 3) -> 12; (3, 5) -> 22; (5, 5) -> 24
    nodes0 = [0, 2, 12, 22, 24]
    R_eff = effective_resistance_pinv(W, nodes0)
    vol_g = float(W.sum())
    C_comm = vol_g * R_eff
    curr, volt, r_st = circuit_current_reference(W, 2, 22)

    # Kron reduction & gluing of two 3x3 resistor tiles along their shared 3-node border!
    tile_a = np.array([[1.0, 3.0, 2.0], [2.0, 5.0, 1.5], [1.5, 2.0, 1.0]])
    tile_b = np.array([[1.5, 2.5, 1.0], [3.0, 1.0, 2.0], [2.0, 4.0, 1.5]])
    Wa = build_conductance_matrix(tile_a, directions=4, combine="harmonic")
    Wb = build_conductance_matrix(tile_b, directions=4, combine="harmonic")
    # West col of A: [0, 1, 2], East col of A: [6, 7, 8]
    # West col of B: [0, 1, 2], East col of B: [6, 7, 8]
    # Glue A east [6, 7, 8] with B west [0, 1, 2] -> 15 vertices total:
    # A maps 0..8 -> 0..8; B maps 0,1,2 -> 6,7,8 and 3..8 -> 9..14
    W_glued = np.zeros((15, 15), dtype=float)
    W_glued[:9, :9] += Wa
    b_map = [6, 7, 8, 9, 10, 11, 12, 13, 14]
    for i in range(9):
        for j in range(9):
            W_glued[b_map[i], b_map[j]] += Wb[i, j]
    np.fill_diagonal(W_glued, 0.0)
    # External terminals of glued network: West of A [0,1,2] + East of B [12,13,14]
    ext_nodes = [0, 1, 2, 12, 13, 14]
    R_glued_full = effective_resistance_pinv(W_glued, ext_nodes)
    # Compare with Kron-reduce first, then glue!
    Wa_k = kron_reduce(Wa, [0, 1, 2, 6, 7, 8])
    Wb_k = kron_reduce(Wb, [0, 1, 2, 6, 7, 8])
    W_kg = np.zeros((9, 9), dtype=float)
    W_kg[:6, :6] += Wa_k
    bk_map = [3, 4, 5, 6, 7, 8]
    for i in range(6):
        for j in range(6):
            W_kg[bk_map[i], bk_map[j]] += Wb_k[i, j]
    np.fill_diagonal(W_kg, 0.0)
    R_kron_glued = effective_resistance_pinv(W_kg, [0, 1, 2, 6, 7, 8])
    assert np.allclose(R_glued_full, R_kron_glued, atol=1e-12)

    return {
        "pinch_resistance": res.tolist(),
        "focal_nodes_1based": [u + 1 for u in nodes0],
        "effective_resistance": R_eff.tolist(),
        "vol_g": vol_g,
        "commute_distance": C_comm.tolist(),
        "current_map_colmajor": curr.tolist(),
        "voltage_map_colmajor": volt.tolist(),
        "r_eff_src_tgt": r_st,
        "tile_a": tile_a.tolist(),
        "tile_b": tile_b.tolist(),
        "glued_external_resistance": R_glued_full.tolist(),
        "kron_glued_resistance": R_kron_glued.tolist(),
    }


def run_saura_dpc() -> dict:
    areas = np.array([25.0, 18.0, 22.0, 2.0, 24.0, 16.0, 20.0, 10.0], dtype=float)
    al = 250.0
    n = len(areas)
    P = np.eye(n, dtype=float)
    edges = [
        (0, 1, 0.78),
        (0, 2, 0.70),
        (1, 2, 0.85),
        (2, 3, 0.82),  # patch 3 (1-based 4) is tiny stepping stone!
        (3, 4, 0.80),
        (4, 5, 0.76),
        (4, 6, 0.72),
        (5, 6, 0.84),
        (6, 7, 0.65),
        (2, 4, 0.06),  # weak direct bypass
    ]
    for i, j, p in edges:
        P[i, j] = p
        P[j, i] = p

    def p_star_mat(P_sub: np.ndarray) -> np.ndarray:
        m = P_sub.shape[0]
        W_log = np.full((m, m), np.inf)
        np.fill_diagonal(W_log, 0.0)
        for i in range(m):
            for j in range(m):
                if i != j and P_sub[i, j] > 0:
                    W_log[i, j] = -math.log(P_sub[i, j])
        D = csgraph.shortest_path(
            csgraph.csgraph_from_dense(W_log, null_value=np.inf), directed=False
        )
        Ps = np.where(np.isfinite(D), np.exp(-D), 0.0)
        np.fill_diagonal(Ps, 1.0)
        return Ps

    Ps = p_star_mat(P)
    pc_num = float(areas @ Ps @ areas)
    pc = pc_num / (al ** 2)

    # IIC with threshold = 0.5
    adj = ((P >= 0.5) & (np.eye(n) == 0)).astype(float)
    nl = csgraph.shortest_path(adj, directed=False, unweighted=True)
    iic_num = 0.0
    for i in range(n):
        for j in range(n):
            if math.isfinite(nl[i, j]):
                iic_num += (areas[i] * areas[j]) / (1.0 + nl[i, j])
    iic = iic_num / (al ** 2)

    dpc, dpc_intra, dpc_flux, dpc_conn = [], [], [], []
    for k in range(n):
        intra = 100.0 * (areas[k] ** 2) / pc_num
        flux = 100.0 * (2.0 * areas[k] * np.sum(areas * Ps[k, :]) - 2.0 * areas[k] ** 2) / pc_num
        rem = [i for i in range(n) if i != k]
        Ps_rem = p_star_mat(P[np.ix_(rem, rem)])
        a_rem = areas[rem]
        pc_num_rem = float(a_rem @ Ps_rem @ a_rem)
        tot = 100.0 * (pc_num - pc_num_rem) / pc_num
        conn = tot - intra - flux
        dpc.append(tot)
        dpc_intra.append(intra)
        dpc_flux.append(flux)
        dpc_conn.append(conn)

    return {
        "areas": areas.tolist(),
        "total_landscape_area": al,
        "dispersal_probs": P.tolist(),
        "binary_threshold": 0.5,
        "iic": iic,
        "pc": pc,
        "pc_num": pc_num,
        "p_star": Ps.tolist(),
        "dpc": dpc,
        "dpc_intra": dpc_intra,
        "dpc_flux": dpc_flux,
        "dpc_connector": dpc_conn,
    }


def run_cote_rivers() -> dict:
    # 10-reach dendritic watershed draining into reach 1 (index 0)
    lengths = np.array([6.0, 10.0, 14.0, 8.0, 12.0, 18.0, 9.0, 7.0, 11.0, 15.0], dtype=float)
    # Directed (upstream, downstream) 1-based edges:
    edges_1 = [
        (2, 1),   # e1: lower mainstem dam (near mouth, low passability!)
        (3, 2),   # e2: mid mainstem dam
        (4, 2),   # e3: east tributary
        (5, 3),   # e4: upper west fork dam
        (6, 3),   # e5: headwater A (large!)
        (7, 4),   # e6: east fork dam
        (8, 4),   # e7: east headwater
        (9, 5),   # e8: upper dam
        (10, 5),  # e9: big headwater B
    ]
    p_up = np.array([0.15, 0.30, 1.0, 0.20, 1.0, 0.10, 1.0, 0.40, 1.0], dtype=float)
    p_dn = np.array([0.85, 0.90, 1.0, 0.80, 1.0, 0.90, 1.0, 0.85, 1.0], dtype=float)
    costs = np.array([5.0, 4.0, 0.0, 3.0, 0.0, 2.5, 0.0, 2.0, 0.0], dtype=float)

    def calc_dci(pu: np.ndarray, pd: np.ndarray) -> tuple[float, float]:
        n = len(lengths)
        L = float(lengths.sum())
        frac = lengths / L
        W_log = np.full((n, n), np.inf)
        np.fill_diagonal(W_log, 0.0)
        for (u1, d1), u_p, d_p in zip(edges_1, pu, pd):
            p_rt = u_p * d_p
            if p_rt > 0:
                w = -math.log(p_rt)
                W_log[u1 - 1, d1 - 1] = w
                W_log[d1 - 1, u1 - 1] = w
        D = csgraph.shortest_path(
            csgraph.csgraph_from_dense(W_log, null_value=np.inf), directed=False
        )
        C = np.where(np.isfinite(D), np.exp(-D), 0.0)
        np.fill_diagonal(C, 1.0)
        dci_d = 100.0 * float(np.sum(frac * C[0, :]))
        dci_p = 100.0 * float(frac @ C @ frac)
        return dci_d, dci_p

    base_d, base_p = calc_dci(p_up, p_dn)
    marg_d, marg_p = [], []
    for k in range(len(edges_1)):
        pu2, pd2 = p_up.copy(), p_dn.copy()
        pu2[k], pd2[k] = 1.0, 1.0
        dd, dp = calc_dci(pu2, pd2)
        marg_d.append(dd - base_d)
        marg_p.append(dp - base_p)

    # Exact optimal subset for budget = 9.0 (diadromous)
    budget = 9.0
    active = [k for k in range(len(edges_1)) if p_up[k] < 1.0 or p_dn[k] < 1.0]
    best_d, best_sub, best_cost = base_d, [], 0.0
    for mask in range(1, 1 << len(active)):
        sub = [active[b] for b in range(len(active)) if (mask >> b) & 1]
        c_sub = float(sum(costs[k] for k in sub))
        if c_sub <= budget + 1e-12:
            pu2, pd2 = p_up.copy(), p_dn.copy()
            for k in sub:
                pu2[k], pd2[k] = 1.0, 1.0
            dd, _ = calc_dci(pu2, pd2)
            if dd > best_d + 1e-12 or (abs(dd - best_d) <= 1e-12 and c_sub < best_cost):
                best_d, best_sub, best_cost = dd, sub, c_sub

    return {
        "lengths": lengths.tolist(),
        "edges_1based": [list(e) for e in edges_1],
        "outlet_1based": 1,
        "passability_up": p_up.tolist(),
        "passability_down": p_dn.tolist(),
        "barrier_costs": costs.tolist(),
        "dci_diadromous": base_d,
        "dci_potamodromous": base_p,
        "marginal_dci_diadromous": marg_d,
        "marginal_dci_potamodromous": marg_p,
        "budget": budget,
        "optimal_barriers_1based": [k + 1 for k in best_sub],
        "optimal_dci_diadromous": best_d,
        "optimal_cost": best_cost,
    }


def run_hanski_metapop() -> dict:
    areas = np.array([4.5, 2.2, 6.0, 1.8, 3.5, 5.1, 2.7, 4.0], dtype=float)
    coords = np.array(
        [
            [0.0, 0.0],
            [1.2, 0.8],
            [2.1, 0.3],
            [0.6, 2.1],
            [1.8, 1.9],
            [3.2, 1.4],
            [2.6, 2.8],
            [4.0, 2.2],
        ],
        dtype=float,
    )
    alpha = 0.65
    n = len(areas)
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            D[i, j] = math.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1])

    M = np.exp(-alpha * D) * np.outer(areas, areas)
    np.fill_diagonal(M, 0.0)
    vals, vecs = la.eigh(M)
    idx = int(np.argmax(vals))
    lam_m = float(vals[idx])
    v = vecs[:, idx]
    if v.sum() < 0:
        v = -v
    v = v / la.norm(v)
    patch_vals = (lam_m * v ** 2).tolist()

    # Exact patch removal drops
    removal_drops = []
    for k in range(n):
        keep = [i for i in range(n) if i != k]
        vk = la.eigvalsh(M[np.ix_(keep, keep)])
        removal_drops.append(float(lam_m - np.max(vk)))

    # Equilibrium occupancies at delta_low < lam_m, delta_mid < lam_m, delta_high > lam_m
    def solve_ifm(delta: float) -> list[float]:
        if lam_m <= delta:
            return [0.0] * n
        p = np.ones(n, dtype=float)
        for _ in range(50000):
            mp = M @ p
            p_new = mp / (delta + mp)
            if np.max(np.abs(p_new - p)) < 1e-13:
                p = p_new
                break
            p = p_new
        return p.tolist()

    delta_low = 0.25 * lam_m
    delta_mid = 0.70 * lam_m
    delta_high = 1.25 * lam_m

    return {
        "areas": areas.tolist(),
        "distances": D.tolist(),
        "alpha": alpha,
        "lambda_m": lam_m,
        "eigenvector": v.tolist(),
        "patch_contributions": patch_vals,
        "removal_drops": removal_drops,
        "delta_low": delta_low,
        "p_star_low": solve_ifm(delta_low),
        "delta_mid": delta_mid,
        "p_star_mid": solve_ifm(delta_mid),
        "delta_high": delta_high,
        "p_star_high": solve_ifm(delta_high),
    }


def main() -> None:
    fixture = {
        "metadata": {
            "generator": "validation/scipy_connectivity_reference.py",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "circuit_and_kron": run_circuit_and_kron(),
        "saura_dpc": run_saura_dpc(),
        "cote_rivers": run_cote_rivers(),
        "hanski_metapopulation": run_hanski_metapop(),
    }
    out_dir = os.path.join("test", "fixtures", "validation")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "scipy_connectivity_reference.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(fixture, fh, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
