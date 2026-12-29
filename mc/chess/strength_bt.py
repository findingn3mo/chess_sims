"""Strength-dependent hierarchical W/D/L Bradley-Terry model (arXiv:2505.24783).

Extends David (1988) paired comparison:
    logit(White win) = theta_i + (alpha_0 + alpha_1 * mean_theta) / 4
    logit(Black win) = theta_j - (alpha_0 + alpha_1 * mean_theta) / 4
    logit(Draw)      = mean_theta + beta_0 + beta_1 * mean_theta

where:
    theta_i = gamma * z_elo_i + u_i   (hierarchical shrinkage u_i ~ N(0, tau^2))
    mean_theta = (theta_i + theta_j) / 2

Includes optional time-control shifts on draw propensity (beta_0) and White
first-move advantage (alpha_0) to handle Bullet / Blitz / Rapid cleanly.

Run standalone:
    python -m mc.chess.strength_bt --cache-dir path/to/.local/chess
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from .fit import CACHE_DIR, GameRecord, load_records, split_chronological

RES_IDX = {"win": 0, "draw": 1, "loss": 2}  # White perspective


def _softmax3(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(z)
    return ex / ex.sum(axis=1, keepdims=True)


def _brier3(probs: np.ndarray, y: np.ndarray) -> float:
    oh = np.zeros_like(probs)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def _paired_z(loss_a: np.ndarray, loss_b: np.ndarray) -> dict[str, float]:
    diff = loss_a - loss_b
    n = len(diff)
    if n < 5:
        return {"mean_diff": 0.0, "z": 0.0, "p_value": 1.0}
    md = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / math.sqrt(n))
    if se <= 1e-12:
        return {"mean_diff": round(md, 4), "z": 0.0, "p_value": 1.0}
    z = md / se
    return {"mean_diff": round(md, 4), "z": round(z, 3), "p_value": round(float(2.0 * (1.0 - norm.cdf(abs(z)))), 4)}


def _prepare_arrays(
    recs: list[GameRecord],
    p_idx: dict[str, int],
    elo_mu: float,
    elo_sd: float,
) -> dict[str, np.ndarray]:
    n = len(recs)
    i_idx = np.full(n, -1, dtype=np.int64)
    j_idx = np.full(n, -1, dtype=np.int64)
    z_w = np.zeros(n, dtype=np.float64)
    z_b = np.zeros(n, dtype=np.float64)
    is_bullet = np.zeros(n, dtype=np.float64)
    is_rapid = np.zeros(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.int64)
    for k, r in enumerate(recs):
        i_idx[k] = p_idx.get(r.player, -1)
        j_idx[k] = p_idx.get(r.opponent, -1)
        z_w[k] = (float(r.my_elo) - elo_mu) / elo_sd
        z_b[k] = (float(r.opp_elo) - elo_mu) / elo_sd
        is_bullet[k] = 1.0 if r.time_class == "bullet" else 0.0
        is_rapid[k] = 1.0 if r.time_class == "rapid" else 0.0
        y[k] = RES_IDX[r.result]
    return {"i": i_idx, "j": j_idx, "z_w": z_w, "z_b": z_b, "is_bullet": is_bullet, "is_rapid": is_rapid, "y": y}


def _logits_strength_bt(
    params: np.ndarray,
    arr: dict[str, np.ndarray],
    n_p: int,
    use_strength_slope: bool,
    use_player_u: bool,
    use_tc: bool,
) -> np.ndarray:
    gamma = params[0]
    alpha0 = params[1]
    beta0 = params[2]
    off = 3
    alpha1 = params[off] if use_strength_slope else 0.0
    beta1 = params[off + 1] if use_strength_slope else 0.0
    if use_strength_slope:
        off += 2
    tc_ab = params[off:off + 4] if use_tc else np.zeros(4)  # (a_bul, a_rap, b_bul, b_rap)
    if use_tc:
        off += 4
    u = params[off:off + n_p] if use_player_u else np.zeros(n_p)

    u_i = np.where(arr["i"] >= 0, u[np.maximum(arr["i"], 0)], 0.0)
    u_j = np.where(arr["j"] >= 0, u[np.maximum(arr["j"], 0)], 0.0)
    th_i = gamma * arr["z_w"] + u_i
    th_j = gamma * arr["z_b"] + u_j
    th_bar = 0.5 * (th_i + th_j)

    a_eff = alpha0 + alpha1 * th_bar + tc_ab[0] * arr["is_bullet"] + tc_ab[1] * arr["is_rapid"]
    b_eff = beta0 + beta1 * th_bar + tc_ab[2] * arr["is_bullet"] + tc_ab[3] * arr["is_rapid"]

    lg = np.empty((len(th_i), 3), dtype=np.float64)
    lg[:, 0] = th_i + 0.25 * a_eff
    lg[:, 1] = th_bar + b_eff
    lg[:, 2] = th_j - 0.25 * a_eff
    return lg


def fit_strength_bt_model(
    tr_recs: list[GameRecord],
    te_recs: list[GameRecord],
    players: list[str],
    use_strength_slope: bool = True,
    use_player_u: bool = True,
    use_tc: bool = True,
    l2_u: float = 12.0,
    l2_slope: float = 2.0,
) -> dict[str, Any]:
    """Fit strength-dependent David-BT model strictly on tr_recs and evaluate on te_recs."""
    p_idx = {p: i for i, p in enumerate(players)}
    n_p = len(players)
    all_elos = np.array([r.my_elo for r in tr_recs] + [r.opp_elo for r in tr_recs], dtype=np.float64)
    elo_mu = float(np.mean(all_elos))
    elo_sd = max(10.0, float(np.std(all_elos)))

    tr = _prepare_arrays(tr_recs, p_idx, elo_mu, elo_sd)
    te = _prepare_arrays(te_recs, p_idx, elo_mu, elo_sd)

    n_params = 3 + (2 if use_strength_slope else 0) + (4 if use_tc else 0) + (n_p if use_player_u else 0)
    x0 = np.zeros(n_params, dtype=np.float64)
    x0[0] = 1.0   # Elo slope ~1 std
    x0[1] = 0.35  # White advantage prior (arXiv:2505.24783)
    x0[2] = -0.5  # Draw propensity prior

    n_tr = len(tr["y"])

    def obj(p: np.ndarray) -> float:
        lg = _logits_strength_bt(p, tr, n_p, use_strength_slope, use_player_u, use_tc)
        pr = _softmax3(lg)
        nll = -np.sum(np.log(np.clip(pr[np.arange(n_tr), tr["y"]], 1e-12, 1.0)))
        reg = 0.0
        off = 3
        if use_strength_slope:
            reg += 0.5 * l2_slope * float(np.sum(p[off:off + 2] ** 2))
            off += 2
        if use_tc:
            reg += 0.5 * l2_slope * float(np.sum(p[off:off + 4] ** 2))
            off += 4
        if use_player_u:
            reg += 0.5 * l2_u * float(np.sum(p[off:off + n_p] ** 2))
        return float((nll + reg) / n_tr)

    res = minimize(obj, x0, method="L-BFGS-B")
    p_hat = res.x
    pr_te = _softmax3(_logits_strength_bt(p_hat, te, n_p, use_strength_slope, use_player_u, use_tc))
    row_ll = -np.log(np.clip(pr_te[np.arange(len(te["y"])), te["y"]], 1e-12, 1.0))
    ll = float(np.mean(row_ll))
    acc = float(np.mean(np.argmax(pr_te, axis=1) == te["y"]))
    brier = _brier3(pr_te, te["y"])

    off = 3
    alpha1 = float(p_hat[off]) if use_strength_slope else 0.0
    beta1 = float(p_hat[off + 1]) if use_strength_slope else 0.0
    if use_strength_slope:
        off += 2
    tc_ab = p_hat[off:off + 4] if use_tc else np.zeros(4)
    if use_tc:
        off += 4
    u_hat = p_hat[off:off + n_p] if use_player_u else np.zeros(n_p)

    # Implied evenly-matched W/D/L probabilities across strength tiers (blitz baseline).
    tiers = {}
    for label, th in (("low_-2", -2.0), ("avg_0", 0.0), ("elite_+2", 2.0)):
        a = float(p_hat[1]) + alpha1 * th
        b = float(p_hat[2]) + beta1 * th
        p_tier = _softmax3(np.array([[0.25 * a, b, -0.25 * a]]))[0]
        tiers[label] = {"win": round(float(p_tier[0]), 4), "draw": round(float(p_tier[1]), 4), "loss": round(float(p_tier[2]), 4)}

    return {
        "elo_mu": round(elo_mu, 1),
        "elo_sd": round(elo_sd, 1),
        "ll": round(ll, 4),
        "acc": round(acc, 4),
        "brier": round(brier, 4),
        "row_ll": row_ll,
        "params": {
            "gamma": round(float(p_hat[0]), 4),
            "alpha0": round(float(p_hat[1]), 4),
            "alpha1": round(alpha1, 4),
            "beta0": round(float(p_hat[2]), 4),
            "beta1": round(beta1, 4),
            "tc_alpha_bullet": round(float(tc_ab[0]), 4),
            "tc_alpha_rapid": round(float(tc_ab[1]), 4),
            "tc_beta_bullet": round(float(tc_ab[2]), 4),
            "tc_beta_rapid": round(float(tc_ab[3]), 4),
        },
        "implied_even_wdl": tiers,
        "player_u": {players[k]: round(float(u_hat[k]), 4) for k in range(n_p)} if use_player_u else {},
    }


def predict_strength_bt(model: dict[str, Any], white_elo: float, black_elo: float, white_u: str = "", black_u: str = "", tc: str = "blitz") -> dict[str, float]:
    pm = model["params"]
    z_i = (white_elo - model["elo_mu"]) / model["elo_sd"]
    z_j = (black_elo - model["elo_mu"]) / model["elo_sd"]
    u_i = model.get("player_u", {}).get(white_u, 0.0)
    u_j = model.get("player_u", {}).get(black_u, 0.0)
    th_i = pm["gamma"] * z_i + u_i
    th_j = pm["gamma"] * z_j + u_j
    th_bar = 0.5 * (th_i + th_j)
    a = pm["alpha0"] + pm["alpha1"] * th_bar + (pm["tc_alpha_bullet"] if tc == "bullet" else pm["tc_alpha_rapid"] if tc == "rapid" else 0.0)
    b = pm["beta0"] + pm["beta1"] * th_bar + (pm["tc_beta_bullet"] if tc == "bullet" else pm["tc_beta_rapid"] if tc == "rapid" else 0.0)
    pr = _softmax3(np.array([[th_i + 0.25 * a, th_bar + b, th_j - 0.25 * a]]))[0]
    return {"win": float(pr[0]), "draw": float(pr[1]), "loss": float(pr[2])}


def benchmark_strength_bt(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    roster_file = cache_dir / "top20_roster.json"
    if roster_file.exists():
        roster = json.loads(roster_file.read_text(encoding="utf8"))
        users = [r["username"] for r in roster if (cache_dir / f"{r['username']}.json").exists()]
    else:
        users = sorted(p.stem for p in cache_dir.glob("*.json") if p.stem not in {"fitted_summary", "match_sim_data", "top20_summary"})

    w_tr, w_te = [], []
    players = []
    for u in users:
        recs = load_records(u, cache_dir=cache_dir)
        if len(recs) < 40:
            continue
        players.append(u)
        ws = [r for r in recs if r.side == "white"]
        a, b = split_chronological(ws)
        w_tr.extend(a)
        w_te.extend(b)

    # Compare 4 nested models (strictly deduplicated White-side games, pre-game Elo!).
    m_flat = fit_strength_bt_model(w_tr, w_te, players, use_strength_slope=False, use_player_u=False, use_tc=False)
    m_slope = fit_strength_bt_model(w_tr, w_te, players, use_strength_slope=True, use_player_u=False, use_tc=False)
    m_tc = fit_strength_bt_model(w_tr, w_te, players, use_strength_slope=True, use_player_u=False, use_tc=True)
    m_hier = fit_strength_bt_model(w_tr, w_te, players, use_strength_slope=True, use_player_u=True, use_tc=True, l2_u=15.0)

    # Sparse-cohort slice check (bullet / blitz / rapid).
    by_tc = {}
    for tc in ("bullet", "blitz", "rapid"):
        mask = np.array([r.time_class == tc for r in w_te], dtype=bool)
        if int(np.sum(mask)) > 0:
            by_tc[tc] = {
                "n_test": int(np.sum(mask)),
                "flat_ll": round(float(np.mean(m_flat["row_ll"][mask])), 4),
                "strength_tc_ll": round(float(np.mean(m_tc["row_ll"][mask])), 4),
                "hier_tc_ll": round(float(np.mean(m_hier["row_ll"][mask])), 4),
            }

    out = {
        "n_players": len(players),
        "n_train": len(w_tr),
        "n_test": len(w_te),
        "models": {
            name: {k: v for k, v in m.items() if k != "row_ll"}
            for name, m in (
                ("flat_bt", m_flat),
                ("strength_bt", m_slope),
                ("strength_bt_tc", m_tc),
                ("strength_bt_hier_tc", m_hier),
            )
        },
        "paired_z_vs_flat": {
            "strength_bt": _paired_z(m_slope["row_ll"], m_flat["row_ll"]),
            "strength_bt_tc": _paired_z(m_tc["row_ll"], m_flat["row_ll"]),
            "strength_bt_hier_tc": _paired_z(m_hier["row_ll"], m_flat["row_ll"]),
        },
        "by_time_class": by_tc,
    }
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    p = argparse.ArgumentParser(description="Strength-dependent hierarchical W/D/L Bradley-Terry benchmark.")
    p.add_argument("--cache-dir", default=str(CACHE_DIR))
    p.add_argument("--out", default=".local/chess/strength_bt_summary.json")
    args = p.parse_args()

    res = benchmark_strength_bt(Path(args.cache_dir))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf8")

    print(f"=== Strength-Dependent W/D/L Bradley-Terry ({res['n_players']} GMs | n_train={res['n_train']}, n_test={res['n_test']}) ===")
    for name, m in res["models"].items():
        pm = m["params"]
        print(
            f"  {name:22s} LL={m['ll']:.4f}  brier={m['brier']:.4f}  acc={m['acc']*100:5.1f}% | "
            f"a0={pm['alpha0']:+.3f} a1={pm['alpha1']:+.3f} b0={pm['beta0']:+.3f} b1={pm['beta1']:+.3f}"
        )
    print("\nPaired z-test vs flat_bt (neg mean_diff = better):")
    for k, z in res["paired_z_vs_flat"].items():
        print(f"  {k:22s} diff={z['mean_diff']:+.4f}  z={z['z']:+.3f}  p={z['p_value']:.4f}")
    print("\nImplied evenly-matched W/D/L across strength tiers (strength_bt_hier_tc):")
    for tk, tv in res["models"]["strength_bt_hier_tc"]["implied_even_wdl"].items():
        print(f"  {tk:10s} W={tv['win']*100:5.1f}%  D={tv['draw']*100:5.1f}%  L={tv['loss']*100:5.1f}%")
    print("\nBy time control:", res["by_time_class"])
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
