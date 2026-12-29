"""Audit cached Chess.com games with Stockfish and fit empirical player traits.

Examples:
    python -m mc.chess.analyze_sf audit --h2h magnuscarlsen hikaru --cache-dir path/to/.local/chess --depth 12
    python -m mc.chess.analyze_sf fit --in .local/chess/sf_moves.jsonl --out .local/chess/sf_fitted.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kendalltau, norm

from .adapters import parse_pgn_games
from .model import T_CALM, T_GRIND, T_NOV, T_RISK, T_SHARP, T_TILT, TIME_CONTROLS, TRAIT_NAMES
from .stockfish import DEFAULT_CACHE_PATH, StockfishAdapter

DEFAULT_MOVES_PATH = Path(".local/chess/sf_moves.jsonl")
DEFAULT_FIT_PATH = Path(".local/chess/sf_fitted.json")


def _result_for_side(raw: str) -> str:
    if raw == "win":
        return "win"
    if raw in {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}:
        return "draw"
    return "loss"


def _parse_increment_sec(tc_str: str) -> float:
    if not tc_str:
        return 0.0
    if "+" in tc_str:
        try:
            return max(0.0, float(tc_str.split("+", 1)[1]))
        except ValueError:
            return 0.0
    return 0.0


def _load_games_for_audit(
    cache_dir: Path,
    players: list[str],
    h2h_pair: tuple[str, str] | None = None,
    all_h2h: bool = False,
    max_games: int = 30,
) -> list[dict[str, Any]]:
    seen_urls: set[str] = set()
    games: list[dict[str, Any]] = []
    if all_h2h:
        scan_users = sorted(
            p.stem.lower()
            for p in cache_dir.glob("*.json")
            if p.stem not in {"fitted_summary", "match_sim_data", "top20_roster", "top20_summary", "top20_summary_clean", "top20_summary_pr1", "sf_fitted"}
        )
        roster_set = set(scan_users)
    else:
        scan_users = list(h2h_pair) if h2h_pair else [p.lower() for p in players]
        roster_set = set(scan_users)

    # First pass per user: chronological streak, pre-game rating, inter-game gap, and
    # streak-excluded rolling rating drift (Chessiverse control).
    user_meta: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    raw_by_user: dict[str, list[dict[str, Any]]] = {}
    for user in scan_users:
        path = cache_dir / f"{user}.json"
        if not path.exists():
            print(f"  [skip] missing archive: {path}")
            continue
        raw_games = json.loads(path.read_text(encoding="utf8"))
        raw_games.sort(key=lambda g: g.get("end_time", 0))
        raw_by_user[user] = raw_games

        last_rating: dict[str, int] = {}
        rating_hist: dict[str, list[int]] = defaultdict(list)
        last_end: int | None = None
        cur_streak = 0
        for g in raw_games:
            if g.get("rules") != "chess" or not g.get("rated", True):
                continue
            tc = g.get("time_class", "")
            w = g.get("white", {})
            b = g.get("black", {})
            wu = w.get("username", "").lower()
            bu = b.get("username", "").lower()
            if wu == user:
                me, opp = w, b
                res = _result_for_side(w.get("result", ""))
            elif bu == user:
                me, opp = b, w
                res = _result_for_side(b.get("result", ""))
            else:
                continue
            url = g.get("url") or f"{wu}-{bu}-{g.get('end_time', 0)}"
            end_t = int(g.get("end_time", 0))
            rating_after = int(me.get("rating", 2800))
            rating_before = last_rating.get(tc, rating_after)
            opp_before = int(opp.get("rating", 2800)) + (rating_after - rating_before)

            # Baseline rating excluding active streak window.
            hist = rating_hist[tc]
            excl = abs(cur_streak)
            base_slice = hist[:-excl] if (excl > 0 and len(hist) > excl) else hist
            base_elo = float(np.mean(base_slice[-20:])) if base_slice else float(rating_before)
            drift = float(rating_before) - base_elo
            gap_sec = (end_t - last_end) if last_end is not None else 86400

            user_meta[user][url] = {
                "streak": cur_streak,
                "my_pre_elo": rating_before,
                "opp_pre_elo": opp_before,
                "rating_drift": round(drift, 1),
                "inter_game_gap_sec": max(0, int(gap_sec)),
            }
            last_rating[tc] = rating_after
            hist.append(rating_after)
            last_end = end_t
            if res == "win":
                cur_streak = cur_streak + 1 if cur_streak >= 0 else 1
            elif res == "loss":
                cur_streak = cur_streak - 1 if cur_streak <= 0 else -1
            else:
                cur_streak = 0

    candidates: list[dict[str, Any]] = []
    for user, raw_games in raw_by_user.items():
        picked = 0
        for g in reversed(raw_games):
            if g.get("rules") != "chess" or not g.get("rated", True):
                continue
            tc = g.get("time_class", "")
            if tc not in {"bullet", "blitz", "rapid"}:
                continue
            wu = g.get("white", {}).get("username", "").lower()
            bu = g.get("black", {}).get("username", "").lower()
            if h2h_pair is not None and {wu, bu} != {h2h_pair[0].lower(), h2h_pair[1].lower()}:
                continue
            if all_h2h and (wu not in roster_set or bu not in roster_set or wu == bu):
                continue
            url = g.get("url") or f"{wu}-{bu}-{g.get('end_time', 0)}"
            if url in seen_urls:
                continue
            pgn = g.get("pgn") or ""
            parsed = parse_pgn_games(pgn)
            if not parsed or len(parsed[0].moves) < 8:
                continue
            seen_urls.add(url)
            wm = user_meta.get(wu, {}).get(url, {})
            bm = user_meta.get(bu, {}).get(url, {})
            pre_w = wm.get("my_pre_elo", bm.get("opp_pre_elo", int(g.get("white", {}).get("rating", 2800))))
            pre_b = bm.get("my_pre_elo", wm.get("opp_pre_elo", int(g.get("black", {}).get("rating", 2800))))
            candidates.append(
                {
                    "game_id": url,
                    "end_time": int(g.get("end_time", 0)),
                    "time_class": tc,
                    "increment_sec": _parse_increment_sec(str(g.get("time_control", ""))),
                    "white": wu,
                    "black": bu,
                    "white_elo": pre_w,
                    "black_elo": pre_b,
                    "white_streak": wm.get("streak", 0),
                    "black_streak": bm.get("streak", 0),
                    "white_drift": wm.get("rating_drift", 0.0),
                    "black_drift": bm.get("rating_drift", 0.0),
                    "white_gap_sec": wm.get("inter_game_gap_sec", 86400),
                    "black_gap_sec": bm.get("inter_game_gap_sec", 86400),
                    "moves": parsed[0].moves,
                    "clocks": parsed[0].clocks,
                }
            )
            picked += 1
            if not all_h2h and h2h_pair is None and picked >= max_games:
                break

    if all_h2h and len(candidates) > max_games:
        # Balanced round-robin selection across H2H pairs, prioritizing Magnus-Hikaru first.
        by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for g in candidates:
            by_pair[tuple(sorted((g["white"], g["black"])))].append(g)
        for lst in by_pair.values():
            lst.sort(key=lambda x: -x["end_time"])

        chosen: list[dict[str, Any]] = []
        mh = ("hikaru", "magnuscarlsen")
        if mh in by_pair:
            chosen.extend(by_pair.pop(mh))
        pair_keys = sorted(by_pair.keys(), key=lambda pk: -len(by_pair[pk]))
        idx = 0
        while len(chosen) < max_games and any(by_pair.values()):
            pk = pair_keys[idx % len(pair_keys)]
            if by_pair[pk]:
                chosen.append(by_pair[pk].pop(0))
            idx += 1
        games = chosen[:max_games]
    else:
        games = candidates

    games.sort(key=lambda g: g["end_time"])
    return games


def audit_games(
    games: list[dict[str, Any]],
    adapter: StockfishAdapter,
    out_path: Path = DEFAULT_MOVES_PATH,
    min_ply: int = 4,
    max_ply: int = 48,
    stride: int = 1,
    target_players: set[str] | None = None,
    shallow_depth: int | None = None,
) -> list[dict[str, Any]]:
    import chess  # type: ignore

    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    t0 = time.time()

    with out_path.open("w", encoding="utf8") as fh:
        for gi, g in enumerate(games, 1):
            board = chess.Board()
            prev_prov = False
            moves = g["moves"]
            clocks = g.get("clocks", [])
            tc_default = TIME_CONTROLS[g["time_class"]]["default_clock"]
            inc_sec = float(g.get("increment_sec", 0.0))

            for ply, san in enumerate(moves):
                if ply >= max_ply:
                    break
                fen = board.fen()
                side = "white" if board.turn else "black"
                player = g[side]
                should_audit = ply >= min_ply and ((ply - min_ply) % stride == 0) and (target_players is None or player in target_players)

                if should_audit:
                    kwargs: dict[str, Any] = {"prev_provocative": prev_prov}
                    if shallow_depth is not None:
                        kwargs["shallow_depth"] = shallow_depth
                    res = adapter.evaluate_played_move(fen, san, **kwargs)
                    if res is not None:
                        # %clk is the time left after a move, so this choice was made with the player's previous reading.
                        clk = clocks[ply - 2] if 2 <= ply < len(clocks) + 2 else tc_default
                        clk_after = clocks[ply] if ply < len(clocks) else None
                        time_spent = max(0.0, float(clk) - float(clk_after) + inc_sec) if clk_after is not None else None
                        rec = {
                            "game_id": g["game_id"],
                            "end_time": g["end_time"],
                            "ply": ply,
                            "player": player,
                            "opponent": g["black" if side == "white" else "white"],
                            "time_class": g["time_class"],
                            "clock_sec": round(float(clk), 1),
                            "time_spent_sec": round(time_spent, 2) if time_spent is not None else None,
                            "my_elo": g["white_elo" if side == "white" else "black_elo"],
                            "opp_elo": g["black_elo" if side == "white" else "white_elo"],
                            "streak": g["white_streak" if side == "white" else "black_streak"],
                            "rating_drift": g.get("white_drift" if side == "white" else "black_drift", 0.0),
                            "inter_game_gap_sec": g.get("white_gap_sec" if side == "white" else "black_gap_sec", 86400),
                            "prev_provocative": prev_prov,
                            **res,
                        }
                        records.append(rec)
                        fh.write(json.dumps(rec) + "\n")
                        prev_prov = bool(res["played_provocative"])
                try:
                    board.push_san(san)
                except ValueError:
                    break

            elapsed = time.time() - t0
            if gi <= 5 or gi % 10 == 0 or gi == len(games):
                print(
                    f"  [{gi:3d}/{len(games)}] {g['white']} vs {g['black']} ({g['time_class']}) | "
                    f"audited={len(records)} | sf_calls={adapter.engine_calls} cache_hits={adapter.cache_hits} | {elapsed:.1f}s",
                    flush=True,
                )
    return records


def _build_candidate_matrix(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Return (cp_loss[A], phi[A, D], chosen_idx) for moves whose played move is in top-K."""
    cands = rec["candidates"]
    played = rec["played_san"]
    chosen = next((i for i, c in enumerate(cands) if c["san"] == played), None)
    if chosen is None:
        return np.empty(0), np.empty((0, len(TRAIT_NAMES))), None

    tc = TIME_CONTROLS.get(rec["time_class"], TIME_CONTROLS["blitz"])
    clock_frac = min(1.0, max(0.05, float(rec.get("clock_sec", tc["default_clock"])) / tc["default_clock"]))
    pressure = 1.0 - clock_frac
    neg_streak = max(0, -int(rec.get("streak", 0))) / 3.0
    prov = 1.0 if rec.get("prev_provocative") else 0.0
    slight_edge = 1.0 if 15.0 <= abs(float(rec.get("best_eval_cp", 0.0))) <= 120.0 else 0.3
    nov_mult = 1.15 if rec["time_class"] in ("blitz", "bullet") else 0.75

    cp_loss = np.array([float(c["cp_loss"]) for c in cands], dtype=np.float64)
    phi = np.zeros((len(cands), len(TRAIT_NAMES)), dtype=np.float64)
    for i, c in enumerate(cands):
        phi[i, T_RISK] = float(c["risk"]) * tc["chaos_amp"]
        phi[i, T_SHARP] = float(c["sharpness"]) * tc["chaos_amp"]
        phi[i, T_GRIND] = float(c["endgame_entry"]) + 0.35 * (1.0 - float(c["simplification"])) * slight_edge
        phi[i, T_NOV] = float(c["novelty"]) * nov_mult
        phi[i, T_TILT] = (neg_streak + 0.5 * prov) * (0.9 * float(c["retaliation"]) + 0.6 * float(c["risk"]) - 0.5 * float(c["simplification"]))
        phi[i, T_CALM] = pressure * (0.65 * (1.0 if float(c["cp_loss"]) == 0.0 else 0.0) - 0.45 * float(c["risk"]))
    return cp_loss, phi, chosen


def _build_asym_features(rec: dict[str, Any]) -> np.ndarray:
    """Global behavioral & complexity covariates [A, 5]:
    0: clock_pressure * risk        (Carow & Witzig: expect < 0, risk-averse under low clock)
    1: eval_deficit * risk          (expect > 0, loss-aversion risk-seeking when losing)
    2: log_knodes * (cp_loss/100)   (DDM search-complexity cost penalty)
    3: clock_pressure * is_best     (time-trouble reliance on obvious #1 move)
    4: same_session_neg_streak*risk (Chessiverse session-controlled streak tilt)
    """
    cands = rec["candidates"]
    tc = TIME_CONTROLS.get(rec["time_class"], TIME_CONTROLS["blitz"])
    clk_frac = min(1.0, max(0.05, float(rec.get("clock_sec", tc["default_clock"])) / tc["default_clock"]))
    pressure = 1.0 - clk_frac
    stm_eval = float(rec.get("stm_eval_cp", rec.get("best_eval_cp", 0.0) if rec.get("side", "white") == "white" else -rec.get("best_eval_cp", 0.0)))
    # Clamp extreme decisive scores to 500cp (matches Carow & Witzig subsample).
    eval_deficit = min(5.0, max(0.0, -stm_eval) / 100.0)
    nodes = max(0.0, float(rec.get("search_nodes", 0.0) or 0.0))
    log_knodes = math.log1p(nodes / 1000.0) / 8.0
    same_session = 1.0 if float(rec.get("inter_game_gap_sec", 86400)) <= 600.0 else 0.3
    neg_streak = min(3.0, max(0.0, -float(rec.get("streak", 0)))) / 3.0

    mat = np.zeros((len(cands), 5), dtype=np.float64)
    for i, c in enumerate(cands):
        rk = float(c["risk"])
        cpl = float(c["cp_loss"]) / 100.0
        mat[i, 0] = pressure * rk
        mat[i, 1] = eval_deficit * rk
        mat[i, 2] = log_knodes * cpl
        mat[i, 3] = pressure * (1.0 if float(c["cp_loss"]) == 0.0 else 0.0)
        mat[i, 4] = same_session * neg_streak * rk
    return mat


def analyze_clock_complexity(records: list[dict[str, Any]]) -> dict[str, Any]:
    """OLS regression of log1p(time_spent_sec) on complexity & clock covariates (Russek et al. / DDM)."""
    names = ["intercept", "log1p_clock", "log1p_knodes", "gap_100cp", "depth_diff_100cp", "is_opening", "is_endgame"]
    xs, ys = [], []
    for r in records:
        ts = r.get("time_spent_sec")
        nodes = float(r.get("search_nodes", 0) or 0)
        if ts is None or ts < 0 or ts > 600 or nodes <= 0:
            continue
        gap = float(r.get("top1_top2_gap_cp", 0) or 0) / 100.0
        ddiff = float(r.get("depth_diff_cp", 0) or 0) / 100.0
        ph = r.get("phase", "middlegame")
        xs.append([
            1.0,
            math.log1p(max(0.0, float(r.get("clock_sec", 0.0)))),
            math.log1p(max(0.0, nodes) / 1000.0),
            min(5.0, max(0.0, gap)),
            min(5.0, max(0.0, ddiff)),
            1.0 if ph == "opening" else 0.0,
            1.0 if ph == "endgame" else 0.0,
        ])
        ys.append(math.log1p(float(ts)))
    if len(ys) < 25:
        return {"n": len(ys), "r2": None, "coefs": {}}
    x = np.array(xs, dtype=np.float64)
    y = np.array(ys, dtype=np.float64)
    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ beta
    resid = y - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)
    dof = max(1, len(y) - x.shape[1])
    s2 = ss_res / dof
    cov = s2 * np.linalg.pinv(x.T @ x)
    se = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    tvals = beta / se
    return {
        "n": len(y),
        "r2": round(r2, 4),
        "coefs": {
            names[j]: {"coef": round(float(beta[j]), 4), "se": round(float(se[j]), 4), "t": round(float(tvals[j]), 2)}
            for j in range(len(names))
        },
    }


def _paired_z_test(loss_a: list[float], loss_b: list[float]) -> dict[str, float]:
    diff = np.array(loss_a, dtype=np.float64) - np.array(loss_b, dtype=np.float64)
    n = len(diff)
    if n < 5:
        return {"mean_diff": 0.0, "z": 0.0, "p_value": 1.0}
    mean_d = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / math.sqrt(n))
    if se <= 1e-12:
        return {"mean_diff": round(mean_d, 4), "z": 0.0, "p_value": 1.0}
    z = mean_d / se
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {"mean_diff": round(mean_d, 4), "z": round(z, 3), "p_value": round(p, 4)}


def fit_from_audited_moves(records: list[dict[str, Any]], l2: float = 2.0) -> dict[str, Any]:
    """Chronologically fit global beta + per-player traits + asymmetric clock/eval model."""
    records_sorted = sorted(records, key=lambda r: (r.get("end_time", 0), r.get("game_id", ""), r.get("ply", 0)))

    # 1. Empirical player diagnostics (all audited moves, including rank > K).
    by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records_sorted:
        by_player[r["player"]].append(r)

    player_stats: dict[str, dict[str, Any]] = {}
    for p, rs in sorted(by_player.items()):
        cpls = [float(r["cp_loss"]) for r in rs]
        wdls = [float(r["wdl_loss"]) for r in rs]
        best_rate = sum(1 for r in rs if r["rank"] == 1) / len(rs)
        blunder_rate = sum(1 for r in rs if r["cp_loss"] >= 150.0) / len(rs)
        low_clk = [r["cp_loss"] for r in rs if r.get("clock_sec", 999) < 25.0]
        high_clk = [r["cp_loss"] for r in rs if r.get("clock_sec", 0) >= 60.0]
        loss_streak = [r["cp_loss"] for r in rs if r.get("streak", 0) < 0]
        win_streak = [r["cp_loss"] for r in rs if r.get("streak", 0) > 0]
        player_stats[p] = {
            "moves": len(rs),
            "acpl": round(float(np.mean(cpls)), 1),
            "median_cp_loss": round(float(np.median(cpls)), 1),
            "mean_wdl_loss": round(float(np.mean(wdls)), 4),
            "engine_best_rate": round(best_rate, 4),
            "blunder_rate_150": round(blunder_rate, 4),
            "acpl_low_clk_lt25s": round(float(np.mean(low_clk)), 1) if low_clk else None,
            "acpl_high_clk_ge60s": round(float(np.mean(high_clk)), 1) if high_clk else None,
            "acpl_after_loss": round(float(np.mean(loss_streak)), 1) if loss_streak else None,
            "acpl_after_win": round(float(np.mean(win_streak)), 1) if win_streak else None,
            "n_low_clk": len(low_clk),
            "n_high_clk": len(high_clk),
        }

    # 2. Candidate-set choice model fitting (moves falling in MultiPV top-K).
    examples = []
    for r in records_sorted:
        cp_l, phi, ch = _build_candidate_matrix(r)
        if ch is not None and len(cp_l) >= 2:
            examples.append({"player": r["player"], "cp_loss": cp_l, "phi": phi, "asym": _build_asym_features(r), "chosen": ch})

    if len(examples) < 12:
        return {"n_audited": len(records_sorted), "n_multipv_examples": len(examples), "player_stats": player_stats, "metrics": {}, "fitted_traits": {}}

    cut = max(1, int(len(examples) * 0.75))
    tr, te = examples[:cut], examples[cut:]
    players = sorted({e["player"] for e in examples})
    p_idx = {p: i for i, p in enumerate(players)}
    d = len(TRAIT_NAMES)
    da = 5
    asym_names = ["clock_pressure_x_risk", "eval_deficit_x_risk", "log_knodes_x_cp_loss", "clock_pressure_x_best", "same_session_streak_x_risk"]

    def eval_detail(params: np.ndarray, data: list[dict[str, Any]], use_traits: bool, use_asym: bool) -> tuple[float, float, list[float], float | None]:
        beta = math.exp(params[0])
        offset = 1
        w_asym = params[offset:offset + da] if use_asym else None
        if use_asym:
            offset += da
        thetas = params[offset:].reshape(len(players), d) if use_traits else None
        losses: list[float] = []
        hits = 0
        taus: list[float] = []
        for e in data:
            lg = -beta * (e["cp_loss"] / 100.0)
            if use_asym and w_asym is not None:
                lg = lg + e["asym"] @ w_asym
            if use_traits and thetas is not None:
                lg = lg + e["phi"] @ thetas[p_idx[e["player"]]]
            lg_s = lg - float(np.max(lg))
            pr = np.exp(lg_s)
            pr = pr / pr.sum()
            losses.append(-math.log(max(float(pr[e["chosen"]]), 1e-12)))
            if int(np.argmax(pr)) == e["chosen"]:
                hits += 1
            if len(e["cp_loss"]) >= 3 and np.std(-e["cp_loss"]) > 1e-9 and np.std(lg) > 1e-9:
                tau_val = kendalltau(lg, -e["cp_loss"]).statistic
                if tau_val is not None and math.isfinite(tau_val):
                    taus.append(float(tau_val))
        return float(np.mean(losses)), hits / len(data), losses, (float(np.mean(taus)) if taus else None)

    # Uniform baseline
    uni_losses = [math.log(len(e["cp_loss"])) for e in te]
    uni_ll = float(np.mean(uni_losses))
    uni_acc = float(np.mean([1.0 / len(e["cp_loss"]) for e in te]))

    # Beta-only baseline
    res_b = minimize(lambda p: eval_detail(p, tr, False, False)[0], x0=np.array([0.8]), method="BFGS")
    beta_only = math.exp(float(res_b.x[0]))
    b_ll, b_acc, b_losses, b_tau = eval_detail(res_b.x, te, False, False)

    # Shared beta + per-player 6-dim trait vectors (L2 regularized)
    x0_full = np.zeros(1 + len(players) * d, dtype=np.float64)
    x0_full[0] = float(res_b.x[0])

    def loss_full(params: np.ndarray) -> float:
        nll = eval_detail(params, tr, True, False)[0]
        reg = 0.5 * (l2 / len(tr)) * float(np.sum(params[1:] ** 2))
        return nll + reg

    res_f = minimize(loss_full, x0=x0_full, method="L-BFGS-B")
    beta_full = math.exp(float(res_f.x[0]))
    f_ll, f_acc, f_losses, f_tau = eval_detail(res_f.x, te, True, False)
    thetas_hat = res_f.x[1:].reshape(len(players), d)

    # Asymmetric global behavioral + complexity + per-player traits
    x0_asym = np.zeros(1 + da + len(players) * d, dtype=np.float64)
    x0_asym[0] = float(res_b.x[0])

    def loss_asym(params: np.ndarray) -> float:
        nll = eval_detail(params, tr, True, True)[0]
        reg = 0.5 * (l2 / len(tr)) * float(np.sum(params[1:] ** 2))
        return nll + reg

    res_a = minimize(loss_asym, x0=x0_asym, method="L-BFGS-B")
    beta_asym = math.exp(float(res_a.x[0]))
    a_ll, a_acc, a_losses, a_tau = eval_detail(res_a.x, te, True, True)
    asym_coefs = {asym_names[j]: round(float(res_a.x[1 + j]), 4) for j in range(da)}

    # Asymmetric-only (no player traits) ablation
    x0_ao = np.zeros(1 + da, dtype=np.float64)
    x0_ao[0] = float(res_b.x[0])
    res_ao = minimize(lambda p: eval_detail(p, tr, False, True)[0] + 0.5 * (l2 / len(tr)) * float(np.sum(p[1:] ** 2)), x0=x0_ao, method="L-BFGS-B")
    ao_ll, ao_acc, ao_losses, ao_tau = eval_detail(res_ao.x, te, False, True)
    asym_only_coefs = {asym_names[j]: round(float(res_ao.x[1 + j]), 4) for j in range(da)}

    fitted_traits = {
        p: {TRAIT_NAMES[j]: round(float(thetas_hat[p_idx[p], j]), 3) for j in range(d)}
        for p in players
    }

    return {
        "n_audited": len(records_sorted),
        "n_multipv_examples": len(examples),
        "n_train": len(tr),
        "n_test": len(te),
        "beta_only": round(beta_only, 3),
        "beta_full": round(beta_full, 3),
        "beta_asym": round(beta_asym, 3),
        "metrics": {
            "uniform": {"ll": round(uni_ll, 4), "ppl": round(math.exp(uni_ll), 3), "acc": round(uni_acc, 4), "kendall_tau": None},
            "beta_only": {"ll": round(b_ll, 4), "ppl": round(math.exp(b_ll), 3), "acc": round(b_acc, 4), "kendall_tau": round(b_tau, 4) if b_tau is not None else None},
            "beta_plus_asym": {"ll": round(ao_ll, 4), "ppl": round(math.exp(ao_ll), 3), "acc": round(ao_acc, 4), "kendall_tau": round(ao_tau, 4) if ao_tau is not None else None},
            "beta_plus_traits": {"ll": round(f_ll, 4), "ppl": round(math.exp(f_ll), 3), "acc": round(f_acc, 4), "kendall_tau": round(f_tau, 4) if f_tau is not None else None},
            "beta_plus_traits_asym": {"ll": round(a_ll, 4), "ppl": round(math.exp(a_ll), 3), "acc": round(a_acc, 4), "kendall_tau": round(a_tau, 4) if a_tau is not None else None},
        },
        "paired_tests_vs_beta": {
            "beta_plus_asym": _paired_z_test(ao_losses, b_losses),
            "beta_plus_traits": _paired_z_test(f_losses, b_losses),
            "beta_plus_traits_asym": _paired_z_test(a_losses, b_losses),
        },
        "asym_coefs_with_traits": asym_coefs,
        "asym_coefs_only": asym_only_coefs,
        "complexity_regression": analyze_clock_complexity(records_sorted),
        "player_stats": player_stats,
        "fitted_traits": fitted_traits,
    }


def cmd_audit(args: argparse.Namespace) -> None:
    cache_dir = Path(args.cache_dir)
    h2h = (args.h2h[0], args.h2h[1]) if args.h2h else None
    games = _load_games_for_audit(cache_dir, args.players, h2h_pair=h2h, all_h2h=args.all_h2h, max_games=args.max_games)
    if not games:
        print("No matching games found.")
        return
    print(f"Auditing {len(games)} games (plies {args.min_ply}..{args.max_ply}, depth={args.depth}, shallow={args.shallow_depth}, multipv={args.multipv})...")
    target = None if args.all_h2h else (set(p.lower() for p in (args.h2h or args.players)) if (args.h2h or args.players) else None)
    with StockfishAdapter(
        binary_path=args.stockfish_path,
        depth=args.depth,
        multipv=args.multipv,
        threads=args.threads,
        cache_path=Path(args.sf_cache),
    ) as sf:
        recs = audit_games(
            games,
            sf,
            out_path=Path(args.out),
            min_ply=args.min_ply,
            max_ply=args.max_ply,
            stride=args.stride,
            target_players=target,
            shallow_depth=args.shallow_depth,
        )
    print(f"Saved {len(recs)} audited moves to {args.out}")


def cmd_fit(args: argparse.Namespace) -> None:
    in_path = Path(args.input)
    records = [json.loads(line) for line in in_path.read_text(encoding="utf8").splitlines() if line.strip()]
    res = fit_from_audited_moves(records, l2=args.l2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf8")

    print(f"=== Stockfish Real-Game Audit & Fit (n_audited={res['n_audited']}, multipv_fit={res['n_multipv_examples']}) ===")
    for p, st in res["player_stats"].items():
        print(
            f"  {p:20s} | moves={st['moves']:4d} | ACPL={st['acpl']:5.1f} | #1={st['engine_best_rate']*100:5.1f}% "
            f"| blnd={st['blunder_rate_150']*100:4.1f}% | clk<25s={st['acpl_low_clk_lt25s']} vs >=60s={st['acpl_high_clk_ge60s']}"
        )
    if res["metrics"]:
        print(f"\nHeld-out chronological choice prediction (n_train={res['n_train']}, n_test={res['n_test']}):")
        for k, m in res["metrics"].items():
            print(f"  {k:22s} LL={m['ll']:.4f}  ppl={m['ppl']:.3f}  acc={m['acc']*100:5.1f}%  tau={m['kendall_tau']}")
        print(f"  beta_only={res['beta_only']}  beta_full={res['beta_full']}  beta_asym={res['beta_asym']}")
        print("\nPaired z-test vs beta_only (neg mean_diff = better):")
        for k, pt in res["paired_tests_vs_beta"].items():
            print(f"  {k:22s} diff={pt['mean_diff']:+.4f}  z={pt['z']:+.3f}  p={pt['p_value']:.4f}")
        print("\nAsymmetric behavioral coefficients (beta_plus_asym):")
        for k, v in res["asym_coefs_only"].items():
            print(f"  {k:28s} {v:+.4f}")
        creg = res["complexity_regression"]
        print(f"\nClock-complexity OLS (log1p time_spent_sec, n={creg['n']}, R2={creg['r2']}):")
        for k, c in creg["coefs"].items():
            print(f"  {k:18s} coef={c['coef']:+.4f}  se={c['se']:.4f}  t={c['t']:+.2f}")
    print(f"\nSaved {out}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description="Stockfish audit & trait fitting over cached Chess.com games.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("audit")
    pa.add_argument("--cache-dir", default=".local/chess")
    pa.add_argument("--players", nargs="*", default=[])
    pa.add_argument("--h2h", nargs=2, default=None, metavar=("P1", "P2"))
    pa.add_argument("--all-h2h", action="store_true")
    pa.add_argument("--max-games", type=int, default=30)
    pa.add_argument("--min-ply", type=int, default=4)
    pa.add_argument("--max-ply", type=int, default=48)
    pa.add_argument("--stride", type=int, default=1)
    pa.add_argument("--depth", type=int, default=12)
    pa.add_argument("--shallow-depth", type=int, default=None)
    pa.add_argument("--multipv", type=int, default=4)
    pa.add_argument("--threads", type=int, default=2)
    pa.add_argument("--stockfish-path", default=None)
    pa.add_argument("--sf-cache", default=str(DEFAULT_CACHE_PATH))
    pa.add_argument("--out", default=str(DEFAULT_MOVES_PATH))
    pa.set_defaults(func=cmd_audit)

    pf = sub.add_parser("fit")
    pf.add_argument("--in", dest="input", default=str(DEFAULT_MOVES_PATH))
    pf.add_argument("--out", default=str(DEFAULT_FIT_PATH))
    pf.add_argument("--l2", type=float, default=2.0)
    pf.set_defaults(func=cmd_fit)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
