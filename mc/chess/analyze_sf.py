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


def _load_games_for_audit(
    cache_dir: Path,
    players: list[str],
    h2h_pair: tuple[str, str] | None = None,
    max_games: int = 30,
) -> list[dict[str, Any]]:
    seen_urls: set[str] = set()
    games: list[dict[str, Any]] = []
    scan_users = list(h2h_pair) if h2h_pair else [p.lower() for p in players]

    for user in scan_users:
        path = cache_dir / f"{user}.json"
        if not path.exists():
            print(f"  [skip] missing archive: {path}")
            continue
        raw_games = json.loads(path.read_text(encoding="utf8"))
        # Compute running streak and pre-game rating per user chronologically.
        raw_games.sort(key=lambda g: g.get("end_time", 0))
        streak_map: dict[str, int] = {}
        pre_elo_map: dict[str, tuple[int, int]] = {}  # url -> (pre_white_elo, pre_black_elo)
        last_rating: dict[str, int] = {}
        cur_streak = 0
        for g in raw_games:
            url = g.get("url") or f"{user}-{g.get('end_time', 0)}"
            if g.get("rules") != "chess" or not g.get("rated", True):
                continue
            tc = g.get("time_class", "")
            w = g.get("white", {})
            b = g.get("black", {})
            wu = w.get("username", "").lower()
            bu = b.get("username", "").lower()
            if wu == user:
                streak_map[url] = cur_streak
                me, opp = w, b
                res = _result_for_side(w.get("result", ""))
            elif bu == user:
                streak_map[url] = cur_streak
                me, opp = b, w
                res = _result_for_side(b.get("result", ""))
            else:
                continue
            rating_after = int(me.get("rating", 2800))
            rating_before = last_rating.get(tc, rating_after)
            opp_before = int(opp.get("rating", 2800)) + (rating_after - rating_before)
            last_rating[tc] = rating_after
            pre_elo_map[url] = (rating_before, opp_before) if wu == user else (opp_before, rating_before)
            if res == "win":
                cur_streak = cur_streak + 1 if cur_streak >= 0 else 1
            elif res == "loss":
                cur_streak = cur_streak - 1 if cur_streak <= 0 else -1
            else:
                cur_streak = 0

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
            url = g.get("url") or f"{wu}-{bu}-{g.get('end_time', 0)}"
            if url in seen_urls:
                continue
            pgn = g.get("pgn") or ""
            parsed = parse_pgn_games(pgn)
            if not parsed or len(parsed[0].moves) < 8:
                continue
            seen_urls.add(url)
            pre_w, pre_b = pre_elo_map.get(url, (int(g.get("white", {}).get("rating", 2800)), int(g.get("black", {}).get("rating", 2800))))
            games.append(
                {
                    "game_id": url,
                    "end_time": int(g.get("end_time", 0)),
                    "time_class": tc,
                    "white": wu,
                    "black": bu,
                    "white_elo": pre_w,
                    "black_elo": pre_b,
                    "white_streak": streak_map.get(url, 0) if wu == user else 0,
                    "black_streak": streak_map.get(url, 0) if bu == user else 0,
                    "moves": parsed[0].moves,
                    "clocks": parsed[0].clocks,
                }
            )
            picked += 1
            if h2h_pair is None and picked >= max_games:
                break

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

            for ply, san in enumerate(moves):
                if ply >= max_ply:
                    break
                fen = board.fen()
                side = "white" if board.turn else "black"
                player = g[side]
                should_audit = ply >= min_ply and ((ply - min_ply) % stride == 0) and (target_players is None or player in target_players)

                if should_audit:
                    res = adapter.evaluate_played_move(fen, san, prev_provocative=prev_prov)
                    if res is not None:
                        # %clk is the time left after a move, so this choice was made with the player's previous reading.
                        clk = clocks[ply - 2] if 2 <= ply < len(clocks) + 2 else tc_default
                        rec = {
                            "game_id": g["game_id"],
                            "end_time": g["end_time"],
                            "ply": ply,
                            "player": player,
                            "opponent": g["black" if side == "white" else "white"],
                            "time_class": g["time_class"],
                            "clock_sec": round(float(clk), 1),
                            "my_elo": g["white_elo" if side == "white" else "black_elo"],
                            "opp_elo": g["black_elo" if side == "white" else "white_elo"],
                            "streak": g["white_streak" if side == "white" else "black_streak"],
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
            print(
                f"  [{gi:2d}/{len(games)}] {g['white']} vs {g['black']} ({g['time_class']}) | "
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


def fit_from_audited_moves(records: list[dict[str, Any]], l2: float = 2.0) -> dict[str, Any]:
    """Chronologically fit global beta + per-player traits over Stockfish MultiPV candidates."""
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
            examples.append({"player": r["player"], "cp_loss": cp_l, "phi": phi, "chosen": ch})

    if len(examples) < 12:
        return {"n_audited": len(records_sorted), "n_multipv_examples": len(examples), "player_stats": player_stats, "metrics": {}, "fitted_traits": {}}

    cut = max(1, int(len(examples) * 0.75))
    tr, te = examples[:cut], examples[cut:]
    players = sorted({e["player"] for e in examples})
    p_idx = {p: i for i, p in enumerate(players)}
    d = len(TRAIT_NAMES)

    def eval_ll(params: np.ndarray, data: list[dict[str, Any]], use_traits: bool) -> tuple[float, float]:
        beta = math.exp(params[0])
        thetas = params[1:].reshape(len(players), d) if use_traits else None
        ll_sum = 0.0
        hits = 0
        for e in data:
            lg = -beta * (e["cp_loss"] / 100.0)
            if use_traits and thetas is not None:
                lg = lg + e["phi"] @ thetas[p_idx[e["player"]]]
            lg = lg - float(np.max(lg))
            pr = np.exp(lg)
            pr = pr / pr.sum()
            ll_sum += -math.log(max(float(pr[e["chosen"]]), 1e-12))
            if int(np.argmax(pr)) == e["chosen"]:
                hits += 1
        return ll_sum / len(data), hits / len(data)

    # Uniform baseline
    uni_ll = float(np.mean([math.log(len(e["cp_loss"])) for e in te]))
    uni_acc = float(np.mean([1.0 / len(e["cp_loss"]) for e in te]))

    # Beta-only (pure engine optimality) baseline
    res_b = minimize(lambda p: eval_ll(p, tr, False)[0], x0=np.array([0.8]), method="BFGS")
    beta_only = math.exp(float(res_b.x[0]))
    b_ll, b_acc = eval_ll(res_b.x, te, False)

    # Full: shared beta + per-player 6-dim trait vectors (L2 regularized)
    x0_full = np.zeros(1 + len(players) * d, dtype=np.float64)
    x0_full[0] = float(res_b.x[0])

    def loss_full(params: np.ndarray) -> float:
        nll = eval_ll(params, tr, True)[0]
        reg = 0.5 * (l2 / len(tr)) * float(np.sum(params[1:] ** 2))
        return nll + reg

    res_f = minimize(loss_full, x0=x0_full, method="L-BFGS-B")
    beta_full = math.exp(float(res_f.x[0]))
    f_ll, f_acc = eval_ll(res_f.x, te, True)
    thetas_hat = res_f.x[1:].reshape(len(players), d)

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
        "metrics": {
            "uniform": {"ll": round(uni_ll, 4), "acc": round(uni_acc, 4)},
            "beta_only": {"ll": round(b_ll, 4), "acc": round(b_acc, 4)},
            "beta_plus_traits": {"ll": round(f_ll, 4), "acc": round(f_acc, 4)},
        },
        "player_stats": player_stats,
        "fitted_traits": fitted_traits,
    }


def cmd_audit(args: argparse.Namespace) -> None:
    cache_dir = Path(args.cache_dir)
    h2h = (args.h2h[0], args.h2h[1]) if args.h2h else None
    games = _load_games_for_audit(cache_dir, args.players, h2h_pair=h2h, max_games=args.max_games)
    if not games:
        print("No matching games found.")
        return
    print(f"Auditing {len(games)} games (plies {args.min_ply}..{args.max_ply}, depth={args.depth}, multipv={args.multipv})...")
    target = set(p.lower() for p in (args.h2h or args.players)) if (args.h2h or args.players) else None
    with StockfishAdapter(
        binary_path=args.stockfish_path,
        depth=args.depth,
        multipv=args.multipv,
        threads=args.threads,
        cache_path=Path(args.sf_cache),
    ) as sf:
        recs = audit_games(games, sf, out_path=Path(args.out), min_ply=args.min_ply, max_ply=args.max_ply, stride=args.stride, target_players=target)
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
            f"  {p:16s} | moves={st['moves']:4d} | ACPL={st['acpl']:5.1f} | #1={st['engine_best_rate']*100:5.1f}% "
            f"| blnd={st['blunder_rate_150']*100:4.1f}% | clk<25s={st['acpl_low_clk_lt25s']} vs >=60s={st['acpl_high_clk_ge60s']}"
        )
    if res["metrics"]:
        print(f"\nHeld-out chronological choice prediction (n_train={res['n_train']}, n_test={res['n_test']}):")
        for k, m in res["metrics"].items():
            print(f"  {k:18s} LL={m['ll']:.4f}  acc={m['acc']*100:5.1f}%")
        print(f"  beta_only={res['beta_only']}  beta_full={res['beta_full']}")
        print("\nFitted player trait weights:")
        for p, tr in res["fitted_traits"].items():
            print(" ", p, tr)
    print(f"\nSaved {out}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description="Stockfish audit & trait fitting over cached Chess.com games.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("audit")
    pa.add_argument("--cache-dir", default=".local/chess")
    pa.add_argument("--players", nargs="*", default=[])
    pa.add_argument("--h2h", nargs=2, default=None, metavar=("P1", "P2"))
    pa.add_argument("--max-games", type=int, default=30)
    pa.add_argument("--min-ply", type=int, default=4)
    pa.add_argument("--max-ply", type=int, default=48)
    pa.add_argument("--stride", type=int, default=1)
    pa.add_argument("--depth", type=int, default=12)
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
