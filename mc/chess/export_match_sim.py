"""Fit real conditional move & W/D/L outcome models across the 19,852 Chess.com games.

Exports a compact JSON payload for mc/chess/dashboards/match_decision_tree.html.

Usage:
    python -m mc.chess.export_match_sim --out .local/chess/match_sim_data.json
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .fit import CACHE_DIR, GameRecord, load_records, split_chronological
from .top20 import ROSTER_FILE

M1_MOVES = ["e4", "d4", "Nf3", "c4", "b3", "g3", "Other"]
R1_MOVES = ["Nf6", "c5", "g6", "e5", "d5", "c6", "Other"]
RESULTS = ["win", "draw", "loss"]  # from White's perspective


def _cat(move: str, allowed: list[str]) -> str:
    return move if move in allowed[:-1] else "Other"


def _fit_logreg(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, c_n: int, l2: float = 3.0) -> tuple[np.ndarray, float, float]:
    d = x_tr.shape[1]

    def fn(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(d, c_n)
        lg = x_tr @ w
        lg = lg - lg.max(axis=1, keepdims=True)
        ex = np.exp(lg)
        pr = ex / ex.sum(axis=1, keepdims=True)
        nll = -np.sum(np.log(np.clip(pr[np.arange(len(y_tr)), y_tr], 1e-12, 1.0)))
        reg = 0.5 * l2 * np.sum(w[1:] ** 2)
        diff = pr
        diff[np.arange(len(y_tr)), y_tr] -= 1.0
        grad = x_tr.T @ diff
        grad[1:] += l2 * w[1:]
        return float((nll + reg) / len(y_tr)), (grad / len(y_tr)).ravel()

    res = minimize(fn, np.zeros(d * c_n), jac=True, method="L-BFGS-B")
    w_hat = res.x.reshape(d, c_n)
    lg_t = x_te @ w_hat
    lg_t = lg_t - lg_t.max(axis=1, keepdims=True)
    pr_t = np.exp(lg_t) / np.exp(lg_t).sum(axis=1, keepdims=True)
    ll = float(-np.mean(np.log(np.clip(pr_t[np.arange(len(y_te)), y_te], 1e-12, 1.0))))
    acc = float(np.mean(np.argmax(pr_t, axis=1) == y_te))
    return w_hat, ll, acc


def build_export(out_path: Path = CACHE_DIR / "match_sim_data.json") -> dict[str, Any]:
    roster = json.loads(ROSTER_FILE.read_text(encoding="utf8"))
    roster_map = {r["username"]: r for r in roster}

    by_player: dict[str, list[GameRecord]] = {}
    for info in roster:
        u = info["username"]
        f = CACHE_DIR / f"{u}.json"
        if f.exists():
            recs = load_records(u, cache_dir=CACHE_DIR)
            if len(recs) >= 40:
                by_player[u] = recs

    players = sorted(by_player.keys(), key=lambda u: roster_map[u]["rank"] or 999)
    p_idx = {p: i for i, p in enumerate(players)}
    n_p = len(players)
    m1_idx = {m: i for i, m in enumerate(M1_MOVES)}
    r1_idx = {m: i for i, m in enumerate(R1_MOVES)}
    res_idx = {r: i for i, r in enumerate(RESULTS)}

    # Split chronologically per player.
    w_tr, w_te, b_tr, b_te = [], [], [], []
    for u in players:
        ws = [r for r in by_player[u] if r.side == "white"]
        bs = [r for r in by_player[u] if r.side == "black"]
        a, b = split_chronological(ws)
        c, d = split_chronological(bs)
        w_tr.extend(a); w_te.extend(b)
        b_tr.extend(c); b_te.extend(d)

    # 1. White Move 1 model: [1, player_onehot, is_bullet, is_rapid, streak_div3, elo_diff_200]
    def enc_w1(recs: list[GameRecord]) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros((len(recs), 1 + n_p + 4), dtype=np.float64)
        y = np.empty(len(recs), dtype=np.int64)
        for i, r in enumerate(recs):
            x[i, 0] = 1.0
            x[i, 1 + p_idx[r.player]] = 1.0
            x[i, 1 + n_p] = 1.0 if r.time_class == "bullet" else 0.0
            x[i, 2 + n_p] = 1.0 if r.time_class == "rapid" else 0.0
            x[i, 3 + n_p] = max(-5.0, min(5.0, float(r.streak_before))) / 3.0
            x[i, 4 + n_p] = max(-3.0, min(3.0, (r.my_elo - r.opp_elo) / 200.0))
            y[i] = m1_idx[_cat(r.moves[0], M1_MOVES)]
        return x, y

    xw_tr, yw_tr = enc_w1(w_tr)
    xw_te, yw_te = enc_w1(w_te)
    W_m1, m1_ll, m1_acc = _fit_logreg(xw_tr, yw_tr, xw_te, yw_te, len(M1_MOVES), l2=3.0)

    # 2. Black Reply 1 model conditioned on White Move 1:
    # [1, player_onehot, m1_onehot(7), is_bullet, is_rapid, streak_div3, elo_diff_200, player_x_m1_onehot(n_p*7)]
    def enc_b1(recs: list[GameRecord]) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros((len(recs), 1 + n_p + len(M1_MOVES) + 4 + n_p * len(M1_MOVES)), dtype=np.float64)
        y = np.empty(len(recs), dtype=np.int64)
        for i, r in enumerate(recs):
            x[i, 0] = 1.0
            x[i, 1 + p_idx[r.player]] = 1.0
            m1 = m1_idx[_cat(r.moves[0], M1_MOVES)]
            x[i, 1 + n_p + m1] = 1.0
            off = 1 + n_p + len(M1_MOVES)
            x[i, off] = 1.0 if r.time_class == "bullet" else 0.0
            x[i, off + 1] = 1.0 if r.time_class == "rapid" else 0.0
            x[i, off + 2] = max(-5.0, min(5.0, float(r.streak_before))) / 3.0
            x[i, off + 3] = max(-3.0, min(3.0, (r.my_elo - r.opp_elo) / 200.0))
            x[i, off + 4 + p_idx[r.player] * len(M1_MOVES) + m1] = 1.0
            y[i] = r1_idx[_cat(r.moves[1], R1_MOVES)]
        return x, y

    xb_tr, yb_tr = enc_b1(b_tr)
    xb_te, yb_te = enc_b1(b_te)
    W_r1, r1_ll, r1_acc = _fit_logreg(xb_tr, yb_tr, xb_te, yb_te, len(R1_MOVES), l2=3.0)

    # 3. Real W/D/L outcome model on White games:
    # [1, white_player_onehot, is_bullet, is_rapid, white_streak_div3, elo_diff_200, m1_onehot(7), r1_onehot(7)]
    # Also train an Elo-only baseline to verify our features improve prediction!
    def enc_wdl(recs: list[GameRecord]) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros((len(recs), 1 + n_p + 4 + len(M1_MOVES) + len(R1_MOVES)), dtype=np.float64)
        y = np.empty(len(recs), dtype=np.int64)
        for i, r in enumerate(recs):
            x[i, 0] = 1.0
            x[i, 1 + p_idx[r.player]] = 1.0
            off = 1 + n_p
            x[i, off] = 1.0 if r.time_class == "bullet" else 0.0
            x[i, off + 1] = 1.0 if r.time_class == "rapid" else 0.0
            x[i, off + 2] = max(-5.0, min(5.0, float(r.streak_before))) / 3.0
            x[i, off + 3] = max(-3.0, min(3.0, (r.my_elo - r.opp_elo) / 200.0))
            off2 = off + 4
            x[i, off2 + m1_idx[_cat(r.moves[0], M1_MOVES)]] = 1.0
            x[i, off2 + len(M1_MOVES) + r1_idx[_cat(r.moves[1], R1_MOVES)]] = 1.0
            y[i] = res_idx[r.result]
        return x, y

    xout_tr, yout_tr = enc_wdl(w_tr)
    xout_te, yout_te = enc_wdl(w_te)
    # Elo-only baseline (intercept + elo_diff_200)
    _, elo_ll, elo_acc = _fit_logreg(
        np.c_[xout_tr[:, 0], xout_tr[:, 1 + n_p + 3]],
        yout_tr,
        np.c_[xout_te[:, 0], xout_te[:, 1 + n_p + 3]],
        yout_te,
        3,
        l2=1.0,
    )
    W_wdl, wdl_ll, wdl_acc = _fit_logreg(xout_tr, yout_tr, xout_te, yout_te, 3, l2=5.0)

    # W/D/L at move 20: the same inputs plus White's clock lead, which is not known before the game.
    def with_clock(x: np.ndarray, recs: list[GameRecord]) -> np.ndarray:
        return np.c_[x, [max(-5.0, min(5.0, r.clock_lead * 10.0)) for r in recs]]

    c_tr = [r for r in w_tr if r.clock_lead is not None]
    c_te = [r for r in w_te if r.clock_lead is not None]
    xc_tr, yc_tr = enc_wdl(c_tr)
    xc_te, yc_te = enc_wdl(c_te)
    _, m20_ll, m20_acc = _fit_logreg(xc_tr, yc_tr, xc_te, yc_te, 3, l2=5.0)
    W_clock, clock_ll, clock_acc = _fit_logreg(with_clock(xc_tr, c_tr), yc_tr, with_clock(xc_te, c_te), yc_te, 3, l2=5.0)

    # 4. Also compute Black's strength residual relative to Elo (so Black identity counts cleanly in W/D/L!).
    # Fit player-only residual on Black games (mean actual score - Elo expected score).
    # Actual score: win=1, draw=0.5, loss=0
    all_games = [r for u in players for r in by_player[u]]
    elo_deltas = []
    scores = []
    for r in all_games:
        sc = 1.0 if r.result == "win" else 0.5 if r.result == "draw" else 0.0
        exp = 1.0 / (1.0 + 10.0 ** ((r.opp_elo - r.my_elo) / 400.0))
        elo_deltas.append(sc - exp)
        scores.append(sc)
    black_adj = {}
    for u in players:
        bs = [r for r in by_player[u] if r.side == "black"]
        diffs = [
            (1.0 if r.result == "win" else 0.5 if r.result == "draw" else 0.0)
            - 1.0 / (1.0 + 10.0 ** ((r.opp_elo - r.my_elo) / 400.0))
            for r in bs
        ]
        # Empirical Bayes shrinkage toward 0 (k=80 pseudo-games).
        black_adj[u] = round(float(np.sum(diffs) / (len(diffs) + 80.0)), 4)

    # 5. Empirical Move 2 follow-up map per player for (m1_cat, r1_cat) -> top 4 White M2 moves.
    m2_map: dict[str, dict[str, list[list[Any]]]] = {}
    for u in players:
        ws = [r for r in by_player[u] if r.side == "white"]
        by_pair: dict[str, Counter] = defaultdict(Counter)
        for r in ws:
            key = f"{_cat(r.moves[0], M1_MOVES)}|{_cat(r.moves[1], R1_MOVES)}"
            by_pair[key][r.moves[2]] += 1
        m2_map[u] = {k: [[m, int(c)] for m, c in cnt.most_common(4)] for k, cnt in by_pair.items() if sum(cnt.values()) >= 3}

    # 6. Head-to-head real records (unordered pair).
    p_set = set(players)
    h2h_seen = set()
    h2h_pairs: dict[str, dict[str, Any]] = {}
    for u in players:
        for r in by_player[u]:
            if r.opponent not in p_set or r.opponent == u:
                continue
            a, b = sorted((u, r.opponent))
            gk = (a, b, r.end_time)
            if gk in h2h_seen:
                continue
            h2h_seen.add(gk)
            pk = f"{a}|{b}"
            if pk not in h2h_pairs:
                h2h_pairs[pk] = {"a": a, "b": b, "aw": 0, "d": 0, "bw": 0, "n": 0, "top": Counter()}
            e = h2h_pairs[pk]
            e["n"] += 1
            e["top"][r.moves[0]] += 1
            if r.result == "draw":
                e["d"] += 1
            elif (r.player == a and r.result == "win") or (r.player == b and r.result == "loss"):
                e["aw"] += 1
            else:
                e["bw"] += 1

    # Player metadata.
    player_meta = []
    for u in players:
        recs = by_player[u]
        elos = {}
        for tc in ("blitz", "bullet", "rapid"):
            vals = [r.my_elo for r in recs if r.time_class == tc]
            if vals:
                elos[tc] = int(round(float(np.mean(vals))))
        fallback_elo = int(round(float(np.mean([r.my_elo for r in recs]))))
        for tc in ("blitz", "bullet", "rapid"):
            elos.setdefault(tc, fallback_elo)
        info = roster_map[u]
        player_meta.append(
            {
                "u": u,
                "name": info["display"],
                "rank": info["rank"],
                "games": len(recs),
                "elo": elos,
                "black_adj": black_adj[u],
            }
        )

    def rmat(m: np.ndarray) -> list[list[float]]:
        return [[round(float(v), 4) for v in row] for row in m]

    payload = {
        "players": player_meta,
        "m1_moves": M1_MOVES,
        "r1_moves": R1_MOVES,
        "eval": {
            "m1": {"train": len(w_tr), "test": len(w_te), "ll": round(m1_ll, 4), "acc": round(m1_acc, 4)},
            "r1": {"train": len(b_tr), "test": len(b_te), "ll": round(r1_ll, 4), "acc": round(r1_acc, 4)},
            "wdl_elo_only": {"ll": round(elo_ll, 4), "acc": round(elo_acc, 4)},
            "wdl_full": {"ll": round(wdl_ll, 4), "acc": round(wdl_acc, 4)},
            "wdl_move20_no_clock": {"train": len(c_tr), "test": len(c_te), "ll": round(m20_ll, 4), "acc": round(m20_acc, 4)},
            "wdl_move20_clock": {"train": len(c_tr), "test": len(c_te), "ll": round(clock_ll, 4), "acc": round(clock_acc, 4)},
            "total_games": sum(len(by_player[u]) for u in players),
            "h2h_games": len(h2h_seen),
        },
        "W_m1": rmat(W_m1),
        "W_r1": rmat(W_r1),
        "W_wdl": rmat(W_wdl),
        "W_wdl_clock": rmat(W_clock),
        "m2_map": m2_map,
        "h2h": {k: {"a": v["a"], "b": v["b"], "aw": v["aw"], "d": v["d"], "bw": v["bw"], "n": v["n"], "top": v["top"].most_common(3)} for k, v in h2h_pairs.items()},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf8")
    return payload


if __name__ == "__main__":
    p = build_export()
    print("WROTE .local/chess/match_sim_data.json", len(json.dumps(p)), "bytes")
    print("EVAL:", json.dumps(p["eval"], indent=2))
