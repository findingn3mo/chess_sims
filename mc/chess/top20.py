"""Fetch and analyze the Chess.com Top 20 Blitz players (real public archives).

Stores all raw JSON archives under gitignored `.local/chess/`.

Usage:
    python -m mc.chess.top20 fetch --limit 20 --months 8 --max-games 1200
    python -m mc.chess.top20 analyze --out .local/chess/top20_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .fit import CACHE_DIR, HEADERS, GameRecord, fetch_user_archives, load_records, split_chronological

LEADERBOARD_URL = "https://api.chess.com/pub/leaderboards"
ROSTER_FILE = CACHE_DIR / "top20_roster.json"


def _get_json(url: str, timeout: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf8"))


def fetch_top20(limit: int = 20, months: int = 8, max_games: int = 1200, cache_dir: Path = CACHE_DIR) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    lb = _get_json(LEADERBOARD_URL)
    blitz = lb.get("live_blitz", [])[:limit]
    roster = []
    seen = set()
    for rank, entry in enumerate(blitz, 1):
        user = entry["username"].lower()
        seen.add(user)
        roster.append(
            {
                "rank": rank,
                "username": user,
                "display": entry.get("name") or entry["username"],
                "title": entry.get("title", ""),
                "score": entry.get("score", 0),
                "country": (entry.get("country") or "").rsplit("/", 1)[-1],
            }
        )
    # Ensure Magnus and Hikaru are always included for continuity.
    for must in ("magnuscarlsen", "hikaru"):
        if must not in seen:
            roster.append({"rank": 0, "username": must, "display": must, "title": "GM", "score": 0, "country": ""})

    ROSTER_FILE.write_text(json.dumps(roster, indent=2), encoding="utf8")
    print(f"Leaderboard loaded: {len(roster)} players.", flush=True)

    for info in roster:
        user = info["username"]
        path = cache_dir / f"{user}.json"
        if path.exists() and path.stat().st_size > 1000:
            print(f"  [cached] #{info['rank']:2d} {user} ({path.stat().st_size // 1024} KB)", flush=True)
            continue
        for attempt in range(2):
            try:
                print(f"  [fetch ] #{info['rank']:2d} {user} ...", flush=True)
                fetch_user_archives(user, months=months, max_games=max_games, cache_dir=cache_dir)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
                print(f"    retry {attempt + 1} for {user}: {exc}", flush=True)
                time.sleep(1.5)
        time.sleep(0.25)
    return roster


def _fit_multi_player(
    train_recs: list[GameRecord],
    test_recs: list[GameRecord],
    players: list[str],
    ply: int,
    top_k: int = 6,
    l2: float = 3.0,
    cond_m1: bool = False,
) -> dict[str, Any]:
    p_idx = {p: i for i, p in enumerate(players)}
    n_p = len(players)
    counts = Counter(r.moves[ply] for r in train_recs)
    labels = [m for m, _ in counts.most_common(top_k)]
    other = "Other"
    if any(r.moves[ply] not in labels for r in train_recs):
        labels.append(other)
    lbl_idx = {lbl: i for i, lbl in enumerate(labels)}
    c_n = len(labels)

    m1_labels: list[str] = []
    m1_idx: dict[str, int] = {}
    if cond_m1 and ply >= 1:
        m1_counts = Counter(r.moves[0] for r in train_recs)
        m1_labels = [m for m, _ in m1_counts.most_common(6)] + [other]
        m1_idx = {m: i for i, m in enumerate(m1_labels)}
    n_m1 = len(m1_labels)

    # Features: [intercept, player_oh(n_p), ctx(4), (m1_oh(n_m1), player_x_m1_oh(n_p*n_m1))]
    base_d = 1 + n_p + 4
    d = base_d + (n_m1 + n_p * n_m1 if n_m1 else 0)

    def encode(recs: list[GameRecord]) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros((len(recs), d), dtype=np.float64)
        y = np.empty(len(recs), dtype=np.int64)
        for i, r in enumerate(recs):
            x[i, 0] = 1.0
            pi = p_idx[r.player]
            x[i, 1 + pi] = 1.0
            x[i, 1 + n_p] = 1.0 if r.time_class == "bullet" else 0.0
            x[i, 2 + n_p] = 1.0 if r.time_class == "rapid" else 0.0
            x[i, 3 + n_p] = max(-5.0, min(5.0, float(r.streak_before))) / 3.0
            x[i, 4 + n_p] = max(-3.0, min(3.0, (r.my_elo - r.opp_elo) / 200.0))
            if n_m1:
                mi = m1_idx.get(r.moves[0], m1_idx[other])
                x[i, base_d + mi] = 1.0
                x[i, base_d + n_m1 + pi * n_m1 + mi] = 1.0
            mv_ply = r.moves[ply]
            y[i] = lbl_idx[mv_ply] if mv_ply in lbl_idx else lbl_idx[other]
        return x, y

    x_tr, y_tr = encode(train_recs)
    x_te, y_te = encode(test_recs)

    uniform_ll = math.log(c_n)
    emp_counts = np.bincount(y_tr, minlength=c_n).astype(np.float64) + 1.0
    emp_p = emp_counts / emp_counts.sum()
    global_ll = float(-np.mean(np.log(emp_p[y_te])))
    global_acc = float(np.mean(y_te == int(np.argmax(emp_p))))

    def solve(x_mat: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, float, float]:
        cols = x_mat.shape[1]

        def fn(flat: np.ndarray) -> tuple[float, np.ndarray]:
            w = flat.reshape(cols, c_n)
            lg = x_mat @ w
            lg = lg - lg.max(axis=1, keepdims=True)
            ex = np.exp(lg)
            pr = ex / ex.sum(axis=1, keepdims=True)
            nll = -np.sum(np.log(np.clip(pr[np.arange(len(y_tr)), y_tr], 1e-12, 1.0)))
            reg = 0.5 * l2 * np.sum(w[1:] ** 2)
            diff = pr
            diff[np.arange(len(y_tr)), y_tr] -= 1.0
            grad = x_mat.T @ diff
            grad[1:] += l2 * w[1:]
            return float((nll + reg) / len(y_tr)), (grad / len(y_tr)).ravel()

        res = minimize(fn, np.zeros(cols * c_n), jac=True, method="L-BFGS-B")
        w_hat = res.x.reshape(cols, c_n)
        lg_t = x_test @ w_hat
        lg_t = lg_t - lg_t.max(axis=1, keepdims=True)
        pr_t = np.exp(lg_t) / np.exp(lg_t).sum(axis=1, keepdims=True)
        ll = float(-np.mean(np.log(np.clip(pr_t[np.arange(len(y_te)), y_te], 1e-12, 1.0))))
        acc = float(np.mean(np.argmax(pr_t, axis=1) == y_te))
        return w_hat, ll, acc

    # Ablation: player-only vs additive (player+ctx+m1) vs full (+ player x m1).
    _, p_ll, p_acc = solve(x_tr[:, : 1 + n_p], x_te[:, : 1 + n_p])
    add_ll, add_acc = None, None
    if n_m1:
        _, add_ll, add_acc = solve(x_tr[:, : base_d + n_m1], x_te[:, : base_d + n_m1])
    w_full, full_ll, full_acc = solve(x_tr, x_te)

    # Extract blitz neutral predictions per player (conditioned on most common M1 when cond_m1=True).
    def pred_vec(player: str, tc: str = "blitz", streak: float = 0.0, elo_diff: float = 0.0, m1_move: str | None = None) -> dict[str, float]:
        xv = np.zeros((1, d), dtype=np.float64)
        xv[0, 0] = 1.0
        pi = p_idx[player]
        xv[0, 1 + pi] = 1.0
        if tc == "bullet":
            xv[0, 1 + n_p] = 1.0
        elif tc == "rapid":
            xv[0, 2 + n_p] = 1.0
        xv[0, 3 + n_p] = streak / 3.0
        xv[0, 4 + n_p] = elo_diff / 200.0
        if n_m1:
            use_m1 = m1_move or m1_labels[0]
            mi = m1_idx.get(use_m1, m1_idx[other])
            xv[0, base_d + mi] = 1.0
            xv[0, base_d + n_m1 + pi * n_m1 + mi] = 1.0
        lg = (xv @ w_full)[0]
        lg = lg - lg.max()
        pr = np.exp(lg) / np.exp(lg).sum()
        return {lbl: float(pr[i]) for i, lbl in enumerate(labels)}

    ctx_names = ["is_bullet", "is_rapid", "streak_div3", "elo_diff_200"]
    ctx_weights = {
        lbl: {cn: round(float(w_full[1 + n_p + ci, li]), 4) for ci, cn in enumerate(ctx_names)}
        for li, lbl in enumerate(labels)
    }

    out = {
        "ply": ply + 1,
        "labels": labels,
        "n_train": len(train_recs),
        "n_test": len(test_recs),
        "uniform_ll": round(uniform_ll, 4),
        "global_ll": round(global_ll, 4),
        "global_acc": round(global_acc, 4),
        "player_only_ll": round(p_ll, 4),
        "player_only_acc": round(p_acc, 4),
        "full_ll": round(full_ll, 4),
        "full_acc": round(full_acc, 4),
        "ctx_weights": ctx_weights,
        "per_player_blitz": {p: {k: round(v, 4) for k, v in pred_vec(p, "blitz").items()} for p in players},
        "per_player_bullet": {p: {k: round(v, 4) for k, v in pred_vec(p, "bullet").items()} for p in players},
    }
    if n_m1 and add_ll is not None and add_acc is not None:
        out["m1_labels"] = m1_labels
        out["additive_m1_ll"] = round(add_ll, 4)
        out["additive_m1_acc"] = round(add_acc, 4)
    return out


def analyze_top20(out_path: Path = CACHE_DIR / "top20_summary.json", cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    roster = json.loads(ROSTER_FILE.read_text(encoding="utf8"))
    roster_map = {r["username"]: r for r in roster}

    by_player: dict[str, list[GameRecord]] = {}
    for info in roster:
        u = info["username"]
        f = cache_dir / f"{u}.json"
        if not f.exists():
            continue
        recs = load_records(u, cache_dir=cache_dir)
        if len(recs) >= 40:
            by_player[u] = recs

    players = sorted(by_player.keys(), key=lambda u: roster_map[u]["rank"] or 999)
    player_set = set(players)

    # Chronological 75/25 split per player.
    w_tr, w_te, b_tr, b_te = [], [], [], []
    for u in players:
        ws = [r for r in by_player[u] if r.side == "white"]
        bs = [r for r in by_player[u] if r.side == "black"]
        a, b = split_chronological(ws)
        c, d = split_chronological(bs)
        w_tr.extend(a); w_te.extend(b)
        b_tr.extend(c); b_te.extend(d)

    fit_w = _fit_multi_player(w_tr, w_te, players, ply=0, top_k=6, l2=3.0, cond_m1=False)
    fit_b = _fit_multi_player(b_tr, b_te, players, ply=1, top_k=6, l2=3.0, cond_m1=True)

    # Per-player summary stats + raw reply maps for interactive pairwise lookup.
    player_stats = []
    pca_rows = []
    style_moves_w = ["e4", "d4", "c4", "Nf3", "b3", "g3"]
    style_moves_b = ["c5", "e5", "Nf6", "d5", "g6", "e6"]

    reply_map: dict[str, dict[str, dict[str, int]]] = {}  # player -> m1 -> {reply: count}
    m2_map: dict[str, dict[str, dict[str, int]]] = {}     # player -> "m1|m2" -> {m3: count}

    for u in players:
        recs = by_player[u]
        ws = [r for r in recs if r.side == "white"]
        bs = [r for r in recs if r.side == "black"]
        tc = Counter(r.time_class for r in recs)
        res = Counter(r.result for r in recs)
        wc = Counter(r.moves[0] for r in ws)
        bc = Counter(r.moves[1] for r in bs)
        # Sideline / bold rate: White non-(e4,d4,c4,Nf3) or Black g6/b6/d6/f5/etc.
        sideline_w = 1.0 - sum(wc[m] for m in ("e4", "d4", "c4", "Nf3")) / max(1, len(ws))
        # Streak reactivity: e4 share on win streak >=2 minus lose streak <=-1 (White).
        ws_win = [r for r in ws if r.streak_before >= 2]
        ws_los = [r for r in ws if r.streak_before <= -1]
        e4_win = sum(r.moves[0] == "e4" for r in ws_win) / len(ws_win) if len(ws_win) >= 10 else None
        e4_los = sum(r.moves[0] == "e4" for r in ws_los) / len(ws_los) if len(ws_los) >= 10 else None

        vec = [wc[m] / max(1, len(ws)) for m in style_moves_w] + [bc[m] / max(1, len(bs)) for m in style_moves_b]
        pca_rows.append(vec)

        rm: dict[str, Counter] = defaultdict(Counter)
        for r in bs:
            rm[r.moves[0]][r.moves[1]] += 1
        reply_map[u] = {m1: dict(cnt.most_common(5)) for m1, cnt in rm.items() if sum(cnt.values()) >= 5}

        mm: dict[str, Counter] = defaultdict(Counter)
        for r in ws:
            mm[f"{r.moves[0]}|{r.moves[1]}"][r.moves[2]] += 1
        m2_map[u] = {k: dict(cnt.most_common(4)) for k, cnt in mm.items() if sum(cnt.values()) >= 5}

        info = roster_map[u]
        blitz_elo = [r.my_elo for r in recs if r.time_class == "blitz"]
        player_stats.append(
            {
                "username": u,
                "display": info["display"],
                "title": info["title"],
                "rank": info["rank"],
                "country": info["country"],
                "games": len(recs),
                "white_games": len(ws),
                "black_games": len(bs),
                "by_tc": dict(tc),
                "avg_blitz_elo": round(float(np.mean(blitz_elo)), 0) if blitz_elo else None,
                "win_rate": round(res["win"] / len(recs), 4),
                "draw_rate": round(res["draw"] / len(recs), 4),
                "loss_rate": round(res["loss"] / len(recs), 4),
                "sideline_rate_w": round(sideline_w, 4),
                "top_w": wc.most_common(4),
                "top_b": bc.most_common(4),
                "e4_win_minus_lose": round(e4_win - e4_los, 4) if (e4_win is not None and e4_los is not None) else None,
            }
        )

    # 2D PCA over centered opening-style vectors for all players.
    mat = np.asarray(pca_rows, dtype=np.float64)
    centered = mat - mat.mean(axis=0, keepdims=True)
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    ev_ratio = (svals[:2] ** 2) / max(1e-12, float(np.sum(svals ** 2)))
    for i, ps in enumerate(player_stats):
        ps["pca_x"] = round(float(coords[i, 0]), 4)
        ps["pca_y"] = round(float(coords[i, 1]), 4)
    pca_axes = {
        "var_explained": [round(float(ev_ratio[0]), 3), round(float(ev_ratio[1]), 3)],
        "pc1_top": sorted(zip(style_moves_w + [f"...{m}" for m in style_moves_b], vt[0].tolist()), key=lambda x: -abs(x[1]))[:4],
        "pc2_top": sorted(zip(style_moves_w + [f"...{m}" for m in style_moves_b], vt[1].tolist()), key=lambda x: -abs(x[1]))[:4],
    }

    # Real head-to-head matrix among players in our roster (deduplicated by unordered pair + timestamp).
    h2h_seen = set()
    h2h_pairs: dict[str, dict[str, Any]] = {}
    for u in players:
        for r in by_player[u]:
            if r.opponent not in player_set or r.opponent == u:
                continue
            a, b = sorted((u, r.opponent))
            gk = (a, b, r.end_time)
            if gk in h2h_seen:
                continue
            h2h_seen.add(gk)
            pkey = f"{a}|{b}"
            if pkey not in h2h_pairs:
                h2h_pairs[pkey] = {"a": a, "b": b, "a_win": 0, "draw": 0, "b_win": 0, "n": 0, "openings": Counter()}
            entry = h2h_pairs[pkey]
            entry["n"] += 1
            entry["openings"][r.moves[0]] += 1
            if r.result == "draw":
                entry["draw"] += 1
            elif (r.player == a and r.result == "win") or (r.player == b and r.result == "loss"):
                entry["a_win"] += 1
            else:
                entry["b_win"] += 1

    h2h_list = [
        {**{k: v for k, v in e.items() if k != "openings"}, "top_openings": e["openings"].most_common(3)}
        for e in sorted(h2h_pairs.values(), key=lambda x: -x["n"])
    ]

    summary = {
        "total_games": sum(len(by_player[u]) for u in players),
        "num_players": len(players),
        "h2h_total_games": len(h2h_seen),
        "players": player_stats,
        "pca_axes": pca_axes,
        "fit_white_m1": fit_w,
        "fit_black_m1": fit_b,
        "h2h": h2h_list,
        "reply_map": reply_map,
        "m2_map": m2_map,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description="Top-20 Chess.com player fetcher & style analyzer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("fetch")
    p_f.add_argument("--limit", type=int, default=20)
    p_f.add_argument("--months", type=int, default=8)
    p_f.add_argument("--max-games", type=int, default=1200)

    p_a = sub.add_parser("analyze")
    p_a.add_argument("--out", default=".local/chess/top20_summary.json")
    p_a.add_argument("--cache-dir", default=str(CACHE_DIR))

    args = parser.parse_args()
    if args.cmd == "fetch":
        fetch_top20(limit=args.limit, months=args.months, max_games=args.max_games)
    else:
        cdir = Path(args.cache_dir)
        global ROSTER_FILE
        ROSTER_FILE = cdir / "top20_roster.json"
        s = analyze_top20(Path(args.out), cache_dir=cdir)
        print(f"=== TOP {s['num_players']} CHESS.COM PLAYERS — {s['total_games']:,} REAL RATED GAMES ({s['h2h_total_games']} H2H) ===")
        for label in ("fit_white_m1", "fit_black_m1"):
            f = s[label]
            print(f"\n[{label}] train={f['n_train']:,}  held-out test={f['n_test']:,}")
            print(f"  Uniform:      LL={f['uniform_ll']:.4f}")
            print(f"  Global freq:  LL={f['global_ll']:.4f}  acc={f['global_acc']*100:.1f}%")
            print(f"  Player-only:  LL={f['player_only_ll']:.4f}  acc={f['player_only_acc']*100:.1f}%")
            if "additive_m1_ll" in f:
                print(f"  Additive +M1: LL={f['additive_m1_ll']:.4f}  acc={f['additive_m1_acc']*100:.1f}%")
            print(f"  Full model:   LL={f['full_ll']:.4f}  acc={f['full_acc']*100:.1f}%")
        print("\nTop 10 Head-to-Head Pairs in sample:")
        for e in s["h2h"][:10]:
            print(f"  {e['a']:16s} vs {e['b']:16s}  n={e['n']:3d}  ({e['a_win']}-{e['draw']}-{e['b_win']})  open={e['top_openings']}")
        print("\nPlayer styles (ranked):")
        for p in s["players"]:
            tw = p["top_w"][0] if p["top_w"] else ("?", 0)
            tb = p["top_b"][0] if p["top_b"] else ("?", 0)
            print(f"  #{p['rank']:2d} {p['username']:18s} n={p['games']:4d} W={p['win_rate']*100:4.1f}%  topW={tw[0]:4s} topB={tb[0]:4s}  side={p['sideline_rate_w']*100:4.1f}%  pca=({p['pca_x']:+.2f},{p['pca_y']:+.2f})")


if __name__ == "__main__":
    main()
