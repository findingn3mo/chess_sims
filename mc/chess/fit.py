"""Fetch public Chess.com games and fit real player/context move-choice models.

Stores raw public game archives strictly under gitignored `.local/chess/`.
Evaluates fitted trait + context models chronologically (75% train / 25% held-out
test) against global-frequency and uniform baselines.

Usage:
    python -m mc.chess.fit fetch --users magnuscarlsen hikaru --months 12
    python -m mc.chess.fit fit --users magnuscarlsen hikaru --out .local/chess/fitted_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .adapters import parse_pgn_games

CACHE_DIR = Path(".local/chess")
HEADERS = {"User-Agent": "chess_sims/0.1"}


@dataclass
class GameRecord:
    player: str
    end_time: int
    time_class: str  # "bullet", "blitz", "rapid", "daily"
    side: str        # "white" or "black"
    my_elo: int
    opp_elo: int
    result: str      # "win", "draw", "loss"
    streak_before: int
    moves: list[str]
    opponent: str
    clock_lead: float | None  # share of the starting time ahead of the opponent after move 20


def _get_json(url: str, timeout: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf8"))


def fetch_user_archives(username: str, months: int = 12, max_games: int = 4000, cache_dir: Path = CACHE_DIR) -> Path:
    """Download recent monthly Chess.com public game archives into .local/chess/."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    user = username.lower()
    idx_url = f"https://api.chess.com/pub/player/{user}/games/archives"
    archives = _get_json(idx_url).get("archives", [])
    chosen = archives[-months:] if months > 0 else archives
    collected: list[dict[str, Any]] = []
    # Fetch newest first so max_games captures the most recent games.
    for url in reversed(chosen):
        data = _get_json(url)
        games = data.get("games", [])
        collected.extend(games)
        print(f"  [{user}] {url.rsplit('/', 2)[-2]}/{url.rsplit('/', 1)[-1]}: {len(games)} games (total {len(collected)})", flush=True)
        if len(collected) >= max_games:
            break
        time.sleep(0.2)
    collected.sort(key=lambda g: g.get("end_time", 0))
    if max_games and len(collected) > max_games:
        collected = collected[-max_games:]
    out_path = cache_dir / f"{user}.json"
    out_path.write_text(json.dumps(collected), encoding="utf8")
    return out_path


def _result_for_side(raw_result: str) -> str:
    if raw_result == "win":
        return "win"
    if raw_result in {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}:
        return "draw"
    return "loss"


def _clock_lead(clocks: list[float], side: str, time_control: str) -> float | None:
    if len(clocks) < 40:
        return None
    lead = (clocks[38] - clocks[39]) / float(time_control.split("+")[0])
    return lead if side == "white" else -lead


def load_records(username: str, cache_dir: Path = CACHE_DIR, min_plies: int = 6) -> list[GameRecord]:
    """Parse cached Chess.com JSON into chronological GameRecord list with running streaks."""
    user = username.lower()
    raw_games = json.loads((cache_dir / f"{user}.json").read_text(encoding="utf8"))
    raw_games.sort(key=lambda g: g.get("end_time", 0))

    records: list[GameRecord] = []
    streak = 0  # positive = consecutive wins, negative = consecutive losses
    last_rating: dict[str, int] = {}
    for g in raw_games:
        if g.get("rules") != "chess" or not g.get("rated", True):
            continue
        tc = g.get("time_class", "")
        if tc not in {"bullet", "blitz", "rapid"}:
            continue
        w_info = g.get("white", {})
        b_info = g.get("black", {})
        if w_info.get("username", "").lower() == user:
            side, me, opp = "white", w_info, b_info
        elif b_info.get("username", "").lower() == user:
            side, me, opp = "black", b_info, w_info
        else:
            continue
        # Chess.com stores post-game ratings, so the pre-game rating is the one left by the previous game.
        rating_after = int(me.get("rating", 0))
        rating_before = last_rating.get(tc)
        last_rating[tc] = rating_after
        pgn = g.get("pgn") or ""
        if not pgn:
            continue
        parsed = parse_pgn_games(pgn)
        if not parsed or len(parsed[0].moves) < min_plies:
            continue
        res = _result_for_side(me.get("result", ""))
        if rating_before is not None:
            records.append(
                GameRecord(
                    player=user,
                    end_time=int(g.get("end_time", 0)),
                    time_class=tc,
                    side=side,
                    my_elo=rating_before,
                    # The opponent's rating moves by the same amount in the other direction.
                    opp_elo=int(opp.get("rating", 0)) + rating_after - rating_before,
                    result=res,
                    streak_before=streak,
                    moves=parsed[0].moves[:8],
                    opponent=opp.get("username", "").lower(),
                    clock_lead=_clock_lead(parsed[0].clocks, side, g["time_control"]),
                )
            )
        # Update running streak after recording streak_before.
        if res == "win":
            streak = streak + 1 if streak > 0 else 1
        elif res == "loss":
            streak = streak - 1 if streak < 0 else -1
        else:
            streak = 0
    return records


def _features(rec: GameRecord) -> np.ndarray:
    """Context + player style feature vector:
    [intercept, is_magnus, is_bullet, is_rapid, streak_clipped, elo_diff_200]
    (Reference category: Hikaru, Blitz, neutral streak, equal Elo.)
    """
    return np.array(
        [
            1.0,
            1.0 if rec.player == "magnuscarlsen" else 0.0,
            1.0 if rec.time_class == "bullet" else 0.0,
            1.0 if rec.time_class == "rapid" else 0.0,
            max(-5.0, min(5.0, float(rec.streak_before))) / 3.0,
            max(-3.0, min(3.0, (rec.my_elo - rec.opp_elo) / 200.0)),
        ],
        dtype=np.float64,
    )


FEATURE_NAMES = ["intercept", "is_magnus", "is_bullet", "is_rapid", "streak_div3", "elo_diff_200"]


def fit_multinomial(
    train_recs: list[GameRecord],
    test_recs: list[GameRecord],
    ply: int,
    top_k: int = 5,
    l2: float = 2.0,
) -> dict[str, Any]:
    """Fit L2-regularized multinomial logistic regression at `ply` (0-indexed).

    For ply >= 1 (Black Reply 1), conditions on White's first move (`m1_onehot`)
    plus a `is_magnus x m1` interaction block so each player's reply repertoire
    against 1.e4 vs 1.d4 stays separate (matching PR #1 in export_match_sim.py).
    Groups moves outside `top_k` into "Other". Evaluates held-out log loss and
    top-1 accuracy against uniform and pooled global-frequency baselines.
    """
    counts = Counter(r.moves[ply] for r in train_recs)
    labels = [m for m, _ in counts.most_common(top_k)]
    other = "Other"
    if any(r.moves[ply] not in labels for r in train_recs):
        labels.append(other)
    lbl_idx = {lbl: i for i, lbl in enumerate(labels)}
    c_n = len(labels)

    m1_labels: list[str] = []
    m1_idx: dict[str, int] = {}
    if ply >= 1:
        m1_counts = Counter(r.moves[0] for r in train_recs)
        m1_labels = [m for m, _ in m1_counts.most_common(6)] + [other]
        m1_idx = {m: i for i, m in enumerate(m1_labels)}
    n_m1 = len(m1_labels)
    feat_names = list(FEATURE_NAMES)
    if n_m1:
        feat_names += [f"m1_{m}" for m in m1_labels] + [f"magnus_x_m1_{m}" for m in m1_labels]

    def encode(recs: list[GameRecord]) -> tuple[np.ndarray, np.ndarray]:
        base = np.stack([_features(r) for r in recs], axis=0)
        if n_m1:
            inter = np.zeros((len(recs), 2 * n_m1), dtype=np.float64)
            for i, r in enumerate(recs):
                mi = m1_idx.get(r.moves[0], m1_idx[other])
                inter[i, mi] = 1.0
                if r.player == "magnuscarlsen":
                    inter[i, n_m1 + mi] = 1.0
            x = np.c_[base, inter]
        else:
            x = base
        y = np.array([lbl_idx[r.moves[ply]] if r.moves[ply] in lbl_idx else lbl_idx[other] for r in recs], dtype=np.int64)
        return x, y

    x_tr, y_tr = encode(train_recs)
    x_te, y_te = encode(test_recs)
    d = x_tr.shape[1]

    # Baselines on test set.
    uniform_ll = math.log(c_n)
    emp_counts = np.bincount(y_tr, minlength=c_n).astype(np.float64) + 1.0
    emp_p = emp_counts / emp_counts.sum()
    global_ll = float(-np.mean(np.log(emp_p[y_te])))
    global_acc = float(np.mean(y_te == int(np.argmax(emp_p))))

    # Optimize W of shape [d, c_n] (do not penalize intercept row 0).
    def loss_and_grad(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(d, c_n)
        logits = x_tr @ w
        logits = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / ex.sum(axis=1, keepdims=True)
        nll = -np.sum(np.log(np.clip(probs[np.arange(len(y_tr)), y_tr], 1e-12, 1.0)))
        reg = 0.5 * l2 * np.sum(w[1:] ** 2)
        diff = probs
        diff[np.arange(len(y_tr)), y_tr] -= 1.0
        grad = x_tr.T @ diff
        grad[1:] += l2 * w[1:]
        return float((nll + reg) / len(y_tr)), (grad / len(y_tr)).ravel()

    res = minimize(loss_and_grad, np.zeros(d * c_n), jac=True, method="L-BFGS-B")
    w_hat = res.x.reshape(d, c_n)

    def predict(x: np.ndarray) -> np.ndarray:
        lg = x @ w_hat
        lg = lg - lg.max(axis=1, keepdims=True)
        ex = np.exp(lg)
        return ex / ex.sum(axis=1, keepdims=True)

    p_te = predict(x_te)
    model_ll = float(-np.mean(np.log(np.clip(p_te[np.arange(len(y_te)), y_te], 1e-12, 1.0))))
    model_acc = float(np.mean(np.argmax(p_te, axis=1) == y_te))

    # Player-specific predicted distributions in Blitz (neutral streak, equal Elo).
    def make_vec(is_mag: float, is_bul: float = 0.0, streak: float = 0.0, m1_move: str | None = None) -> np.ndarray:
        base = np.array([[1.0, is_mag, is_bul, 0.0, streak, 0.0]], dtype=np.float64)
        if not n_m1:
            return base
        inter = np.zeros((1, 2 * n_m1), dtype=np.float64)
        mi = m1_idx.get(m1_move or m1_labels[0], m1_idx[other])
        inter[0, mi] = 1.0
        if is_mag > 0.5:
            inter[0, n_m1 + mi] = 1.0
        return np.c_[base, inter]

    p_mag = predict(make_vec(1.0))[0]
    p_hik = predict(make_vec(0.0))[0]

    # Compare vs. a player-only model (ablation: does time control + streak add signal?)
    x_tr_p = x_tr[:, :2]
    x_te_p = x_te[:, :2]

    def loss_p(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(2, c_n)
        logits = x_tr_p @ w
        logits = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / ex.sum(axis=1, keepdims=True)
        nll = -np.sum(np.log(np.clip(probs[np.arange(len(y_tr)), y_tr], 1e-12, 1.0)))
        reg = 0.5 * l2 * np.sum(w[1:] ** 2)
        diff = probs
        diff[np.arange(len(y_tr)), y_tr] -= 1.0
        grad = x_tr_p.T @ diff
        grad[1:] += l2 * w[1:]
        return float((nll + reg) / len(y_tr)), (grad / len(y_tr)).ravel()

    res_p = minimize(loss_p, np.zeros(2 * c_n), jac=True, method="L-BFGS-B")
    wp = res_p.x.reshape(2, c_n)
    lg_p = x_te_p @ wp
    lg_p = lg_p - lg_p.max(axis=1, keepdims=True)
    p_te_p = np.exp(lg_p) / np.exp(lg_p).sum(axis=1, keepdims=True)
    player_only_ll = float(-np.mean(np.log(np.clip(p_te_p[np.arange(len(y_te)), y_te], 1e-12, 1.0))))
    player_only_acc = float(np.mean(np.argmax(p_te_p, axis=1) == y_te))

    return {
        "ply": ply + 1,
        "labels": labels,
        "n_train": len(train_recs),
        "n_test": len(test_recs),
        "uniform_ll": uniform_ll,
        "global_ll": global_ll,
        "global_acc": global_acc,
        "player_only_ll": player_only_ll,
        "player_only_acc": player_only_acc,
        "model_ll": model_ll,
        "model_acc": model_acc,
        "magnus_blitz_probs": {lbl: float(p_mag[i]) for i, lbl in enumerate(labels)},
        "hikaru_blitz_probs": {lbl: float(p_hik[i]) for i, lbl in enumerate(labels)},
        "weights": {
            lbl: {fn: float(w_hat[fi, ci]) for fi, fn in enumerate(feat_names)}
            for ci, lbl in enumerate(labels)
        },
        "context_shift": {
            "magnus_bullet": {lbl: float(predict(make_vec(1.0, 1.0, 0.0))[0, i]) for i, lbl in enumerate(labels)},
            "magnus_blitz_lose2": {lbl: float(predict(make_vec(1.0, 0.0, -2.0 / 3.0))[0, i]) for i, lbl in enumerate(labels)},
            "magnus_blitz_win3": {lbl: float(predict(make_vec(1.0, 0.0, 1.0))[0, i]) for i, lbl in enumerate(labels)},
            "hikaru_bullet": {lbl: float(predict(make_vec(0.0, 1.0, 0.0))[0, i]) for i, lbl in enumerate(labels)},
            "hikaru_blitz_lose2": {lbl: float(predict(make_vec(0.0, 0.0, -2.0 / 3.0))[0, i]) for i, lbl in enumerate(labels)},
            "hikaru_blitz_win3": {lbl: float(predict(make_vec(0.0, 0.0, 1.0))[0, i]) for i, lbl in enumerate(labels)},
        },
    }


def empirical_tree(white_recs: list[GameRecord], black_recs: list[GameRecord], top_l1: int = 4, top_l2: int = 3, top_l3: int = 2) -> dict[str, Any]:
    """Build real empirical 3-ply House-of-Cards tree combining:
      Ply 1: Magnus's real White Move 1 games
      Ply 2: Hikaru's real Black Reply 1 games (conditioned on Move 1)
      Ply 3: Magnus's real White Move 2 games (conditioned on Move 1 -> Reply 1)
    Also reports real White win/draw/loss rates from Magnus's games at each node!
    """
    n_w = len(white_recs)
    c1 = Counter(r.moves[0] for r in white_recs)
    res1: dict[str, Counter] = defaultdict(Counter)
    for r in white_recs:
        res1[r.moves[0]][r.result] += 1

    # Also compute Hikaru's empirical replies for each Move 1.
    b_by_m1: dict[str, list[GameRecord]] = defaultdict(list)
    for r in black_recs:
        b_by_m1[r.moves[0]].append(r)

    # Magnus's Move 2 for each (Move 1, Reply 1).
    w_by_m12: dict[tuple[str, str], list[GameRecord]] = defaultdict(list)
    for r in white_recs:
        w_by_m12[(r.moves[0], r.moves[1])].append(r)

    def wdl_dict(cnt: Counter) -> dict[str, float]:
        tot = sum(cnt.values())
        if tot == 0:
            return {"win": 0.0, "draw": 0.0, "loss": 0.0}
        return {k: cnt[k] / tot for k in ("win", "draw", "loss")}

    nodes = []
    for m1, cnt1 in c1.most_common(top_l1):
        p1 = cnt1 / n_w
        b_list = b_by_m1[m1]
        c2 = Counter(r.moves[1] for r in b_list)
        n_b = len(b_list)
        ch2 = []
        for m2, cnt2 in c2.most_common(top_l2):
            cond2 = cnt2 / n_b if n_b else 0.0
            cum2 = p1 * cond2
            w_list = w_by_m12[(m1, m2)]
            c3 = Counter(r.moves[2] for r in w_list)
            res3: dict[str, Counter] = defaultdict(Counter)
            for r in w_list:
                res3[r.moves[2]][r.result] += 1
            n_w2 = len(w_list)
            ch3 = []
            for m3, cnt3 in c3.most_common(top_l3):
                cond3 = cnt3 / n_w2 if n_w2 else 0.0
                ch3.append(
                    {
                        "move": m3,
                        "count": cnt3,
                        "parent_n": n_w2,
                        "cond": cond3,
                        "cum": cum2 * cond3,
                        "wdl": wdl_dict(res3[m3]),
                    }
                )
            ch2.append(
                {
                    "move": m2,
                    "count": cnt2,
                    "parent_n": n_b,
                    "cond": cond2,
                    "cum": cum2,
                    "children": ch3,
                }
            )
        nodes.append(
            {
                "move": m1,
                "count": cnt1,
                "parent_n": n_w,
                "cond": p1,
                "cum": p1,
                "wdl": wdl_dict(res1[m1]),
                "children": ch2,
            }
        )
    return {"white_games": n_w, "black_games": len(black_recs), "children": nodes}


def head_to_head_stats(mag_recs: list[GameRecord]) -> dict[str, Any]:
    h2h = [r for r in mag_recs if r.opponent == "hikaru"]
    by_tc: dict[str, dict[str, int]] = defaultdict(lambda: {"win": 0, "draw": 0, "loss": 0, "n": 0})
    for r in h2h:
        by_tc[r.time_class][r.result] += 1
        by_tc[r.time_class]["n"] += 1
    return {"total": len(h2h), "by_tc": dict(by_tc)}


def split_chronological(recs: list[GameRecord], train_frac: float = 0.75) -> tuple[list[GameRecord], list[GameRecord]]:
    recs = sorted(recs, key=lambda r: r.end_time)
    cut = int(len(recs) * train_frac)
    return recs[:cut], recs[cut:]


def run_fit(users: list[str], out_path: Path | None = None) -> dict[str, Any]:
    all_recs: dict[str, list[GameRecord]] = {}
    for u in users:
        all_recs[u.lower()] = load_records(u)

    def side_stats(recs: list[GameRecord]) -> dict[str, Any]:
        tc = Counter(r.time_class for r in recs)
        res = Counter(r.result for r in recs)
        elo_by_tc = {k: round(float(np.mean([r.my_elo for r in recs if r.time_class == k])), 1) for k in tc}
        top_w = Counter(r.moves[0] for r in recs if r.side == "white").most_common(5)
        top_b = Counter(r.moves[1] for r in recs if r.side == "black").most_common(5)
        return {
            "total": len(recs),
            "by_tc": dict(tc),
            "avg_elo_by_tc": elo_by_tc,
            "wdl": {k: round(res[k] / len(recs), 4) for k in ("win", "draw", "loss")} if recs else {},
            "top_white_m1": top_w,
            "top_black_m1": top_b,
        }

    mag = all_recs.get("magnuscarlsen", [])
    hik = all_recs.get("hikaru", [])

    # Chronological 75/25 split per player, White Move 1 and Black Move 1.
    mag_w_tr, mag_w_te = split_chronological([r for r in mag if r.side == "white"])
    hik_w_tr, hik_w_te = split_chronological([r for r in hik if r.side == "white"])
    mag_b_tr, mag_b_te = split_chronological([r for r in mag if r.side == "black"])
    hik_b_tr, hik_b_te = split_chronological([r for r in hik if r.side == "black"])

    fit_white_m1 = fit_multinomial(mag_w_tr + hik_w_tr, mag_w_te + hik_w_te, ply=0, top_k=5, l2=2.0)
    fit_black_m1 = fit_multinomial(mag_b_tr + hik_b_tr, mag_b_te + hik_b_te, ply=1, top_k=5, l2=2.0)

    # Real 3-ply empirical tree: Magnus (W) -> Hikaru (B) -> Magnus (W)
    tree_all = empirical_tree([r for r in mag if r.side == "white"], [r for r in hik if r.side == "black"])
    tree_blitz = empirical_tree(
        [r for r in mag if r.side == "white" and r.time_class == "blitz"],
        [r for r in hik if r.side == "black" and r.time_class == "blitz"],
    )

    summary = {
        "players": {u.lower(): side_stats(all_recs[u.lower()]) for u in users},
        "head_to_head": head_to_head_stats(mag),
        "fit_white_m1": fit_white_m1,
        "fit_black_m1": fit_black_m1,
        "tree_all": tree_all,
        "tree_blitz": tree_blitz,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description="Fetch real Chess.com games and fit trait/context weights.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("fetch", help="Download public Chess.com monthly archives into .local/chess/.")
    p_f.add_argument("--users", nargs="+", default=["magnuscarlsen", "hikaru"])
    p_f.add_argument("--months", type=int, default=18)
    p_f.add_argument("--max-games", type=int, default=4000)

    p_fit = sub.add_parser("fit", help="Fit multinomial move-choice models and build empirical House-of-Cards tree.")
    p_fit.add_argument("--users", nargs="+", default=["magnuscarlsen", "hikaru"])
    p_fit.add_argument("--out", default=".local/chess/fitted_summary.json")

    args = parser.parse_args()
    if args.cmd == "fetch":
        for u in args.users:
            path = fetch_user_archives(u, months=args.months, max_games=args.max_games)
            print(f"Saved {path}")
    else:
        s = run_fit(args.users, Path(args.out))
        print("=== REAL CHESS.COM GAME SUMMARY ===")
        for u, st in s["players"].items():
            print(f"\n{u}: {st['total']} rated games | by_tc={st['by_tc']} | avg_elo={st['avg_elo_by_tc']}")
            print(f"  W/D/L: {st['wdl']}")
            print(f"  Top White M1: {st['top_white_m1']}")
            print(f"  Top Black M1: {st['top_black_m1']}")
        print(f"\nHead-to-head in sample: {s['head_to_head']}")
        for label in ("fit_white_m1", "fit_black_m1"):
            f = s[label]
            print(f"\n=== {label} (train={f['n_train']}, held-out test={f['n_test']}) ===")
            print(f"  Uniform LL:     {f['uniform_ll']:.4f}")
            print(f"  Global freq LL: {f['global_ll']:.4f}  acc={f['global_acc']*100:.1f}%")
            print(f"  Player-only LL: {f['player_only_ll']:.4f}  acc={f['player_only_acc']*100:.1f}%")
            print(f"  Full model LL:  {f['model_ll']:.4f}  acc={f['model_acc']*100:.1f}%")
            print("  Magnus blitz:", {k: round(v * 100, 1) for k, v in f["magnus_blitz_probs"].items()})
            print("  Hikaru blitz:", {k: round(v * 100, 1) for k, v in f["hikaru_blitz_probs"].items()})
        print(f"\n=== Empirical 3-ply tree (ALL: {s['tree_all']['white_games']} W / {s['tree_all']['black_games']} B games) ===")
        for n1 in s["tree_all"]["children"]:
            print(f"  W {n1['move']:5s} {n1['cum']*100:5.1f}% (n={n1['count']}, W/D/L={n1['wdl']['win']*100:.0f}/{n1['wdl']['draw']*100:.0f}/{n1['wdl']['loss']*100:.0f})")
            for n2 in n1["children"]:
                print(f"    B {n2['move']:5s} cond={n2['cond']*100:4.1f}% cum={n2['cum']*100:4.1f}% (n={n2['count']}/{n2['parent_n']})")
                for n3 in n2["children"]:
                    print(f"      W {n3['move']:5s} cond={n3['cond']*100:4.1f}% cum={n3['cum']*100:4.1f}% (n={n3['count']}/{n3['parent_n']})")


if __name__ == "__main__":
    main()
