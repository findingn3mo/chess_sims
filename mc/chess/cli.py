"""CLI for the chess trait-driven Monte Carlo proof of concept.

Examples:
    python -m mc.chess.cli matchup --scenario opening --tc blitz --streak -2
    python -m mc.chess.cli compare-tc --scenario retaliation --white magnus --black hikaru
    python -m mc.chess.cli infer --player hikaru --tc blitz --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .adapters import parse_pgn_games
from .matchup import MatchupSimulator, compare_time_controls, make_context, make_filter
from .model import TRAIT_NAMES
from .scenarios import ARCHETYPES, SCENARIOS, get_scenario


def _fmt_probs(probs: dict[str, float]) -> str:
    return ", ".join(f"{k}: {v * 100:.1f}%" for k, v in sorted(probs.items(), key=lambda kv: -kv[1]))


def cmd_matchup(args: argparse.Namespace) -> None:
    sim = MatchupSimulator(white=args.white, black=args.black, num_particles=args.particles, seed=args.seed)
    wc = make_context(
        args.white,
        args.black,
        time_control=args.tc,
        streak=args.streak,
        match_state=args.match_state,
        clock_sec=args.clock,
    )
    bc = make_context(args.black, args.white, time_control=args.tc, streak=0)
    res = sim.project_tree(args.scenario, wc, bc, depth=args.depth, rollouts=args.rollouts, seed=args.seed)

    print(f"=== {res.white_name} (W) vs {res.black_name} (B) — {SCENARIOS[args.scenario]['title']} ===")
    print(f"Time control: {args.tc} | Streak: {args.streak:+d} | Match state: {args.match_state} | NOTE: illustrative archetypes")
    print(f"Engine best move: {res.engine_best} | Trait deviation rate: {res.deviation_rate * 100:.1f}% | Entropy: {res.entropy_bits:.3f} bits")
    print(f"Move 1 exact odds: {_fmt_probs(res.depth1_exact)}")
    print(f"Expected W/D/L (White): W {res.expected_wdl['win'] * 100:.1f}% / D {res.expected_wdl['draw'] * 100:.1f}% / L {res.expected_wdl['loss'] * 100:.1f}%")
    print()
    print(f"Top {len(res.top_lines)} projected lines ({res.rollouts} MC rollouts):")
    for row in res.top_lines:
        lo, hi = row["ci95"]
        line = " → ".join(row["line"])
        print(f"  {row['probability'] * 100:5.1f}% [{lo * 100:4.1f}-{hi * 100:4.1f}%]  eval {row['eval_cp']:+5.0f}cp  |  {line}")


def cmd_compare_tc(args: argparse.Namespace) -> None:
    results = compare_time_controls(
        scenario=args.scenario,
        white=args.white,
        black=args.black,
        streak=args.streak,
        match_state=args.match_state,
        rollouts=args.rollouts,
        seed=args.seed,
    )
    print(f"=== Time-Control Shift: {ARCHETYPES[args.white]['name']} vs {ARCHETYPES[args.black]['name']} ({args.scenario}) ===")
    print("NOTE: illustrative archetypes (not yet fitted to real PGN/Stockfish data)")
    for r in results:
        best_p = r.depth1_exact[r.engine_best] * 100
        print(
            f"  {r.time_control:10s} | engine best ({r.engine_best}): {best_p:5.1f}% "
            f"| deviate: {r.deviation_rate * 100:5.1f}% | H={r.entropy_bits:.2f}b "
            f"| W/D/L {r.expected_wdl['win']*100:4.1f}/{r.expected_wdl['draw']*100:4.1f}/{r.expected_wdl['loss']*100:4.1f}"
        )
        print(f"             top: {_fmt_probs(r.depth1_exact)}")


def cmd_infer(args: argparse.Namespace) -> None:
    # Generate moves from a hidden archetype player, infer from uninformative 'unknown' prior!
    true_arch = ARCHETYPES[args.player]
    rng = np.random.default_rng(args.seed)
    true_theta = true_arch["mean"] + rng.normal(size=len(TRAIT_NAMES)) * (true_arch["std"] * 0.25)

    pf, model = make_filter("unknown", num_particles=args.particles, seed=args.seed, rejuvenate=True)
    print(f"=== Bayesian Trait Inference (hidden player archetype: {true_arch['name']}, {args.tc}) ===")
    print("Starting from uninformative N(0, I) prior...")

    for sc_name in ("opening", "retaliation", "endgame"):
        root, _ = get_scenario(sc_name)
        ctx = make_context(args.player, "unknown", time_control=args.tc, streak=-2 if sc_name == "retaliation" else 0, eval_cp=root.eval_cp)
        state = {"node": root, "ctx": ctx}
        san, _, _ = model.step_rollout(state, 0, true_theta[None, :], rng)
        summary = pf.observe(san, state)
        print(f"  [{sc_name:11s}] observed '{san:8s}' | ESS {summary.ess_before:.0f}->{summary.ess_after:.0f} | KL {summary.kl_shift_predictive:.4f}")

    mu, sd = pf.belief.mean(), pf.belief.std()
    print("\nInferred traits vs hidden true archetype mean:")
    for i, name in enumerate(TRAIT_NAMES):
        print(f"  {name:18s}  post={mu[i]:+.2f} ± {sd[i]:.2f}   true_archetype={true_arch['mean'][i]:+.2f}")


def cmd_pgn_summary(args: argparse.Namespace) -> None:
    text = Path(args.file).read_text(encoding="utf8")
    games = parse_pgn_games(text)
    print(f"Parsed {len(games)} game(s) from {args.file}.")
    for i, g in enumerate(games[:5], 1):
        print(f"  {i}. {g.headers.get('White', '?')} vs {g.headers.get('Black', '?')} ({g.result}) — {len(g.moves)} half-moves: {' '.join(g.moves[:8])}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description="Chess trait-driven Monte Carlo POC.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("matchup", help="Run a two-player matchup House-of-Cards simulation.")
    p_m.add_argument("--scenario", choices=sorted(SCENARIOS), default="opening")
    p_m.add_argument("--white", choices=sorted(ARCHETYPES), default="magnus")
    p_m.add_argument("--black", choices=sorted(ARCHETYPES), default="hikaru")
    p_m.add_argument("--tc", choices=("classical", "rapid", "blitz", "bullet"), default="blitz")
    p_m.add_argument("--streak", type=int, default=0)
    p_m.add_argument("--match-state", choices=("normal", "need_win", "draw_ok"), default="normal")
    p_m.add_argument("--clock", type=float, default=None)
    p_m.add_argument("--depth", type=int, default=3)
    p_m.add_argument("--particles", type=int, default=1000)
    p_m.add_argument("--rollouts", type=int, default=4000)
    p_m.add_argument("--seed", type=int, default=0)
    p_m.set_defaults(func=cmd_matchup)

    p_tc = sub.add_parser("compare-tc", help="Compare deviation from engine best across time controls.")
    p_tc.add_argument("--scenario", choices=sorted(SCENARIOS), default="retaliation")
    p_tc.add_argument("--white", choices=sorted(ARCHETYPES), default="magnus")
    p_tc.add_argument("--black", choices=sorted(ARCHETYPES), default="hikaru")
    p_tc.add_argument("--streak", type=int, default=0)
    p_tc.add_argument("--match-state", choices=("normal", "need_win", "draw_ok"), default="normal")
    p_tc.add_argument("--rollouts", type=int, default=3000)
    p_tc.add_argument("--seed", type=int, default=0)
    p_tc.set_defaults(func=cmd_compare_tc)

    p_inf = sub.add_parser("infer", help="Infer hidden player traits from observed moves.")
    p_inf.add_argument("--player", choices=("magnus", "hikaru"), default="hikaru")
    p_inf.add_argument("--tc", choices=("classical", "rapid", "blitz", "bullet"), default="blitz")
    p_inf.add_argument("--particles", type=int, default=2000)
    p_inf.add_argument("--seed", type=int, default=7)
    p_inf.set_defaults(func=cmd_infer)

    p_pgn = sub.add_parser("pgn-summary", help="Inspect a PGN file with the pure-Python parser.")
    p_pgn.add_argument("file")
    p_pgn.set_defaults(func=cmd_pgn_summary)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
