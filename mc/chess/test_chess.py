"""Unit tests for mc/chess/ (offline-first trait-driven chess POC).

Run with:
    python -m unittest discover -s mc/chess -p "test_chess.py" -v
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from mc.chess.adapters import create_stockfish_evaluator, parse_pgn_games
from mc.chess.matchup import MatchupSimulator, make_context, make_filter
from mc.chess.model import (
    T_GRIND,
    T_TILT,
    TRAIT_NAMES,
    ChessDecisionModel,
    GameContext,
    engine_best_move,
    wdl_probs,
)
from mc.chess.scenarios import ARCHETYPES, get_scenario


class ChessModelTest(unittest.TestCase):
    def test_engine_best_increases_with_elo_and_slower_tc(self):
        root, _ = get_scenario("retaliation")
        best = engine_best_move(root).san
        model = ChessDecisionModel()
        zero = np.zeros((1, len(TRAIT_NAMES)), dtype=np.float64)
        w = np.array([1.0])

        p_classical_gm = model.predictive_step(
            {"node": root, "ctx": GameContext(time_control="classical", clock_sec=3600, elo=2830)},
            zero,
            w,
        )[best]
        p_blitz_gm = model.predictive_step(
            {"node": root, "ctx": GameContext(time_control="blitz", clock_sec=180, elo=2830)},
            zero,
            w,
        )[best]
        p_blitz_amateur = model.predictive_step(
            {"node": root, "ctx": GameContext(time_control="blitz", clock_sec=180, elo=1800)},
            zero,
            w,
        )[best]

        self.assertGreater(p_classical_gm, p_blitz_gm)
        self.assertGreater(p_blitz_gm, p_blitz_amateur)

    def test_traits_and_streak_warp_probabilities(self):
        model = ChessDecisionModel()
        w = np.array([1.0])

        # Endgame grind boosts technical squeeze ("h4!") over neutral.
        end_root, _ = get_scenario("endgame")
        neutral = np.zeros((1, len(TRAIT_NAMES)))
        grinder = neutral.copy()
        grinder[0, T_GRIND] = 2.0
        ctx_end = GameContext(time_control="classical", clock_sec=3600, elo=2830, eval_cp=42.0)
        p_neutral = model.predictive_step({"node": end_root, "ctx": ctx_end}, neutral, w)["h4!"]
        p_grinder = model.predictive_step({"node": end_root, "ctx": ctx_end}, grinder, w)["h4!"]
        self.assertGreater(p_grinder, p_neutral)

        # High tilt sensitivity + losing streak boosts counter-punch ("f4!?").
        ret_root, _ = get_scenario("retaliation")
        tilter = neutral.copy()
        tilter[0, T_TILT] = 2.0
        ctx_calm = GameContext(time_control="blitz", clock_sec=180, elo=2830, streak=0, prev_sharpness=0.2)
        ctx_tilted = GameContext(time_control="blitz", clock_sec=180, elo=2830, streak=-3, prev_sharpness=0.9, prev_provocative=True)
        p_calm = model.predictive_step({"node": ret_root, "ctx": ctx_calm}, tilter, w)["f4!?"]
        p_tilted = model.predictive_step({"node": ret_root, "ctx": ctx_tilted}, tilter, w)["f4!?"]
        self.assertGreater(p_tilted, p_calm)

        # Must-win penalizes liquidation ("Rxe8").
        ctx_normal = GameContext(time_control="classical", clock_sec=3600, elo=2830, match_state="normal")
        ctx_win = GameContext(time_control="classical", clock_sec=3600, elo=2830, match_state="need_win")
        self.assertLess(
            model.predictive_step({"node": end_root, "ctx": ctx_win}, neutral, w)["Rxe8"],
            model.predictive_step({"node": end_root, "ctx": ctx_normal}, neutral, w)["Rxe8"],
        )

    def test_bayesian_inference_recovers_style_direction(self):
        # Observe sharp/retaliatory Hikaru-like moves and verify sharpness_pref & risk rise.
        pf, model = make_filter("unknown", num_particles=2000, seed=5, rejuvenate=True)
        prior_mean = pf.belief.mean().copy()

        open_root, nodes = get_scenario("opening")
        ret_root, _ = get_scenario("retaliation")
        end_root, _ = get_scenario("endgame")

        observations = [
            (open_root, "e4", make_context("hikaru", "magnus", "blitz", streak=-1)),
            (nodes["open_after_e4"], "c5", make_context("hikaru", "magnus", "blitz", streak=-1, prev_sharpness=0.75, prev_provocative=True)),
            (ret_root, "f4!?", make_context("hikaru", "magnus", "blitz", streak=-2, prev_sharpness=0.9, prev_provocative=True)),
            (end_root, "g4!?", make_context("hikaru", "magnus", "blitz", streak=-2)),
        ]

        # Compare cumulative predictive log-loss: updated posterior vs frozen prior.
        prior_ll = []
        post_ll = []
        prior_w = np.full(pf.belief.num_particles, 1.0 / pf.belief.num_particles)
        for node, mv, ctx in observations:
            st = {"node": node, "ctx": ctx}
            prior_ll.append(math.log(max(model.predictive_step(st, pf.belief.theta, prior_w)[mv], 1e-12)))
            post_ll.append(math.log(max(model.predictive_step(st, pf.belief.theta, pf.belief.weights())[mv], 1e-12)))
            pf.observe(mv, st)

        post_mean = pf.belief.mean()
        # Trait indices: 0 = risk_appetite, 1 = sharpness_pref, 2 = endgame_grind
        self.assertGreater(post_mean[0], prior_mean[0] + 0.5)
        self.assertGreater(post_mean[1], prior_mean[1] + 0.5)
        self.assertGreater(sum(post_ll[1:]), sum(prior_ll[1:]))

    def test_two_player_house_of_cards_and_determinism(self):
        def run_once():
            sim = MatchupSimulator("magnus", "hikaru", num_particles=400, seed=42)
            wc = make_context("magnus", "hikaru", "blitz", streak=-1)
            bc = make_context("hikaru", "magnus", "blitz", streak=1)
            return sim.project_tree("opening", wc, bc, depth=3, rollouts=1000, seed=42)

        r1, r2 = run_once(), run_once()
        self.assertEqual(r1.depth1_exact, r2.depth1_exact)
        self.assertEqual(r1.top_lines, r2.top_lines)
        self.assertAlmostEqual(sum(r1.depth1_exact.values()), 1.0, places=6)
        self.assertAlmostEqual(sum(r1.expected_wdl.values()), 1.0, places=6)

        # Verify chain rule: parent_cum * cond == child_cum at every node.
        def check_node(node):
            if node["children"]:
                cond_sum = sum(ch["cond"] for ch in node["children"])
                self.assertAlmostEqual(cond_sum, 1.0, delta=1e-6)
                for ch in node["children"]:
                    self.assertAlmostEqual(node["cum"] * ch["cond"], ch["cum"], delta=1e-6)
                    check_node(ch)

        check_node(r1.tree)

    def test_wdl_probabilities_valid_and_tc_sensitive(self):
        c = wdl_probs(0.0, 2830, 2830, "classical")
        b = wdl_probs(0.0, 2830, 2830, "bullet")
        self.assertAlmostEqual(sum(c.values()), 1.0, places=6)
        self.assertAlmostEqual(sum(b.values()), 1.0, places=6)
        self.assertGreater(c["draw"], b["draw"])

    def test_pgn_parser_handles_headers_comments_and_moves(self):
        sample = """[Event "Speed Chess Final"]
[White "Magnus Carlsen"]
[Black "Hikaru Nakamura"]
[Result "1-0"]

1. e4 {sharp opening} c5 2. Nf3 (2. Bb5+ Nc6) d6 $1 3. d4 cxd4 1-0
"""
        games = parse_pgn_games(sample)
        self.assertEqual(len(games), 1)
        g = games[0]
        self.assertEqual(g.headers["White"], "Magnus Carlsen")
        self.assertEqual(g.headers["Black"], "Hikaru Nakamura")
        self.assertEqual(g.result, "1-0")
        self.assertEqual(g.moves, ["e4", "c5", "Nf3", "d6", "d4", "cxd4"])

    def test_stockfish_missing_fails_gracefully(self):
        try:
            ev = create_stockfish_evaluator()
            ev.close()
        except RuntimeError as exc:
            self.assertIn("python-chess", str(exc))


if __name__ == "__main__":
    unittest.main()
