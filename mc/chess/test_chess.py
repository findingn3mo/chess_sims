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
            msg = str(exc).lower()
            self.assertTrue("python-chess" in msg or "stockfish binary not found" in msg, msg)

    def test_parse_pgn_extracts_clk_timestamps(self):
        sample = """[Event "Live Blitz"]
[White "magnuscarlsen"]
[Black "hikaru"]
[Result "1-0"]

1. e4 {[%clk 0:03:00]} 1... c5 {[%clk 0:02:59.4]} 2. Nf3 {[%clk 0:02:57.5]} (2. d4 {[%clk 0:01:00]}) 2... d6 {[%clk 0:02:55]} 1-0
"""
        g = parse_pgn_games(sample)[0]
        self.assertEqual(g.moves, ["e4", "c5", "Nf3", "d6"])
        self.assertEqual(g.clocks, [180.0, 179.4, 177.5, 175.0])

    def test_load_records_uses_pre_game_ratings(self):
        import json
        import tempfile
        from pathlib import Path
        from mc.chess.fit import load_records

        def game(end_time, my_rating, opp_rating, result, moves="1. e4 c5 2. Nf3 d6 3. d4 cxd4"):
            return {
                "rules": "chess", "rated": True, "time_class": "blitz", "time_control": "180", "end_time": end_time,
                "white": {"username": "Me", "rating": my_rating, "result": result},
                "black": {"username": "Opp", "rating": opp_rating, "result": "resigned" if result == "win" else "win"},
                "pgn": f'[Event "Live Chess"]\n\n{moves} *',
            }

        games = [game(1, 3000, 2900, "win"), game(2, 3008, 2892, "win", moves="1. e4 e5"), game(3, 2996, 2904, "resigned")]
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "me.json").write_text(json.dumps(games), encoding="utf8")
            recs = load_records("me", cache_dir=Path(td))
        # Game 1 has no earlier rating; game 2 is too short to keep but still moved the rating to 3008.
        self.assertEqual([(r.end_time, r.my_elo, r.opp_elo) for r in recs], [(3, 3008, 2892)])

    def test_clock_lead_after_move_20(self):
        from mc.chess.fit import _clock_lead

        clocks = [180.0] * 38 + [120.0, 102.0]
        self.assertAlmostEqual(_clock_lead(clocks, "white", "180+1"), 0.1)
        self.assertAlmostEqual(_clock_lead(clocks, "black", "180+1"), -0.1)
        self.assertIsNone(_clock_lead(clocks[:39], "white", "180"))

    def test_audit_uses_clock_from_before_the_move(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from mc.chess.analyze_sf import audit_games

        adapter = SimpleNamespace(engine_calls=0, cache_hits=0, evaluate_played_move=lambda *a, **k: {"played_provocative": False})
        game = {
            "game_id": "g", "end_time": 1, "time_class": "blitz", "white": "w", "black": "b", "white_elo": 3000, "black_elo": 3000,
            "white_streak": 0, "black_streak": 0, "moves": ["e4", "c5", "Nf3", "d6"], "clocks": [179.0, 178.0, 150.0, 140.0],
        }
        with tempfile.TemporaryDirectory() as td:
            recs = audit_games([game], adapter, out_path=Path(td) / "m.jsonl", min_ply=2)
        self.assertEqual([r["clock_sec"] for r in recs], [179.0, 178.0])

    def test_stockfish_cache_auto_features_and_perspective(self):
        import tempfile
        from pathlib import Path
        import chess
        import chess.engine
        from mc.chess.stockfish import StockfishAdapter

        class FakeEngine:
            def __init__(self):
                self.calls = 0

            def analyse(self, board, limit, multipv=4):
                self.calls += 1
                mvs = list(board.legal_moves)
                # Prefer queen capture if present, else first moves.
                def score_move(m):
                    if board.is_capture(m):
                        return 120
                    if board.gives_check(m):
                        return 60
                    return 0
                ordered = sorted(mvs, key=score_move, reverse=True)[:multipv]
                out = []
                for idx, mv in enumerate(ordered):
                    # Always side-to-move advantage descending by 45cp per rank.
                    stm_cp = 80 - idx * 45
                    w_cp = stm_cp if board.turn else -stm_cp
                    sc = chess.engine.PovScore(chess.engine.Cp(w_cp), chess.WHITE)
                    wdl_rel = chess.engine.PovWdl(chess.engine.Wdl(550 - idx * 80, 300, 150 + idx * 80), board.turn)
                    out.append({"score": sc, "wdl": wdl_rel, "pv": [mv]})
                return out

        fake = FakeEngine()
        # Queen-trade middlegame position (White queen on d1 can capture Black queen on d8!).
        q_fen = "3q1rk1/pp3ppp/8/8/8/8/PP3PPP/3Q1RK1 w - - 0 1"
        with tempfile.TemporaryDirectory() as td:
            cache_p = Path(td) / "sf.sqlite"
            with StockfishAdapter(depth=10, multipv=3, cache_path=cache_p, engine=fake) as sf:
                c1 = sf.evaluate_fen(q_fen, prev_provocative=True)
                self.assertEqual(fake.calls, 1)
                c2 = sf.evaluate_fen(q_fen, prev_provocative=True)
                self.assertEqual(fake.calls, 1)  # second call hit SQLite cache
                self.assertEqual(c1[0].cp_loss, 0.0)
                self.assertGreater(c1[1].cp_loss, 0.0)
                self.assertEqual(c1[0].san, "Qxd8")
                self.assertGreaterEqual(c1[0].simplification, 0.65)
                self.assertGreater(c1[0].endgame_entry, 0.5)
                self.assertGreater(c1[0].retaliation, 0.4)

                # Verify Black-to-move perspective produces cp_loss == 0 for #1 and > 0 for #2.
                b_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
                bc = sf.evaluate_fen(b_fen)
                aud_best = sf.evaluate_played_move(b_fen, bc[0].san)
                aud_alt = sf.evaluate_played_move(b_fen, bc[1].san)
                self.assertEqual(aud_best["cp_loss"], 0.0)
                self.assertGreater(aud_alt["cp_loss"], 0.0)

    def test_fit_sf_recovers_trait_signal(self):
        from mc.chess.analyze_sf import fit_from_audited_moves

        rng = np.random.default_rng(123)
        recs = []
        # Player 'sharpie' consistently picks the high-sharpness move even with 40cp loss.
        for i in range(60):
            cands = [
                {"san": "Nf3", "cp_loss": 0.0, "sharpness": 0.1, "risk": 0.1, "novelty": 0.0, "endgame_entry": 0.0, "simplification": 0.6, "retaliation": 0.0, "provocative": False},
                {"san": "f4", "cp_loss": 35.0, "sharpness": 0.95, "risk": 0.8, "novelty": 0.5, "endgame_entry": 0.0, "simplification": 0.0, "retaliation": 0.7, "provocative": True},
                {"san": "d3", "cp_loss": 40.0, "sharpness": 0.15, "risk": 0.1, "novelty": 0.2, "endgame_entry": 0.0, "simplification": 0.3, "retaliation": 0.0, "provocative": False},
            ]
            played = "f4" if rng.random() < 0.85 else "Nf3"
            recs.append({
                "game_id": f"g{i}", "end_time": i, "ply": 10, "player": "sharpie",
                "time_class": "blitz", "clock_sec": 120.0, "streak": 0, "prev_provocative": False,
                "best_eval_cp": 20.0, "played_san": played, "cp_loss": 35.0 if played == "f4" else 0.0,
                "wdl_loss": 0.03, "rank": 2 if played == "f4" else 1, "candidates": cands,
            })
        res = fit_from_audited_moves(recs, l2=1.0)
        self.assertLess(res["metrics"]["beta_plus_traits"]["ll"], res["metrics"]["beta_only"]["ll"])
        self.assertGreater(res["fitted_traits"]["sharpie"]["sharpness_pref"], 0.3)

    def test_player_reply_repertoire_separates_e4_and_d4(self):
        from mc.chess.fit import GameRecord
        from mc.chess.top20 import _fit_multi_player

        recs = []
        # Player A answers e4 -> c5 and d4 -> Nf6; Player B answers e4 -> e5 and d4 -> d5.
        for i in range(40):
            m1 = "e4" if i % 2 == 0 else "d4"
            recs.append(GameRecord("p_a", i, "blitz", "black", 3200, 3200, "win", 0, [m1, "c5" if m1 == "e4" else "Nf6", "Nf3", "d6", "d4", "cxd4"], "opp", None))
            recs.append(GameRecord("p_b", i, "blitz", "black", 3200, 3200, "win", 0, [m1, "e5" if m1 == "e4" else "d5", "Nf3", "Nc6", "Bb5", "a6"], "opp", None))
        tr, te = recs[:56], recs[56:]
        res = _fit_multi_player(tr, te, ["p_a", "p_b"], ply=1, top_k=6, l2=1.0, cond_m1=True)
        # Interaction model must dramatically beat additive (player + m1) on held-out log-loss.
        self.assertIn("additive_m1_ll", res)
        self.assertLess(res["full_ll"], res["additive_m1_ll"] - 0.05)
        self.assertGreaterEqual(res["full_acc"], 0.95)

    def test_stockfish_captures_nodes_gap_and_shallow_delta(self):
        import tempfile
        from pathlib import Path
        import chess
        import chess.engine
        from mc.chess.stockfish import StockfishAdapter

        class ComplexityFakeEngine:
            def analyse(self, board, limit, multipv=4):
                mvs = list(board.legal_moves)[:max(multipv, 2)]
                # Flip best move between shallow (<=6) and deep (>6) to simulate a horizon trap.
                if (limit.depth or 12) <= 6:
                    ordered = [mvs[1], mvs[0]]
                    cps = [10, -20]
                    nodes = 500
                else:
                    ordered = mvs[:multipv]
                    cps = [90 - i * 45 for i in range(len(ordered))]
                    nodes = 250_000
                out = []
                for mv, cp in zip(ordered, cps):
                    w_cp = cp if board.turn else -cp
                    sc = chess.engine.PovScore(chess.engine.Cp(w_cp), chess.WHITE)
                    wdl_rel = chess.engine.PovWdl(chess.engine.Wdl(500, 300, 200), board.turn)
                    out.append({"score": sc, "wdl": wdl_rel, "pv": [mv], "nodes": nodes})
                return out

        fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        with tempfile.TemporaryDirectory() as td:
            with StockfishAdapter(depth=12, multipv=3, cache_path=Path(td) / "sf.sqlite", engine=ComplexityFakeEngine()) as sf:
                mv0 = list(chess.Board(fen).legal_moves)[0]
                res = sf.evaluate_played_move(fen, chess.Board(fen).san(mv0), shallow_depth=6)
                self.assertEqual(res["search_nodes"], 250_000)
                self.assertEqual(res["top1_top2_gap_cp"], 45.0)
                self.assertFalse(res["shallow_agrees"])
                self.assertEqual(res["depth_diff_cp"], 80.0)
                self.assertEqual(res["voc_delta_cp"], 45.0)

    def test_clock_complexity_and_asymmetric_fit(self):
        from mc.chess.analyze_sf import analyze_clock_complexity, fit_from_audited_moves

        rng = np.random.default_rng(9)
        recs = []
        for i in range(120):
            low_clk = (i % 2 == 0)
            losing = (i % 3 == 0)
            clk = 18.0 if low_clk else 150.0
            stm_eval = -220.0 if losing else 40.0
            nodes = float(10 ** rng.uniform(3.2, 5.8))
            gap = float(rng.uniform(5.0, 180.0))
            ts = max(0.2, 0.8 * math.log1p(nodes / 1000.0) - 0.5 * (gap / 100.0) + 0.3 * math.log1p(clk) + rng.normal(0, 0.15))
            ts = math.exp(max(0.0, ts)) - 1.0
            cands = [
                {"san": "a", "cp_loss": 0.0, "sharpness": 0.1, "risk": 0.05, "novelty": 0.0, "endgame_entry": 0.0, "simplification": 0.5, "retaliation": 0.0, "provocative": False},
                {"san": "b", "cp_loss": 20.0, "sharpness": 0.8, "risk": 0.90, "novelty": 0.3, "endgame_entry": 0.0, "simplification": 0.0, "retaliation": 0.5, "provocative": True},
                {"san": "c", "cp_loss": 50.0, "sharpness": 0.2, "risk": 0.20, "novelty": 0.1, "endgame_entry": 0.0, "simplification": 0.2, "retaliation": 0.0, "provocative": False},
            ]
            # Risk-averse under time pressure, risk-seeking when losing!
            p_b = 0.85 if (losing and not low_clk) else (0.05 if low_clk else 0.35)
            played = "b" if rng.random() < p_b else "a"
            recs.append({
                "game_id": f"g{i}", "end_time": i, "ply": 20, "player": "p1",
                "time_class": "blitz", "clock_sec": clk, "time_spent_sec": ts,
                "streak": 0, "inter_game_gap_sec": 300, "prev_provocative": False,
                "phase": "middlegame", "best_eval_cp": stm_eval, "stm_eval_cp": stm_eval,
                "search_nodes": nodes, "top1_top2_gap_cp": gap, "depth_diff_cp": 20.0,
                "played_san": played, "cp_loss": 20.0 if played == "b" else 0.0,
                "wdl_loss": 0.02 if played == "b" else 0.0, "rank": 2 if played == "b" else 1, "candidates": cands,
            })
        creg = analyze_clock_complexity(recs)
        self.assertGreater(creg["r2"], 0.6)
        self.assertGreater(creg["coefs"]["log1p_knodes"]["coef"], 0.3)

        fit_res = fit_from_audited_moves(recs, l2=1.0)
        self.assertLess(fit_res["asym_coefs_only"]["clock_pressure_x_risk"], -0.5)
        self.assertGreater(fit_res["asym_coefs_only"]["eval_deficit_x_risk"], 0.5)
        self.assertLess(fit_res["metrics"]["beta_plus_asym"]["ll"], fit_res["metrics"]["beta_only"]["ll"])
        self.assertIsNotNone(fit_res["metrics"]["beta_plus_asym"]["kendall_tau"])

    def test_strength_dependent_wdl_bt_recovers_draw_scaling(self):
        from mc.chess.fit import GameRecord
        from mc.chess.strength_bt import _softmax3, fit_strength_bt_model, predict_strength_bt

        rng = np.random.default_rng(17)
        recs = []
        # Synthetic players spanning Elo 2200..3300 where higher average Elo draws more often (beta1 > 0).
        for i in range(400):
            base = float(rng.uniform(2200, 3300))
            diff = float(rng.normal(0, 120))
            w_elo = int(round(base + diff / 2))
            b_elo = int(round(base - diff / 2))
            z_w = (w_elo - 2750.0) / 300.0
            z_b = (b_elo - 2750.0) / 300.0
            zb = 0.5 * (z_w + z_b)
            # True data-generating parameters: gamma=0.9, alpha0=0.4, beta0=-0.6, beta1=+0.7
            pr = _softmax3(np.array([[0.9 * z_w + 0.1, zb - 0.6 + 0.7 * zb, 0.9 * z_b - 0.1]]))[0]
            res = str(rng.choice(["win", "draw", "loss"], p=pr))
            recs.append(GameRecord("p1" if i % 2 == 0 else "p2", i, "blitz", "white", w_elo, b_elo, res, 0, ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"], "opp", None))

        tr, te = recs[:300], recs[300:]
        m_flat = fit_strength_bt_model(tr, te, ["p1", "p2"], use_strength_slope=False, use_player_u=False, use_tc=False)
        m_str = fit_strength_bt_model(tr, te, ["p1", "p2"], use_strength_slope=True, use_player_u=True, use_tc=False, l2_u=10.0)
        self.assertGreater(m_str["params"]["beta1"], 0.25)
        self.assertGreater(m_str["implied_even_wdl"]["elite_+2"]["draw"], m_str["implied_even_wdl"]["low_-2"]["draw"])
        self.assertLess(m_str["ll"], m_flat["ll"])
        p_out = predict_strength_bt(m_str, 3000, 3000, "p1", "p2", "blitz")
        self.assertAlmostEqual(sum(p_out.values()), 1.0, places=6)

    def test_maia3_tokenization_vocab_and_mock_policy(self):
        import chess
        from mc.chess.maia3 import Maia3Prior, get_all_possible_moves, mirror_move_uci, tokenize_board_np

        vocab = get_all_possible_moves()
        self.assertEqual(len(vocab), 4352)
        self.assertEqual(mirror_move_uci("e7e5"), "e2e4")
        self.assertEqual(mirror_move_uci("a7a8q"), "a2a1q")

        b_w = chess.Board()
        t_w = tokenize_board_np(b_w)
        self.assertEqual(t_w.shape, (64, 12))
        self.assertEqual(float(t_w.sum()), 32.0)

        # After 1. e4 (Black to move), mirroring must put Black's e7 pawn on e2 (index 12, Black pawn ch=6 -> White ch=0).
        b_b = chess.Board()
        b_b.push_san("e4")
        t_b = tokenize_board_np(b_b)
        self.assertEqual(float(t_b.sum()), 32.0)
        # White's e4 pawn moved to mirrored e5 (channel 6 = Black pawn on mirrored board).
        self.assertEqual(float(t_b[chess.E5, 6]), 1.0)

        class FakeOrtSession:
            def run(self, outputs, feeds):
                bsz = feeds["tokens"].shape[0]
                logits = np.zeros((bsz, 4352), dtype=np.float32)
                # Boost e2e4 (mirrored e7e5 for Black) strongly.
                idx_e2e4 = vocab.index("e2e4")
                logits[:, idx_e2e4] = 6.0
                return [logits, np.zeros((bsz, 3), dtype=np.float32)]

        prior = Maia3Prior(session=FakeOrtSession())
        lg, vl = prior.predict_batch([b_w.fen(), b_b.fen()], [2800, 2800], [2800, 2800])
        self.assertEqual(lg.shape, (2, 4352))
        self.assertEqual(vl.shape, (2, 3))
        pol_w = prior.legal_policy(b_w.fen(), lg[0])
        pol_b = prior.legal_policy(b_b.fen(), lg[1])
        self.assertGreater(pol_w["e4"], 0.90)
        self.assertGreater(pol_b["e5"], 0.90)
        self.assertAlmostEqual(sum(pol_w.values()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
