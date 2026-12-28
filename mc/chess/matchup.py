"""Two-player Monte Carlo chess matchup simulator (White vs. Black).

Maintains separate Bayesian ParticleFilter beliefs (mc.core.ParticleFilter) for
each player, updating each player's latent traits strictly from their own moves,
then builds a House-of-Cards move tree across White -> Black -> White plies.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from mc.core import ParticleFilter, entropy_bits, wilson_interval

from .model import (
    TIME_CONTROLS,
    TRAIT_NAMES,
    ChessDecisionModel,
    ChessNode,
    GameContext,
    engine_best_move,
    wdl_probs,
)
from .scenarios import ARCHETYPES, get_scenario


def make_filter(archetype: str = "unknown", num_particles: int = 1000, seed: int = 0, rejuvenate: bool = True) -> tuple[ParticleFilter, ChessDecisionModel]:
    if archetype not in ARCHETYPES:
        raise ValueError(f"Unknown archetype '{archetype}'. Choose from {sorted(ARCHETYPES)}.")
    arch = ARCHETYPES[archetype]
    cov = np.diag(arch["std"] ** 2)
    model = ChessDecisionModel(prior_mean=arch["mean"], prior_cov=cov)
    pf = ParticleFilter(model, num_particles=num_particles, seed=seed, rejuvenate=rejuvenate)
    return pf, model


def make_context(
    archetype: str,
    opponent_archetype: str,
    time_control: str = "blitz",
    streak: int = 0,
    eval_cp: float = 0.0,
    match_state: str = "normal",
    clock_sec: float | None = None,
    prev_sharpness: float = 0.0,
    prev_provocative: bool = False,
) -> GameContext:
    tc = TIME_CONTROLS[time_control]
    return GameContext(
        time_control=time_control,
        clock_sec=tc["default_clock"] if clock_sec is None else float(clock_sec),
        elo=float(ARCHETYPES[archetype]["elo"][time_control]),
        opponent_elo=float(ARCHETYPES[opponent_archetype]["elo"][time_control]),
        streak=int(streak),
        eval_cp=float(eval_cp),
        match_state=match_state,
        prev_sharpness=float(prev_sharpness),
        prev_provocative=bool(prev_provocative),
    )


@dataclass
class MatchupResult:
    scenario: str
    time_control: str
    white_name: str
    black_name: str
    engine_best: str
    depth1_exact: dict[str, float]
    deviation_rate: float
    entropy_bits: float
    expected_wdl: dict[str, float]
    top_lines: list[dict[str, Any]]
    tree: dict[str, Any]
    rollouts: int


class MatchupSimulator:
    """Runs two-player Bayesian updating and House-of-Cards MC projections."""

    def __init__(
        self,
        white: str = "magnus",
        black: str = "hikaru",
        num_particles: int = 1000,
        seed: int = 0,
        rejuvenate: bool = True,
    ):
        self.white_key = white
        self.black_key = black
        self.white_filter, self.white_model = make_filter(white, num_particles, seed, rejuvenate)
        self.black_filter, self.black_model = make_filter(black, num_particles, seed + 1000, rejuvenate)

    def observe_move(self, side: str, node: ChessNode, move_san: str, ctx: GameContext) -> Any:
        state = {"node": node, "ctx": ctx}
        if side == "white":
            return self.white_filter.observe(move_san, state)
        if side == "black":
            return self.black_filter.observe(move_san, state)
        raise ValueError("side must be 'white' or 'black'.")

    def trait_summary(self, side: str) -> dict[str, tuple[float, float]]:
        pf = self.white_filter if side == "white" else self.black_filter
        mu, sd = pf.belief.mean(), pf.belief.std()
        return {name: (float(mu[i]), float(sd[i])) for i, name in enumerate(TRAIT_NAMES)}

    def project_tree(
        self,
        scenario: str,
        white_ctx: GameContext,
        black_ctx: GameContext,
        depth: int = 3,
        rollouts: int = 4000,
        seed: int = 0,
        top_k: int = 8,
    ) -> MatchupResult:
        root, nodes = get_scenario(scenario)
        rng = np.random.default_rng(seed)

        # Exact depth-1 predictive for side to move at root.
        root_pf, root_model, root_ctx = (
            (self.white_filter, self.white_model, white_ctx)
            if root.side_to_move == "white"
            else (self.black_filter, self.black_model, black_ctx)
        )
        root_ctx = root_ctx.with_updates(eval_cp=root.eval_cp)
        depth1_state = {"node": root, "ctx": root_ctx}
        depth1 = root_model.predictive_step(depth1_state, root_pf.belief.theta, root_pf.belief.weights())
        best = engine_best_move(root).san
        dev = max(0.0, 1.0 - depth1.get(best, 0.0))

        # Sample paired player trait particles for each Monte Carlo game rollout.
        w_idx = rng.choice(self.white_filter.belief.num_particles, size=rollouts, replace=True, p=self.white_filter.belief.weights())
        b_idx = rng.choice(self.black_filter.belief.num_particles, size=rollouts, replace=True, p=self.black_filter.belief.weights())

        line_counts: Counter = Counter()
        level_counts: list[Counter] = [Counter() for _ in range(depth)]
        eval_sums: dict[tuple[str, ...], float] = {}
        wdl_total = np.zeros(3, dtype=np.float64)

        for n in range(rollouts):
            node = root
            w_c = white_ctx.with_updates(eval_cp=root.eval_cp)
            b_c = black_ctx.with_updates(eval_cp=root.eval_cp)
            seq: list[str] = []
            last_eval = root.eval_cp

            for ply in range(depth):
                if node is None:
                    break
                if node.side_to_move == "white":
                    pf, mod, cur_c = self.white_filter, self.white_model, w_c
                    mi = int(w_idx[n])
                else:
                    pf, mod, cur_c = self.black_filter, self.black_model, b_c
                    mi = int(b_idx[n])

                san, out_st, _ = mod.step_rollout({"node": node, "ctx": cur_c}, mi, pf.belief.theta, rng)
                mv = out_st["move"]
                seq.append(f"{san}")
                prefix = tuple(seq)
                level_counts[ply][prefix] += 1
                eval_sums[prefix] = eval_sums.get(prefix, 0.0) + mv.eval_after_cp
                last_eval = mv.eval_after_cp

                # Propagate opponent context with the move that just landed on the board.
                if node.side_to_move == "white":
                    w_c = out_st["ctx"]
                    b_c = b_c.with_updates(eval_cp=mv.eval_after_cp, prev_sharpness=mv.sharpness, prev_provocative=mv.provocative)
                else:
                    b_c = out_st["ctx"]
                    w_c = w_c.with_updates(eval_cp=mv.eval_after_cp, prev_sharpness=mv.sharpness, prev_provocative=mv.provocative)
                node = nodes.get(mv.next_node) if mv.next_node else None

            line_counts[tuple(seq)] += 1
            wdl = wdl_probs(last_eval, white_ctx.elo, black_ctx.elo, white_ctx.time_control)
            wdl_total += np.array([wdl["win"], wdl["draw"], wdl["loss"]], dtype=np.float64)

        wdl_avg = wdl_total / rollouts
        expected_wdl = {"win": float(wdl_avg[0]), "draw": float(wdl_avg[1]), "loss": float(wdl_avg[2])}

        # Build nested House-of-Cards tree.
        def build(prefix: tuple[str, ...], ply: int, parent_count: int) -> list[dict[str, Any]]:
            if ply >= depth:
                return []
            items = [(k, c) for k, c in level_counts[ply].items() if k[:-1] == prefix]
            items.sort(key=lambda kv: -kv[1])
            out = []
            for key, count in items:
                avg_eval = eval_sums[key] / count
                wdl = wdl_probs(avg_eval, white_ctx.elo, black_ctx.elo, white_ctx.time_control)
                out.append(
                    {
                        "move": key[-1],
                        "path": list(key),
                        "side": "white" if (ply % 2 == 0) == (root.side_to_move == "white") else "black",
                        "count": count,
                        "cond": count / parent_count if parent_count > 0 else 0.0,
                        "cum": count / rollouts,
                        "eval_cp": avg_eval,
                        "wdl": wdl,
                        "children": build(key, ply + 1, count),
                    }
                )
            return out

        tree = {"move": root.node_id, "cum": 1.0, "cond": 1.0, "count": rollouts, "eval_cp": root.eval_cp, "children": build((), 0, rollouts)}
        top_lines = [
            {
                "line": list(path),
                "count": count,
                "probability": count / rollouts,
                "ci95": wilson_interval(count, rollouts),
                "eval_cp": eval_sums[path] / count,
            }
            for path, count in line_counts.most_common(top_k)
        ]

        return MatchupResult(
            scenario=scenario,
            time_control=white_ctx.time_control,
            white_name=ARCHETYPES[self.white_key]["name"],
            black_name=ARCHETYPES[self.black_key]["name"],
            engine_best=best,
            depth1_exact=depth1,
            deviation_rate=dev,
            entropy_bits=entropy_bits(depth1),
            expected_wdl=expected_wdl,
            top_lines=top_lines,
            tree=tree,
            rollouts=rollouts,
        )


    def project_from_fen(
        self,
        fen: str,
        white_ctx: GameContext,
        black_ctx: GameContext,
        evaluator: Any,
        depth: int = 3,
        rollouts: int = 1000,
        top_k_moves: int = 4,
        seed: int = 0,
        top_k: int = 8,
    ) -> MatchupResult:
        """Build a live House-of-Cards tree starting from any FEN via StockfishAdapter."""
        rng = np.random.default_rng(seed)
        node_cache: dict[tuple[str, bool], ChessNode] = {}

        def get_node(cur_fen: str, prev_prov: bool) -> ChessNode:
            key = (cur_fen, prev_prov)
            if key not in node_cache:
                node_cache[key] = evaluator.build_node(cur_fen, top_k=top_k_moves, prev_provocative=prev_prov)
            return node_cache[key]

        root = get_node(fen, white_ctx.prev_provocative or black_ctx.prev_provocative)
        root_pf, root_model, root_ctx = (
            (self.white_filter, self.white_model, white_ctx)
            if root.side_to_move == "white"
            else (self.black_filter, self.black_model, black_ctx)
        )
        root_ctx = root_ctx.with_updates(eval_cp=root.eval_cp)
        depth1 = root_model.predictive_step({"node": root, "ctx": root_ctx}, root_pf.belief.theta, root_pf.belief.weights())
        best = engine_best_move(root).san
        dev = max(0.0, 1.0 - depth1.get(best, 0.0))

        w_idx = rng.choice(self.white_filter.belief.num_particles, size=rollouts, replace=True, p=self.white_filter.belief.weights())
        b_idx = rng.choice(self.black_filter.belief.num_particles, size=rollouts, replace=True, p=self.black_filter.belief.weights())

        line_counts: Counter = Counter()
        level_counts: list[Counter] = [Counter() for _ in range(depth)]
        eval_sums: dict[tuple[str, ...], float] = {}
        wdl_total = np.zeros(3, dtype=np.float64)

        for n in range(rollouts):
            node = root
            w_c = white_ctx.with_updates(eval_cp=root.eval_cp)
            b_c = black_ctx.with_updates(eval_cp=root.eval_cp)
            seq: list[str] = []
            last_eval = root.eval_cp

            for ply in range(depth):
                if node is None or not node.moves:
                    break
                if node.side_to_move == "white":
                    pf, mod, cur_c, mi = self.white_filter, self.white_model, w_c, int(w_idx[n])
                else:
                    pf, mod, cur_c, mi = self.black_filter, self.black_model, b_c, int(b_idx[n])
                san, out_st, _ = mod.step_rollout({"node": node, "ctx": cur_c}, mi, pf.belief.theta, rng)
                mv = out_st["move"]
                seq.append(san)
                prefix = tuple(seq)
                level_counts[ply][prefix] += 1
                eval_sums[prefix] = eval_sums.get(prefix, 0.0) + mv.eval_after_cp
                last_eval = mv.eval_after_cp

                if node.side_to_move == "white":
                    w_c = out_st["ctx"]
                    b_c = b_c.with_updates(eval_cp=mv.eval_after_cp, prev_sharpness=mv.sharpness, prev_provocative=mv.provocative)
                else:
                    b_c = out_st["ctx"]
                    w_c = w_c.with_updates(eval_cp=mv.eval_after_cp, prev_sharpness=mv.sharpness, prev_provocative=mv.provocative)
                node = get_node(mv.next_node, mv.provocative) if (mv.next_node and ply + 1 < depth) else None

            line_counts[tuple(seq)] += 1
            wdl = wdl_probs(last_eval, white_ctx.elo, black_ctx.elo, white_ctx.time_control)
            wdl_total += np.array([wdl["win"], wdl["draw"], wdl["loss"]], dtype=np.float64)

        wdl_avg = wdl_total / rollouts
        expected_wdl = {"win": float(wdl_avg[0]), "draw": float(wdl_avg[1]), "loss": float(wdl_avg[2])}

        def build(prefix: tuple[str, ...], ply: int, parent_count: int) -> list[dict[str, Any]]:
            if ply >= depth:
                return []
            items = [(k, c) for k, c in level_counts[ply].items() if k[:-1] == prefix]
            items.sort(key=lambda kv: -kv[1])
            out = []
            for key, count in items:
                avg_eval = eval_sums[key] / count
                wdl = wdl_probs(avg_eval, white_ctx.elo, black_ctx.elo, white_ctx.time_control)
                out.append(
                    {
                        "move": key[-1],
                        "path": list(key),
                        "side": "white" if (ply % 2 == 0) == (root.side_to_move == "white") else "black",
                        "count": count,
                        "cond": count / parent_count if parent_count > 0 else 0.0,
                        "cum": count / rollouts,
                        "eval_cp": avg_eval,
                        "wdl": wdl,
                        "children": build(key, ply + 1, count),
                    }
                )
            return out

        tree = {"move": fen, "cum": 1.0, "cond": 1.0, "count": rollouts, "eval_cp": root.eval_cp, "children": build((), 0, rollouts)}
        top_lines = [
            {
                "line": list(path),
                "count": count,
                "probability": count / rollouts,
                "ci95": wilson_interval(count, rollouts),
                "eval_cp": eval_sums[path] / count,
            }
            for path, count in line_counts.most_common(top_k)
        ]
        return MatchupResult(
            scenario=f"fen:{fen}",
            time_control=white_ctx.time_control,
            white_name=ARCHETYPES[self.white_key]["name"],
            black_name=ARCHETYPES[self.black_key]["name"],
            engine_best=best,
            depth1_exact=depth1,
            deviation_rate=dev,
            entropy_bits=entropy_bits(depth1),
            expected_wdl=expected_wdl,
            top_lines=top_lines,
            tree=tree,
            rollouts=rollouts,
        )


def compare_time_controls(
    scenario: str = "retaliation",
    white: str = "magnus",
    black: str = "hikaru",
    streak: int = 0,
    match_state: str = "normal",
    rollouts: int = 3000,
    seed: int = 0,
) -> list[MatchupResult]:
    out = []
    for tc in ("classical", "rapid", "blitz", "bullet"):
        sim = MatchupSimulator(white=white, black=black, num_particles=1000, seed=seed)
        wc = make_context(white, black, time_control=tc, streak=streak, match_state=match_state)
        bc = make_context(black, white, time_control=tc, streak=0)
        out.append(sim.project_tree(scenario, wc, bc, depth=3, rollouts=rollouts, seed=seed))
    return out
