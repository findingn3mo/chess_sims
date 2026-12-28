"""Chess trait-weighted decision model plugging into mc.core.ParticleFilter.

Separates mathematical optimality (engine centipawn loss) from latent player
traits (risk appetite, sharpness preference, endgame grind, novelty drive,
tilt sensitivity, time-trouble calm) and game situation (time control, clock,
winning/losing streak, match score, opponent's previous move).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np

from mc.core import logsumexp

TRAIT_NAMES: tuple[str, ...] = (
    "risk_appetite",
    "sharpness_pref",
    "endgame_grind",
    "novelty_drive",
    "tilt_sensitivity",
    "time_trouble_calm",
)
T_RISK, T_SHARP, T_GRIND, T_NOV, T_TILT, T_CALM = range(len(TRAIT_NAMES))

TIME_CONTROLS: dict[str, dict[str, float]] = {
    "classical": {"beta_scale": 3.80, "default_clock": 3600.0, "chaos_amp": 0.75, "draw_bonus": 0.22},
    "rapid":     {"beta_scale": 2.70, "default_clock": 900.0,  "chaos_amp": 1.00, "draw_bonus": 0.14},
    "blitz":     {"beta_scale": 1.90, "default_clock": 180.0,  "chaos_amp": 1.25, "draw_bonus": 0.06},
    "bullet":    {"beta_scale": 1.25, "default_clock": 60.0,   "chaos_amp": 1.45, "draw_bonus": 0.00},
}


@dataclass(frozen=True)
class GameContext:
    time_control: str = "blitz"
    clock_sec: float = 180.0
    elo: float = 2850.0
    opponent_elo: float = 2830.0
    streak: int = 0
    eval_cp: float = 0.0
    match_state: str = "normal"  # "normal", "need_win", "draw_ok"
    prev_sharpness: float = 0.0
    prev_provocative: bool = False

    def with_updates(self, **kwargs: Any) -> "GameContext":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class CandidateMove:
    san: str
    label: str
    style: str  # "engine_best", "solid", "sharp", "sideline", "grind", "retaliate", "simplify"
    cp_loss: float  # >= 0; 0 is the mathematical engine best move
    sharpness: float = 0.0
    risk: float = 0.0
    novelty: float = 0.0
    endgame_entry: float = 0.0
    simplification: float = 0.0
    retaliation: float = 0.0
    eval_after_cp: float = 0.0  # from White's perspective
    provocative: bool = False
    next_node: str | None = None


@dataclass(frozen=True)
class ChessNode:
    node_id: str
    phase: str  # "opening", "middlegame", "endgame"
    side_to_move: str  # "white" or "black"
    description: str
    eval_cp: float  # from White's perspective
    moves: tuple[CandidateMove, ...]


def wdl_probs(eval_cp_white: float, white_elo: float, black_elo: float, time_control: str = "blitz") -> dict[str, float]:
    """Smooth logistic Win / Draw / Loss probabilities from White's perspective."""
    tc = TIME_CONTROLS[time_control]
    adj_cp = eval_cp_white + 0.18 * (white_elo - black_elo)
    d_logit = -0.35 + 4.8 * tc["draw_bonus"] - 0.0028 * abs(adj_cp)
    w_logit = adj_cp / 160.0
    b_logit = -adj_cp / 160.0
    arr = np.array([w_logit, d_logit, b_logit], dtype=np.float64)
    arr = arr - float(logsumexp(arr))
    probs = np.exp(arr)
    probs = probs / probs.sum()
    return {"win": float(probs[0]), "draw": float(probs[1]), "loss": float(probs[2])}


def engine_best_move(node: ChessNode) -> CandidateMove:
    return min(node.moves, key=lambda m: m.cp_loss)


def move_feature_matrix(node: ChessNode, ctx: GameContext) -> tuple[np.ndarray, np.ndarray]:
    """Return (phi [A, D], static_bias [A]) for all candidate moves at `node` under `ctx`."""
    tc = TIME_CONTROLS[ctx.time_control]
    clock_frac = min(1.0, max(0.05, ctx.clock_sec / tc["default_clock"]))
    pressure = 1.0 - clock_frac
    neg_streak = max(0, -ctx.streak) / 3.0
    prov = ctx.prev_sharpness if ctx.prev_provocative else 0.3 * ctx.prev_sharpness
    slight_edge = 1.0 if 15.0 <= abs(ctx.eval_cp) <= 120.0 else 0.3
    nov_mult = 1.15 if ctx.time_control in ("blitz", "bullet") else 0.75

    a_n = len(node.moves)
    phi = np.zeros((a_n, len(TRAIT_NAMES)), dtype=np.float64)
    bias = np.zeros(a_n, dtype=np.float64)

    for i, mv in enumerate(node.moves):
        phi[i, T_RISK] = mv.risk * tc["chaos_amp"]
        phi[i, T_SHARP] = mv.sharpness * tc["chaos_amp"]
        phi[i, T_GRIND] = mv.endgame_entry + 0.35 * (1.0 - mv.simplification) * slight_edge
        phi[i, T_NOV] = mv.novelty * nov_mult
        phi[i, T_TILT] = (neg_streak + prov) * (0.9 * mv.retaliation + 0.6 * mv.risk - 0.5 * mv.simplification)
        phi[i, T_CALM] = pressure * (0.65 * (1.0 if mv.cp_loss == 0 else 0.0) - 0.45 * mv.risk)

        b = 0.0
        if ctx.match_state == "need_win":
            b += -1.1 * mv.simplification + 0.45 * mv.risk + 0.35 * mv.sharpness
        elif ctx.match_state == "draw_ok":
            b += 0.9 * mv.simplification - 0.55 * mv.risk
        if ctx.streak > 0:
            b += 0.12 * min(ctx.streak, 4) * (mv.endgame_entry + 0.5 * mv.retaliation)
        if ctx.prev_provocative:
            b -= 0.25 * mv.simplification
        bias[i] = b

    return phi, bias


def precision_beta(ctx: GameContext, particles: np.ndarray) -> np.ndarray:
    """Engine-optimality precision beta for each particle. Shape [M]."""
    tc = TIME_CONTROLS[ctx.time_control]
    elo_mult = max(0.35, 1.0 + (ctx.elo - 2400.0) / 800.0)
    clock_frac = min(1.0, max(0.05, ctx.clock_sec / tc["default_clock"]))
    pressure = 1.0 - clock_frac
    calm = np.clip(particles[:, T_CALM], -2.0, 2.0)
    calm_mod = 1.0 - pressure * (0.45 - 0.18 * calm)
    return tc["beta_scale"] * elo_mult * np.clip(calm_mod, 0.35, 1.35)


class ChessDecisionModel:
    """Implements mc.core.DecisionModel for trait-driven chess move choices.

    The state passed to ParticleFilter is a dict: {"node": ChessNode, "ctx": GameContext}.
    """

    def __init__(
        self,
        prior_mean: Sequence[float] | np.ndarray | None = None,
        prior_cov: Sequence[Sequence[float]] | np.ndarray | None = None,
    ):
        d = len(TRAIT_NAMES)
        self.prior_mean = np.zeros(d, dtype=np.float64) if prior_mean is None else np.asarray(prior_mean, dtype=np.float64)
        self.prior_cov = np.eye(d, dtype=np.float64) if prior_cov is None else np.asarray(prior_cov, dtype=np.float64)
        self._chol = np.linalg.cholesky(self.prior_cov)
        self._inv_cov = np.linalg.inv(self.prior_cov)
        self._log_det = float(np.linalg.slogdet(self.prior_cov)[1])

    def sample_prior(self, m: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.normal(size=(m, len(TRAIT_NAMES)))
        return self.prior_mean[None, :] + z @ self._chol.T

    def log_prior(self, particles: np.ndarray) -> np.ndarray:
        diff = particles - self.prior_mean[None, :]
        quad = np.einsum("mi,ij,mj->m", diff, self._inv_cov, diff)
        d = len(TRAIT_NAMES)
        return -0.5 * (quad + self._log_det + d * math.log(2.0 * math.pi))

    def move_log_probs(self, state: dict[str, Any], particles: np.ndarray) -> np.ndarray:
        """Exact log P(move | node, ctx, theta) for every particle. Shape [M, A]."""
        node: ChessNode = state["node"]
        ctx: GameContext = state["ctx"]
        phi, bias = move_feature_matrix(node, ctx)
        cp_loss = np.array([m.cp_loss for m in node.moves], dtype=np.float64)
        beta = precision_beta(ctx, particles)  # [M]
        engine_term = -beta[:, None] * (cp_loss[None, :] / 100.0)
        trait_term = particles @ phi.T
        logits = engine_term + trait_term + bias[None, :]
        return logits - np.asarray(logsumexp(logits, axis=1))[:, None]

    def log_likelihood(self, state: dict[str, Any], decision: str, particles: np.ndarray) -> np.ndarray:
        node: ChessNode = state["node"]
        idx = next(i for i, m in enumerate(node.moves) if m.san == decision)
        return self.move_log_probs(state, particles)[:, idx]

    def predictive_step(self, state: dict[str, Any], particles: np.ndarray, weights: np.ndarray) -> dict[str, float]:
        node: ChessNode = state["node"]
        probs = np.exp(self.move_log_probs(state, particles))
        avg = weights @ probs
        avg = avg / avg.sum()
        return {m.san: float(avg[i]) for i, m in enumerate(node.moves)}

    def deviation_rate(self, state: dict[str, Any], particles: np.ndarray, weights: np.ndarray) -> float:
        """Probability that the player skips the mathematical engine best move."""
        node: ChessNode = state["node"]
        best = engine_best_move(node).san
        pred = self.predictive_step(state, particles, weights)
        return max(0.0, 1.0 - pred.get(best, 0.0))

    def step_rollout(
        self,
        state: dict[str, Any],
        particle_idx: int,
        particles: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[str, dict[str, Any], float]:
        node: ChessNode = state["node"]
        lp = self.move_log_probs(state, particles[particle_idx : particle_idx + 1])[0]
        probs = np.exp(lp)
        probs = probs / probs.sum()
        idx = int(rng.choice(len(node.moves), p=probs))
        mv = node.moves[idx]
        nxt_ctx = state["ctx"].with_updates(
            eval_cp=mv.eval_after_cp,
            prev_sharpness=mv.sharpness,
            prev_provocative=mv.provocative,
        )
        return mv.san, {"node": node, "ctx": nxt_ctx, "move": mv}, float(lp[idx])
