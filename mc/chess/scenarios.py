"""Curated offline chess decision trees and illustrative player archetypes.

NOTE: Archetype priors (`magnus`, `hikaru`) and candidate move features are
curated illustrative values for offline proof-of-concept testing — NOT fitted
from real PGN/Stockfish datasets yet. Use mc/chess/adapters.py to plug in real
game logs and engine evaluations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .model import CandidateMove, ChessNode, TRAIT_NAMES

# Order: (risk_appetite, sharpness_pref, endgame_grind, novelty_drive, tilt_sensitivity, time_trouble_calm)
ARCHETYPES: dict[str, dict[str, Any]] = {
    "magnus": {
        "name": "Magnus Carlsen",
        "elo": {"classical": 2830.0, "rapid": 2825.0, "blitz": 2890.0, "bullet": 2950.0},
        "mean": np.array([0.15, 0.05, 1.35, 0.65, -0.35, 1.25], dtype=np.float64),
        "std":  np.array([0.45, 0.45, 0.40, 0.45,  0.35, 0.35], dtype=np.float64),
        "note": "Illustrative archetype: elite endgame squeeze, calm under clock pressure, low tilt, willing to try sidelines.",
    },
    "hikaru": {
        "name": "Hikaru Nakamura",
        "elo": {"classical": 2802.0, "rapid": 2765.0, "blitz": 2880.0, "bullet": 2945.0},
        "mean": np.array([0.75, 1.05, 0.25, 0.55, 0.45, 1.35], dtype=np.float64),
        "std":  np.array([0.45, 0.45, 0.45, 0.45, 0.40, 0.35], dtype=np.float64),
        "note": "Illustrative archetype: sharper tactical appetite, strong speed-chess intuition, readily retaliates.",
    },
    "unknown": {
        "name": "Unknown Player",
        "elo": {"classical": 2780.0, "rapid": 2780.0, "blitz": 2820.0, "bullet": 2850.0},
        "mean": np.zeros(len(TRAIT_NAMES), dtype=np.float64),
        "std":  np.ones(len(TRAIT_NAMES), dtype=np.float64),
        "note": "Uninformative N(0, I) prior used for Bayesian player-style inference.",
    },
}


# ---------------------------------------------------------------------------
# Scenario 1: Opening tree (White Move 1 -> Black Reply -> White Move 2/3)
# ---------------------------------------------------------------------------
_OPENING_NODES: dict[str, ChessNode] = {
    "open_root": ChessNode(
        node_id="open_root",
        phase="opening",
        side_to_move="white",
        description="Starting position (Move 1). Engine prefers e4/d4 marginally; sidelines trade tiny eval for surprise.",
        eval_cp=20.0,
        moves=(
            CandidateMove("e4", "Mainline open", "engine_best", cp_loss=0.0, sharpness=0.75, risk=0.45, novelty=0.10, endgame_entry=0.0, simplification=0.0, retaliation=0.25, eval_after_cp=20.0, provocative=True, next_node="open_after_e4"),
            CandidateMove("d4", "Positional squeeze", "grind", cp_loss=3.0, sharpness=0.35, risk=0.15, novelty=0.10, endgame_entry=0.75, simplification=0.20, retaliation=0.0, eval_after_cp=17.0, next_node="open_after_d4"),
            CandidateMove("c4", "English sideline", "sideline", cp_loss=10.0, sharpness=0.25, risk=0.20, novelty=0.80, endgame_entry=0.60, simplification=0.15, retaliation=0.0, eval_after_cp=10.0, next_node="open_after_c4"),
            CandidateMove("Nf3", "Flexible Reti", "solid", cp_loss=12.0, sharpness=0.15, risk=0.05, novelty=0.65, endgame_entry=0.45, simplification=0.30, retaliation=0.0, eval_after_cp=8.0, next_node="open_after_c4"),
        ),
    ),
    "open_after_e4": ChessNode(
        node_id="open_after_e4",
        phase="opening",
        side_to_move="black",
        description="After 1. e4. Black picks between Sicilian counter-punch, solid e5, or fighting sidelines.",
        eval_cp=20.0,
        moves=(
            CandidateMove("e5", "Classical symmetry", "engine_best", cp_loss=0.0, sharpness=0.45, risk=0.15, novelty=0.05, endgame_entry=0.45, simplification=0.35, retaliation=0.10, eval_after_cp=20.0, next_node="open_e4_e5"),
            CandidateMove("c5", "Sicilian counter", "sharp", cp_loss=5.0, sharpness=0.95, risk=0.70, novelty=0.20, endgame_entry=0.10, simplification=0.0, retaliation=0.85, eval_after_cp=25.0, provocative=True, next_node="open_e4_c5"),
            CandidateMove("e6", "French / flexible", "solid", cp_loss=18.0, sharpness=0.30, risk=0.25, novelty=0.55, endgame_entry=0.55, simplification=0.20, retaliation=0.15, eval_after_cp=38.0, next_node="open_e4_e5"),
        ),
    ),
    "open_after_d4": ChessNode(
        node_id="open_after_d4",
        phase="opening",
        side_to_move="black",
        description="After 1. d4. Black chooses between dynamic Nf6 or rock-solid d5.",
        eval_cp=17.0,
        moves=(
            CandidateMove("Nf6", "Indian complex", "engine_best", cp_loss=0.0, sharpness=0.55, risk=0.35, novelty=0.15, endgame_entry=0.40, simplification=0.10, retaliation=0.35, eval_after_cp=17.0, next_node="open_d4_nf6"),
            CandidateMove("d5", "Classical QGD", "solid", cp_loss=4.0, sharpness=0.20, risk=0.05, novelty=0.05, endgame_entry=0.65, simplification=0.40, retaliation=0.0, eval_after_cp=21.0, next_node="open_d4_nf6"),
            CandidateMove("f5", "Dutch gamble", "retaliate", cp_loss=42.0, sharpness=0.95, risk=0.95, novelty=0.85, endgame_entry=0.0, simplification=0.0, retaliation=0.90, eval_after_cp=59.0, provocative=True, next_node="open_d4_nf6"),
        ),
    ),
    "open_after_c4": ChessNode(
        node_id="open_after_c4",
        phase="opening",
        side_to_move="black",
        description="After flexible flank opening (1. c4 / 1. Nf3).",
        eval_cp=10.0,
        moves=(
            CandidateMove("e5", "Claim center", "engine_best", cp_loss=0.0, sharpness=0.65, risk=0.40, novelty=0.20, endgame_entry=0.20, simplification=0.10, retaliation=0.45, eval_after_cp=10.0, next_node="open_d4_nf6"),
            CandidateMove("Nf6", "Keep tension", "solid", cp_loss=3.0, sharpness=0.30, risk=0.15, novelty=0.15, endgame_entry=0.65, simplification=0.25, retaliation=0.0, eval_after_cp=13.0, next_node="open_d4_nf6"),
            CandidateMove("c5", "Symmetrical", "grind", cp_loss=9.0, sharpness=0.25, risk=0.10, novelty=0.45, endgame_entry=0.70, simplification=0.40, retaliation=0.0, eval_after_cp=19.0, next_node="open_d4_nf6"),
        ),
    ),
    "open_e4_e5": ChessNode(
        node_id="open_e4_e5",
        phase="opening",
        side_to_move="white",
        description="Open Game (1. e4 e5). Mainline Ruy Lopez vs. sharp King's Gambit vs. quiet Italian squeeze.",
        eval_cp=20.0,
        moves=(
            CandidateMove("Bb5", "Ruy Lopez (best)", "engine_best", cp_loss=0.0, sharpness=0.45, risk=0.15, novelty=0.05, endgame_entry=0.70, simplification=0.25, retaliation=0.10, eval_after_cp=20.0),
            CandidateMove("Bc4", "Italian slow grind", "grind", cp_loss=6.0, sharpness=0.30, risk=0.10, novelty=0.35, endgame_entry=0.80, simplification=0.20, retaliation=0.0, eval_after_cp=14.0),
            CandidateMove("f4", "King's Gambit blitz", "retaliate", cp_loss=68.0, sharpness=1.0, risk=0.95, novelty=0.90, endgame_entry=0.0, simplification=0.0, retaliation=0.95, eval_after_cp=-48.0),
        ),
    ),
    "open_e4_c5": ChessNode(
        node_id="open_e4_c5",
        phase="opening",
        side_to_move="white",
        description="After 1. e4 c5 (Sicilian provocation). Open Sicilian vs. Rossolimo vs. Alapin.",
        eval_cp=25.0,
        moves=(
            CandidateMove("Nf3/d4", "Open Sicilian (best)", "engine_best", cp_loss=0.0, sharpness=0.95, risk=0.65, novelty=0.10, endgame_entry=0.10, simplification=0.0, retaliation=0.75, eval_after_cp=25.0),
            CandidateMove("Bb5", "Rossolimo squeeze", "grind", cp_loss=8.0, sharpness=0.30, risk=0.15, novelty=0.45, endgame_entry=0.85, simplification=0.35, retaliation=0.05, eval_after_cp=17.0),
            CandidateMove("c3", "Alapin practical", "sideline", cp_loss=24.0, sharpness=0.35, risk=0.20, novelty=0.75, endgame_entry=0.40, simplification=0.25, retaliation=0.15, eval_after_cp=1.0),
        ),
    ),
    "open_d4_nf6": ChessNode(
        node_id="open_d4_nf6",
        phase="opening",
        side_to_move="white",
        description="Closed game structure. Catalan endgame pressure vs. sharp Benoni/Trompowsky attack.",
        eval_cp=18.0,
        moves=(
            CandidateMove("g3", "Catalan squeeze (best)", "engine_best", cp_loss=0.0, sharpness=0.35, risk=0.15, novelty=0.20, endgame_entry=0.90, simplification=0.20, retaliation=0.0, eval_after_cp=18.0),
            CandidateMove("Bg5", "Trompowsky ambush", "sharp", cp_loss=18.0, sharpness=0.80, risk=0.60, novelty=0.75, endgame_entry=0.15, simplification=0.05, retaliation=0.65, eval_after_cp=0.0),
            CandidateMove("Nf3", "Solid London/QGD", "solid", cp_loss=7.0, sharpness=0.15, risk=0.05, novelty=0.15, endgame_entry=0.60, simplification=0.40, retaliation=0.0, eval_after_cp=11.0),
        ),
    ),
}


# ---------------------------------------------------------------------------
# Scenario 2: Middlegame retaliation (opponent throws a sharp sacrifice)
# ---------------------------------------------------------------------------
_RETALIATION_NODES: dict[str, ChessNode] = {
    "ret_root": ChessNode(
        node_id="ret_root",
        phase="middlegame",
        side_to_move="white",
        description="Black just played a provocative ...g5-g4 / exchange sac threat. Accepting is objectively best (+65cp), but messy under time pressure.",
        eval_cp=65.0,
        moves=(
            CandidateMove("Nxg5!", "Accept & calculate (best)", "engine_best", cp_loss=0.0, sharpness=0.75, risk=0.50, novelty=0.10, endgame_entry=0.10, simplification=0.15, retaliation=0.55, eval_after_cp=65.0, provocative=True, next_node="ret_sharp_reply"),
            CandidateMove("f4!?", "Counter-punch center", "retaliate", cp_loss=24.0, sharpness=0.95, risk=0.85, novelty=0.55, endgame_entry=0.0, simplification=0.0, retaliation=0.95, eval_after_cp=41.0, provocative=True, next_node="ret_sharp_reply"),
            CandidateMove("Qd3", "Solid prophylactic step", "solid", cp_loss=30.0, sharpness=0.25, risk=0.10, novelty=0.15, endgame_entry=0.60, simplification=0.35, retaliation=0.0, eval_after_cp=35.0, next_node="ret_quiet_reply"),
            CandidateMove("Qxd6", "Trade queens & grind", "grind", cp_loss=18.0, sharpness=0.15, risk=0.05, novelty=0.10, endgame_entry=0.95, simplification=0.65, retaliation=0.0, eval_after_cp=47.0, next_node="ret_quiet_reply"),
        ),
    ),
    "ret_sharp_reply": ChessNode(
        node_id="ret_sharp_reply",
        phase="middlegame",
        side_to_move="black",
        description="Sharp complications on the board. Black decides whether to double down or bail out.",
        eval_cp=50.0,
        moves=(
            CandidateMove("Qh4+", "All-out forcing check", "retaliate", cp_loss=15.0, sharpness=1.0, risk=0.90, novelty=0.35, endgame_entry=0.0, simplification=0.0, retaliation=0.95, eval_after_cp=65.0, provocative=True, next_node="ret_white_finish"),
            CandidateMove("Bxg5", "Recapture objectively", "engine_best", cp_loss=0.0, sharpness=0.60, risk=0.35, novelty=0.0, endgame_entry=0.20, simplification=0.25, retaliation=0.35, eval_after_cp=50.0, next_node="ret_white_finish"),
            CandidateMove("Qe7", "Retreat & regroup", "solid", cp_loss=38.0, sharpness=0.20, risk=0.10, novelty=0.05, endgame_entry=0.45, simplification=0.35, retaliation=0.0, eval_after_cp=88.0, next_node="ret_white_finish"),
        ),
    ),
    "ret_quiet_reply": ChessNode(
        node_id="ret_quiet_reply",
        phase="middlegame",
        side_to_move="black",
        description="Position cooled slightly. Black can provoke again or accept a technical defense.",
        eval_cp=40.0,
        moves=(
            CandidateMove("c5", "Active counterplay (best)", "engine_best", cp_loss=0.0, sharpness=0.55, risk=0.35, novelty=0.20, endgame_entry=0.20, simplification=0.10, retaliation=0.45, eval_after_cp=40.0, next_node="ret_white_finish"),
            CandidateMove("Nxd6", "Hold passive endgame", "solid", cp_loss=14.0, sharpness=0.10, risk=0.05, novelty=0.0, endgame_entry=0.80, simplification=0.60, retaliation=0.0, eval_after_cp=54.0, next_node="ret_white_finish"),
            CandidateMove("h5", "Re-ignite kingside", "retaliate", cp_loss=48.0, sharpness=0.90, risk=0.85, novelty=0.65, endgame_entry=0.0, simplification=0.0, retaliation=0.85, eval_after_cp=88.0, provocative=True, next_node="ret_white_finish"),
        ),
    ),
    "ret_white_finish": ChessNode(
        node_id="ret_white_finish",
        phase="middlegame",
        side_to_move="white",
        description="Conversion moment: punish accurately, simplify safely, or push for a crushing attack.",
        eval_cp=60.0,
        moves=(
            CandidateMove("Rfe1", "Central precision (best)", "engine_best", cp_loss=0.0, sharpness=0.40, risk=0.15, novelty=0.05, endgame_entry=0.55, simplification=0.25, retaliation=0.15, eval_after_cp=60.0),
            CandidateMove("e5!", "Knockout tactical blow", "sharp", cp_loss=22.0, sharpness=0.95, risk=0.80, novelty=0.40, endgame_entry=0.0, simplification=0.0, retaliation=0.85, eval_after_cp=38.0),
            CandidateMove("Kf1", "Safe consolidation", "grind", cp_loss=10.0, sharpness=0.15, risk=0.05, novelty=0.0, endgame_entry=0.85, simplification=0.45, retaliation=0.0, eval_after_cp=50.0),
        ),
    ),
}


# ---------------------------------------------------------------------------
# Scenario 3: Technical endgame grind (+42 cp slight edge)
# ---------------------------------------------------------------------------
_ENDGAME_NODES: dict[str, ChessNode] = {
    "end_root": ChessNode(
        node_id="end_root",
        phase="endgame",
        side_to_move="white",
        description="Slight technical edge (+42cp). Engine likes exact centralization; a grinder loves keeping annoying imbalances alive.",
        eval_cp=42.0,
        moves=(
            CandidateMove("Ke3", "Exact centralization (best)", "engine_best", cp_loss=0.0, sharpness=0.15, risk=0.05, novelty=0.05, endgame_entry=0.75, simplification=0.25, retaliation=0.0, eval_after_cp=42.0, next_node="end_reply"),
            CandidateMove("h4!", "Minor-piece squeeze", "grind", cp_loss=6.0, sharpness=0.25, risk=0.15, novelty=0.40, endgame_entry=1.00, simplification=0.05, retaliation=0.10, eval_after_cp=36.0, next_node="end_reply"),
            CandidateMove("Rxe8", "Liquidated drawn rook end", "simplify", cp_loss=28.0, sharpness=0.05, risk=0.0, novelty=0.0, endgame_entry=0.20, simplification=0.95, retaliation=0.0, eval_after_cp=14.0, next_node="end_reply"),
            CandidateMove("g4!?", "Speculative pawn push", "sharp", cp_loss=38.0, sharpness=0.85, risk=0.85, novelty=0.70, endgame_entry=0.25, simplification=0.0, retaliation=0.55, eval_after_cp=4.0, provocative=True, next_node="end_reply"),
        ),
    ),
    "end_reply": ChessNode(
        node_id="end_reply",
        phase="endgame",
        side_to_move="black",
        description="Black chooses between passive fortress defense or active counter-push.",
        eval_cp=36.0,
        moves=(
            CandidateMove("Kd6", "Active king (best)", "engine_best", cp_loss=0.0, sharpness=0.20, risk=0.10, novelty=0.05, endgame_entry=0.70, simplification=0.35, retaliation=0.0, eval_after_cp=36.0, next_node="end_finish"),
            CandidateMove("f5", "Create counterplay", "retaliate", cp_loss=20.0, sharpness=0.80, risk=0.70, novelty=0.35, endgame_entry=0.20, simplification=0.15, retaliation=0.80, eval_after_cp=56.0, provocative=True, next_node="end_finish"),
            CandidateMove("a6", "Sit tight fortress", "solid", cp_loss=10.0, sharpness=0.05, risk=0.0, novelty=0.0, endgame_entry=0.60, simplification=0.55, retaliation=0.0, eval_after_cp=46.0, next_node="end_finish"),
        ),
    ),
    "end_finish": ChessNode(
        node_id="end_finish",
        phase="endgame",
        side_to_move="white",
        description="Fifth-hour squeeze: repeat to gain time, trade down, or break through.",
        eval_cp=44.0,
        moves=(
            CandidateMove("Kd4", "Maximum clamp (best)", "engine_best", cp_loss=0.0, sharpness=0.20, risk=0.10, novelty=0.0, endgame_entry=0.90, simplification=0.20, retaliation=0.0, eval_after_cp=44.0),
            CandidateMove("c5!", "Dynamic breakthrough", "sharp", cp_loss=19.0, sharpness=0.85, risk=0.75, novelty=0.45, endgame_entry=0.25, simplification=0.0, retaliation=0.55, eval_after_cp=25.0),
            CandidateMove("Rb8", "Bank the half-point", "simplify", cp_loss=30.0, sharpness=0.05, risk=0.0, novelty=0.0, endgame_entry=0.10, simplification=0.95, retaliation=0.0, eval_after_cp=14.0),
        ),
    ),
}

SCENARIOS: dict[str, dict[str, Any]] = {
    "opening": {"title": "Opening (Move 1 → Reply → Follow-up)", "root": "open_root", "nodes": _OPENING_NODES},
    "retaliation": {"title": "Middlegame Retaliation (Provocative Sacrifice)", "root": "ret_root", "nodes": _RETALIATION_NODES},
    "endgame": {"title": "Technical Endgame Grind (+42 cp)", "root": "end_root", "nodes": _ENDGAME_NODES},
}


def get_scenario(name: str) -> tuple[ChessNode, dict[str, ChessNode]]:
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Choose from {sorted(SCENARIOS)}.")
    sc = SCENARIOS[name]
    nodes = sc["nodes"]
    return nodes[sc["root"]], nodes
