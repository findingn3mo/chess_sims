"""Stockfish UCI adapter with SQLite FEN caching, WDL output, and auto trait labeling.

Converts raw engine MultiPV evaluations into `CandidateMove` / `ChessNode` objects
that plug directly into `mc.chess.model.ChessDecisionModel` and `MatchupSimulator`.

Supports injecting a mock engine in unit tests so the entire pipeline runs offline
without requiring a Stockfish binary.
"""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .model import CandidateMove, ChessNode, wdl_probs

DEFAULT_CACHE_PATH = Path(".local/chess/sf_cache.sqlite")
PIECE_VALUES = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}  # pawn=1 .. king=0


def find_stockfish_binary(explicit: str | None = None) -> str | None:
    """Locate Stockfish binary via explicit path, PATH, or local `.local/bin/`."""
    if explicit:
        p = Path(explicit)
        if p.exists():
            return str(p)
        hit = shutil.which(explicit)
        if hit:
            return hit
        return None
    hit = shutil.which("stockfish")
    if hit:
        return hit
    local_bin = Path(".local/bin")
    if local_bin.exists():
        for exe in sorted(local_bin.rglob("*stockfish*.exe")) + sorted(local_bin.rglob("stockfish")):
            if exe.is_file():
                return str(exe)
    return None


@dataclass(frozen=True)
class CandidateEval:
    san: str
    uci: str
    eval_cp: float          # White's perspective (+ favors White)
    cp_loss: float          # >= 0; 0 is best for side to move
    wdl: tuple[float, float, float]  # (win, draw, loss) from side-to-move perspective
    pv: tuple[str, ...]
    sharpness: float
    risk: float
    novelty: float
    endgame_entry: float
    simplification: float
    retaliation: float
    provocative: bool
    next_fen: str

    def to_candidate_move(self, rank: int) -> CandidateMove:
        if self.cp_loss == 0.0:
            style = "engine_best"
        elif self.simplification >= 0.65:
            style = "simplify"
        elif self.endgame_entry >= 0.65:
            style = "grind"
        elif self.retaliation >= 0.65:
            style = "retaliate"
        elif self.sharpness >= 0.65:
            style = "sharp"
        else:
            style = "solid"
        label = f"#{rank} {self.san}" if rank > 0 else self.san
        return CandidateMove(
            san=self.san,
            label=label,
            style=style,
            cp_loss=self.cp_loss,
            sharpness=self.sharpness,
            risk=self.risk,
            novelty=self.novelty,
            endgame_entry=self.endgame_entry,
            simplification=self.simplification,
            retaliation=self.retaliation,
            eval_after_cp=self.eval_cp,
            provocative=self.provocative,
            next_node=self.next_fen,
        )


def _non_pawn_material(board: Any) -> int:
    total = 0
    for sq, piece in board.piece_map().items():
        if piece.piece_type not in (1, 6):
            total += PIECE_VALUES.get(piece.piece_type, 0)
    return total


def _phase_name(board: Any) -> str:
    mat = _non_pawn_material(board)
    if board.fullmove_number <= 10 and mat >= 50:
        return "opening"
    if mat <= 26:
        return "endgame"
    return "middlegame"


def _derive_move_features(
    board: Any,
    mv: Any,
    eval_cp_white: float,
    cp_loss: float,
    best_draw_prob: float,
    cand_draw_prob: float,
    pv_spread_cp: float,
    pv_len: int,
    prev_provocative: bool,
    rank: int,
) -> dict[str, Any]:
    """Derive normalized [0, 1] CandidateMove trait features from board & MultiPV."""
    mat_before = _non_pawn_material(board)
    is_capture = board.is_capture(mv)
    is_check = board.gives_check(mv)
    moved_piece = board.piece_at(mv.from_square)
    moved_val = PIECE_VALUES.get(moved_piece.piece_type, 0) if moved_piece else 0

    after = board.copy(stack=False)
    after.push(mv)
    mat_after = _non_pawn_material(after)
    traded_mat = max(0, mat_before - mat_after)
    next_fen = after.fen()

    # Queen trade or heavy material liquidation signals simplification.
    queen_trade = (moved_val == 9 and is_capture)
    simplification = min(1.0, (0.65 if queen_trade else 0.0) + traded_mat / 14.0)
    if is_check and not is_capture:
        simplification = max(0.0, simplification - 0.15)

    # Endgame entry triggers when remaining non-pawn material drops low.
    endgame_entry = 1.0 if mat_after <= 24 else max(0.0, min(1.0, (34 - mat_after) / 10.0))

    # Sharpness combines MultiPV spread, forcing tactics, and pawn-push tension.
    spread_term = min(1.0, pv_spread_cp / 180.0)
    tactic_term = (0.35 if is_capture else 0.0) + (0.30 if is_check else 0.0)
    sharpness = min(1.0, 0.45 * spread_term + 0.55 * tactic_term + (0.15 if moved_val == 1 and abs(mv.to_square // 8 - mv.from_square // 8) == 2 else 0.0))

    # Risk reflects draw-rate drop relative to top-1 plus eval cost / volatility.
    draw_drop = max(0.0, best_draw_prob - cand_draw_prob)
    risk = min(1.0, 1.8 * draw_drop + 0.45 * min(1.0, cp_loss / 120.0) + 0.25 * (1.0 - simplification) * spread_term)

    # Novelty proxy: lower engine rank in early/opening phase.
    novelty = min(1.0, (0.35 * max(0, rank - 1)) + (0.25 if board.fullmove_number <= 12 and rank >= 2 else 0.0))

    # Retaliation: forcing counter-move right after an opponent's provocative move.
    retaliation = min(1.0, (0.45 if is_capture else 0.0) + (0.45 if is_check else 0.0) + (0.25 if prev_provocative and sharpness >= 0.45 else 0.0))
    provocative = bool((is_check or (is_capture and traded_mat >= 3) or sharpness >= 0.65) and cp_loss <= 150.0)

    return {
        "sharpness": round(sharpness, 4),
        "risk": round(risk, 4),
        "novelty": round(novelty, 4),
        "endgame_entry": round(endgame_entry, 4),
        "simplification": round(simplification, 4),
        "retaliation": round(retaliation, 4),
        "provocative": provocative,
        "next_fen": next_fen,
    }


class StockfishCache:
    """Persistent SQLite cache keyed by (fen, depth, multipv)."""

    def __init__(self, path: Path | str = DEFAULT_CACHE_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evals (
                fen TEXT NOT NULL,
                depth INTEGER NOT NULL,
                multipv INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (fen, depth, multipv)
            )
            """
        )
        self._conn.commit()

    def get(self, fen: str, depth: int, multipv: int) -> list[dict[str, Any]] | None:
        row = self._conn.execute(
            "SELECT payload_json FROM evals WHERE fen = ? AND depth = ? AND multipv = ?",
            (fen, depth, multipv),
        ).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def put(self, fen: str, depth: int, multipv: int, payload: list[dict[str, Any]]) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO evals (fen, depth, multipv, payload_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (fen, depth, multipv, json.dumps(payload), time.time()),
        )
        self._conn.commit()

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM evals").fetchone()[0])

    def close(self) -> None:
        self._conn.close()


def _extract_score_white_cp(info: dict[str, Any]) -> float:
    score_obj = info["score"].white()
    cp = score_obj.score(mate_score=10000)
    return 0.0 if cp is None else float(cp)


def _extract_wdl_stm(info: dict[str, Any], board: Any, eval_cp_white: float) -> tuple[float, float, float]:
    wdl_obj = info.get("wdl")
    if wdl_obj is not None:
        rel = wdl_obj.relative
        total = max(1.0, float(rel.wins + rel.draws + rel.losses))
        return (rel.wins / total, rel.draws / total, rel.losses / total)
    # Fallback calibrated from White-perspective eval when WDL isn't emitted.
    wp = wdl_probs(eval_cp_white, 2800, 2800, "classical")
    if board.turn:
        return (wp["win"], wp["draw"], wp["loss"])
    return (wp["loss"], wp["draw"], wp["win"])


class StockfishAdapter:
    """Cached UCI Stockfish wrapper producing `CandidateEval` and `ChessNode` objects."""

    def __init__(
        self,
        binary_path: str | None = None,
        depth: int = 12,
        multipv: int = 4,
        threads: int = 2,
        hash_mb: int = 128,
        cache_path: Path | str | None = DEFAULT_CACHE_PATH,
        engine: Any | None = None,
    ) -> None:
        try:
            import chess  # type: ignore
            import chess.engine  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Stockfish adapter requires `python-chess` (`pip install chess`)."
            ) from exc

        self._chess = chess
        self._chess_engine = chess.engine
        self.depth = int(depth)
        self.multipv = int(multipv)
        self.cache = StockfishCache(cache_path) if cache_path is not None else None
        self.cache_hits = 0
        self.engine_calls = 0

        if engine is not None:
            self._engine = engine
            self._owns_engine = False
        else:
            resolved = find_stockfish_binary(binary_path)
            if not resolved:
                raise RuntimeError(
                    "Stockfish binary not found. Pass `--stockfish-path`, put `stockfish` on PATH, "
                    "or place the binary in `.local/bin/`."
                )
            self._engine = chess.engine.SimpleEngine.popen_uci(resolved)
            try:
                self._engine.configure({"Threads": threads, "Hash": hash_mb})
            except Exception:
                pass
            self._owns_engine = True

    def __enter__(self) -> "StockfishAdapter":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_engine and self._engine is not None:
            self._engine.quit()
            self._engine = None
        if self.cache is not None:
            self.cache.close()

    def _raw_analyse(self, board: Any, depth: int, multipv: int) -> list[dict[str, Any]]:
        fen = board.fen()
        if self.cache is not None:
            hit = self.cache.get(fen, depth, multipv)
            if hit is not None:
                self.cache_hits += 1
                return hit

        self.engine_calls += 1
        limit = self._chess_engine.Limit(depth=depth)
        infos = self._engine.analyse(board, limit, multipv=multipv)
        if isinstance(infos, dict):
            infos = [infos]

        # Build compact raw payload (PV in UCI, White cp, stm WDL, search nodes).
        raw: list[dict[str, Any]] = []
        best_stm_cp: float | None = None
        for info in infos:
            pv = info.get("pv", [])
            if not pv:
                continue
            eval_cp_white = _extract_score_white_cp(info)
            stm_cp = eval_cp_white if board.turn else -eval_cp_white
            if best_stm_cp is None:
                best_stm_cp = stm_cp
            cp_loss = max(0.0, best_stm_cp - stm_cp)
            wdl = _extract_wdl_stm(info, board, eval_cp_white)
            nodes = int(info.get("nodes", 0) or 0)
            raw.append(
                {
                    "uci": pv[0].uci(),
                    "san": board.san(pv[0]),
                    "eval_cp": round(eval_cp_white, 1),
                    "cp_loss": round(cp_loss, 1),
                    "wdl": [round(x, 4) for x in wdl],
                    "pv_uci": [m.uci() for m in pv[:8]],
                    "nodes": nodes,
                }
            )
        # Ensure sorted strictly by ascending cp_loss.
        raw.sort(key=lambda r: r["cp_loss"])
        if raw:
            floor_stm = raw[0]["eval_cp"] if board.turn else -raw[0]["eval_cp"]
            for r in raw:
                cur_stm = r["eval_cp"] if board.turn else -r["eval_cp"]
                r["cp_loss"] = round(max(0.0, floor_stm - cur_stm), 1)

        if self.cache is not None and raw:
            self.cache.put(fen, depth, multipv, raw)
        return raw

    def evaluate_fen(
        self,
        fen: str,
        top_k: int | None = None,
        depth: int | None = None,
        prev_provocative: bool = False,
    ) -> list[CandidateEval]:
        board = self._chess.Board(fen)
        k = self.multipv if top_k is None else int(top_k)
        d = self.depth if depth is None else int(depth)
        raw = self._raw_analyse(board, d, k)
        if not raw:
            return []

        best_draw = raw[0]["wdl"][1]
        pv_spread = (raw[1]["cp_loss"] - raw[0]["cp_loss"]) if len(raw) >= 2 else 0.0
        out: list[CandidateEval] = []
        for rank, r in enumerate(raw[:k], 1):
            mv = self._chess.Move.from_uci(r["uci"])
            # Convert PV to SAN safely.
            tmp = board.copy(stack=False)
            pv_san: list[str] = []
            for u in r.get("pv_uci", [r["uci"]]):
                pm = self._chess.Move.from_uci(u)
                if pm in tmp.legal_moves:
                    pv_san.append(tmp.san(pm))
                    tmp.push(pm)
                else:
                    break
            feats = _derive_move_features(
                board=board,
                mv=mv,
                eval_cp_white=r["eval_cp"],
                cp_loss=r["cp_loss"],
                best_draw_prob=best_draw,
                cand_draw_prob=r["wdl"][1],
                pv_spread_cp=pv_spread,
                pv_len=len(pv_san),
                prev_provocative=prev_provocative,
                rank=rank,
            )
            out.append(
                CandidateEval(
                    san=r["san"],
                    uci=r["uci"],
                    eval_cp=r["eval_cp"],
                    cp_loss=r["cp_loss"],
                    wdl=(r["wdl"][0], r["wdl"][1], r["wdl"][2]),
                    pv=tuple(pv_san),
                    **feats,
                )
            )
        return out

    def evaluate_candidates(self, fen: str, top_k: int = 4) -> list[dict[str, Any]]:
        """PositionEvaluator protocol compatibility."""
        return [asdict(c) for c in self.evaluate_fen(fen, top_k=top_k)]

    def build_node(
        self,
        fen: str,
        top_k: int | None = None,
        depth: int | None = None,
        prev_provocative: bool = False,
    ) -> ChessNode:
        board = self._chess.Board(fen)
        cands = self.evaluate_fen(fen, top_k=top_k, depth=depth, prev_provocative=prev_provocative)
        top_eval = cands[0].eval_cp if cands else 0.0
        side = "white" if board.turn else "black"
        phase = _phase_name(board)
        desc = f"{phase.title()} ({side} to move, eval {top_eval:+.0f}cp)"
        moves = tuple(c.to_candidate_move(rank=i + 1) for i, c in enumerate(cands))
        return ChessNode(
            node_id=fen,
            phase=phase,
            side_to_move=side,
            description=desc,
            eval_cp=top_eval,
            moves=moves,
        )

    def evaluate_played_move(
        self,
        fen: str,
        played_san: str,
        top_k: int | None = None,
        depth: int | None = None,
        prev_provocative: bool = False,
        shallow_depth: int | None = None,
    ) -> dict[str, Any] | None:
        """Audit an actual move played in a real game against Stockfish MultiPV.

        Optionally records shallow-vs-deep Value of Computation (`depth_diff_cp`,
        `shallow_agrees`, `voc_delta_cp`), search `nodes`, and `top1_top2_gap_cp`.
        """
        board = self._chess.Board(fen)
        try:
            mv = board.parse_san(played_san)
        except ValueError:
            return None
        canon_san = board.san(mv)
        k = self.multipv if top_k is None else int(top_k)
        d = self.depth if depth is None else int(depth)
        raw_deep = self._raw_analyse(board, d, k)
        cands = self.evaluate_fen(fen, top_k=k, depth=d, prev_provocative=prev_provocative)
        if not cands:
            return None

        best = cands[0]
        deep_stm_cp = best.eval_cp if board.turn else -best.eval_cp
        search_nodes = max((int(r.get("nodes", 0) or 0) for r in raw_deep), default=0)
        top1_top2_gap = round(float(cands[1].cp_loss - cands[0].cp_loss), 1) if len(cands) >= 2 else 0.0

        # Optional shallow-vs-deep horizon uncertainty (Russek et al. VoC Delta).
        shallow_agrees: bool | None = None
        depth_diff_cp: float | None = None
        voc_delta_cp: float | None = None
        if shallow_depth is not None and shallow_depth < d:
            sh_raw = self._raw_analyse(board, int(shallow_depth), 1)
            if sh_raw:
                sh_uci = sh_raw[0]["uci"]
                sh_cp_w = float(sh_raw[0]["eval_cp"])
                sh_stm_cp = sh_cp_w if board.turn else -sh_cp_w
                shallow_agrees = sh_uci == best.uci
                depth_diff_cp = round(abs(deep_stm_cp - sh_stm_cp), 1)
                if shallow_agrees:
                    voc_delta_cp = 0.0
                else:
                    sh_hit = next((c for c in cands if c.uci == sh_uci), None)
                    if sh_hit is not None:
                        voc_delta_cp = round(float(sh_hit.cp_loss), 1)
                    else:
                        # Proxy from worst visible MultiPV loss + |deep-shallow| when outside top-K.
                        voc_delta_cp = round(max(float(cands[-1].cp_loss), depth_diff_cp), 1)

        match_idx = next((i for i, c in enumerate(cands) if c.uci == mv.uci()), None)
        if match_idx is not None:
            played_eval = cands[match_idx]
            rank = match_idx + 1
            cp_loss = played_eval.cp_loss
            wdl_loss = max(0.0, best.wdl[0] - played_eval.wdl[0] + 0.5 * (best.wdl[1] - played_eval.wdl[1]))
            after_cp = played_eval.eval_cp
            played_prov = played_eval.provocative
        else:
            # Played move fell outside MultiPV top-K; evaluate the resulting position once.
            after = board.copy(stack=False)
            after.push(mv)
            if after.is_game_over():
                res = after.result()
                if res == "1-0":
                    after_cp = 10000.0
                elif res == "0-1":
                    after_cp = -10000.0
                else:
                    after_cp = 0.0
                stm_wdl = (1.0, 0.0, 0.0) if (res == "1-0") == board.turn else ((0.0, 1.0, 0.0) if res == "1/2-1/2" else (0.0, 0.0, 1.0))
            else:
                after_raw = self._raw_analyse(after, d, 1)
                after_cp = after_raw[0]["eval_cp"] if after_raw else best.eval_cp
                opp_wdl = after_raw[0]["wdl"] if after_raw else [0.33, 0.34, 0.33]
                stm_wdl = (opp_wdl[2], opp_wdl[1], opp_wdl[0])
            best_stm = best.eval_cp if board.turn else -best.eval_cp
            after_stm = after_cp if board.turn else -after_cp
            cp_loss = max(0.0, best_stm - after_stm)
            wdl_loss = max(0.0, best.wdl[0] - stm_wdl[0] + 0.5 * (best.wdl[1] - stm_wdl[1]))
            rank = len(cands) + 1
            played_prov = False

        return {
            "fen": fen,
            "side": "white" if board.turn else "black",
            "phase": _phase_name(board),
            "played_san": canon_san,
            "best_san": best.san,
            "best_eval_cp": best.eval_cp,
            "stm_eval_cp": round(deep_stm_cp, 1),
            "after_eval_cp": after_cp,
            "cp_loss": round(min(cp_loss, 1000.0), 1),
            "wdl_loss": round(min(wdl_loss, 1.0), 4),
            "rank": rank,
            "played_provocative": played_prov,
            "search_nodes": search_nodes,
            "top1_top2_gap_cp": top1_top2_gap,
            "shallow_agrees": shallow_agrees,
            "depth_diff_cp": depth_diff_cp,
            "voc_delta_cp": voc_delta_cp,
            "candidates": [
                {
                    "san": c.san,
                    "cp_loss": c.cp_loss,
                    "sharpness": c.sharpness,
                    "risk": c.risk,
                    "novelty": c.novelty,
                    "endgame_entry": c.endgame_entry,
                    "simplification": c.simplification,
                    "retaliation": c.retaliation,
                    "provocative": c.provocative,
                }
                for c in cands
            ],
        }


class LichessCloudEvaluator:
    """Optional online fallback querying Lichess Cloud Eval API (explicitly invoked only)."""

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout

    def evaluate_candidates(self, fen: str, top_k: int = 4) -> list[dict[str, Any]]:
        url = f"https://lichess.org/api/cloud-eval?fen={urllib.parse.quote(fen)}&multiPv={top_k}"
        req = urllib.request.Request(url, headers={"User-Agent": "chess_sims/0.1"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf8"))
        import chess  # type: ignore

        board = chess.Board(fen)
        pvs = data.get("pvs", [])
        out: list[dict[str, Any]] = []
        best_stm: float | None = None
        for pv in pvs[:top_k]:
            uci_moves = pv.get("moves", "").split()
            if not uci_moves:
                continue
            mv = chess.Move.from_uci(uci_moves[0])
            if "cp" in pv:
                eval_cp_w = float(pv["cp"])
            elif "mate" in pv:
                eval_cp_w = 10000.0 if pv["mate"] > 0 else -10000.0
            else:
                eval_cp_w = 0.0
            stm_cp = eval_cp_w if board.turn else -eval_cp_w
            if best_stm is None:
                best_stm = stm_cp
            out.append(
                {
                    "san": board.san(mv),
                    "uci": mv.uci(),
                    "eval_cp": eval_cp_w,
                    "cp_loss": round(max(0.0, best_stm - stm_cp), 1),
                }
            )
        return out
