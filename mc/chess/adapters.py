"""Pluggable real-data adapters for PGN files, Chess.com / Lichess APIs, and Stockfish.

Offline-first: nothing here makes a network request unless the caller explicitly
invokes a fetch function, and python-chess / Stockfish are imported lazily.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class ParsedGame:
    headers: dict[str, str]
    moves: list[str]
    result: str


def parse_pgn_games(pgn_text: str) -> list[ParsedGame]:
    """Pure-Python PGN extractor (headers + SAN move list, strips comments/variations/NAGs)."""
    games: list[ParsedGame] = []
    # Split on blank line before a new [Event ...] header block.
    blocks = re.split(r"\n(?=\[Event\s+\")", pgn_text.strip())
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        headers: dict[str, str] = {}
        body_lines: list[str] = []
        for line in block.splitlines():
            m = re.match(r'^\[(\w+)\s+"(.*)"\]\s*$', line.strip())
            if m:
                headers[m.group(1)] = m.group(2)
            else:
                body_lines.append(line)
        body = " ".join(body_lines)
        # Strip {comments}, ; line comments, (variations), and $NAG markers.
        body = re.sub(r"\{[^}]*\}", " ", body)
        while re.search(r"\([^()]*\)", body):
            body = re.sub(r"\([^()]*\)", " ", body)
        body = re.sub(r"\$\d+", " ", body)
        body = re.sub(r"\d+\.(\.\.)?", " ", body)
        tokens = [t for t in body.split() if t]
        result = headers.get("Result", "*")
        moves = [t for t in tokens if t not in {"1-0", "0-1", "1/2-1/2", "*"}]
        if headers or moves:
            games.append(ParsedGame(headers=headers, moves=moves, result=result))
    return games


def fetch_chesscom_games(username: str, year: int, month: int, timeout: int = 30) -> list[dict[str, Any]]:
    """Fetch public monthly archive games from Chess.com (requires network access)."""
    url = f"https://api.chess.com/pub/player/{username.lower()}/games/{year:04d}/{month:02d}"
    req = urllib.request.Request(url, headers={"User-Agent": "chess_sims/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf8"))
    return data.get("games", [])


def fetch_lichess_games(username: str, max_games: int = 20, perf_type: str = "blitz", timeout: int = 30) -> str:
    """Fetch public PGN games from Lichess (requires network access)."""
    url = f"https://lichess.org/api/games/user/{username}?max={max_games}&perfType={perf_type}&pgnInJson=false"
    req = urllib.request.Request(url, headers={"Accept": "application/x-chess-pgn", "User-Agent": "chess_sims/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf8")


class PositionEvaluator(Protocol):
    def evaluate_candidates(self, fen: str, top_k: int = 4) -> list[dict[str, Any]]:
        ...


def create_stockfish_evaluator(binary_path: str = "stockfish", depth: int = 16) -> Any:
    """Optional bridge to Stockfish UCI via python-chess.

    Raises RuntimeError with install instructions if python-chess is unavailable.
    """
    try:
        import chess  # type: ignore
        import chess.engine  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Stockfish evaluation requires optional dependencies: install `python-chess` "
            "(`pip install chess`) and ensure the Stockfish binary is on PATH."
        ) from exc

    class _StockfishEval:
        def __init__(self) -> None:
            self._engine = chess.engine.SimpleEngine.popen_uci(binary_path)

        def evaluate_candidates(self, fen: str, top_k: int = 4) -> list[dict[str, Any]]:
            board = chess.Board(fen)
            infos = self._engine.analyse(board, chess.engine.Limit(depth=depth), multipv=top_k)
            best_cp = None
            out = []
            for info in infos:
                score = info["score"].white().score(mate_score=10000) or 0
                if best_cp is None:
                    best_cp = score
                pv = info.get("pv", [])
                if not pv:
                    continue
                out.append(
                    {
                        "san": board.san(pv[0]),
                        "eval_cp": float(score),
                        "cp_loss": float(max(0, (best_cp - score) if board.turn else (score - best_cp))),
                    }
                )
            return out

        def close(self) -> None:
            self._engine.quit()

    return _StockfishEval()
