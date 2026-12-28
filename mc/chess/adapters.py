"""Pluggable real-data adapters for PGN files, Chess.com / Lichess APIs, and Stockfish.

Offline-first: nothing here makes a network request unless the caller explicitly
invokes a fetch function, and python-chess / Stockfish are imported lazily.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ParsedGame:
    headers: dict[str, str]
    moves: list[str]
    result: str
    clocks: list[float] = field(default_factory=list)


def _parse_clock_str(clk: str) -> float | None:
    parts = clk.strip().split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 1:
            return float(parts[0])
    except ValueError:
        return None
    return None


def parse_pgn_games(pgn_text: str) -> list[ParsedGame]:
    """Pure-Python PGN extractor (headers + SAN moves + optional Chess.com %clk seconds)."""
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
        # Strip (variations) first so clocks inside comments correspond only to mainline moves.
        while re.search(r"\([^()]*\)", body):
            body = re.sub(r"\([^()]*\)", " ", body)
        raw_clocks = re.findall(r"\[%clk\s+([0-9:.]+)\]", body)
        clocks = [c for c in (_parse_clock_str(x) for x in raw_clocks) if c is not None]
        # Strip {comments}, $NAG markers, and move numbers.
        body = re.sub(r"\{[^}]*\}", " ", body)
        body = re.sub(r"\$\d+", " ", body)
        body = re.sub(r"\d+\.(\.\.)?", " ", body)
        tokens = [t for t in body.split() if t]
        result = headers.get("Result", "*")
        moves = [t for t in tokens if t not in {"1-0", "0-1", "1/2-1/2", "*"}]
        if headers or moves:
            games.append(ParsedGame(headers=headers, moves=moves, result=result, clocks=clocks))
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


def create_stockfish_evaluator(binary_path: str | None = None, depth: int = 12, multipv: int = 4) -> Any:
    """Optional bridge to Stockfish UCI via python-chess (delegates to StockfishAdapter).

    Raises RuntimeError with install instructions if python-chess or Stockfish is unavailable.
    """
    from .stockfish import StockfishAdapter

    return StockfishAdapter(binary_path=binary_path, depth=depth, multipv=multipv)
