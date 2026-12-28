# `mc/chess/`: Trait-Driven Chess Moves & Two-Player Monte Carlo

Plugs into [mc/core.py](../core.py)'s Bayesian `ParticleFilter` and connects to both real Chess.com archives and local Stockfish UCI evaluations. See the root [README.md](../../README.md) for full methodology, anti-leakage rules, and verified benchmarks.

## Core equation

```math
\text{Logit}(m \mid s, \text{ctx}, \theta) = \beta(\text{elo}, \text{tc}, \text{clock}) \cdot \left(-\frac{\text{cp loss}(s, m)}{100}\right) + \langle \phi(s, m, \text{ctx}), \theta \rangle + \tau(\text{prev move}, m, \text{ctx})
```

- **Engine best move** sets the objective baseline (`cp_loss = 0`).
- **Player traits ($\theta$):** `risk_appetite`, `sharpness_pref`, `endgame_grind`, `novelty_drive`, `tilt_sensitivity`, `time_trouble_calm`.
- **Situation (`GameContext`):** `time_control` (`classical`, `rapid`, `blitz`, `bullet`), `clock_sec`, pre-game `elo` / `opponent_elo`, `streak`, `match_state` (`normal`, `need_win`, `draw_ok`), and opponent's previous move sharpness/provocation.
- **Two-player House of Cards (`matchup.py`):** keeps separate `ParticleFilter` beliefs for White and Black and runs sequential Monte Carlo rollouts (`White → Black → White`), via either curated `scenarios.py` trees or live-FEN `project_from_fen()` backed by `StockfishAdapter`.

## Modules

- `model.py` — `ChessDecisionModel`, `GameContext`, `CandidateMove`, `wdl_probs()`.
- `stockfish.py` — `StockfishAdapter`, SQLite `StockfishCache`, `UCI_ShowWDL`, auto move-trait extractor, optional `LichessCloudEvaluator`.
- `analyze_sf.py` — resumable Stockfish game auditor (using pre-move `clocks[ply - 2]` and pre-game Elo) and empirical trait/`beta` fitter.
- `adapters.py` — pure-Python PGN parser (with `{[%clk ...]}` extraction), Chess.com/Lichess helpers, `create_stockfish_evaluator()`.
- `fit.py` / `top20.py` / `export_match_sim.py` — pre-game-Elo archive loader, `player × White M1` reply repertoire models, and dashboard exporter.
- `matchup.py` / `scenarios.py` / `cli.py` / `test_chess.py`.

## Run it

```sh
python -m unittest mc.chess.test_chess -v
python -m mc.chess.cli compare-tc --scenario retaliation --white magnus --black hikaru
python -m mc.chess.cli matchup --scenario opening --tc blitz --streak -2
python -m mc.chess.cli infer --player hikaru --tc blitz
python -m mc.chess.cli eval-fen --fen "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6" --depth 14
python -m mc.chess.analyze_sf audit --h2h magnuscarlsen hikaru --min-ply 4 --max-ply 40 --depth 10
python -m mc.chess.analyze_sf fit
```

## Caveat

Built-in priors in `scenarios.py` (`magnus`, `hikaru`) are illustrative archetypes; empirical fits live in `fit.py`, `top20.py`, `export_match_sim.py`, and `analyze_sf.py` (using pre-game ratings and pre-move clocks to avoid Chess.com post-game/post-move leakage).
