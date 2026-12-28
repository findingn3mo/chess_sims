# `mc/chess/`: Trait-Driven Chess Moves & Two-Player Monte Carlo

An offline-first proof of concept plugging directly into [mc/core.py](../core.py)'s Bayesian `ParticleFilter` (zero extra installs, pure NumPy/SciPy).

## Core equation

$$\text{Logit}(m \mid s, \text{ctx}, \theta) = \beta(\text{elo}, \text{tc}, \text{clock}) \cdot \left(-\frac{\text{cp\_loss}(s, m)}{100}\right) + \langle \phi(s, m, \text{ctx}), \theta \rangle + \tau(\text{prev\_move}, m, \text{ctx})$$

- **Engine best move** sets the objective baseline (`cp_loss = 0`).
- **Player traits ($\theta$):** `risk_appetite`, `sharpness_pref`, `endgame_grind`, `novelty_drive`, `tilt_sensitivity`, `time_trouble_calm`.
- **Situation (`GameContext`):** `time_control` (`classical`, `rapid`, `blitz`, `bullet`), `clock_sec`, `elo`, `opponent_elo`, `streak`, `match_state` (`normal`, `need_win`, `draw_ok`), and opponent's previous move sharpness/provocation.
- **Two-player House of Cards (`matchup.py`):** keeps separate `ParticleFilter` beliefs for White and Black and runs sequential Monte Carlo rollouts (`White → Black → White`), outputting conditional %, cumulative path %, eval (cp), and W/D/L.

## Run it

```sh
python -m unittest discover -s mc/chess -p "test_chess.py" -v
python -m mc.chess.cli compare-tc --scenario retaliation --white magnus --black hikaru
python -m mc.chess.cli matchup --scenario opening --tc blitz --streak -2
python -m mc.chess.cli infer --player hikaru --tc blitz
```

## Important caveat

The built-in player priors (`magnus`, `hikaru`) and curated opening/retaliation/endgame trees in `scenarios.py` are **illustrative archetypes**, not fitted from real game logs yet. Use `mc/chess/adapters.py` (`parse_pgn_games`, `fetch_chesscom_games`, `fetch_lichess_games`, `create_stockfish_evaluator`) to connect real games and Stockfish evaluations when ready.
