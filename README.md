# chess_sims

Bayesian trait-weight inference and Monte Carlo decision-tree simulations for chess — comparing optimal engine moves against player style, time control (`classical` / `rapid` / `blitz` / `bullet`), winning/losing streaks, and opponent reactions.

## Highlights

- **Generic Bayesian Particle Filter (`mc/core.py`):** Sequential Monte Carlo filter with `ESS` tracking, systematic resampling, optional exact Metropolis-Hastings rejuvenation, multi-step rollouts, Shannon entropy, and Wilson 95% confidence intervals.
- **Two-player chess simulator (`mc/chess/`):**
  - `model.py` — separates mathematical optimality (`cp_loss` scaled by Elo, time control, clock pressure, and `time_trouble_calm`) from latent player traits (`risk_appetite`, `sharpness_pref`, `endgame_grind`, `novelty_drive`, `tilt_sensitivity`, `time_trouble_calm`).
  - `scenarios.py` — curated illustrative 3-ply trees (`opening`, `retaliation`, `endgame`).
  - `matchup.py` — paired White/Black Bayesian belief updating and House-of-Cards tree builder.
  - `fit.py` & `top20.py` — fetch public Chess.com game archives (cached locally under gitignored `.local/`) and fit L2-regularized multinomial move-choice models evaluated chronologically (75% train / 25% held-out test).
  - `export_match_sim.py` — fits conditional Move 1, Reply 1, and W/D/L outcome models and exports JSON for the interactive simulator dashboard.
  - `adapters.py` — pure-Python PGN parser, Chess.com / Lichess public-API helpers, and optional Stockfish/python-chess evaluator interface.
- **Interactive HTML dashboards (`mc/chess/dashboards/`):**
  - `match_decision_tree.html` — simulate 5,000 games between any two of the 19 live Top-20 Chess.com Blitz GMs with time control, streak and move-20 clock settings.
  - `top20_explorer.html` — pick any White GM × Black GM and explore their real 3-ply move trees and head-to-head record.
  - `top20_style_inline.html` — 2D PCA opening-style map, streak reactivity, and top rivalries.
  - `real_chess_dashboard.html` & `real_chess_tree_inline.html` — real fitted Magnus vs. Hikaru weights and opening tree (6,649 rated games).
  - `chess_matchup_cards.html` & `chess_tree_inline.html` — interactive illustrative Magnus vs. Hikaru House-of-Cards viewer.

## Setup & run

Requires Python 3.9+ with `numpy` and `scipy`.

```sh
pip install -r requirements.txt

# Run unit tests
python -m unittest discover -s mc/chess -p "test_chess.py" -v

# Compare deviation from engine best across time controls (illustrative archetypes)
python -m mc.chess.cli compare-tc --scenario retaliation --white magnus --black hikaru

# Run a two-player Monte Carlo matchup tree
python -m mc.chess.cli matchup --scenario opening --tc blitz --streak -2

# Fetch real Chess.com archives and fit models locally (stored in gitignored .local/)
python -m mc.chess.fit fetch --users magnuscarlsen hikaru --months 18 --max-games 4000
python -m mc.chess.fit fit --users magnuscarlsen hikaru
python -m mc.chess.top20 fetch --limit 20 --months 8 --max-games 1200
python -m mc.chess.top20 analyze
```
