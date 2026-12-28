# chess_sims

Bayesian trait-weight inference and Monte Carlo decision-tree simulations for chess — comparing optimal engine moves against player style, time control (`classical` / `rapid` / `blitz` / `bullet`), winning/losing streaks, clock pressure, and opponent reactions.

## Highlights

- **Generic Bayesian Particle Filter (`mc/core.py`):** Sequential Monte Carlo filter with `ESS` tracking, systematic resampling, optional exact Metropolis-Hastings rejuvenation, multi-step rollouts, Shannon entropy, and Wilson 95% confidence intervals.
- **Two-player chess simulator & real-data pipeline (`mc/chess/`):**
  - `model.py` — separates mathematical optimality (`cp_loss` scaled by Elo, time control, clock pressure, and `time_trouble_calm`) from 6 latent player traits (`risk_appetite`, `sharpness_pref`, `endgame_grind`, `novelty_drive`, `tilt_sensitivity`, `time_trouble_calm`).
  - `stockfish.py` — Stockfish UCI adapter (`MultiPV` + `UCI_ShowWDL`) with persistent SQLite FEN caching (`.local/chess/sf_cache.sqlite`), automatic `CandidateMove` trait extraction, arbitrary-FEN `build_node()`, and optional `LichessCloudEvaluator`.
  - `analyze_sf.py` — resumable move-by-move game auditor (`audit`) and empirical trait / optimality-`beta` fitter (`fit`) over Stockfish MultiPV candidates using pre-move clocks and pre-game ratings.
  - `fit.py` & `top20.py` — fetch public Chess.com game archives (cached locally under gitignored `.local/chess/`) and fit L2-regularized multinomial move-choice models with `player × White M1` reply-repertoire interactions.
  - `export_match_sim.py` — fits conditional Move 1, Reply 1 (`player × White M1`), pre-game W/D/L, and move-20 clock-lead W/D/L models and exports JSON for the interactive simulator dashboard.
  - `matchup.py` — paired White/Black Bayesian belief updating, 3-ply House-of-Cards trees, and live-FEN `project_from_fen()`.
  - `adapters.py` — pure-Python PGN parser preserving Chess.com `{[%clk ...]}` timestamps, Chess.com / Lichess API helpers, and `create_stockfish_evaluator()`.
  - `scenarios.py` — curated illustrative 3-ply trees (`opening`, `retaliation`, `endgame`).
- **Interactive HTML dashboards (`mc/chess/dashboards/`):**
  - `match_decision_tree.html` — simulate 5,000 games between any two of the 19 live Top-20 Chess.com Blitz GMs with time control, streak, and move-20 clock settings.
  - `top20_explorer.html` — pick any White GM × Black GM and explore their real 3-ply move trees and head-to-head record.
  - `top20_style_inline.html` — 2D PCA opening-style map, streak reactivity, and top rivalries.
  - `real_chess_dashboard.html` & `real_chess_tree_inline.html` — real fitted Magnus vs. Hikaru weights and opening tree.
  - `chess_matchup_cards.html` & `chess_tree_inline.html` — interactive illustrative Magnus vs. Hikaru House-of-Cards viewer.

---

## Methodology

### 1. Decision Model
Every move choice is modeled as a softmax over objective engine cost plus latent player traits and game situation:

```math
\text{Logit}(m \mid s, \text{ctx}, \theta) = \beta(\text{elo}, \text{tc}, \text{clock}) \cdot \left(-\frac{\text{cp loss}(s, m)}{100}\right) + \langle \phi(s, m, \text{ctx}), \theta \rangle + \tau(\text{prev move}, m, \text{ctx})
```

- **Objective optimality:** `cp_loss` (`>= 0`, `0` = engine #1) is computed from Stockfish MultiPV in side-to-move perspective.
- **Auto-derived move traits (`stockfish.py`):** Computed directly from `python-chess` board geometry, MultiPV spread, and Stockfish WDL — no hand-typed labels:
  - `sharpness` (MultiPV gap `top1 - top2` + checks/captures/pawn tension)
  - `risk` (draw-rate drop relative to #1 + eval cost + volatility)
  - `simplification` (queen trade / traded non-pawn material)
  - `endgame_entry` (remaining non-pawn material crossing the endgame threshold)
  - `novelty` (lower engine rank in the opening phase)
  - `retaliation` (forcing checks/captures following an opponent's provocative move)

### 2. Data Sources & Anti-Leakage Rules
All raw archives are downloaded once from public endpoints into gitignored `.local/chess/`. Every prediction strictly uses only information available **before** the decision being predicted:

1. **Pre-game Elo ratings (`fit.py`, `analyze_sf.py`):** Chess.com stores *post-game* ratings, so raw rating gaps leak game outcomes. `load_records()` and `_load_games_for_audit()` replace each player's rating with the rating left by their *previous* game in the same time class (updating across short skipped games) and adjust the opponent's rating symmetrically (`opp_after + (me_after - me_before)`). Verified against cached mutual pairs: **1,434 / 1,440 exact** (6 off by 1 point); 49 games lacking a prior rating are dropped (`19,852` / `19,850` usable games depending on archive snapshot).
2. **Pre-move clock (`analyze_sf.py`):** PGN `{[%clk ...]}` comments record the clock *after* a move is played. Auditing ply `i` reads `clocks[i - 2]` (that player's previous reading) so thinking time spent on a blunder is never leaked as pre-move time pressure.
3. **Separate move-20 clock model (`export_match_sim.py`):** In-game clock lead at move 20 is *not* known before the game, so `match_decision_tree.html` defaults to the pre-game W/D/L model and only switches to `W_wdl_clock` when a user explicitly selects a move-20 clock lead.
4. **Reply-repertoire interactions (`export_match_sim.py`, `top20.py`, `fit.py`):** Black Reply 1 (`R1`) includes both `White M1` and `player × White M1` interaction columns with L2 regularization, preventing habits against `1. e4` from leaking into `1. d4` while shrinking sparse pairs toward the shared pattern.
5. **Chronological 75 / 25 split:** Every player's games are split chronologically (earlier 75% train, later 25% held-out test) with L2-regularized multinomial logistic regression (`L-BFGS-B`).

### 3. Verified Benchmarks

**Top-19 Chess.com Blitz GMs (`19,850` pre-game-Elo games, `1,344` H2H; `#1 nihalsarin` returned HTTP 404):**

| Task | Uniform LL | Global Freq | Player-only | Additive `+M1` | **Full model** |
|---|---:|---:|---:|---:|---:|
| **White M1** (`7,461 / 2,498`) | `1.9459` | `1.4721` (`43.7%`) | `1.2082` (`50.5%`) | — | **`1.1880` (`51.4%`)** |
| **Black M1** (`7,409 / 2,482`) | `1.9459` | `1.8906` (`22.5%`) | `1.6478` (`34.3%`) | `1.3125` (`49.9%`) | **`1.2614` (`51.8%`)** |

**W/D/L outcome models (`export_match_sim.py`, PR #2 pre-game ratings & move-20 clock):**
- Pre-game (`19,852` games): Elo-only **`0.690` LL** vs. Full **`0.686` LL** (previously `0.661` / `0.657` due to post-game Elo leakage).
- Move 20 (`2,376` held-out White games reaching move 20): without clock **`0.698` LL** (`71.7%`) vs. with clock **`0.676` LL** (`72.9%`).

**Stockfish 19 Real-Game Audit — 29 Magnus vs. Hikaru H2H games (`plies 4..40, depth=10, multipv=4`, pre-move clocks):**
- Audited **`1,044`** moves (`890` inside MultiPV top-4; `1,195/1,195` cache hits on re-audit in `2.5s`).
  - **Magnus Carlsen** (`522` moves): ACPL **`10.5`**, #1 match **`52.9%`**, blunder (`>=150cp`) **`0.4%`**, `clk>=60s` ACPL `9.8`.
  - **Hikaru Nakamura** (`522` moves): ACPL **`12.7`**, #1 match **`48.3%`**, blunder **`1.0%`**, `clk>=60s` ACPL `11.4`.
- Held-out choice prediction (`n_train=667, n_test=223`):
  - `uniform`: LL `1.3863` · Acc `25.0%`
  - `beta_only` (`beta=4.699`): LL `1.0044` · Acc `60.1%`
  - **`beta_plus_traits` (`beta=2.829`)**: **LL `0.9928` · Acc `60.1%`**
- Fitted empirical traits (learned from Stockfish MultiPV, zero hand-typing):
  - **Hikaru:** `sharpness_pref +0.660`, `risk_appetite +0.133`, `endgame_grind -0.566`, `novelty_drive -0.552`, `time_trouble_calm +0.600`
  - **Magnus:** `sharpness_pref +0.105`, `risk_appetite +0.033`, `endgame_grind +0.082`, `novelty_drive -1.058`, `time_trouble_calm +0.052`

### 4. Known Limitations
- **Small Stockfish cohort so far:** The Stockfish fit covers 29 H2H games (`plies 4..40, depth=10`), leaving `n=0` low-clock (`<25s`) samples for Hikaru and sparse tilt samples.
- **No Stockfish binary in repo:** Install Stockfish locally (on `PATH`, via `--stockfish-path`, or inside gitignored `.local/bin/`). Offline unit tests use a deterministic mock UCI engine and require no binary.
- **Estimated opponent Elo:** Pre-game opponent Elo assumes symmetric change (`Δ_opp ≈ -Δ_me`) when only one player's archive is cached.
- **Confounded move-20 clock lead:** A clock lead at move 20 correlates with winning, partly because already-better positions are faster to play.
- **Rare `"Other"` first moves & Rapid sample size:** Reply-repertoire interactions slightly degrade on rare `"Other"` first moves (`71` test games), and Rapid has only `100` White games (`0` in held-out test).
- **Dashboard sync:** `top20_explorer.html`, `real_chess_dashboard.html`, and `real_chess_tree_inline.html` still display their earlier snapshots; `match_decision_tree.html` has the latest PR #1 + PR #2 weights.

---

## Setup & run

Requires Python 3.9+ with `numpy`, `scipy`, and `chess` (`python-chess`).

```sh
pip install -r requirements.txt

# Run all 14 offline unit tests (no Stockfish binary required)
python -m unittest mc.chess.test_chess -v

# Compare deviation from engine best across time controls (illustrative archetypes)
python -m mc.chess.cli compare-tc --scenario retaliation --white magnus --black hikaru

# Run a two-player Monte Carlo matchup tree
python -m mc.chess.cli matchup --scenario opening --tc blitz --streak -2

# Fetch real Chess.com archives and fit models locally (stored in gitignored .local/)
python -m mc.chess.fit fetch --users magnuscarlsen hikaru --months 18 --max-games 4000
python -m mc.chess.fit fit --users magnuscarlsen hikaru
python -m mc.chess.top20 fetch --limit 20 --months 8 --max-games 1200
python -m mc.chess.top20 analyze
python -m mc.chess.export_match_sim

# Stockfish UCI commands (requires local Stockfish binary)
python -m mc.chess.cli eval-fen --fen "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6" --depth 14 --multipv 4
python -m mc.chess.cli tree-fen --fen "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6" --white magnus --black hikaru --tc blitz --depth 2
python -m mc.chess.analyze_sf audit --h2h magnuscarlsen hikaru --min-ply 4 --max-ply 40 --depth 10 --multipv 4
python -m mc.chess.analyze_sf fit
```
