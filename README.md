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
  - `strength_bt.py` — strength-dependent hierarchical W/D/L Bradley-Terry model (`arXiv:2505.24783`) with time-control draw intercepts (`bullet` / `blitz` / `rapid`) and shrunk player residuals `u_i`.
  - `maia3.py` — optional Maia-3 (Chessformer) ONNX human policy prior (`onnxruntime`, zero PyTorch) with exact `CSSLab/maia3` 64×12 tokenization and analytical `L-BFGS-B` combination with Stockfish `cp_loss`.
  - `matchup.py` — paired White/Black Bayesian belief updating, 3-ply House-of-Cards trees, and live-FEN `project_from_fen()`.
  - `adapters.py` — pure-Python PGN parser preserving Chess.com `{[%clk ...]}` timestamps, Chess.com / Lichess API helpers, and `create_stockfish_evaluator()`.
  - `scenarios.py` — curated illustrative 3-ply trees (`opening`, `retaliation`, `endgame`).
- **Interactive HTML dashboards (`mc/chess/dashboards/`):**
  - `chess_v2_dashboard.html` — unified 6-tab research dashboard: Overview & Model Ladder (`beta_only` → Maia-3 `0.8079` LL), 19-GM Population Visuals (PCA trait map, ACPL vs #1 match scatter, clock-pressure dumbbell, search-nodes complexity ramp, `cp_loss`/rank distributions), Live Match Simulator (`Strength-BT v2` vs `Logit PR #2`), sortable SF19 Leaderboard & traits, Clock Complexity OLS, and interactive Strength-BT draw-scaling curve.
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
- **Two-signal human policy + engine verification (`maia3.py`, Step 6):** Combines Maia-3's intuitive legal-move log-probability with Stockfish's objective `cp_loss`, player traits, and asymmetric context terms:

```math
\text{Logit}(m \mid s, \text{ctx}, \theta) = w_m \log P_{\text{Maia3}}(m \mid s, \text{elo}) - \beta \cdot \frac{\text{cp loss}(s, m)}{100} + \langle \phi(s, m, \text{ctx}), \theta \rangle + \langle a(s, m, \text{ctx}), w_a \rangle
```

- **Strength-dependent W/D/L Bradley-Terry (`strength_bt.py`, Step 5, `arXiv:2505.24783`):** Models White win, draw, and Black win probabilities with strength-scaled White advantage and draw propensity plus time-control intercepts and shrunk player residuals `u_i`:

```math
\eta_{\text{win}} = \theta_i + \frac{\alpha_0 + \alpha_1 \bar{\theta} + \alpha_{\text{tc}}}{4}, \quad \eta_{\text{draw}} = \bar{\theta} + \beta_0 + \beta_1 \bar{\theta} + \beta_{\text{tc}}, \quad \eta_{\text{loss}} = \theta_j - \frac{\alpha_0 + \alpha_1 \bar{\theta} + \alpha_{\text{tc}}}{4}
```

- **Complexity & VoC covariates (`stockfish.py`, `analyze_sf.py`, Step 4):** Records Stockfish `search_nodes`, `top1_top2_gap_cp`, and shallow-vs-deep horizon swing (`depth_diff_cp = |d10 - d6|`) alongside pre-move `time_spent_sec`, `rating_drift`, and `inter_game_gap_sec`.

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

- **Maia-3 (Chessformer) ONNX Human Policy Prior (`maia3.py`, optional `onnxruntime`, `maia3-5m.fp32.onnx` local in gitignored `.local/bin/`):**
  - Exact `CSSLab/maia3` 64×12 board tokenization (mirrored when Black is to move) and 4,352-move vocabulary.
  - CPU ONNX inference over all **`4,228`** MultiPV positions from the 150-game Top-19 H2H audit finished in **`15.89s`**.
  - **All-legal zero-shot accuracy:** **`57.1%`** (`LL = 1.3070`, `ppl = 3.695`), matching the Chessformer / Maia-3 paper headline.

| Model (MultiPV top-4, `n_train=3,171, n_test=1,057`) | Held-out LL | Perplexity | Top-1 Acc | Kendall's τ | Paired `z` vs Step 4 best |
|---|---:|---:|---:|---:|---:|
| `beta_only` (`beta=1.822`) | `1.1074` | `3.026` | `58.9%` | `1.0000` | `+0.0555` (`z=+4.11, p<0.0001`) |
| `beta_plus_traits` (Step 4) | `1.0488` | `2.854` | `58.9%` | `0.9813` | `-0.0031` (`z=-2.07, p=0.0381`) |
| `beta_plus_traits_asym` (Step 4) | `1.0519` | `2.863` | `58.8%` | `0.9783` | baseline |
| `maia3_only` (`w_maia=0.826`) | `0.8744` | `2.397` | `63.0%` | `0.3918` | `-0.1775` (`z=-4.11, p<0.0001`) |
| `beta_plus_maia3` (`beta=1.061, w=0.706`) | `0.8474` | `2.333` | `67.7%` | `0.5423` | `-0.2045` (`z=-10.53, p<0.0001`) |
| `beta_plus_maia3_traits` (`beta=0.123, w=0.685`) | `0.8132` | `2.255` | **`67.8%`** | `0.6107` | `-0.2387` (`z=-8.76, p<0.0001`) |
| **`beta_plus_maia3_traits_asym`** | **`0.8079`** | **`2.243`** | `67.5%` | `0.6125` | **`-0.2440` (`z=-7.72, p<0.0001`)** |

  - **Key takeaway:** Combining intuitive human likelihood (`maia3_logp`) with objective Stockfish cost (`cp_loss`) jumps MultiPV accuracy from **`58.9% → 67.7%` (`+8.8 pp`)** and breaks through the `1.05` ceiling all the way to **`0.8079` LL** (`ppl 3.026 → 2.243`, **`z = -7.72, p < 0.0001`**). Per-player traits add a further `-0.0342` LL on top of `beta_plus_maia3`. Note: `beta_sf` shrinks toward zero inside `beta_plus_maia3_traits_asym` because `risk` (`+0.45 * cp_loss/120`) and `maia3_logp` already absorb average `cp_loss`.

- **Strength-dependent hierarchical W/D/L Bradley-Terry (`strength_bt.py`, `arXiv:2505.24783` pattern; `19 GMs, n_train=7,461, n_test=2,498` deduplicated White-side pre-game-Elo games):**

| Model | Held-out LL | Brier | Acc | `a0` / `a1` | `b0` / `b1` | Paired `z` vs `flat_bt` |
|---|---:|---:|---:|---:|---:|---:|
| `flat_bt` | `0.6979` | `0.3925` | `72.3%` | `+0.582` / `0` | `-1.199` / `0` | baseline |
| `strength_bt` | `0.6977` | `0.3924` | `72.2%` | `+0.588` / `-0.013` | `-1.201` / `+0.015` | `-0.0002` (`z=-4.43, p<0.0001`) |
| `strength_bt_tc` | `0.6901` | `0.3902` | `72.3%` | `+0.658` / `-0.006` | `-1.200` / `+0.462` | `-0.0078` (`z=-5.82, p<0.0001`) |
| **`strength_bt_hier_tc`** | **`0.6892`** | **`0.3899`** | **`72.3%`** | `+0.703` / `-0.047` | `-1.205` / **`+0.514`** | **`-0.0087` (`z=-5.54, p<0.0001`)** |

  - Controlling for time control exposes strong draw scaling (`b1 = +0.514`): evenly-matched implied draw rate rises from **`5.0%`** (`low_-2`) → **`12.9%`** (`avg_0`) → **`29.3%`** (`elite_+2`), beating `flat_bt` in both `bullet` (`0.6716 → 0.6603`, `n=888`) and `blitz` (`0.7124 → 0.7052`, `n=1,610`). Note: White's baseline advantage (`a0 = +0.703`) is larger in online fast chess than classical US Open (`+0.363`), while `a1 = -0.047` narrows slightly at elite strength (vs classical `+0.037`).

**W/D/L outcome models (`export_match_sim.py`, PR #2 pre-game ratings & move-20 clock):**
- Pre-game (`19,852` games): Elo-only **`0.690` LL** vs. Full **`0.686` LL** (previously `0.661` / `0.657` due to post-game Elo leakage).
- Move 20 (`2,376` held-out White games reaching move 20): without clock **`0.698` LL** (`71.7%`) vs. with clock **`0.676` LL** (`72.9%`).

- **Stockfish 19 Step 4 Audit — 150 Top-19 H2H games (`plies 6..80, depth=10, shallow=6, stride=2, multipv=4`, pre-move clocks & pre-game Elo):**
  - Audited **`5,044`** moves across all 19 GMs (`4,228` inside MultiPV top-4; chronological split `n_train=3,171, n_test=1,057`).

| Model | Held-out LL | Perplexity | Top-1 Acc | Kendall's τ | Paired `z` vs `beta_only` |
|---|---:|---:|---:|---:|---:|
| `uniform` | `1.3769` | `3.962` | `25.3%` | — | — |
| `beta_only` (`beta=1.983`) | `1.1109` | `3.037` | **`58.9%`** | `1.0000` | baseline |
| `beta_plus_asym` (`beta=1.831`) | `1.0999` | `3.004` | **`58.9%`** | `0.9985` | `-0.0110` (`z=-2.45, p=0.0143`) |
| `beta_plus_traits` (`beta=0.926`) | `1.0491` | `2.855` | `58.8%` | `0.9790` | `-0.0618` (`z=-5.11, p<0.0001`) |
| **`beta_plus_traits_asym`** | **`1.0470`** | **`2.849`** | `58.7%` | `0.9783` | **`-0.0639` (`z=-5.35, p<0.0001`)** |

  - **Clock-complexity OLS (`log1p(time_spent_sec)`, `n=4,499` fresh Stockfish 19 positions, `R²=0.2336`):** Every covariate from Russek et al. (`PMC12553403`) & EconStor DDM (`1801405433`) matches its predicted sign: `log1p_clock` **`+0.3797` (`t=+26.14`)**, `gap_100cp` **`-0.1389` (`t=-12.62`)**, `depth_diff_100cp` **`+0.3525` (`t=+7.46`)**, `log1p_knodes` **`+0.1388` (`t=+6.95`)**, `is_opening` **`-0.7331` (`t=-22.17`)**, `is_endgame` **`-0.0696` (`t=-2.30`)**.
  - **Asymmetric behavioral coefficients (`beta_plus_asym`):** `eval_deficit_x_risk = +0.3539` (risk-seeking when losing), `same_session_streak_x_risk = +0.2493`, `clock_pressure_x_best = +0.6450` (leaning on obvious #1 under low clock), `log_knodes_x_cp_loss = +2.1501` (higher `cp_loss` in high-node complex positions), `clock_pressure_x_risk = +1.5936`.
  - **Honest sign note:** `clock_pressure_x_risk` is **positive** (opposite of Carow & Witzig's strategic risk-aversion under time pressure) because `stockfish.py`'s `risk` feature includes `+0.45 * min(1, cp_loss / 120)` — blitz time-trouble inaccuracies mechanically raise `risk`. Separating pure strategic risk from blunder cost requires a `cp_loss`-free opponent-reply variance metric.

**Earlier 29-game Magnus vs. Hikaru Stockfish 19 baseline (`plies 4..40, depth=10, multipv=4`, pre-move clocks):**
- Audited **`1,044`** moves (`890` inside MultiPV top-4; `n_train=667, n_test=223`): `uniform` `1.3863` → `beta_only` `1.0044` (`60.1%`, `beta=4.699`) → `beta_plus_traits` **`0.9928`** (`60.1%`, `beta=2.829`).
- Magnus (`522` moves): ACPL **`10.5`**, #1 **`52.9%`**, blunder `0.4%`; Hikaru (`522` moves): ACPL **`12.7`**, #1 **`48.3%`**, blunder `1.0%`.

### 4. Known Limitations
- **`risk` blends `cp_loss`:** `clock_pressure_x_risk` in Step 4 reflects both strategic risk and blitz time-trouble inaccuracies because `risk` includes `0.45 * min(1, cp_loss / 120)`.
- **No model weights in repo:** Neither Stockfish nor Maia-3 ONNX weights (`maia3-5m.fp32.onnx`, ~21 MB from `bqrio/maia3-onnx`) are committed; place them locally in gitignored `.local/bin/`. Offline unit tests use deterministic mocks and require neither binary nor `onnxruntime`.
- **Estimated opponent Elo:** Pre-game opponent Elo assumes symmetric change (`Δ_opp ≈ -Δ_me`) when only one player's archive is cached.
- **Confounded move-20 clock lead:** A clock lead at move 20 correlates with winning, partly because already-better positions are faster to play.
- **Rare `"Other"` first moves & Rapid sample size:** Reply-repertoire interactions slightly degrade on rare `"Other"` first moves (`71` test games), and Rapid has only `100` White games (`0` in held-out test).
- **Dashboard sync:** `chess_v2_dashboard.html` is fully synced with fresh PR #1 + PR #2 weights (`W_r1: 164 × 7`, pre-game Elo) and all Steps 4–6 results. `match_decision_tree.html` has PR #1 + PR #2 weights; `top20_explorer.html`, `real_chess_dashboard.html`, and `real_chess_tree_inline.html` still display their earlier snapshots.

---

## Setup & run

Requires Python 3.9+ with `numpy`, `scipy`, and `chess` (`python-chess`).

```sh
pip install -r requirements.txt

# Run all 18 offline unit tests (no Stockfish binary required)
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
python -m mc.chess.strength_bt --cache-dir .local/chess --out .local/chess/strength_bt_summary.json

# Optional Maia-3 ONNX human policy prior (requires `pip install onnxruntime` + local `.local/bin/maia3-5m.fp32.onnx`)
python -m mc.chess.maia3 --moves .local/chess/sf_h2h150.jsonl --out .local/chess/maia3_step6.json --batch-size 64

# Stockfish UCI commands (requires local Stockfish binary)
python -m mc.chess.cli eval-fen --fen "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6" --depth 14 --multipv 4
python -m mc.chess.cli tree-fen --fen "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6" --white magnus --black hikaru --tc blitz --depth 2
python -m mc.chess.analyze_sf audit --h2h magnuscarlsen hikaru --min-ply 4 --max-ply 40 --depth 10 --multipv 4
python -m mc.chess.analyze_sf audit --all-h2h --max-games 150 --min-ply 6 --max-ply 80 --stride 2 --depth 10 --shallow-depth 6 --multipv 4 --out .local/chess/sf_h2h150.jsonl
python -m mc.chess.analyze_sf fit --in .local/chess/sf_h2h150.jsonl --out .local/chess/sf_h2h150_fit.json
```
