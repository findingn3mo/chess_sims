"""Maia-3 (Chessformer) ONNX human policy prior adapter (optional onnxruntime dependency).

Uses the exact CSSLab/maia3 64x12 board tokenization (mirrored when Black is to move)
and 4,352-move vocabulary (4,096 from-to pairs + 256 promotion entries).

Model weights are NOT committed to the repository; place `maia3-*.onnx` locally in
gitignored `.local/bin/` (e.g., from Hugging Face `bqrio/maia3-onnx`).

Run benchmark against an audited Stockfish JSONL:
    python -m mc.chess.maia3 --moves .local/chess/sf_h2h150.jsonl --out .local/chess/maia3_step6.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kendalltau, norm

from .analyze_sf import _build_asym_features, _build_candidate_matrix
from .model import TRAIT_NAMES

PIECE_MAP = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}  # chess.PAWN..KING -> 1..6


def get_all_possible_moves() -> list[str]:
    """Build exact 4,352-entry Maia-3 move vocabulary (White perspective)."""
    import chess  # type: ignore

    moves: list[str] = []
    for rank in range(8):
        for file_idx in range(8):
            sq = chess.square(file_idx, rank)
            s_name = chess.square_name(sq)
            for t_rank in range(8):
                for t_file in range(8):
                    tsq = chess.square(t_file, t_rank)
                    moves.append(s_name + chess.square_name(tsq))
    for ff in "abcdefgh":
        for ft in "abcdefgh":
            for pc in ("q", "r", "b", "n"):
                moves.append(f"{ff}7{ft}8{pc}")
    return moves


def mirror_move_uci(uci: str) -> str:
    s1 = uci[0] + str(9 - int(uci[1]))
    s2 = uci[2] + str(9 - int(uci[3]))
    return s1 + s2 + (uci[4:] if len(uci) > 4 else "")


def tokenize_board_np(board: Any) -> np.ndarray:
    """Convert python-chess Board to exact Maia-3 float32 (64, 12) tensor."""
    import chess  # type: ignore

    tokens = np.zeros((64, 12), dtype=np.float32)
    b = board.mirror() if board.turn == chess.BLACK else board
    for sq in chess.SQUARES:
        pc = b.piece_at(sq)
        if pc is not None:
            idx = PIECE_MAP[pc.piece_type] + (6 if pc.color == chess.BLACK else 0) - 1
            tokens[sq, idx] = 1.0
    return tokens


def find_maia3_model(explicit: str | None = None) -> str | None:
    if explicit:
        p = Path(explicit)
        return str(p) if p.exists() else None
    local_bin = Path(".local/bin")
    if local_bin.exists():
        hits = sorted(local_bin.glob("maia3-*.onnx"))
        if hits:
            return str(hits[0])
    return None


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    z = x - float(np.max(x))
    ex = np.exp(z)
    return ex / float(np.sum(ex))


class Maia3Prior:
    """Lightweight ONNX Runtime wrapper for Maia-3 Chessformer human policy priors."""

    def __init__(self, model_path: str | None = None, session: Any | None = None) -> None:
        import chess  # type: ignore

        self._chess = chess
        self.all_moves = get_all_possible_moves()
        self.move_to_idx = {m: i for i, m in enumerate(self.all_moves)}
        if session is not None:
            self._sess = session
            self.model_path = "<injected>"
        else:
            try:
                import onnxruntime as ort  # type: ignore
            except ImportError as exc:
                raise RuntimeError("Maia-3 prior requires `onnxruntime` (`pip install onnxruntime`).") from exc
            resolved = find_maia3_model(model_path)
            if not resolved:
                raise RuntimeError("Maia-3 ONNX model not found in `.local/bin/`. Pass `--model-path`.")
            self.model_path = resolved
            self._sess = ort.InferenceSession(resolved, providers=["CPUExecutionProvider"])

    def predict_batch(
        self,
        fens: list[str],
        elo_selfs: list[float],
        elo_oppos: list[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (move_logits [B, 4352], value_logits [B, 3])."""
        tokens = np.stack([tokenize_board_np(self._chess.Board(f)) for f in fens], axis=0)
        es = np.array([max(600.0, min(3200.0, float(e))) for e in elo_selfs], dtype=np.float32)
        eo = np.array([max(600.0, min(3200.0, float(e))) for e in elo_oppos], dtype=np.float32)
        outs = self._sess.run(None, {"tokens": tokens, "elo_self": es, "elo_oppo": eo})
        return np.asarray(outs[0], dtype=np.float64), np.asarray(outs[1], dtype=np.float64)

    def legal_policy(
        self,
        fen: str,
        move_logits: np.ndarray,
        eps: float = 1e-9,
    ) -> dict[str, float]:
        """Mask raw 4,352 logits strictly to legal moves and return {san: prob}."""
        board = self._chess.Board(fen)
        sans: list[str] = []
        vals: list[float] = []
        for mv in board.legal_moves:
            uci_key = mv.uci() if board.turn == self._chess.WHITE else mirror_move_uci(mv.uci())
            idx = self.move_to_idx.get(uci_key)
            if idx is not None:
                sans.append(board.san(mv))
                vals.append(float(move_logits[idx]))
        if not vals:
            return {}
        pr = _softmax_1d(np.array(vals, dtype=np.float64))
        return {s: max(eps, float(p)) for s, p in zip(sans, pr)}


def _paired_z(loss_a: list[float], loss_b: list[float]) -> dict[str, float]:
    diff = np.array(loss_a, dtype=np.float64) - np.array(loss_b, dtype=np.float64)
    if len(diff) < 5:
        return {"mean_diff": 0.0, "z": 0.0, "p_value": 1.0}
    md = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
    if se <= 1e-12:
        return {"mean_diff": round(md, 4), "z": 0.0, "p_value": 1.0}
    z = md / se
    return {"mean_diff": round(md, 4), "z": round(z, 3), "p_value": round(float(2.0 * (1.0 - norm.cdf(abs(z)))), 4)}


def benchmark_maia3_on_audit(
    moves_path: Path,
    model_path: str | None = None,
    batch_size: int = 32,
    l2: float = 2.0,
) -> dict[str, Any]:
    records = [json.loads(line) for line in moves_path.read_text(encoding="utf8").splitlines() if line.strip()]
    records.sort(key=lambda r: (r.get("end_time", 0), r.get("game_id", ""), r.get("ply", 0)))

    # Collect MultiPV examples (exact same chronological split as Step 4).
    raw_ex = []
    for r in records:
        cp_l, phi, ch = _build_candidate_matrix(r)
        if ch is not None and len(cp_l) >= 2:
            raw_ex.append((r, cp_l, phi, _build_asym_features(r), ch))

    prior = Maia3Prior(model_path=model_path)
    t0 = time.time()
    all_logits: list[np.ndarray] = []
    all_vals: list[np.ndarray] = []
    for s in range(0, len(raw_ex), batch_size):
        chunk = raw_ex[s:s + batch_size]
        lg, vl = prior.predict_batch(
            [c[0]["fen"] for c in chunk],
            [float(c[0].get("my_elo", 2800)) for c in chunk],
            [float(c[0].get("opp_elo", 2800)) for c in chunk],
        )
        all_logits.extend(lg)
        all_vals.extend(vl)
    infer_sec = time.time() - t0

    # Build aligned examples + standalone all-legal Maia-3 metrics.
    examples = []
    legal_hits = 0
    legal_lls = []
    surprise_played = []
    for (r, cp_l, phi, asym, ch), m_lg in zip(raw_ex, all_logits):
        pol = prior.legal_policy(r["fen"], m_lg)
        if not pol:
            continue
        top1_legal = max(pol.items(), key=lambda kv: kv[1])[0]
        if top1_legal == r["played_san"]:
            legal_hits += 1
        p_played_legal = max(1e-9, pol.get(r["played_san"], 1e-9))
        legal_lls.append(-math.log(p_played_legal))
        surprise_played.append(-math.log(p_played_legal))

        # Per-candidate log-probability (centered inside candidate set via softmax invariance).
        cand_sans = [c["san"] for c in r["candidates"]]
        cand_logp = np.array([math.log(max(1e-9, pol.get(s, 1e-9))) for s in cand_sans], dtype=np.float64)
        examples.append({
            "player": r["player"],
            "cp_loss": cp_l,
            "phi": phi,
            "asym": asym,
            "maia_logp": cand_logp,
            "chosen": ch,
        })

    cut = max(1, int(len(examples) * 0.75))
    tr, te = examples[:cut], examples[cut:]
    players = sorted({e["player"] for e in examples})
    p_idx = {p: i for i, p in enumerate(players)}
    d = len(TRAIT_NAMES)
    da = 5

    def eval_mod(
        params: np.ndarray,
        data: list[dict[str, Any]],
        use_sf: bool,
        use_maia: bool,
        use_traits: bool,
        use_asym: bool,
    ) -> tuple[float, float, list[float], float | None]:
        off = 0
        beta = math.exp(params[off]) if use_sf else 0.0
        if use_sf:
            off += 1
        w_m = params[off] if use_maia else 0.0
        if use_maia:
            off += 1
        w_a = params[off:off + da] if use_asym else None
        if use_asym:
            off += da
        th = params[off:].reshape(len(players), d) if use_traits else None

        losses = []
        hits = 0
        taus = []
        for e in data:
            lg = np.zeros(len(e["cp_loss"]), dtype=np.float64)
            if use_sf:
                lg = lg - beta * (e["cp_loss"] / 100.0)
            if use_maia:
                lg = lg + w_m * e["maia_logp"]
            if use_asym and w_a is not None:
                lg = lg + e["asym"] @ w_a
            if use_traits and th is not None:
                lg = lg + e["phi"] @ th[p_idx[e["player"]]]
            pr = _softmax_1d(lg)
            losses.append(-math.log(max(float(pr[e["chosen"]]), 1e-12)))
            if int(np.argmax(pr)) == e["chosen"]:
                hits += 1
            if len(e["cp_loss"]) >= 3 and np.std(-e["cp_loss"]) > 1e-9 and np.std(lg) > 1e-9:
                tv = kendalltau(lg, -e["cp_loss"]).statistic
                if tv is not None and math.isfinite(tv):
                    taus.append(float(tv))
        return float(np.mean(losses)), hits / len(data), losses, (float(np.mean(taus)) if taus else None)

    def fit_cfg(use_sf: bool, use_maia: bool, use_traits: bool, use_asym: bool) -> dict[str, Any]:
        n_glob = (1 if use_sf else 0) + (1 if use_maia else 0)
        n_tot = n_glob + (da if use_asym else 0) + (len(players) * d if use_traits else 0)
        x0 = np.zeros(n_tot, dtype=np.float64)
        idx = 0
        if use_sf:
            x0[idx] = 0.6
            idx += 1
        if use_maia:
            x0[idx] = 1.0

        def obj_and_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
            off = 0
            beta = math.exp(float(np.clip(p[off], -10.0, 10.0))) if use_sf else 0.0
            i_sf = off if use_sf else -1
            if use_sf:
                off += 1
            w_m = p[off] if use_maia else 0.0
            i_m = off if use_maia else -1
            if use_maia:
                off += 1
            i_a = off
            w_a = p[off:off + da] if use_asym else None
            if use_asym:
                off += da
            i_th = off
            th = p[off:].reshape(len(players), d) if use_traits else None

            nll = 0.0
            grad = np.zeros_like(p)
            for e in tr:
                lg = np.zeros(len(e["cp_loss"]), dtype=np.float64)
                cpl_s = e["cp_loss"] / 100.0
                if use_sf:
                    lg = lg - beta * cpl_s
                if use_maia:
                    lg = lg + w_m * e["maia_logp"]
                if use_asym and w_a is not None:
                    lg = lg + e["asym"] @ w_a
                if use_traits and th is not None:
                    pi = p_idx[e["player"]]
                    lg = lg + e["phi"] @ th[pi]
                pr = _softmax_1d(lg)
                ch = e["chosen"]
                nll -= math.log(max(float(pr[ch]), 1e-12))
                diff = pr
                diff[ch] -= 1.0  # d(NLL)/d(logit)
                if use_sf:
                    # d(logit)/d(log_beta) = -beta * cpl_s
                    grad[i_sf] += float(np.dot(diff, -beta * cpl_s))
                if use_maia:
                    grad[i_m] += float(np.dot(diff, e["maia_logp"]))
                if use_asym:
                    grad[i_a:i_a + da] += diff @ e["asym"]
                if use_traits:
                    pi = p_idx[e["player"]]
                    s = i_th + pi * d
                    grad[s:s + d] += diff @ e["phi"]

            inv_n = 1.0 / len(tr)
            val = nll * inv_n
            grad *= inv_n
            if n_tot > n_glob:
                val += 0.5 * (l2 * inv_n) * float(np.sum(p[n_glob:] ** 2))
                grad[n_glob:] += (l2 * inv_n) * p[n_glob:]
            return val, grad

        res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B")
        ll, acc, losses, tau = eval_mod(res.x, te, use_sf, use_maia, use_traits, use_asym)
        p_out = {}
        k = 0
        if use_sf:
            p_out["beta_sf"] = round(math.exp(float(res.x[k])), 4)
            k += 1
        if use_maia:
            p_out["w_maia"] = round(float(res.x[k]), 4)
        return {
            "ll": round(ll, 4),
            "ppl": round(math.exp(ll), 3),
            "acc": round(acc, 4),
            "kendall_tau": round(tau, 4) if tau is not None else None,
            "params": p_out,
            "losses": losses,
        }

    m_beta = fit_cfg(True, False, False, False)
    m_maia = fit_cfg(False, True, False, False)
    m_bm = fit_cfg(True, True, False, False)
    m_bt = fit_cfg(True, False, True, False)
    m_bta = fit_cfg(True, False, True, True)
    m_bmt = fit_cfg(True, True, True, False)
    m_bmta = fit_cfg(True, True, True, True)

    all_models = {
        "beta_only": m_beta,
        "maia3_only": m_maia,
        "beta_plus_maia3": m_bm,
        "beta_plus_traits": m_bt,
        "beta_plus_traits_asym": m_bta,
        "beta_plus_maia3_traits": m_bmt,
        "beta_plus_maia3_traits_asym": m_bmta,
    }
    return {
        "model_path": prior.model_path,
        "n_examples": len(examples),
        "n_train": len(tr),
        "n_test": len(te),
        "infer_seconds": round(infer_sec, 2),
        "maia3_all_legal": {
            "top1_acc": round(legal_hits / max(1, len(legal_lls)), 4),
            "ll": round(float(np.mean(legal_lls)), 4),
            "ppl": round(math.exp(float(np.mean(legal_lls))), 3),
            "mean_surprise": round(float(np.mean(surprise_played)), 4),
        },
        "metrics": {k: {mk: mv for mk, mv in v.items() if mk != "losses"} for k, v in all_models.items()},
        "paired_z_vs_beta_only": {k: _paired_z(v["losses"], m_beta["losses"]) for k, v in all_models.items() if k != "beta_only"},
        "paired_z_vs_step4_best": {k: _paired_z(v["losses"], m_bta["losses"]) for k, v in all_models.items() if k != "beta_plus_traits_asym"},
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    p = argparse.ArgumentParser(description="Benchmark Maia-3 ONNX human policy prior vs Stockfish.")
    p.add_argument("--moves", default=".local/chess/sf_h2h150.jsonl")
    p.add_argument("--model-path", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--l2", type=float, default=2.0)
    p.add_argument("--out", default=".local/chess/maia3_step6.json")
    args = p.parse_args()

    res = benchmark_maia3_on_audit(Path(args.moves), model_path=args.model_path, batch_size=args.batch_size, l2=args.l2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf8")

    al = res["maia3_all_legal"]
    print(f"=== Maia-3 ONNX Human Policy Prior ({res['model_path']} | {res['n_examples']} pos in {res['infer_seconds']}s) ===")
    print(f"All-legal zero-shot: top1_acc={al['top1_acc']*100:5.1f}%  LL={al['ll']:.4f}  ppl={al['ppl']:.3f}")
    print(f"\nHeld-out MultiPV top-4 comparison (n_train={res['n_train']}, n_test={res['n_test']}):")
    for k, m in res["metrics"].items():
        print(f"  {k:28s} LL={m['ll']:.4f}  ppl={m['ppl']:.3f}  acc={m['acc']*100:5.1f}%  tau={m['kendall_tau']}  {m['params']}")
    print("\nPaired z-test vs Step 4 best (beta_plus_traits_asym):")
    for k, z in res["paired_z_vs_step4_best"].items():
        print(f"  {k:28s} diff={z['mean_diff']:+.4f}  z={z['z']:+.3f}  p={z['p_value']:.4f}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
