#!/usr/bin/env python3
"""
Diagnostic: Is the model learning sequential patterns or just gap frequencies?

Tests:
1. Frequency-only baseline (always predict most common gap)
2. Top-K frequency baseline (predict top K most common gaps)
3. Trained model with real context (normal)
4. Trained model with SHUFFLED context (destroys sequential info)
5. Trained model with RANDOM context (completely fake input)

If (3) >> (4) >> (5), the model IS using sequential structure.
If (3) ≈ (4) ≈ (5), it's just learning the marginal distribution.
"""
import sys, os, time
import numpy as np
import torch
import torch.nn as nn
import math

sys.stdout.reconfigure(line_buffering=True)

GAP_FILE = "prime_gaps.bin"
CHECKPOINT = "gap_predictor.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_EVAL = 500_000  # samples to evaluate


def log(msg=""):
    print(msg, flush=True)


# ─── Load model from checkpoint ──────────────────────────────────────────────
class GapTransformer(nn.Module):
    def __init__(self, num_classes, d_model, n_heads, n_layers, d_ff, max_gap_val, seq_len):
        super().__init__()
        self.embed = nn.Embedding(max_gap_val + 1, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.drop = nn.Dropout(0.1)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=0.1, batch_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.register_buffer('mask',
            nn.Transformer.generate_square_subsequent_mask(seq_len))
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))
        self.scale = math.sqrt(d_model)

    def forward(self, x):
        h = self.embed(x) * self.scale + self.pos
        h = self.enc(self.drop(h), mask=self.mask, is_causal=True)
        return self.head(h[:, -1])


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt['config']
    seq_len = cfg['seq_len']
    max_gap = cfg.get('max_gap', cfg.get('max_gap_val', 400))
    num_classes = cfg.get('num_classes', max_gap + 1)
    model = GapTransformer(
        num_classes=num_classes, d_model=cfg['d_model'], n_heads=cfg['n_heads'],
        n_layers=cfg['n_layers'], d_ff=cfg['d_ff'], max_gap_val=max_gap, seq_len=seq_len
    ).to(device)
    model.load_state_dict(ckpt['state'])
    model.eval()
    log(f"Loaded model: {sum(p.numel() for p in model.parameters()):,} params, seq={seq_len}")
    log(f"  Checkpoint val_acc={ckpt.get('val_acc', '?'):.1f}% top5={ckpt.get('val_top5', '?'):.1f}%")
    return model, seq_len, max_gap


# ─── Batch builder ────────────────────────────────────────────────────────────
def make_batch(gaps_gpu, starts, seq_len):
    offsets = torch.arange(seq_len + 1, device=starts.device)
    idx = starts.unsqueeze(1) + offsets
    windows = gaps_gpu[idx]
    return windows[:, :-1], windows[:, -1].long()


@torch.no_grad()
def evaluate_model(model, gaps_gpu, seq_len, n_eval, batch_size=512, mode="normal"):
    """
    mode: "normal" = real sequential context
          "shuffled" = each window's context is randomly permuted
          "random" = completely random gap values as context
    """
    n_windows = len(gaps_gpu) - seq_len
    # Use deterministic eval positions (last n_eval windows of the val set)
    starts = torch.arange(n_windows - n_eval, n_windows, device=gaps_gpu.device)

    correct = top5_correct = total = 0
    all_preds = []
    all_targets = []

    for bi in range(0, n_eval, batch_size):
        s = starts[bi:bi + batch_size]
        x, y = make_batch(gaps_gpu, s, seq_len)

        if mode == "shuffled":
            # Shuffle each row independently
            idx = torch.argsort(torch.rand_like(x.float()), dim=1)
            x = x.gather(1, idx)
        elif mode == "random":
            # Replace with random gap values from the distribution
            x = gaps_gpu[torch.randint(0, len(gaps_gpu), x.shape, device=x.device)]

        with torch.amp.autocast('cuda', dtype=torch.float16):
            logits = model(x)

        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        _, t5 = logits.topk(5, dim=1)
        top5_correct += (t5 == y.unsqueeze(1)).any(1).sum().item()
        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

    acc = 100.0 * correct / total
    top5_acc = 100.0 * top5_correct / total
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    return acc, top5_acc, all_preds, all_targets


def main():
    log("=" * 60)
    log("DIAGNOSTIC: Is the model learning sequential structure?")
    log("=" * 60)

    # Load data
    log(f"\nLoading {GAP_FILE}...")
    raw = np.fromfile(GAP_FILE, dtype=np.uint16)
    max_gap_val = 400
    np.clip(raw, 0, max_gap_val, out=raw)
    gaps = torch.from_numpy(raw.astype(np.int32)).to(DEVICE)
    n = len(gaps)
    log(f"  {n:,} gaps on {DEVICE}")

    # Load model
    log(f"\nLoading {CHECKPOINT}...")
    model, seq_len, max_gap = load_model(CHECKPOINT, DEVICE)

    # Use last 2% as eval (same as training val split)
    val_start = int(n * 0.98)
    val_gaps = gaps[val_start - seq_len:]
    n_val = len(val_gaps) - seq_len
    n_eval = min(N_EVAL, n_val)
    log(f"\nEvaluating on {n_eval:,} samples from validation set")

    # ─── Test 1: Frequency baselines ─────────────────────────────────────
    log(f"\n{'─'*60}")
    log("TEST 1: Frequency-only baselines (no model needed)")
    log(f"{'─'*60}")

    # Get gap frequencies from training data
    train_gaps_np = raw[:val_start]
    counts = np.bincount(train_gaps_np.astype(np.int64), minlength=max_gap_val + 1)
    total_g = counts.sum()

    # Most common gap
    most_common = counts.argmax()
    most_common_freq = counts[most_common] / total_g

    # Get actual validation targets
    val_targets = val_gaps[seq_len:seq_len + n_eval].cpu().numpy()

    # Always-predict-mode baseline
    mode_correct = (val_targets == most_common).sum()
    mode_acc = 100.0 * mode_correct / n_eval

    # Top-5 frequency baseline
    top5_gaps = np.argsort(counts)[::-1][:5]
    top5_freq_correct = sum((val_targets == g).sum() for g in top5_gaps)
    top5_freq_acc = 100.0 * top5_freq_correct / n_eval

    # Top-10 frequency baseline
    top10_gaps = np.argsort(counts)[::-1][:10]
    top10_freq_correct = sum((val_targets == g).sum() for g in top10_gaps)
    top10_freq_acc = 100.0 * top10_freq_correct / n_eval

    log(f"  Always predict gap={most_common} (most common, {100*most_common_freq:.1f}% of train):")
    log(f"    Accuracy: {mode_acc:.2f}%")
    log(f"  Top-5 most common gaps {top5_gaps.tolist()}:")
    log(f"    Top-5 acc: {top5_freq_acc:.2f}%")
    log(f"  Top-10 most common gaps {top10_gaps.tolist()}:")
    log(f"    Top-10 acc: {top10_freq_acc:.2f}%")

    # ─── Test 2: Model with normal context ────────────────────────────────
    log(f"\n{'─'*60}")
    log("TEST 2: Trained model with NORMAL (real) context")
    log(f"{'─'*60}")
    t0 = time.time()
    acc_normal, top5_normal, preds_normal, targets = evaluate_model(
        model, val_gaps, seq_len, n_eval, mode="normal")
    log(f"  Accuracy: {acc_normal:.2f}%  Top-5: {top5_normal:.2f}%  ({time.time()-t0:.1f}s)")

    # ─── Test 3: Model with shuffled context ──────────────────────────────
    log(f"\n{'─'*60}")
    log("TEST 3: Trained model with SHUFFLED context (order destroyed)")
    log(f"{'─'*60}")
    t0 = time.time()
    acc_shuffled, top5_shuffled, preds_shuffled, _ = evaluate_model(
        model, val_gaps, seq_len, n_eval, mode="shuffled")
    log(f"  Accuracy: {acc_shuffled:.2f}%  Top-5: {top5_shuffled:.2f}%  ({time.time()-t0:.1f}s)")

    # ─── Test 4: Model with random context ────────────────────────────────
    log(f"\n{'─'*60}")
    log("TEST 4: Trained model with RANDOM context (fake input)")
    log(f"{'─'*60}")
    t0 = time.time()
    acc_random, top5_random, preds_random, _ = evaluate_model(
        model, val_gaps, seq_len, n_eval, mode="random")
    log(f"  Accuracy: {acc_random:.2f}%  Top-5: {top5_random:.2f}%  ({time.time()-t0:.1f}s)")

    # ─── Test 5: Prediction distribution analysis ─────────────────────────
    log(f"\n{'─'*60}")
    log("TEST 5: What is the model actually predicting?")
    log(f"{'─'*60}")

    pred_counts = torch.bincount(preds_normal, minlength=max_gap_val + 1)
    target_counts = torch.bincount(targets, minlength=max_gap_val + 1)
    total_p = pred_counts.sum().item()
    total_t = target_counts.sum().item()

    log(f"\n  {'Gap':>6} {'Predicted%':>10} {'Actual%':>10} {'Ratio':>8}")
    log(f"  {'─'*38}")
    top_targets = target_counts.argsort(descending=True)[:15]
    for g in top_targets:
        g = g.item()
        pp = 100 * pred_counts[g].item() / total_p if total_p > 0 else 0
        ap = 100 * target_counts[g].item() / total_t if total_t > 0 else 0
        ratio = pp / ap if ap > 0 else 0
        log(f"  {g:>6} {pp:>9.2f}% {ap:>9.2f}%  {ratio:>7.2f}x")

    # How many unique values does the model predict?
    unique_preds = (pred_counts > 0).sum().item()
    unique_targets = (target_counts > 0).sum().item()
    log(f"\n  Unique predicted gaps: {unique_preds}")
    log(f"  Unique actual gaps:   {unique_targets}")

    # ─── Test 6: Conditional accuracy (does accuracy vary by context?) ────
    log(f"\n{'─'*60}")
    log("TEST 6: Accuracy by preceding gap value")
    log(f"{'─'*60}")

    # Get the gap immediately before each target
    prev_gaps = val_gaps[seq_len - 1 : seq_len - 1 + n_eval].cpu()
    correct_mask = (preds_normal == targets)

    log(f"\n  {'Prev Gap':>10} {'Count':>8} {'Acc%':>8} {'vs Avg':>8}")
    log(f"  {'─'*38}")
    for pg in [2, 4, 6, 8, 10, 12, 14, 18, 20, 24, 30]:
        mask = prev_gaps == pg
        if mask.sum() > 100:
            pg_acc = 100.0 * correct_mask[mask].float().mean().item()
            log(f"  {pg:>10} {mask.sum().item():>8} {pg_acc:>7.2f}% {'↑' if pg_acc > acc_normal else '↓':>8}")

    # ─── Summary ──────────────────────────────────────────────────────────
    log(f"\n{'='*60}")
    log("SUMMARY")
    log(f"{'='*60}")
    log(f"  Always-predict-mode baseline:  {mode_acc:.2f}%")
    log(f"  Top-5 frequency baseline:      {top5_freq_acc:.2f}% (top-5)")
    log(f"  Model (normal context):        {acc_normal:.2f}% / {top5_normal:.2f}% (top-5)")
    log(f"  Model (shuffled context):      {acc_shuffled:.2f}% / {top5_shuffled:.2f}% (top-5)")
    log(f"  Model (random context):        {acc_random:.2f}% / {top5_random:.2f}% (top-5)")

    normal_vs_shuffled = acc_normal - acc_shuffled
    normal_vs_random = acc_normal - acc_random
    log(f"\n  Context ordering effect:   {normal_vs_shuffled:+.2f}% (normal - shuffled)")
    log(f"  Context presence effect:   {normal_vs_random:+.2f}% (normal - random)")

    if normal_vs_shuffled > 0.5:
        log(f"\n  VERDICT: Model IS using sequential ordering (+{normal_vs_shuffled:.1f}%)")
        log(f"  → Scaling up is justified")
    elif normal_vs_shuffled > 0.1:
        log(f"\n  VERDICT: Weak sequential signal (+{normal_vs_shuffled:.2f}%)")
        log(f"  → May benefit from longer context or different architecture")
    else:
        log(f"\n  VERDICT: No evidence of sequential learning")
        log(f"  → Model is just learning gap frequency distribution")
    log(f"{'='*60}")


if __name__ == "__main__":
    main()
