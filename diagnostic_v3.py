#!/usr/bin/env python3
"""
Diagnostic for V3 model: Does it use sequential structure?
Same tests as diagnostic.py but adapted for 4-feature architecture.
"""
import sys, os, time, math
import numpy as np
import torch
import torch.nn as nn

sys.stdout.reconfigure(line_buffering=True)

GAP_FILE   = "prime_gaps.bin"
CHECKPOINT = "gap_predictor_v3.pt"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
N_EVAL     = 500_000

WHEEL_RESIDUES = {1, 7, 11, 13, 17, 19, 23, 29}

def log(msg=""): print(msg, flush=True)


# ─── Model (must match train_v3_features.py) ─────────────────────────────────
class GapTransformerV3(nn.Module):
    def __init__(self, seq_len, d_model, n_heads, n_layers, d_ff,
                 max_gap, d_gap, d_wheel, d_mod7, d_gmod6):
        super().__init__()
        self.gap_embed   = nn.Embedding(max_gap + 1, d_gap)
        self.wheel_embed = nn.Embedding(30, d_wheel)
        self.mod7_embed  = nn.Embedding(7, d_mod7)
        self.gmod6_embed = nn.Embedding(6, d_gmod6)
        self.pos  = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.drop = nn.Dropout(0.1)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=0.1, batch_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.register_buffer('mask',
            nn.Transformer.generate_square_subsequent_mask(seq_len))
        self.head  = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, max_gap + 1))
        self.scale = math.sqrt(d_model)

    def forward(self, gaps, wheel, mod7, gmod6):
        h = torch.cat([
            self.gap_embed(gaps.long()),
            self.wheel_embed(wheel.long()),
            self.mod7_embed(mod7.long()),
            self.gmod6_embed(gmod6.long()),
        ], dim=-1)
        h = h * self.scale + self.pos
        h = self.enc(self.drop(h), mask=self.mask, is_causal=True)
        return self.head(h[:, -1])


def build_admissibility_mod30(max_gap):
    table = np.zeros((30, max_gap + 1), dtype=np.float32)
    for r in range(30):
        for g in range(1, max_gap + 1):
            if (r + g) % 30 in WHEEL_RESIDUES:
                table[r, g] = 1.0
        if r in {2, 3, 5}:
            table[r, :] = 1.0
    return table

def build_admissibility_mod7(max_gap):
    table = np.ones((7, max_gap + 1), dtype=np.float32)
    for r in range(7):
        for g in range(1, max_gap + 1):
            if (r + g) % 7 == 0:
                table[r, g] = 0.0
        if r == 0:
            table[r, :] = 1.0
    return table


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg  = ckpt['config']
    model = GapTransformerV3(
        seq_len=cfg['seq_len'], d_model=cfg['d_model'], n_heads=cfg['n_heads'],
        n_layers=cfg['n_layers'], d_ff=cfg['d_ff'], max_gap=cfg['max_gap'],
        d_gap=cfg['d_gap'], d_wheel=cfg['d_wheel'],
        d_mod7=cfg['d_mod7'], d_gmod6=cfg['d_gmod6'],
    ).to(device)
    model.load_state_dict(ckpt['state'])
    model.eval()
    log(f"Loaded: {sum(p.numel() for p in model.parameters()):,} params  "
        f"val_acc={ckpt.get('val_acc','?'):.1f}%  top5={ckpt.get('val_top5','?'):.1f}%")
    return model, cfg['seq_len'], cfg['max_gap']


@torch.no_grad()
def evaluate_model(model, gaps, wheel, mod7, gmod6, mask30, mask7,
                   seq_len, n_eval, batch_size=512, mode="normal"):
    n_windows = len(gaps) - seq_len
    starts = torch.arange(n_windows - n_eval, n_windows, device=gaps.device)
    offsets = torch.arange(seq_len + 1, device=gaps.device)

    correct = top5_correct = total = 0
    all_preds, all_targets = [], []

    for bi in range(0, n_eval, batch_size):
        s   = starts[bi:bi + batch_size]
        idx = s.unsqueeze(1) + offsets          # (B, S+1)
        ctx = idx[:, :-1]                        # (B, S)
        tgt_idx = idx[:, -1]

        g   = gaps[ctx]
        w   = wheel[ctx]
        m7  = mod7[ctx]
        gm6 = gmod6[ctx]
        y   = gaps[tgt_idx].long()

        if mode == "shuffled":
            # Shuffle all context features with same permutation (preserves local consistency)
            perm = torch.argsort(torch.rand_like(g.float()), dim=1)
            g   = g.gather(1, perm)
            w   = w.gather(1, perm)
            m7  = m7.gather(1, perm)
            gm6 = gm6.gather(1, perm)
        elif mode == "random":
            # Use completely random window starts from the full dataset
            rand_starts = torch.randint(0, n_windows, (s.size(0),), device=gaps.device)
            rand_idx = rand_starts.unsqueeze(1) + torch.arange(seq_len, device=gaps.device)
            g   = gaps[rand_idx]
            w   = wheel[rand_idx]
            m7  = mod7[rand_idx]
            gm6 = gmod6[rand_idx]

        lw  = wheel[tgt_idx]
        lm7 = mod7[tgt_idx]

        with torch.amp.autocast('cuda', dtype=torch.float16):
            logits = model(g, w, m7, gm6)
            amask  = mask30[lw.long()] * mask7[lm7.long()]
            logits = logits + amask.clamp(min=1e-10).log()

        preds = logits.argmax(1)
        correct      += (preds == y).sum().item()
        total        += y.size(0)
        _, t5 = logits.topk(5, dim=1)
        top5_correct += (t5 == y.unsqueeze(1)).any(1).sum().item()
        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

    return (100.0 * correct / total,
            100.0 * top5_correct / total,
            torch.cat(all_preds),
            torch.cat(all_targets))


def main():
    log("=" * 60)
    log("DIAGNOSTIC V3: Sequential structure + admissibility")
    log("=" * 60)

    log(f"\nLoading {GAP_FILE}...")
    raw = np.fromfile(GAP_FILE, dtype=np.uint16)
    max_gap_val = 400
    np.clip(raw, 0, max_gap_val, out=raw)

    # Precompute features
    cumgaps    = np.cumsum(raw.astype(np.int64))
    pm30       = np.empty(len(raw), dtype=np.int8)
    pm30[0]    = 2; pm30[1:] = (2 + cumgaps[:-1]) % 30
    pm7        = np.empty(len(raw), dtype=np.int8)
    pm7[0]     = 2 % 7; pm7[1:] = (2 + cumgaps[:-1]) % 7
    gm6        = (raw % 6).astype(np.int8)
    del cumgaps
    log(f"  {len(raw):,} gaps | features computed")

    # Build admissibility
    mask30 = torch.from_numpy(build_admissibility_mod30(max_gap_val)).clamp(min=1e-10).to(DEVICE)
    mask7  = torch.from_numpy(build_admissibility_mod7(max_gap_val)).clamp(min=1e-10).to(DEVICE)

    # To GPU
    gaps  = torch.from_numpy(raw.astype(np.int32)).to(DEVICE)
    wheel = torch.from_numpy(pm30).to(DEVICE)
    mod7  = torch.from_numpy(pm7).to(DEVICE)
    gmod6 = torch.from_numpy(gm6).to(DEVICE)
    del raw, pm30, pm7, gm6

    log(f"\nLoading {CHECKPOINT}...")
    model, seq_len, max_gap = load_model(CHECKPOINT, DEVICE)

    n = len(gaps)
    val_start = int(n * 0.98)
    v_gaps  = gaps[val_start - seq_len:]
    v_wheel = wheel[val_start - seq_len:]
    v_mod7  = mod7[val_start - seq_len:]
    v_gmod6 = gmod6[val_start - seq_len:]
    n_eval  = min(N_EVAL, len(v_gaps) - seq_len)
    log(f"\nEvaluating on {n_eval:,} validation samples")

    # ─── Frequency baselines ────────────────────────────────────────────────
    log(f"\n{'─'*60}")
    log("TEST 1: Frequency baselines")
    log(f"{'─'*60}")
    train_raw = gaps[:val_start].cpu().numpy()
    counts = np.bincount(train_raw.astype(np.int64), minlength=max_gap + 1)
    total_g = counts.sum()
    most_common = counts.argmax()
    val_targets_np = v_gaps[seq_len:seq_len + n_eval].cpu().numpy()
    mode_acc  = 100.0 * (val_targets_np == most_common).sum() / n_eval
    top5_gaps = np.argsort(counts)[::-1][:5]
    top5_freq_acc = 100.0 * sum((val_targets_np == g).sum() for g in top5_gaps) / n_eval
    log(f"  Always predict gap={most_common} ({100*counts[most_common]/total_g:.1f}%): {mode_acc:.2f}%")
    log(f"  Top-5 most common {top5_gaps.tolist()}: {top5_freq_acc:.2f}%")

    # ─── Model tests ────────────────────────────────────────────────────────
    for mode, label in [("normal", "NORMAL context"),
                        ("shuffled", "SHUFFLED context (order destroyed)"),
                        ("random",  "RANDOM context (unrelated window)")]:
        log(f"\n{'─'*60}")
        log(f"TEST: Model with {label}")
        log(f"{'─'*60}")
        t0 = time.time()
        acc, top5, preds, targets = evaluate_model(
            model, v_gaps, v_wheel, v_mod7, v_gmod6,
            mask30, mask7, seq_len, n_eval, mode=mode)
        log(f"  Acc: {acc:.2f}%  Top-5: {top5:.2f}%  ({time.time()-t0:.1f}s)")
        if mode == "normal":
            acc_normal, top5_normal = acc, top5
            preds_normal, targets_t = preds, targets
        elif mode == "shuffled":
            acc_shuffled = acc
        elif mode == "random":
            acc_random = acc

    # ─── Prediction distribution ────────────────────────────────────────────
    log(f"\n{'─'*60}")
    log("Prediction distribution (top 15 actual gaps)")
    log(f"{'─'*60}")
    pred_counts   = torch.bincount(preds_normal, minlength=max_gap + 1)
    target_counts = torch.bincount(targets_t, minlength=max_gap + 1)
    log(f"\n  {'Gap':>6} {'Pred%':>8} {'Actual%':>8} {'Ratio':>7}")
    log(f"  {'─'*35}")
    for g in target_counts.argsort(descending=True)[:15]:
        g = g.item()
        pp = 100 * pred_counts[g].item() / n_eval
        ap = 100 * target_counts[g].item() / n_eval
        ratio = pp / ap if ap > 0 else 0
        log(f"  {g:>6} {pp:>7.2f}% {ap:>7.2f}%  {ratio:>6.2f}x")
    log(f"\n  Unique predicted: {(pred_counts > 0).sum().item()}  "
        f"Unique actual: {(target_counts > 0).sum().item()}")

    # ─── Summary ────────────────────────────────────────────────────────────
    log(f"\n{'='*60}")
    log("SUMMARY")
    log(f"{'='*60}")
    log(f"  Always-predict-mode baseline:  {mode_acc:.2f}%")
    log(f"  Top-5 frequency baseline:      {top5_freq_acc:.2f}%")
    log(f"  Model (normal context):        {acc_normal:.2f}% / {top5_normal:.2f}% top-5")
    log(f"  Model (shuffled context):      {acc_shuffled:.2f}%")
    log(f"  Model (random context):        {acc_random:.2f}%")
    log(f"\n  Sequential ordering effect:  {acc_normal - acc_shuffled:+.2f}% (normal - shuffled)")
    log(f"  Context presence effect:     {acc_normal - acc_random:+.2f}% (normal - random)")

    delta = acc_normal - acc_shuffled
    if delta > 0.5:
        log(f"\n  VERDICT: Strong sequential signal (+{delta:.1f}%) — scaling justified")
    elif delta > 0.1:
        log(f"\n  VERDICT: Weak sequential signal (+{delta:.2f}%)")
    else:
        log(f"\n  VERDICT: No sequential signal — model uses marginal distribution only")

    # V2 comparison
    log(f"\n  --- Comparison vs V2 ---")
    log(f"  V2 best val acc:  15.0%  sequential signal: +7.8%")
    log(f"  V3 best val acc:  {acc_normal:.1f}%  sequential signal: {acc_normal - acc_shuffled:+.1f}%")
    log(f"{'='*60}")


if __name__ == "__main__":
    main()
