#!/usr/bin/env python3
"""
V3: Prime gap predictor with number-theoretic features.

Key innovations over V1/V2:
  1. Mod-30 wheel position embedded per context position
  2. Prime residue mod 7 embedded per context position
  3. Gap mod 6 embedded per context position
  4. Admissibility mask on output (eliminates ~77% of impossible gaps)
  5. All features precomputed and stored on GPU

Progress → train_log.txt
"""
import sys, os, time, math
import numpy as np
import torch
import torch.nn as nn

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_FILE = "train_log.txt"
_logf = open(LOG_FILE, "w")
def log(msg=""):
    text = str(msg)
    sys.stdout.write(text + "\n"); sys.stdout.flush()
    _logf.write(text + "\n"); _logf.flush(); os.fsync(_logf.fileno())

# ─── Config ───────────────────────────────────────────────────────────────────
GAP_FILE        = "prime_gaps.bin"
SEQ_LEN         = 128
BATCH_SIZE      = 1024
EPOCHS          = 15
LR              = 3e-4
D_MODEL         = 128
N_HEADS         = 4
N_LAYERS        = 4
D_FF            = 512
DROPOUT         = 0.1
MAX_GAP_VAL     = 400
NUM_CLASSES     = MAX_GAP_VAL + 1
VAL_FRAC        = 0.02
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT      = "gap_predictor_v3.pt"
SAMP_PER_EPOCH  = 10_000_000
WARMUP_STEPS    = 1000

# Embedding dimensions (must sum to D_MODEL)
D_GAP   = 64
D_WHEEL = 32
D_MOD7  = 16
D_GMOD6 = 16
assert D_GAP + D_WHEEL + D_MOD7 + D_GMOD6 == D_MODEL

# Mod-30 wheel: residues coprime to 30
WHEEL_RESIDUES = {1, 7, 11, 13, 17, 19, 23, 29}


# ─── Admissibility tables ────────────────────────────────────────────────────
def build_admissibility_mod30(max_gap):
    """For each residue r mod 30, which gap values g ∈ [0, max_gap] are admissible?
    A gap g is admissible from prime ≡ r (mod 30) if (r + g) mod 30 ∈ WHEEL_RESIDUES."""
    table = np.zeros((30, max_gap + 1), dtype=np.float32)
    for r in range(30):
        for g in range(1, max_gap + 1):
            if (r + g) % 30 in WHEEL_RESIDUES:
                table[r, g] = 1.0
        # Special: primes 2, 3, 5 (residues 2, 3, 5) — allow all gaps
        if r in {0, 2, 3, 5} or r not in WHEEL_RESIDUES:
            if r in {2, 3, 5}:
                table[r, :] = 1.0
    return table


def build_admissibility_mod7(max_gap):
    """For each residue r mod 7, which gaps are admissible?
    Gap g is inadmissible if (r + g) ≡ 0 (mod 7), i.e., next number divisible by 7."""
    table = np.ones((7, max_gap + 1), dtype=np.float32)
    for r in range(7):
        for g in range(1, max_gap + 1):
            if (r + g) % 7 == 0:
                table[r, g] = 0.0
        # Prime 7 itself (r=0): allow all
        if r == 0:
            table[r, :] = 1.0
    return table


# ─── Feature precomputation ──────────────────────────────────────────────────
def precompute_features(raw_gaps):
    """Compute number-theoretic features from the gap sequence.
    Returns dict of numpy arrays, each of length len(raw_gaps).
    """
    n = len(raw_gaps)
    log(f"  Precomputing features for {n:,} gaps...")
    t0 = time.time()

    # Cumulative sum to recover primes (int64 to avoid overflow)
    cumgaps = np.cumsum(raw_gaps.astype(np.int64))

    # prime_before[i] = the prime before gap[i]
    # prime_before[0] = 2, prime_before[i] = 2 + cumgaps[i-1]
    prime_mod30 = np.empty(n, dtype=np.int8)
    prime_mod30[0] = 2
    prime_mod30[1:] = (2 + cumgaps[:-1]) % 30

    prime_mod7 = np.empty(n, dtype=np.int8)
    prime_mod7[0] = 2 % 7
    prime_mod7[1:] = (2 + cumgaps[:-1]) % 7

    gap_mod6 = (raw_gaps % 6).astype(np.int8)

    del cumgaps
    log(f"  Features computed in {time.time()-t0:.1f}s")

    # Stats
    wheel_counts = np.bincount(prime_mod30[prime_mod30 >= 0], minlength=30)
    log(f"  Wheel position distribution (top 8):")
    for r in sorted(WHEEL_RESIDUES):
        log(f"    mod30={r:>2}: {wheel_counts[r]:>12,} ({100*wheel_counts[r]/n:.1f}%)")

    return {
        'prime_mod30': prime_mod30,
        'prime_mod7': prime_mod7,
        'gap_mod6': gap_mod6,
    }


# ─── Model ────────────────────────────────────────────────────────────────────
class GapTransformerV3(nn.Module):
    def __init__(self):
        super().__init__()
        # Multi-feature embedding: gap + wheel + mod7 + gap_mod6 → d_model
        self.gap_embed   = nn.Embedding(MAX_GAP_VAL + 1, D_GAP)
        self.wheel_embed = nn.Embedding(30, D_WHEEL)
        self.mod7_embed  = nn.Embedding(7, D_MOD7)
        self.gmod6_embed = nn.Embedding(6, D_GMOD6)

        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        self.drop = nn.Dropout(DROPOUT)

        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=D_FF,
            dropout=DROPOUT, batch_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.register_buffer('mask',
            nn.Transformer.generate_square_subsequent_mask(SEQ_LEN))

        self.head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, NUM_CLASSES))
        self.scale = math.sqrt(D_MODEL)

    def forward(self, gaps, wheel, mod7, gmod6):
        """
        gaps:  (B, S) int32  — gap values
        wheel: (B, S) int8   — prime mod 30
        mod7:  (B, S) int8   — prime mod 7
        gmod6: (B, S) int8   — gap mod 6
        """
        h = torch.cat([
            self.gap_embed(gaps.long()),
            self.wheel_embed(wheel.long()),
            self.mod7_embed(mod7.long()),
            self.gmod6_embed(gmod6.long()),
        ], dim=-1)  # (B, S, D_MODEL)

        h = h * self.scale + self.pos
        h = self.enc(self.drop(h), mask=self.mask, is_causal=True)
        return self.head(h[:, -1])  # (B, NUM_CLASSES)


# ─── Batch builder ────────────────────────────────────────────────────────────
_offsets = None
def get_offsets(device):
    global _offsets
    if _offsets is None or _offsets.device != device:
        _offsets = torch.arange(SEQ_LEN + 1, device=device)
    return _offsets


def make_batch(gaps_gpu, wheel_gpu, mod7_gpu, gmod6_gpu, starts):
    """Build batch with all features. Returns inputs + target + mask info."""
    off = get_offsets(starts.device)
    idx = starts.unsqueeze(1) + off  # (B, SEQ_LEN+1)

    ctx = idx[:, :-1]  # (B, SEQ_LEN) — context indices
    tgt_idx = idx[:, -1]  # (B,) — target gap index (= start + SEQ_LEN)

    g = gaps_gpu[ctx]        # (B, S)
    w = wheel_gpu[ctx]       # (B, S)
    m7 = mod7_gpu[ctx]       # (B, S)
    gm6 = gmod6_gpu[ctx]     # (B, S)
    target = gaps_gpu[tgt_idx].long()  # (B,)

    # For admissibility mask: wheel/mod7 of the prime BEFORE the target gap
    # That prime is prime[start + SEQ_LEN], whose mod30/mod7 is stored at index start+SEQ_LEN
    last_w = wheel_gpu[tgt_idx]   # (B,)
    last_m7 = mod7_gpu[tgt_idx]   # (B,)

    return g, w, m7, gm6, target, last_w, last_m7


# ─── LR scheduler ────────────────────────────────────────────────────────────
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup, total):
        self.opt = optimizer
        self.warmup = warmup
        self.total = total
        self.base_lr = optimizer.param_groups[0]['lr']
        self.step_num = 0

    def step(self):
        self.step_num += 1
        if self.step_num <= self.warmup:
            lr = self.base_lr * self.step_num / self.warmup
        else:
            p = (self.step_num - self.warmup) / max(1, self.total - self.warmup)
            lr = self.base_lr * 0.5 * (1 + math.cos(math.pi * p))
        for pg in self.opt.param_groups:
            pg['lr'] = lr
        return lr


# ─── Training ─────────────────────────────────────────────────────────────────
def train_epoch(model, data, optimizer, criterion, scheduler, mask30_gpu, mask7_gpu, epoch):
    model.train()
    gaps_gpu, wheel_gpu, mod7_gpu, gmod6_gpu, n_windows = data
    total_loss = correct = total = masked_correct = 0
    t0 = time.time()
    starts = torch.randint(0, n_windows, (SAMP_PER_EPOCH,), device=gaps_gpu.device)
    n_batches = (SAMP_PER_EPOCH + BATCH_SIZE - 1) // BATCH_SIZE
    log_every = max(1, n_batches // 10)
    scaler = torch.amp.GradScaler('cuda')

    for bi in range(n_batches):
        s = starts[bi * BATCH_SIZE : (bi + 1) * BATCH_SIZE]
        g, w, m7, gm6, target, lw, lm7 = make_batch(gaps_gpu, wheel_gpu, mod7_gpu, gmod6_gpu, s)

        with torch.amp.autocast('cuda', dtype=torch.float16):
            logits = model(g, w, m7, gm6)  # (B, NUM_CLASSES)

            # Apply admissibility mask
            amask = mask30_gpu[lw.long()] * mask7_gpu[lm7.long()]  # (B, NUM_CLASSES)
            logits = logits + (amask.log())  # -inf for inadmissible gaps

            loss = criterion(logits, target)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        bs = g.size(0)
        total_loss += loss.item() * bs
        preds = logits.argmax(1)
        correct += (preds == target).sum().item()
        total += bs

        if (bi + 1) % log_every == 0:
            el = time.time() - t0
            lr = optimizer.param_groups[0]['lr']
            log(f"  Ep {epoch}/{EPOCHS} [{bi+1}/{n_batches}] "
                f"loss={total_loss/total:.4f} acc={100*correct/total:.1f}% "
                f"lr={lr:.2e} ({total/el:.0f} s/s)")

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, data, criterion, mask30_gpu, mask7_gpu):
    model.eval()
    gaps_gpu, wheel_gpu, mod7_gpu, gmod6_gpu, n_windows = data
    total_loss = correct = total = top5 = 0
    bs2 = BATCH_SIZE * 2

    for bi in range(0, n_windows, bs2):
        s = torch.arange(bi, min(bi + bs2, n_windows), device=gaps_gpu.device)
        g, w, m7, gm6, target, lw, lm7 = make_batch(gaps_gpu, wheel_gpu, mod7_gpu, gmod6_gpu, s)

        with torch.amp.autocast('cuda', dtype=torch.float16):
            logits = model(g, w, m7, gm6)
            amask = mask30_gpu[lw.long()] * mask7_gpu[lm7.long()]
            logits = logits + (amask.log())
            loss = criterion(logits, target)

        n = g.size(0)
        total_loss += loss.item() * n
        correct += (logits.argmax(1) == target).sum().item()
        total += n
        _, t5 = logits.topk(5, dim=1)
        top5 += (t5 == target.unsqueeze(1)).any(1).sum().item()

    return total_loss / total, 100.0 * correct / total, 100.0 * top5 / total


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    log(f"{'='*60}")
    log(f"V3: Number-Theoretic Feature Transformer")
    log(f"{'='*60}")
    log(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        p = torch.cuda.get_device_properties(0)
        log(f"GPU: {p.name} ({p.total_memory // 1024**2} MB)")
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = True

    # Load raw gaps
    log(f"\nLoading {GAP_FILE}...")
    raw = np.fromfile(GAP_FILE, dtype=np.uint16)
    log(f"  {len(raw):,} gaps | [{raw.min()}, {raw.max()}] | mean={raw.mean():.2f}")
    np.clip(raw, 0, MAX_GAP_VAL, out=raw)

    # Precompute features
    features = precompute_features(raw)

    # Build admissibility tables
    log(f"\nBuilding admissibility tables...")
    admiss30 = build_admissibility_mod30(MAX_GAP_VAL)
    admiss7 = build_admissibility_mod7(MAX_GAP_VAL)

    # Count admissible gaps per wheel position
    for r in sorted(WHEEL_RESIDUES):
        n_admissible = int(admiss30[r, 1:].sum())
        n_total = MAX_GAP_VAL
        combined = admiss30[r] * admiss7[2 % 7]  # example
        log(f"  Wheel pos {r:>2}: {n_admissible}/{n_total} admissible by mod30 "
            f"({100*n_admissible/n_total:.0f}%)")
    # Combined mask eliminates even more
    avg_combined = 0
    for r30 in WHEEL_RESIDUES:
        for r7 in range(1, 7):
            combined = (admiss30[r30] * admiss7[r7])
            avg_combined += combined[1:].sum()
    avg_combined /= (8 * 6)
    log(f"  Average combined admissible: {avg_combined:.0f}/{MAX_GAP_VAL} "
        f"({100*avg_combined/MAX_GAP_VAL:.0f}%)")

    # Move everything to GPU
    log(f"\nMoving data to GPU...")
    gaps_gpu = torch.from_numpy(raw.astype(np.int32)).to(DEVICE)
    wheel_gpu = torch.from_numpy(features['prime_mod30']).to(DEVICE)
    mod7_gpu = torch.from_numpy(features['prime_mod7']).to(DEVICE)
    gmod6_gpu = torch.from_numpy(features['gap_mod6']).to(DEVICE)
    mask30_gpu = torch.from_numpy(admiss30).to(DEVICE)
    mask7_gpu = torch.from_numpy(admiss7).to(DEVICE)

    # Ensure mask has no zeros that would cause log(-inf) issues — use small epsilon
    mask30_gpu = mask30_gpu.clamp(min=1e-10)
    mask7_gpu = mask7_gpu.clamp(min=1e-10)

    del raw, features, admiss30, admiss7

    mem = (gaps_gpu.nbytes + wheel_gpu.nbytes + mod7_gpu.nbytes + gmod6_gpu.nbytes) / 1e6
    log(f"  GPU data: {mem:.0f} MB")

    # Split
    n_all = len(gaps_gpu)
    val_start = int(n_all * (1 - VAL_FRAC))
    train_n = val_start - SEQ_LEN
    val_n = n_all - val_start  # use last portion

    train_data = (gaps_gpu[:val_start], wheel_gpu[:val_start],
                  mod7_gpu[:val_start], gmod6_gpu[:val_start], train_n)
    val_data = (gaps_gpu[val_start - SEQ_LEN:], wheel_gpu[val_start - SEQ_LEN:],
                mod7_gpu[val_start - SEQ_LEN:], gmod6_gpu[val_start - SEQ_LEN:],
                val_n - SEQ_LEN)

    log(f"  Train: {train_n:,} windows | Val: {val_n - SEQ_LEN:,} windows")

    # Model
    model = GapTransformerV3().to(DEVICE)
    nparams = sum(p.numel() for p in model.parameters())
    log(f"\n  Model: {nparams:,} params")
    log(f"  Config: d={D_MODEL} heads={N_HEADS} layers={N_LAYERS} ff={D_FF} seq={SEQ_LEN}")
    log(f"  Features: gap({D_GAP}d) + wheel({D_WHEEL}d) + mod7({D_MOD7}d) + gmod6({D_GMOD6}d)")

    # Unweighted loss
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    n_batches = (SAMP_PER_EPOCH + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = WarmupCosineScheduler(optimizer, WARMUP_STEPS, EPOCHS * n_batches)

    # Resume from checkpoint if available
    start_epoch = 1
    best = 0.0
    if os.path.exists(CHECKPOINT):
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
        if ckpt.get('config', {}).get('version') == 'v3':
            model.load_state_dict(ckpt['state'])
            start_epoch = ckpt['epoch'] + 1
            best = ckpt.get('val_acc', 0.0)
            # Restore scheduler step count
            completed_steps = (ckpt['epoch']) * n_batches
            scheduler.step_num = completed_steps
            # Recompute LR
            scheduler.step(); scheduler.step_num -= 1  # peek without advancing
            for pg in optimizer.param_groups:
                pg['lr'] = scheduler.base_lr  # will be set properly on first step
            log(f"  Resumed from epoch {ckpt['epoch']} (val_acc={best:.1f}%)")
        else:
            log(f"  Checkpoint found but different version, starting fresh")

    log(f"  GPU mem: {torch.cuda.memory_allocated() / 1e6:.0f} MB")
    log(f"\n{'='*60}")
    log(f"Training epochs {start_epoch}-{EPOCHS} x {SAMP_PER_EPOCH:,} samples | batch={BATCH_SIZE}")
    log(f"Admissibility masking ENABLED (mod30 + mod7)")
    log(f"{'='*60}\n")

    for ep in range(start_epoch, EPOCHS + 1):
        t0 = time.time()
        tl, ta = train_epoch(model, train_data, optimizer, criterion, scheduler,
                             mask30_gpu, mask7_gpu, ep)
        vl, va, v5 = evaluate(model, val_data, criterion, mask30_gpu, mask7_gpu)
        dt = time.time() - t0
        log(f"\n>>> Epoch {ep}/{EPOCHS} ({dt:.0f}s) lr={optimizer.param_groups[0]['lr']:.2e}")
        log(f"    Train: loss={tl:.4f} acc={ta:.1f}%")
        log(f"    Val:   loss={vl:.4f} acc={va:.1f}% top5={v5:.1f}%")
        if va > best:
            best = va
            torch.save({'epoch': ep, 'state': model.state_dict(),
                        'val_acc': va, 'val_top5': v5,
                        'config': dict(seq_len=SEQ_LEN, d_model=D_MODEL, n_heads=N_HEADS,
                                       n_layers=N_LAYERS, d_ff=D_FF, max_gap=MAX_GAP_VAL,
                                       d_gap=D_GAP, d_wheel=D_WHEEL, d_mod7=D_MOD7,
                                       d_gmod6=D_GMOD6, version='v3')},
                       CHECKPOINT)
            log(f"    ** Best model saved")
        log()

    log(f"{'='*60}")
    log(f"Done! Best val acc: {best:.1f}%")
    log(f"Checkpoint: {os.path.abspath(CHECKPOINT)}")
    log(f"{'='*60}")
    _logf.close()


if __name__ == "__main__":
    main()
