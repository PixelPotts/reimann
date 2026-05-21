#!/usr/bin/env python3
"""
Train a Transformer to predict the next prime gap from a window of previous gaps.
Gaps tensor lives on GPU for fast random-access batching. No DataLoader needed.
Progress written to train_log.txt for reliable monitoring.

V2: Scaled up - 256d, 6 layers, 512 context, 30 epochs.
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
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
    _logf.write(text + "\n")
    _logf.flush()
    os.fsync(_logf.fileno())

# ─── Config ───────────────────────────────────────────────────────────────────
GAP_FILE        = "prime_gaps.bin"
SEQ_LEN         = 128           # same as V1 for apples-to-apples comparison
BATCH_SIZE      = 1024
EPOCHS          = 5
LR              = 5e-4
D_MODEL         = 128
N_HEADS         = 4
N_LAYERS        = 3
D_FF            = 256
DROPOUT         = 0.1
MAX_GAP_VAL     = 400
NUM_CLASSES     = MAX_GAP_VAL + 1
VAL_FRAC        = 0.02
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT      = "gap_predictor.pt"
SAMP_PER_EPOCH  = 10_000_000
WARMUP_STEPS    = 500           # quick warmup for short run


# ─── Model ────────────────────────────────────────────────────────────────────
class GapTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(MAX_GAP_VAL + 1, D_MODEL)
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

    def forward(self, x):
        h = self.embed(x) * self.scale + self.pos
        h = self.enc(self.drop(h), mask=self.mask, is_causal=True)
        return self.head(h[:, -1])


# ─── Batch builder (all on GPU) ──────────────────────────────────────────────
_offsets = None
def get_offsets(device):
    global _offsets
    if _offsets is None or _offsets.device != device:
        _offsets = torch.arange(SEQ_LEN + 1, device=device)
    return _offsets

def make_batch(gaps_gpu, starts):
    idx = starts.unsqueeze(1) + get_offsets(starts.device)
    windows = gaps_gpu[idx]
    return windows[:, :-1], windows[:, -1].long()


# ─── LR scheduler with warmup ────────────────────────────────────────────────
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.base_lr = optimizer.param_groups[0]['lr']
        self.step_num = 0

    def step(self):
        self.step_num += 1
        if self.step_num <= self.warmup_steps:
            lr = self.base_lr * self.step_num / self.warmup_steps
        else:
            progress = (self.step_num - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            lr = self.base_lr * 0.5 * (1 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        return lr


# ─── Train / Eval ────────────────────────────────────────────────────────────
def train_epoch(model, gaps_gpu, n_windows, optimizer, criterion, scheduler, epoch):
    model.train()
    total_loss = correct = total = 0
    t0 = time.time()
    starts = torch.randint(0, n_windows, (SAMP_PER_EPOCH,), device=gaps_gpu.device)
    n_batches = (SAMP_PER_EPOCH + BATCH_SIZE - 1) // BATCH_SIZE
    log_every = max(1, n_batches // 10)
    scaler = torch.amp.GradScaler('cuda')
    current_lr = optimizer.param_groups[0]['lr']

    for bi in range(n_batches):
        s = starts[bi * BATCH_SIZE : (bi + 1) * BATCH_SIZE]
        x, y = make_batch(gaps_gpu, s)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        current_lr = scheduler.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
        total += bs

        if (bi + 1) % log_every == 0:
            el = time.time() - t0
            log(f"  Ep {epoch}/{EPOCHS} [{bi+1}/{n_batches}] "
                f"loss={total_loss/total:.4f} acc={100*correct/total:.1f}% "
                f"lr={current_lr:.2e} ({total/el:.0f} s/s)")

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, gaps_gpu, n_windows, criterion):
    model.eval()
    total_loss = correct = total = top5 = 0
    bs2 = BATCH_SIZE * 2
    for bi in range(0, n_windows, bs2):
        s = torch.arange(bi, min(bi + bs2, n_windows), device=gaps_gpu.device)
        x, y = make_batch(gaps_gpu, s)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)
        n = x.size(0)
        total_loss += loss.item() * n
        correct += (logits.argmax(1) == y).sum().item()
        total += n
        _, t5 = logits.topk(5, dim=1)
        top5 += (t5 == y.unsqueeze(1)).any(1).sum().item()
    return total_loss / total, 100.0 * correct / total, 100.0 * top5 / total


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    log(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        p = torch.cuda.get_device_properties(0)
        log(f"GPU: {p.name} ({p.total_memory // 1024**2} MB)")
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = True

    log(f"Loading {GAP_FILE}...")
    raw = np.fromfile(GAP_FILE, dtype=np.uint16)
    log(f"  {len(raw):,} gaps | [{raw.min()}, {raw.max()}] | mean={raw.mean():.2f}")
    np.clip(raw, 0, MAX_GAP_VAL, out=raw)
    gaps_all = torch.from_numpy(raw.astype(np.int32)).to(DEVICE)
    log(f"  GPU tensor: {gaps_all.nbytes / 1e6:.0f} MB")

    n_all = len(gaps_all)
    val_start = int(n_all * (1 - VAL_FRAC))
    train_n = val_start - SEQ_LEN
    val_gaps = gaps_all[val_start - SEQ_LEN:]
    val_n = len(val_gaps) - SEQ_LEN

    del raw
    # UNWEIGHTED loss — let the model learn the real distribution
    criterion = nn.CrossEntropyLoss()

    log(f"  Train: {train_n:,} windows | Val: {val_n:,} windows")

    model = GapTransformer().to(DEVICE)
    nparams = sum(p.numel() for p in model.parameters())
    log(f"  Model: {nparams:,} params")
    log(f"  Config: d={D_MODEL} heads={N_HEADS} layers={N_LAYERS} ff={D_FF} seq={SEQ_LEN}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    n_batches_per_epoch = (SAMP_PER_EPOCH + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = EPOCHS * n_batches_per_epoch
    scheduler = WarmupCosineScheduler(optimizer, WARMUP_STEPS, total_steps)

    log(f"  GPU mem: {torch.cuda.memory_allocated() / 1e6:.0f} MB")
    log(f"  Total steps: {total_steps:,} | Warmup: {WARMUP_STEPS}")
    log(f"\n{'='*60}")
    log(f"Training {EPOCHS} epochs x {SAMP_PER_EPOCH:,} samples | batch={BATCH_SIZE}")
    log(f"{'='*60}\n")

    best = 0.0
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tl, ta = train_epoch(model, gaps_all[:val_start], train_n, optimizer, criterion, scheduler, ep)
        vl, va, v5 = evaluate(model, val_gaps, val_n, criterion)
        dt = time.time() - t0
        log(f"\n>>> Epoch {ep}/{EPOCHS} ({dt:.0f}s) lr={optimizer.param_groups[0]['lr']:.2e}")
        log(f"    Train: loss={tl:.4f} acc={ta:.1f}%")
        log(f"    Val:   loss={vl:.4f} acc={va:.1f}% top5={v5:.1f}%")
        if va > best:
            best = va
            torch.save({'epoch': ep, 'state': model.state_dict(),
                        'val_acc': va, 'val_top5': v5,
                        'config': dict(seq_len=SEQ_LEN, d_model=D_MODEL, n_heads=N_HEADS,
                                       n_layers=N_LAYERS, d_ff=D_FF, max_gap=MAX_GAP_VAL)},
                       CHECKPOINT)
            log(f"    ** Best model saved")
        log()

    log(f"{'='*60}")
    log(f"Done! Best val acc: {best:.1f}%")
    log(f"{'='*60}")

    log("\n--- Top 15 Gaps ---")
    raw2 = np.fromfile(GAP_FILE, dtype=np.uint16)
    np.clip(raw2, 0, MAX_GAP_VAL, out=raw2)
    c = np.bincount(raw2, minlength=NUM_CLASSES)
    t = c.sum()
    for g in np.argsort(c)[::-1][:15]:
        log(f"  gap={g:>4}  n={c[g]:>12,}  ({100*c[g]/t:.2f}%)")
    _logf.close()


if __name__ == "__main__":
    main()
