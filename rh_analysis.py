#!/usr/bin/env python3
"""
RH-related analysis of prime gaps.

1. Normalized spacing distribution vs Cramér model (Poisson)
2. ψ(x) - x error term check vs RH bound O(√x log²x)
3. Explicit formula: recover ζ zeros from primes via FFT of (ψ(x)-x)/√x
4. Autocorrelation of normalized gaps
5. Maximal gap records vs Cramér conjecture bound (ln p)²
"""
import sys, time, os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(line_buffering=True)

def log(msg=''):
    print(msg, flush=True)

GAP_FILE = 'prime_gaps.bin'
FIG_OUT  = 'rh_analysis.png'

# Known imaginary parts of first 20 Riemann zeros
KNOWN_ZEROS = [
    14.1347, 21.0220, 25.0109, 30.4249, 32.9351,
    37.5862, 40.9187, 43.3271, 48.0051, 49.7738,
    52.9703, 56.4462, 59.3470, 60.8318, 65.1125,
    67.0798, 69.5465, 72.0672, 75.7047, 77.1448,
]

# ─── Load data ────────────────────────────────────────────────────────────────
log('Loading prime gaps...')
t0 = time.time()
raw = np.fromfile(GAP_FILE, dtype=np.uint16).astype(np.float64)
n   = len(raw)
log(f'  {n:,} gaps loaded ({time.time()-t0:.1f}s)')

log('Reconstructing prime sequence...')
t0 = time.time()
cumgaps = np.cumsum(raw)
# primes[k] = the (k+1)th prime; primes[0]=2, primes[1]=3, ...
# gap[k] = primes[k+1] - primes[k]
# So prime BEFORE gap[k] = primes[k] = 2 + cumgaps[k-1]
primes = np.empty(n + 1, dtype=np.float64)
primes[0] = 2.0
primes[1:] = 2.0 + cumgaps
log(f'  Primes 2 → {primes[-1]:,.0f}  ({time.time()-t0:.1f}s)')

# ─── 1. Normalized spacing distribution ──────────────────────────────────────
log('\n' + '='*60)
log('1. NORMALIZED SPACING DISTRIBUTION')
log('='*60)
# Under Cramér model: gaps ~ Exp(ln p), so s = gap/ln(p) ~ Exp(1)
ln_p = np.log(primes[:n])   # ln(prime before each gap)
s    = raw / ln_p            # normalized spacings

log(f'  Mean s:          {s.mean():.5f}  (Cramér predicts 1.000)')
log(f'  Std  s:          {s.std():.5f}  (Cramér predicts 1.000)')
log(f'  Skewness:        {float(stats.skew(s[:5_000_000])):.4f}  (Exp(1) predicts 2.000)')
log(f'  Excess kurtosis: {float(stats.kurtosis(s[:5_000_000])):.4f}  (Exp(1) predicts 6.000)')

ks_stat, ks_p = stats.kstest(s[:1_000_000], 'expon')
log(f'  KS vs Exp(1):    D={ks_stat:.6f}  p={ks_p:.2e}')
log(f'  (p << 1 = NOT exponential, consistent with even-gap constraint)')

log('\n  Quantile comparison (data vs Cramér/Poisson exponential):')
log(f'  {"Quantile":>10} {"Data":>10} {"Exp(1)":>10} {"Ratio":>8}')
log(f'  {"-"*42}')
for q in [0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 0.9999]:
    actual   = float(np.quantile(s, q))
    expected = -np.log(1 - q)
    log(f'  {q:>10.4f} {actual:>10.5f} {expected:>10.5f} {actual/expected:>8.4f}')

# ─── 2. ψ(x) error term ──────────────────────────────────────────────────────
log('\n' + '='*60)
log('2. ψ(x) ERROR TERM vs RH BOUND')
log('='*60)
log('  RH ⟺ |ψ(x) - x| = O(√x · log²x)  [explicit: < √x·log²x/(8π) for x≥73.2]')

log_p  = np.log(primes[:n])         # ln(p_k) for each prime
psi    = np.cumsum(log_p)            # ψ(p_k) = Σ_{j≤k} ln(p_j)
x      = primes[:n]
error  = psi - x                     # ψ(x) - x
sqrt_x = np.sqrt(x)
rh_bd  = sqrt_x * np.log(x)**2 / (8 * np.pi)  # explicit RH bound

log(f'\n  {"x":>10} {"ψ(x)-x":>14} {"√x":>12} {"(ψ-x)/√x":>12} {"RH bound":>12} {"ratio":>8}')
log(f'  {"-"*72}')
for target_x in [1e5, 1e6, 1e7, 1e8, 1e9, 5e9]:
    idx = int(np.searchsorted(x, target_x)) - 1
    if 0 <= idx < n:
        e = error[idx];  bd = rh_bd[idx]
        log(f'  {target_x:>10.0e} {e:>14.2f} {sqrt_x[idx]:>12.2f} '
            f'{e/sqrt_x[idx]:>12.4f} {bd:>12.2f} {abs(e)/bd:>8.4f}')

# Extremes
max_ratio_idx = np.argmax(np.abs(error) / sqrt_x)
log(f'\n  Max |ψ(x)-x|/√x = {abs(error[max_ratio_idx])/sqrt_x[max_ratio_idx]:.4f} '
    f'at x = {x[max_ratio_idx]:.3e}')
log(f'  (RH predicts this stays < log²(x)/(8π) ≈ {np.log(x[max_ratio_idx])**2/(8*np.pi):.2f})')

# ─── 3. Explicit formula: Recover zeros via FFT ───────────────────────────────
log('\n' + '='*60)
log('3. EXPLICIT FORMULA — RECOVERING ζ ZEROS FROM PRIMES')
log('='*60)
log('  Under RH: (ψ(x)-x)/√x ≈ -2·Σ_γ sin(γ·ln x)/γ')
log('  Fourier transform (in u=ln x) → peaks at imaginary parts γ_n of zeros.')
log()

# Grid ψ(x) - x weighed by 1/√x on uniform ln(x) grid
K      = 1 << 22            # 4M bins — good frequency resolution
u_vals = np.log(x)          # ln(p_k) for each prime
u_min  = u_vals[0]
u_max  = u_vals[-1]
u_rng  = u_max - u_min
du     = u_rng / K

log(f'  Grid: K={K:,}  u ∈ [{u_min:.3f}, {u_max:.3f}]  Δu={du:.2e}')
log(f'  Frequency resolution: Δγ = 2π/u_rng = {2*np.pi/u_rng:.4f}')
log(f'  Max recoverable γ:    {np.pi/du:.1f}')

# Bin f(u) = (ψ(x)-x)/√x onto the grid
log('  Binning...')
t0        = time.time()
f_vals    = error / sqrt_x                                    # (ψ(p_k)-p_k)/√(p_k)
bin_idx   = np.clip(((u_vals - u_min) / du).astype(np.int64), 0, K-1)
f_grid    = np.zeros(K, dtype=np.float64)
np.add.at(f_grid, bin_idx, f_vals)
log(f'  Done in {time.time()-t0:.1f}s.  Non-empty bins: {(f_grid != 0).sum():,}')

log('  FFT...')
t0  = time.time()
F   = np.fft.rfft(f_grid)
pwr = np.abs(F)**2
log(f'  Done in {time.time()-t0:.1f}s.')

# Frequency axis: bin k → γ = 2π·k / u_rng
freqs = np.arange(len(pwr)) * (2 * np.pi / u_rng)

log('\n  Searching for peaks near known zeros:')
log(f'  {"Known γ":>10} {"Peak γ":>10} {"Δγ":>8} {"Rel power":>12} {"Match":>6}')
log(f'  {"-"*52}')
background = np.median(pwr[:200])
for gz in KNOWN_ZEROS:
    idx_ctr    = int(gz / (2 * np.pi / u_rng))
    win        = max(3, int(0.5 / (2*np.pi/u_rng)))  # ±0.5 in γ
    lo, hi     = max(0, idx_ctr - win), min(len(pwr), idx_ctr + win + 1)
    peak_idx   = lo + int(np.argmax(pwr[lo:hi]))
    gamma_hat  = freqs[peak_idx]
    rel_pwr    = pwr[peak_idx] / background
    delta      = gamma_hat - gz
    match      = '✓' if abs(delta) < 0.5 else '✗'
    log(f'  {gz:>10.4f} {gamma_hat:>10.4f} {delta:>+8.4f} {rel_pwr:>12.2f}x {match:>6}')

# ─── 4. Autocorrelation of normalized gaps ────────────────────────────────────
log('\n' + '='*60)
log('4. AUTOCORRELATION OF NORMALIZED GAPS')
log('='*60)
log('  Corr(s_n, s_{n+k}) for lags k=0..30')
log('  Negative lag-1 correlation = "gap reversion" (large gap → smaller next)')

chunk = s[:10_000_000]
chunk_c = chunk - chunk.mean()
fft_c = np.fft.rfft(chunk_c, n=2*len(chunk_c))
acf_full = np.fft.irfft(np.abs(fft_c)**2)[:50]
acf = acf_full / acf_full[0]

log(f'\n  {"Lag":>6} {"Autocorr":>12} {"Interpretation"}')
log(f'  {"-"*50}')
for k in range(0, 31):
    interp = ''
    if k == 0: interp = '(self, always 1.0)'
    elif k == 1:
        if acf[k] < -0.01: interp = '← gap reversion (large→small)'
        elif acf[k] > 0.01: interp = '← gap persistence'
        else: interp = '≈ 0, no lag-1 structure'
    log(f'  {k:>6} {acf[k]:>12.6f}  {interp}')

# ─── 5. Maximal gap records ───────────────────────────────────────────────────
log('\n' + '='*60)
log('5. MAXIMAL GAP RECORDS vs CRAMÉR CONJECTURE')
log('='*60)
log('  Cramér conjecture: max gap near p ≲ (ln p)²')
log('  Under RH only:     max gap = O(√p · ln p)  (much weaker)')

log('\n  Record gaps (new maxima in sequence):')
log(f'  {"Gap":>8} {"Prime before":>16} {"(ln p)²":>10} {"gap/(ln p)²":>13} {"√p·ln p":>12}')
log(f'  {"-"*65}')
curr_max = 0
records  = []
step     = max(1, n // 50_000_000)   # sample for speed
for i in range(0, n, step):
    g = int(raw[i])
    if g > curr_max:
        curr_max = g
        records.append((g, float(primes[i])))

# Also scan full array for absolute max
abs_max_idx = int(np.argmax(raw))
abs_max = (int(raw[abs_max_idx]), float(primes[abs_max_idx]))
if abs_max not in records:
    records.append(abs_max)
    records.sort()

for g, p in records:
    cramer_bd = np.log(p)**2
    rh_bd_gap = np.sqrt(p) * np.log(p)
    log(f'  {g:>8} {p:>16.6e} {cramer_bd:>10.3f} {g/cramer_bd:>13.6f} {rh_bd_gap:>12.2e}')

# ─── Figure ───────────────────────────────────────────────────────────────────
log(f'\nSaving figure to {FIG_OUT}...')
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Prime Gap Analysis: Riemann Hypothesis Statistics\n'
             f'(234M gaps, primes up to {primes[-1]:.2e})', fontsize=13)

# -- Plot 1: Normalized spacing distribution
ax = axes[0, 0]
bins_h = np.linspace(0, 7, 120)
ax.hist(s[::100], bins=bins_h, density=True, alpha=0.65,
        label='Prime gaps (normalized)', color='steelblue', edgecolor='none')
s_t = np.linspace(0, 7, 500)
ax.plot(s_t, np.exp(-s_t), 'r-', lw=2.5, label='Cramér/Poisson: e^{−s}')
# GUE-Wigner (for comparison, not directly applicable to primes)
ax.plot(s_t, (np.pi/2)*s_t*np.exp(-np.pi*s_t**2/4), 'g--', lw=2,
        label='GOE Wigner surmise')
ax.set_xlabel('s = gap / ln(p)', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Normalized Spacing Distribution', fontsize=11)
ax.legend(fontsize=9)
ax.set_xlim(0, 7)

# -- Plot 2: ψ(x) - x error term
ax = axes[0, 1]
step2 = max(1, n // 5000)
x_pl  = x[::step2]
e_pl  = error[::step2]
sq_pl = sqrt_x[::step2]
ax.plot(np.log10(x_pl), e_pl / sq_pl, 'b-', lw=0.6, alpha=0.7, label='(ψ(x)−x)/√x')
log2_bound = np.log(x_pl)**2 / (8*np.pi)
ax.plot(np.log10(x_pl),  log2_bound, 'r--', lw=1.5, alpha=0.8, label='±RH bound: log²x/(8π)')
ax.plot(np.log10(x_pl), -log2_bound, 'r--', lw=1.5, alpha=0.8)
ax.axhline(0, color='k', lw=0.5)
ax.set_xlabel('log₁₀(x)', fontsize=11)
ax.set_ylabel('(ψ(x) − x) / √x', fontsize=11)
ax.set_title('Prime Counting Error (ψ(x)−x)/√x\nStays inside RH bound?', fontsize=11)
ax.legend(fontsize=9)

# -- Plot 3: Power spectrum — zero recovery
ax = axes[1, 0]
mask_plot = (freqs >= 1) & (freqs <= 80)
g_plot    = freqs[mask_plot]
p_plot    = pwr[mask_plot]
p_norm    = p_plot / np.median(p_plot)
ax.plot(g_plot, p_norm, 'b-', lw=0.6, alpha=0.8)
ax.set_ylim(0, min(np.percentile(p_norm, 99.9), 50))
for gz in KNOWN_ZEROS:
    ax.axvline(gz, color='r', lw=1.0, alpha=0.6, linestyle='--')
ax.set_xlabel('γ', fontsize=11)
ax.set_ylabel('Normalized power', fontsize=11)
ax.set_title('FFT of (ψ(x)−x)/√x in ln(x) space\n(red dashed = known ζ zeros)', fontsize=11)

# -- Plot 4: Autocorrelation
ax = axes[1, 1]
lags = np.arange(len(acf))
ax.bar(lags[1:], acf[1:], color=['red' if v < 0 else 'steelblue' for v in acf[1:]], alpha=0.7)
ax.axhline(0, color='k', lw=0.8)
ax.set_xlabel('Lag k', fontsize=11)
ax.set_ylabel('Autocorrelation', fontsize=11)
ax.set_title('Autocorrelation of Normalized Gaps s_n = gap_n/ln(p_n)', fontsize=11)
ax.set_xlim(0, 30)

plt.tight_layout()
fig.savefig(FIG_OUT, dpi=150, bbox_inches='tight')
log(f'Saved.')
log('\nDone!')
