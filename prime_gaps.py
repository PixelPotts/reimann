#!/usr/bin/env python3
"""
Prime Gap Visualizer — maps gaps between consecutive primes
onto a 100x100 pixel grid as an image.

Each pixel represents one gap (prime[i+1] - prime[i]).
Brightness = gap size (normalized). Larger gaps = brighter pixels.
"""

import numpy as np
from PIL import Image
from sympy import primerange
import sys

WIDTH = int(sys.argv[1]) if len(sys.argv) > 1 else 100
HEIGHT = int(sys.argv[2]) if len(sys.argv) > 2 else WIDTH
TOTAL_PIXELS = WIDTH * HEIGHT


def get_primes(n):
    """Return the first n primes."""
    # We need n+1 primes to get n gaps
    # Upper bound estimate: p_n ~ n * (ln(n) + ln(ln(n))) for n >= 6
    import math
    if n < 6:
        upper = 20
    else:
        ln_n = math.log(n + 1)
        upper = int((n + 1) * (ln_n + math.log(ln_n)) * 1.2)
    primes = list(primerange(2, upper))
    while len(primes) < n + 1:
        upper *= 2
        primes = list(primerange(2, upper))
    return primes[:n + 1]


def compute_gaps(primes):
    """Compute gaps between consecutive primes."""
    return [primes[i + 1] - primes[i] for i in range(len(primes) - 1)]


def gaps_to_image(gaps, width, height):
    """Map gap values to a grayscale image. Larger gap = brighter pixel."""
    arr = np.array(gaps[:width * height], dtype=np.float64)
    min_gap = arr.min()
    max_gap = arr.max()
    # Normalize to 0-255
    if max_gap > min_gap:
        normalized = ((arr - min_gap) / (max_gap - min_gap) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(arr, dtype=np.uint8)
    grid = normalized.reshape((height, width))
    return Image.fromarray(grid, mode='L')


def main():
    print(f"Generating {TOTAL_PIXELS + 1} primes...")
    primes = get_primes(TOTAL_PIXELS)

    print(f"First prime: {primes[0]}, Last prime: {primes[TOTAL_PIXELS]}")
    gaps = compute_gaps(primes)
    print(f"Total gaps: {len(gaps)}")
    print(f"Min gap: {min(gaps)}, Max gap: {max(gaps)}, Mean gap: {np.mean(gaps):.2f}")

    # Gap distribution
    from collections import Counter
    dist = Counter(gaps)
    print("\nGap distribution (top 10):")
    for gap, count in sorted(dist.items(), key=lambda x: -x[1])[:10]:
        print(f"  gap={gap}: {count} times ({count/len(gaps)*100:.1f}%)")

    # Generate grayscale image
    img = gaps_to_image(gaps, WIDTH, HEIGHT)
    fname = f"prime_gaps_{WIDTH}x{HEIGHT}.png"
    img.save(fname)
    print(f"\nSaved: {fname}")

    # Also generate a color-mapped version for better visibility
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    grid = np.array(gaps[:TOTAL_PIXELS]).reshape((HEIGHT, WIDTH))
    fig_size = max(8, WIDTH / 60)
    fig, ax = plt.subplots(1, 1, figsize=(fig_size, fig_size))
    im = ax.imshow(grid, cmap='inferno', interpolation='nearest')
    ax.set_title(f'Prime Gaps (primes 2 to {primes[TOTAL_PIXELS]:,})\n'
                 f'Each pixel = one gap, brighter = larger gap')
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    plt.colorbar(im, ax=ax, label='Gap size')
    plt.tight_layout()
    fname_color = f"prime_gaps_{WIDTH}x{HEIGHT}_color.png"
    plt.savefig(fname_color, dpi=150)
    print(f"Saved: {fname_color}")


if __name__ == "__main__":
    main()
