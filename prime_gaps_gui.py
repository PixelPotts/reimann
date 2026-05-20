#!/usr/bin/env python3
"""
Interactive Prime Gap Visualizer with sliders.
Adjust grid dimensions up to 1024x1024 in real-time.
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons
from sympy import primerange
import math


# Pre-cache: generate enough primes for max resolution
MAX_DIM = 1024
MAX_PIXELS = MAX_DIM * MAX_DIM  # 1,048,576

print(f"Pre-generating {MAX_PIXELS + 1} primes (this takes a moment)...")
_upper = int((MAX_PIXELS + 1) * (math.log(MAX_PIXELS + 1) + math.log(math.log(MAX_PIXELS + 1))) * 1.2)
ALL_PRIMES = list(primerange(2, _upper))
while len(ALL_PRIMES) < MAX_PIXELS + 1:
    _upper *= 2
    ALL_PRIMES = list(primerange(2, _upper))
ALL_PRIMES = ALL_PRIMES[:MAX_PIXELS + 1]
ALL_GAPS = np.array([ALL_PRIMES[i + 1] - ALL_PRIMES[i] for i in range(MAX_PIXELS)], dtype=np.float64)
print(f"Ready. {len(ALL_PRIMES)} primes cached (up to {ALL_PRIMES[-1]:,}).")


def build_grid(w, h):
    n = w * h
    gaps = ALL_GAPS[:n]
    return gaps.reshape((h, w))


# Initial dimensions
init_w, init_h = 100, 100

inverted = [False]

fig, ax = plt.subplots(1, 1, figsize=(9, 9))
plt.subplots_adjust(bottom=0.18, right=0.85)

grid = build_grid(init_w, init_h)
im = ax.imshow(grid, cmap='inferno', interpolation='nearest', aspect='equal')
cb = fig.colorbar(im, ax=ax, label='Gap size')
title = ax.set_title(f'Prime Gaps {init_w}x{init_h}  |  primes 2 to {ALL_PRIMES[init_w * init_h]:,}')

# Slider axes
ax_w = plt.axes([0.15, 0.08, 0.7, 0.03])
ax_h = plt.axes([0.15, 0.03, 0.7, 0.03])

slider_w = Slider(ax_w, 'Width', 10, MAX_DIM, valinit=init_w, valstep=1)
slider_h = Slider(ax_h, 'Height', 10, MAX_DIM, valinit=init_h, valstep=1)


def update(val):
    w = int(slider_w.val)
    h = int(slider_h.val)
    grid = build_grid(w, h)
    im.set_data(grid)
    im.set_extent([-0.5, w - 0.5, h - 0.5, -0.5])
    im.set_clim(vmin=grid.min(), vmax=grid.max())
    n = w * h
    title.set_text(f'Prime Gaps {w}x{h}  |  primes 2 to {ALL_PRIMES[n]:,}')
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    fig.canvas.draw_idle()


def get_cmap():
    return 'inferno_r' if inverted[0] else 'inferno'

# Invert checkbox
ax_chk = plt.axes([0.87, 0.45, 0.12, 0.06])
chk_invert = CheckButtons(ax_chk, ['Invert'], [False])


def toggle_invert(label):
    inverted[0] = not inverted[0]
    im.set_cmap(get_cmap())
    fig.canvas.draw_idle()


chk_invert.on_clicked(toggle_invert)

slider_w.on_changed(update)
slider_h.on_changed(update)

plt.show()
