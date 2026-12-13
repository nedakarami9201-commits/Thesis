"""Figures for the LLSM FluoVolt analysis (large bold fonts, thick lines, for print)."""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, VERM, PURP, GREEN, ORANGE, GREY, BLACK = '#0072B2', '#D55E00', '#CC79A7', '#009E73', '#E69F00', '#8c8c8c', '#000000'
COND_COL = {'Baseline': BLUE, 'EP5min': VERM, 'EP15min': VERM, 'EP25min': PURP}
COND_LAB = {'Baseline': 'Baseline', 'EP5min': 'Epi 5 min', 'EP15min': 'Epi 15 min', 'EP25min': 'Epi 25 min'}


def big_style():
    mpl.rcParams.update({
        'font.size': 16, 'axes.labelsize': 17, 'axes.titlesize': 17, 'xtick.labelsize': 15,
        'ytick.labelsize': 15, 'legend.fontsize': 14, 'font.weight': 'bold',
        'axes.labelweight': 'bold', 'axes.titleweight': 'bold', 'lines.linewidth': 2.0,
        'axes.linewidth': 1.8, 'xtick.major.width': 1.8, 'ytick.major.width': 1.8,
        'xtick.major.size': 6, 'ytick.major.size': 6, 'lines.markersize': 8,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.dpi': 100,
        'axes.titlelocation': 'left'})


def letter(ax, L, dx=-0.13, dy=1.04):
    ax.text(dx, dy, L, transform=ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='left')


def bold_ticks(ax):
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight('bold')


def apd_markers(ax, r, ib, t0, colors=(GREEN, ORANGE, VERM)):
    """Mark APD50/80/90 of beat ib on a dF/F (%) axis whose time origin is t0."""
    b = r['beats'][ib]
    s = r['dff_s'] * 100
    for X, c in zip((50, 80, 90), colors):
        if np.isfinite(b[f'APD{X}']):
            tx = b['t_up'] + b[f'APD{X}'] / 1e3
            yv = np.interp(tx, r['t'], s)
            ax.plot([b['t_up'] - t0, tx - t0], [yv, yv], color=c, lw=3.0, solid_capstyle='butt')
            ax.plot(tx - t0, yv, 'o', color=c, ms=9, mec='white', mew=1.5, zorder=5)
