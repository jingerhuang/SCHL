"""
Global Plotting Palette (single source of truth for all figure colors)
=======================================================================
Professional, consistent, colorblind-safe color scheme for the whole project.

Design principles:
  1. Okabe-Ito (2008) colorblind-safe palette — distinguishes up to 8
     categories under protanopia / deuteranopia / tritanopia and prints well
     in grayscale (lightness increases monotonically along the scheme).
  2. One method = one color EVERYWHERE: ablation experiments, training
     curves, paper figures all reference METHOD_COLORS, so a given method
     never changes color between figures.
  3. The star model (Full_PGSN) uses the deepest, most prominent hue; the
     three baselines (ResNet-1D / Transformer / Traditional) use a gray ramp
     of increasing lightness so they read as "references", not competitors.
  4. RANDOM_BASELINE_COLOR (vermillion) is deliberately different from every
     method color, so the random-baseline reference line can never be
     confused with any bar/curve.

Usage:
    from visualization.palette import METHOD_COLORS, RANDOM_BASELINE_COLOR
    from visualization.palette import qualitative_colors, COLORMAPS
"""
import matplotlib.cm as cm

# ─────────────────────────────────────────────────────────────
# Okabe-Ito colorblind-safe qualitative palette (8 colors)
# Order follows the official recommendation (dark → light → black).
# ─────────────────────────────────────────────────────────────
OKABE_ITO = [
    '#0072B2',  # blue         (dark, most prominent hue)
    '#E69F00',  # orange
    '#009E73',  # bluish green
    '#CC79A7',  # reddish purple
    '#56B4E9',  # sky blue
    '#D55E00',  # vermillion
    '#F0E442',  # yellow
    '#000000',  # black
]

# ─────────────────────────────────────────────────────────────
# Method → color mapping (ABSOLUTELY consistent across all figures)
# Ablation variants use the Okabe-Ito hues; baselines use a gray ramp.
# ─────────────────────────────────────────────────────────────
METHOD_COLORS = {
    'Full_PGSN':   '#0072B2',  # star model: deepest, most prominent hue
    'No_Physics':  '#E69F00',  # orange
    'No_Domain':   '#009E73',  # bluish green
    'No_Semi':     '#CC79A7',  # reddish purple
    'No_Augment':  '#56B4E9',  # sky blue
    'ResNet1D':    '#8C8C8C',  # gray ramp → reads as "reference"
    'ResNet-1D':   '#8C8C8C',  # alias used in log files / paper figure
    'SEResNet1D':  '#999999',  # gray ramp (between ResNet and Transformer)
    'SE-ResNet':   '#999999',  # alias used in log files
    'Transformer': '#A6A6A6',  # lighter gray
    'Traditional': '#C0C0C0',  # lightest gray
}

# Random-baseline reference line: vermillion, clashes with NO method color.
RANDOM_BASELINE_COLOR = '#D55E00'

# Single-metric / series colors (OKABE_ITO based, reused by generic figures)
SERIES_COLORS = {
    'primary':   '#0072B2',  # main curve / main series
    'secondary': '#009E73',  # second series in a pair
    'emphasis':  '#D55E00',  # highlight / best value / attention
    'neutral':   '#7F7F7F',  # gray annotation, axis lines, minor series
}

# Sequential / diverging colormaps (professional, perceptually uniform)
COLORMAPS = {
    'physical': 'viridis',   # scalar physical fields (energy, RMS, STC)
    'diverging': 'RdBu_r',   # signed correlations (k-f, sensitivity)
    'categorical': 'tab20',  # >8 categories (fallback for qualitative_colors)
}


def qualitative_colors(n):
    """Return a list of ``n`` distinct categorical colors.

    n <= 8  -> Okabe-Ito (colorblind-safe, grayscale-ordered)
    n >  8  -> tab20 cycle (matplotlib's professional qualitative colormap)
    """
    if n <= 8:
        return OKABE_ITO[:n]
    tab20 = cm.tab20.colors
    return [tuple(tab20[i % 20]) for i in range(n)]
