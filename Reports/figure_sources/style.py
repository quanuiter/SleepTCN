"""Shared look of every figure in the thesis and the paper: fonts, colours, schematic primitives.

All canvases are laid out in millimetres at final print width, so font sizes below are the printed sizes.
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

WIDTH = 155.0  # mm; \textwidth of the thesis
MM = 1 / 25.4
TITLE, BASE, SMALL = 9, 8, 7  # pt

INK, MUTED, RULE = '#222222', '#5F5F5F', '#C9C9C9'
BLUE, ORANGE, GREEN, GREY = '#2F6DA8', '#D9762B', '#3C8D6E', '#8A8A8A'
# one fill per layer type, used in every architecture drawing
LAYER = dict(conv='#F6A874', norm='#CDB4E8', act='#A9DDB1', pool='#FBE58B', dense='#8FC1E8', soft='#F29A9A',
             flat='#9FE0E3', drop='#ECECEC', plain='#FFFFFF')
# containers: epoch encoders, sequence models, and the light panel nested inside them
ENCODER, SEQUENCE, INNER, SHAPES = '#CFE2F3', '#FAD9BC', '#EEF5FB', '#EDEDED'
STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
STAGE_COLOR = dict(W='#E0A03A', N1='#9CC3DE', N2='#4F8FC0', N3='#1F4E79', REM='#B5485D')


def setup():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
        'font.size': BASE, 'axes.titlesize': TITLE, 'axes.labelsize': BASE, 'legend.fontsize': SMALL,
        'xtick.labelsize': SMALL, 'ytick.labelsize': SMALL, 'axes.linewidth': 0.6, 'axes.edgecolor': INK,
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 1.2,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': True})


def figure(height, width=WIDTH):
    return plt.figure(figsize=(width * MM, height * MM))


def canvas(height, width=WIDTH):
    """A figure whose data coordinates are millimetres, origin bottom-left."""
    fig = figure(height, width)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis('off')
    return fig, ax


def axes_mm(fig, x, y, w, h, **kw):
    fw, fh = fig.get_size_inches() / MM
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh], **kw)


def text(ax, x, y, s, size=BASE, ha='center', va='center', color=INK, **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, linespacing=1.15, **kw)


def panel(ax, x, y, letter, title=''):
    text(ax, x, y, letter, TITLE, ha='left', weight='bold')
    if title:
        text(ax, x + 4.2, y, title, TITLE, ha='left')


def axis_panel(ax, letter, title, dx=0.0, pad=5):
    """Panel letter and title above a data axes."""
    ax.set_title(title, loc='left', pad=pad, x=dx + 0.0)
    ax.annotate(letter, (dx, 1), xycoords='axes fraction', xytext=(-9, pad), textcoords='offset points',
                fontsize=TITLE, weight='bold', va='baseline', ha='left')


def box(ax, x, y, w, h, label='', fill='#FFFFFF', edge=INK, size=SMALL, lw=0.6, r=0.7, ls='-', z=2, **kw):
    """Rounded box with its lower-left corner at (x, y)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fill, ec=edge, lw=lw,
                                ls=ls, zorder=z))
    if label:
        text(ax, x + w / 2, y + h / 2, label, size, zorder=z + 1, **kw)


def group(ax, x, y, w, h, fill='#F7F7F7', edge=RULE):
    box(ax, x, y, w, h, fill=fill, edge=edge, r=1.2, z=0)


def arrow(ax, *points, color=INK, lw=0.8, head=True):
    """Straight or right-angled arrow through the given points."""
    xs, ys = zip(*points)
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle='butt', solid_joinstyle='miter', zorder=1.5)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>,head_width=1.5,head_length=3' if head else '-',
                                 mutation_scale=1, color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=1.5))


def zoom(ax, a, b, c, d):
    """Dashed guides from the edge a-b of a block to the edge c-d of its enlarged view."""
    for p, q in ((a, c), (b, d)):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=0.5)


def plus(ax, x, y, r=1.7):
    ax.add_patch(plt.Circle((x, y), r, fc='white', ec=INK, lw=0.6, zorder=3))
    ax.plot([x - r * .55, x + r * .55], [y, y], color=INK, lw=0.7, zorder=4)
    ax.plot([x, x], [y - r * .55, y + r * .55], color=INK, lw=0.7, zorder=4)


def trace(ax, x, y, w, h, signal, color=INK, lw=0.35, limit=None):
    """Draw a recorded signal inside the rectangle (x, y, w, h)."""
    import numpy as np
    s = np.asarray(signal, float)
    limit = limit or abs(s).max()
    ax.plot(np.linspace(x, x + w, s.size), y + h / 2 + s / limit * h / 2, color=color, lw=lw, zorder=3)


def hypnogram(ax, x, y, w, h, labels, lw=0.6, color=INK):
    import numpy as np
    level = np.array([4, 2, 1, 0, 3])[np.asarray(labels)] / 4  # W, REM, N1, N2, N3 from top to bottom
    ax.step(np.linspace(x, x + w, len(level)), y + level * h, where='mid', color=color, lw=lw, zorder=3)


def cells(ax, x, y, n, w, h, fill, vertical=False, gap=0.0, edge=INK, lw=0.4):
    for i in range(n):
        dx, dy = (0, i * (h + gap)) if vertical else (i * (w + gap), 0)
        ax.add_patch(Rectangle((x + dx, y + dy), w, h, fc=fill[i] if isinstance(fill, (list, tuple)) else fill,
                               ec=edge, lw=lw, zorder=3))


# ---------------------------------------------------------------- nested architecture drawings
def container(ax, x, y, w, h, title='', fill=INNER, size=BASE, z=0.8, lw=0.6, weight='normal'):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=INK, lw=lw, zorder=z))
    if title:
        text(ax, x + 1.6, y + h - 3, title, size, ha='left', zorder=z + 0.1, weight=weight)


def layers(ax, x, y, w, items, h=4.6, size=SMALL):
    """Contiguous stack of layers from the top edge y; returns the vertical centre of each and the bottom edge."""
    centres = []
    for kind, label in items:
        ax.add_patch(Rectangle((x, y - h + 0.15), w, h - 0.3, fc=LAYER[kind], ec=INK, lw=0.6, zorder=3))
        text(ax, x + w / 2, y - h / 2, label, size, zorder=4)
        centres.append(y - h / 2)
        y -= h
    return centres, y


def feature_map(ax, cx, top, channels, length, n=7, w=17, h=4.2, step=0.75):
    """Stack of n sheets for a channels x length feature map; returns the bottom edge."""
    x0, y0 = cx - (w + (n - 1) * step) / 2, top - h - (n - 1) * step
    for i in range(n - 1, -1, -1):
        ax.add_patch(Rectangle((x0 + i * step, y0 + i * step), w, h, fc='white', ec=INK, lw=0.5, zorder=3 + (n - i) * 0.01))
    dots(ax, x0, y0, w, h, None, frame=False, z=3.5)
    text(ax, x0 - 1.0, y0 + h + (n - 1) * step / 2 + 0.4, str(channels), 6, ha='right', zorder=4)
    text(ax, x0 + w / 2, y0 - 1.5, str(length), 6, zorder=4)
    return y0 - 3


def dots(ax, x, y, w, h, colors=None, frame=True, edge=INK, z=3, n=5, lw=0.7):
    """Feature vector: n dots, an ellipsis, n dots (or exactly the given colours when frame='all')."""
    if frame:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.9', fc='white', ec=edge, lw=lw, zorder=z))
    colors = colors or [INK] * n
    n = len(colors)
    if frame == 'all':
        xs, cs = [x + w * (i + 1) / (n + 1) for i in range(n)], colors
    else:
        slots = 2 * n + 3
        at = [i for i in range(slots) if i < n or i >= n + 3]
        xs, cs = [x + w * (i + 1) / (slots + 1) for i in at], colors * 2
        ax.plot([x + w * (n + 1 + i) / (slots + 1) for i in range(3)], [y + h / 2] * 3, 'o', ms=0.7, color=INK, zorder=z + 0.2, mew=0)
    r = 2.6 if colors[0] != INK else 1.4
    for px, c in zip(xs, cs):
        ax.plot(px, y + h / 2, 'o', ms=r, color=c, mew=0, zorder=z + 0.2)


def frame(ax, x, y, w, h, color, lw=1.3, z=5, fill='none'):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=color, lw=lw, zorder=z))


def dashed(ax, *pairs, color=INK, z=0.5):
    for p, q in pairs:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=0.7, ls=(0, (2.2, 1.6)), zorder=z)
