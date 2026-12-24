"""Method figures: study overview, evaluation protocol, architectures, preprocessing, dilated convolutions.

Layer sizes follow src/sleeptcn/models.py; tests at the bottom recompute the printed output lengths.
"""
import math

import numpy as np
from scipy.signal import butter, sosfreqz

import style as S
from style import BASE, BLUE, GREY, INK, MUTED, ORANGE, SMALL, STAGE_COLOR, STAGES

ROWS_MUTED = '#F2F5F8'


def conv_len(n, k, s=1, p=0, ceil=False):
    q = (n + 2 * p - k) / s
    return (math.ceil(q) if ceil else math.floor(q)) + 1


def shapes():
    """Output lengths of both encoders for a 3000-sample epoch."""
    stem = conv_len(3000, 50, 5, 25)
    pooled = conv_len(stem, 3, 2, 1)
    r2 = conv_len(pooled, 7, 2, 3)
    r3 = conv_len(r2, 7, 2, 3)
    c1 = conv_len(3000, 16, 16, 0, ceil=True)
    c2 = conv_len(c1, 16, 16, 0, ceil=True)
    return dict(stem=stem, pooled=pooled, r1=pooled, r2=r2, r3=r3, c1=c1, c2=c2)


def night_strip(ax, data, x, y, w, h):
    env = np.array(data['night_envelope'])
    S.trace(ax, x, y, w, h, env, '#27408B', 0.3, abs(env).max())


# --------------------------------------------------------------------------- architecture drawings
CURRENT = '#1E9E5A'  # the epoch being scored, in every architecture drawing
SIGNAL = '#27408B'


def row(ax, x, y, items, w, h=8, size=SMALL):
    """Layers applied left to right, drawn as adjoining cells centred on y; returns the right edge."""
    for kind, label in items:
        ax.add_patch(S.Rectangle((x, y - h / 2), w, h, fc=S.LAYER[kind], ec=INK, lw=0.6, zorder=3))
        S.text(ax, x + w / 2, y, label, size, zorder=4)
        x += w
    return x


def chain(ax, y, items, gap, shape_y, x=1.0):
    """Blocks joined by arrows. Each item: (width, draw(x), output shape). Returns the x range of every block."""
    spans = []
    for i, (w, draw, shape) in enumerate(items):
        if i:
            S.arrow(ax, (x - gap + 0.4, y), (x - 0.4, y))
        draw(x)
        if shape:
            S.text(ax, x + w / 2, shape_y, shape, SMALL, color=MUTED)
        spans.append((x, x + w))
        x += w + gap
    return spans


def simple(ax, y, w, h, label, fill, edge=INK, size=SMALL):
    return w, lambda x: S.box(ax, x, y - h / 2, w, h, label, fill, edge, size, r=0.5, z=3)


def stack(ax, y, w, h, *items):
    """Layers applied from top to bottom inside one block of the chain."""
    return w, lambda x: S.layers(ax, x, y + h / 2, w, items, h=h / len(items))


def simple_lines(ax, y, w, h, lines, fill, edge=INK):
    def draw(x):
        S.box(ax, x, y - h / 2, w, h, '', fill, edge, r=0.5, z=3)
        for i, s in enumerate(lines):
            S.text(ax, x + w / 2, y + (len(lines) / 2 - 0.5 - i) * 3.6, s, SMALL, zorder=4)
    return w, draw


def vector(ax, y, w, h, color=INK, n=7):
    """One feature vector standing upright."""
    def draw(x):
        S.frame(ax, x, y - h / 2, w, h, color, lw=1.1 if color != INK else 0.6, z=4, fill='white')
        for k in range(n):
            ax.plot(x + w / 2, y - h / 2 + h * (k + 1) / (n + 1), 'o', ms=1.6, color=INK, mew=0, zorder=5)
    return draw


def resnet_tcn(L, data):
    """Overview: one recording from signal to stages."""
    fig, ax = S.canvas(47)
    y, h, at = 25, 20, data['n2_position']

    def eeg(x):
        night_strip(ax, data, x, y - 8, 29, 16)
        S.frame(ax, x + 29 * at - 0.9, y - h / 2, 1.8, h, CURRENT)

    def features(x):
        for i in range(5):
            vector(ax, y, 2.6, h, CURRENT if i == 2 else INK)(x + i * 3.6)

    def stages(x):
        S.hypnogram(ax, x, y - 6.5, 29, 13, data['night_labels'], 0.6, SIGNAL)
        S.frame(ax, x + 29 * at - 0.9, y - h / 2, 1.8, h, CURRENT)
    items = [(29, eeg, '$T$ × 3000'),
             (*simple(ax, y, 23, h, L('ResNet-1D\nencoder', 'Bộ mã hóa\nResNet-1D'), S.ENCODER, size=BASE), None),
             (17, features, '$T$ × 128'), (*simple(ax, y, 15, h, 'TCN', S.SEQUENCE, size=BASE), None),
             (*stack(ax, y, 15, h, ('dense', 'Linear 5'), ('soft', 'Softmax')), None), (29, stages, '$T$ × 5')]
    spans = chain(ax, y, items, 5, 10.5)
    heads = [L('EEG recording,\n$T$ epochs of 30 s', 'Bản ghi EEG,\n$T$ epoch 30 s'), L('each epoch\nseparately', 'từng epoch\nriêng rẽ'),
             L('one vector\nper epoch', 'mỗi epoch\nmột vectơ'), L('whole\nsequence', 'cả chuỗi\nepoch'), L('each\nepoch', 'từng\nepoch'),
             L('sleep stages', 'giai đoạn ngủ')]
    for (a, b), s in zip(spans, heads):
        S.text(ax, (a + b) / 2, 40.5, s, SMALL)
    ax.plot([1, 4], [4, 4], color=CURRENT, lw=1.6)
    S.text(ax, 5.5, 4, L('the same epoch at each step', 'cùng một epoch qua các bước'), SMALL, ha='left')
    return fig


def bracket(ax, a, b, top, box):
    """Shade between the repeated blocks a-b and the panel that shows one of them."""
    x0, x1, y = box
    ax.add_patch(S.plt.Polygon([(a, top), (b, top), (x1, y), (x0, y)], closed=True, fc='#EDF1F5', ec='none', zorder=0.3))


def draw_encoder(ax, L, data, y0, letters='ab'):
    n, y, h = shapes(), y0 + 56, 19
    S.panel(ax, 1, y0 + 76, letters[0], L('Epoch encoder', 'Bộ mã hóa epoch'))

    def epoch(x):
        S.frame(ax, x, y - 5.5, 19, 11, CURRENT, fill='white', z=2)
        S.trace(ax, x + 0.8, y - 4.7, 17.4, 9.4, data['epochs']['N2']['raw'], SIGNAL, 0.35)
    block = lambda i, c, s: simple_lines(ax, y, 17.5, h, (L(f'Block {i}', f'Khối {i}'), L(f'{c} channels', f'{c} kênh'), f'$s$ = {s}'), S.ENCODER, BLUE)
    items = [(19, epoch, '1 × 3000'),
             (*stack(ax, y, 22, h, ('conv', 'Conv 50, /5'), ('norm', 'BatchNorm'), ('act', 'ReLU'), ('pool', 'Max-pool 3, /2')), f'32 × {n["pooled"]}'),
             (*block(1, 64, 1), f'64 × {n["r1"]}'), (*block(2, 128, 2), f'128 × {n["r2"]}'), (*block(3, 128, 2), f'128 × {n["r3"]}'),
             (*simple_lines(ax, y, 18, h, L(('Global', 'average', 'pool'), ('Gộp', 'trung bình', 'toàn cục')), S.LAYER['pool']), None),
             (3, vector(ax, y, 3, h, CURRENT), '128')]
    spans = chain(ax, y, items, 6, y + 13)
    a, b = spans[2][0], spans[4][1]
    bracket(ax, a, b, y - h / 2 - 0.8, (1, 154, y0 + 37))
    # one residual block
    ax.add_patch(S.Rectangle((1, y0 + 1), 153, 36, fc='#EDF1F5', ec='none', zorder=0.3))
    S.panel(ax, 4, y0 + 32.5, letters[1], L('Residual block (blocks 1 to 3)', 'Khối phần dư (khối 1 đến 3)'))
    y = y0 + 20.5
    S.arrow(ax, (6, y), (18, y))
    x = row(ax, 18, y, [('conv', 'Conv 7, /$s$'), ('norm', 'BatchNorm'), ('act', 'ReLU')], 17)
    S.arrow(ax, (x, y), (x + 7, y))
    x = row(ax, x + 7, y, [('conv', 'Conv 7'), ('norm', 'BatchNorm')], 17)
    S.arrow(ax, (x, y), (x + 8, y))
    c = x + 9.7
    S.plus(ax, c, y)
    low = y - 13
    S.arrow(ax, (11, y), (11, low), (51, low))
    r = row(ax, 51, low, [('conv', 'Conv 1, /$s$'), ('norm', 'BatchNorm')], 17)
    S.arrow(ax, (r, low), (c, low), (c, y - 1.7))
    S.arrow(ax, (c + 1.7, y), (c + 9, y))
    x = row(ax, c + 9, y, [('act', 'ReLU')], 14)
    S.arrow(ax, (x, y), (x + 9, y))


def draw_tcn(ax, L, y0, letters='ab'):
    y, h = y0 + 56, 19
    S.panel(ax, 1, y0 + 76, letters[0], L('TCN and classifier', 'TCN và lớp phân loại'))

    def features(x):
        for i in range(3):
            vector(ax, y, 2.4, h, CURRENT if i == 1 else INK)(x + i * 3.3)
    items = [(9, features, '$T$ × 128'), (*stack(ax, y, 17, h, ('dense', 'Linear 128'), ('norm', 'LayerNorm'), ('act', 'GELU')), '$T$ × 128')]
    items += [(*simple(ax, y, 10.5, h, f'$d$ = {d}', S.SEQUENCE, ORANGE), None) for d in (1, 2, 4, 8, 16, 32)]
    items += [(*stack(ax, y, 19, h, ('drop', 'Dropout 0.2'), ('dense', 'Linear 5'), ('soft', 'Softmax')), '$T$ × 5')]
    spans = chain(ax, y, items, 5.6, y + 13)
    a, b = spans[2][0], spans[7][1]
    S.text(ax, (a + b) / 2, y + 13, L('six blocks, each $T$ × 128', 'sáu khối, mỗi khối ra $T$ × 128'), SMALL, color=MUTED)
    bracket(ax, a, b, y - h / 2 - 0.8, (1, 154, y0 + 37))
    ax.add_patch(S.Rectangle((1, y0 + 1), 153, 36, fc='#EDF1F5', ec='none', zorder=0.3))
    S.panel(ax, 4, y0 + 32.5, letters[1], L('TCN block with dilation $d$', 'Khối TCN với độ giãn $d$'))
    y = y0 + 20.5
    unit = [('conv', 'Conv 3, $d$'), ('norm', 'LayerNorm'), ('act', 'GELU'), ('drop', 'Dropout 0.2')]
    S.arrow(ax, (4, y), (12, y))
    x = row(ax, 12, y, unit, 14.6)
    S.arrow(ax, (x, y), (x + 5, y))
    x = row(ax, x + 5, y, unit, 14.6)
    S.arrow(ax, (x, y), (x + 4.8, y))
    c, low = x + 6.5, y - 12
    S.plus(ax, c, y)
    S.arrow(ax, (8, y), (8, low), (c, low), (c, y - 1.7))
    S.text(ax, (8 + c) / 2, low + 2.2, L('identity', 'giữ nguyên'), SMALL, color=MUTED)
    S.arrow(ax, (c + 1.7, y), (152, y))


def encoder(L, data):
    fig, ax = S.canvas(80)
    draw_encoder(ax, L, data, 0)
    return fig


def tcn(L, data):
    fig, ax = S.canvas(80)
    draw_tcn(ax, L, 0)
    return fig


def layers_detail(L, data):
    """Encoder and TCN on one page-wide figure, for the paper."""
    fig, ax = S.canvas(166)
    draw_encoder(ax, L, data, 86)
    draw_tcn(ax, L, 0, 'cd')
    return fig


# --------------------------------------------------------------------------- 15-CNN-BiLSTM
CONTEXT = dict(P='#D9762B', C=CURRENT, N='#B5485D')


def baseline(L, data):
    n, H = shapes(), 145
    fig, ax = S.canvas(H)
    five = [STAGE_COLOR[s] for s in STAGES]
    S.panel(ax, 1, H - 3, 'a', L('Whole model', 'Toàn bộ mô hình'))
    groups = [('P', L('previous epoch', 'epoch trước'), 1, data['n2_previous']), ('C', L('current epoch', 'epoch hiện tại'), 53, data['epochs']['N2']['raw']),
              ('N', L('next epoch', 'epoch sau'), 105, data['n2_next'])]
    w, limit = 49, max(np.abs(sig).max() for _, _, _, sig in groups)
    for code, label, x, sig in groups:
        color, c = CONTEXT[code], x + w / 2
        S.text(ax, c, 133, f'{code}: {label}', SMALL)
        S.frame(ax, x, 116, w, 14, color, fill='white', z=2)
        S.trace(ax, x + 0.8, 116.8, w - 1.6, 12.4, sig, SIGNAL, 0.4, limit)
        S.arrow(ax, (c, 116), (c, 110))
        S.container(ax, x, 95, w, 15, fill=S.ENCODER)
        S.text(ax, c, 106.8, L('five CNNs', 'năm CNN'), SMALL)
        for j, stage in enumerate(STAGES):
            S.box(ax, x + 2 + j * 9.2, 97, 8.2, 6.5, stage, '#FFFFFF', BLUE, SMALL, r=0.3, z=3, lw=0.8)
        S.arrow(ax, (c, 95), (c, 87.5))
        S.text(ax, c + 1.5, 91.3, '25', SMALL, ha='left', color=MUTED)
        S.dots(ax, x + 4, 80.5, w - 8, 5, five, edge=color, lw=1.1)
    S.box(ax, 1, 78.5, 153, 9, fill='#FFFFFF', r=0.6, z=1.6)
    # sequence model, left to right
    y = 59.5
    S.arrow(ax, (25.5, 78.5), (25.5, y + 6))
    S.text(ax, 27, 72, L('75 features per epoch', '75 đặc trưng mỗi epoch'), SMALL, ha='left', color=MUTED)
    S.box(ax, 5, y - 6, 41, 12, L('BiLSTM 128 × 2\n(or the TCN)', 'BiLSTM 128 × 2\n(hoặc TCN)'), S.SEQUENCE, INK, BASE, r=0.5, z=3)
    S.arrow(ax, (46, y), (62, y))
    S.text(ax, 54, y + 2.6, '$T$ × 256', SMALL, color=MUTED)
    stack(ax, y, 26, 12, ('dense', 'Linear 5'), ('soft', 'Softmax'))[1](62)
    S.arrow(ax, (88, y), (102, y))
    S.text(ax, 95, y + 2.6, '$T$ × 5', SMALL, color=MUTED)
    S.hypnogram(ax, 105, y - 6, 49, 12, data['night_labels'], 0.6, SIGNAL)
    S.frame(ax, 105 + 49 * data['n2_position'] - 0.9, y - 7.5, 1.8, 15, CURRENT)

    # (b) one CNN
    ax.add_patch(S.Rectangle((1, 1), 153, 42, fc='#EDF1F5', ec='none', zorder=0.3))
    S.panel(ax, 4, 38.5, 'b', L('One of the 15 CNNs', 'Một trong 15 CNN'))
    y, h = 14, 19

    def epoch(x):
        S.frame(ax, x, y - 5.5, 19, 11, CURRENT, fill='white', z=2)
        S.trace(ax, x + 0.8, y - 4.7, 17.4, 9.4, data['epochs']['N2']['raw'], SIGNAL, 0.35)
    conv = lambda k, c: stack(ax, y, 24, h, ('conv', f'Conv {k}, {c}'), ('act', 'ReLU'), ('norm', 'BatchNorm'), ('pool', 'Max-pool 16, /16'))
    items = [(19, epoch, '1 × 3000'), (*conv(55, 10), f'10 × {n["c1"]}'), (*conv(25, 5), f'5 × {n["c2"]}'),
             (*simple(ax, y, 17, h, L('Flatten', 'Làm phẳng'), S.LAYER['flat']), str(5 * n['c2'])),
             (*stack(ax, y, 15, h, ('dense', 'Linear 10'), ('act', 'ReLU')), '10'), (*stack(ax, y, 15, h, ('dense', 'Linear 5'), ('soft', 'Softmax')), '5')]
    chain(ax, y, items, 6, y + 13, x=5)
    return fig


# --------------------------------------------------------------------------- preprocessing
def preprocessing(L, data, names):
    fig, ax = S.canvas(136)
    S.panel(ax, 1, 133, 'a', L('Signal conditions', 'Các điều kiện tín hiệu'))
    steps = [L('Read,\n100 Hz', 'Đọc,\n100 Hz'), L('High-pass\n0.5 Hz', 'Thông cao\n0.5 Hz'), L('Low-pass\n30 Hz', 'Thông thấp\n30 Hz'),
             L('Clip\n±800 µV', 'Cắt\n±800 µV'), L('Rescale', 'Đổi thang'), L('Split into\n30 s epochs', 'Chia epoch\n30 s')]
    xs = [47, 65, 83, 101, 121, 143]
    top = 121.5
    fills = ['#FFFFFF', S.ENCODER, S.ENCODER, S.LAYER['pool'], S.LAYER['norm'], '#FFFFFF']
    for x, s, f in zip(xs, steps, fills):
        S.box(ax, x - 8, top, 16, 7.6, s, f)
    for a, b in zip(xs, xs[1:]):
        S.arrow(ax, (a + 8, top + 3.8), (b - 8, top + 3.8))
    div, rec, win = '÷ 100', L('$z$, recording', '$z$ bản ghi'), L('$z$, 90 min', '$z$ 90 phút')
    rows = [(names['unfiltered'], 0, 0, 0, ''), (names['E2RS'], 'r', 0, 0, ''), (names['E4HP'], 1, 0, 0, ''), (names['E4LP'], 0, 1, 0, ''),
            (names['E4'], 1, 1, 0, ''), (names['E3'], 1, 1, 1, div), (names['E6'], 1, 1, 1, rec), (names['E6R'], 1, 1, 1, win)]
    y, pitch = 117, 5.3
    for i, (name, hp, lp, clip, scale) in enumerate(rows):
        if i % 2 == 0:
            ax.add_patch(S.Rectangle((1, y - pitch / 2), 153, pitch, fc=ROWS_MUTED, ec='none', zorder=0))
        S.text(ax, 3, y, name, SMALL, ha='left')
        resample = hp == 'r'
        hp = 0 if resample else hp
        ax.plot([xs[0], xs[-1]], [y, y], color='#B8B8B8', lw=0.7, zorder=1)
        marks = [1, hp, lp, clip, bool(scale), 1]
        for k, (x, on) in enumerate(zip(xs, marks)):
            if on and not (k == 4):
                ax.plot(x, y, 'o', ms=4.2, color=INK if k in (0, 5) else BLUE, zorder=3)
        if scale:
            S.text(ax, xs[4], y, scale, SMALL, zorder=4, bbox=dict(boxstyle='square,pad=0.15', fc=ROWS_MUTED if i % 2 == 0 else 'white', ec='none'))
        if hp and lp:  # one band-pass filter, not two in series
            ax.plot(xs[1:3], [y, y], color=BLUE, lw=2.2, zorder=2)
        if resample:
            ax.plot(xs[0], y, 'o', ms=4.2, color=INK, zorder=3)
            S.text(ax, 79, y, L('100 → 125 → 100 Hz, SHHS1 resampling filter', '100 → 125 → 100 Hz, bộ lọc lấy mẫu lại của SHHS1'), SMALL, zorder=4,
                   bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'))
        y -= pitch
    # (b) one real epoch through the steps
    e = data['epochs']['N2']
    raw, bp = np.array(e['raw']), np.array(e['bandpass'])
    t = np.arange(3000) / 100
    z = (bp - data['record_bandpass_mean']) / data['record_bandpass_std']
    S.panel(ax, 1, 71.5, 'b', L('One N2 epoch', 'Một epoch N2'))
    traces = [(raw, L('Raw', 'Thô'), 'µV', '#6B6B6B', (-100, 100)),
              (raw - bp, L('Removed by the filter', 'Phần bị lọc bỏ'), 'µV', ORANGE, (-100, 100)),
              (bp, L('Band-pass 0.5–30 Hz', 'Lọc thông dải 0.5-30 Hz'), 'µV', BLUE, (-100, 100)),
              (np.clip(bp, -800, 800) / 100, L('Clip, ÷ 100', 'Cắt, ÷ 100'), '', BLUE, (-1, 1)),
              (z, L('$z$-score, recording', '$z$-score bản ghi'), '', BLUE, (-5, 5))]
    for i, (sig, label, unit, color, lim) in enumerate(traces):
        a = S.axes_mm(fig, 13, 58.5 - i * 11.7, 84, 7.6)
        a.plot(t, sig, color=color, lw=0.5)
        a.set(xlim=(0, 30), ylim=lim, yticks=[lim[0], 0, lim[1]], xticks=range(0, 31, 5))
        a.set_yticklabels([f'−{abs(lim[0])}', '0', str(lim[1])])
        a.tick_params(labelsize=6)
        if i < 4:
            a.set_xticklabels([])
            a.spines['bottom'].set_visible(False)
            a.tick_params(bottom=False)
        else:
            a.set_xlabel(L('Time (s)', 'Thời gian (s)'), fontsize=SMALL, labelpad=1)
            a.tick_params(axis='x', labelsize=SMALL)
        a.set_title(label + (f' ({unit})' if unit else ''), fontsize=SMALL, loc='left', pad=1.5)
    # (c) response of the filters, forward-backward
    S.panel(ax, 104, 71.5, 'c', L('Filter response', 'Đáp ứng bộ lọc'))
    a = S.axes_mm(fig, 116, 11.7, 37, 52)
    f = np.logspace(-1, np.log10(49.9), 800)

    def gain(kind, cut):
        _, r = sosfreqz(butter(4, cut, btype=kind, fs=100, output='sos'), worN=f, fs=100)
        return 40 * np.log10(np.maximum(abs(r), 1e-9))  # applied twice
    a.axvspan(0.5, 30, color='#EEF3F8', lw=0)
    a.plot(f, gain('highpass', 0.5), color=ORANGE, lw=1.1, ls=(0, (4, 2)), label=L('high-pass', 'thông cao'))
    a.plot(f, gain('lowpass', 30), color=S.GREEN, lw=1.1, ls=(0, (1, 1.2)), label=L('low-pass', 'thông thấp'))
    a.plot(f, gain('bandpass', [0.5, 30]), color=BLUE, lw=1.3, label=L('band-pass', 'thông dải'), zorder=1.9)
    a.set_xscale('log')
    a.set(xlim=(0.1, 50), ylim=(-60, 4), xticks=[0.1, 0.5, 2, 10, 30], xticklabels=['0.1', '0.5', '2', '10', '30'], yticks=[-60, -40, -20, 0])
    a.minorticks_off()
    a.set_xlabel(L('Frequency (Hz)', 'Tần số (Hz)'), labelpad=1, fontsize=SMALL)
    a.set_ylabel(L('Gain (dB)', 'Độ lợi (dB)'), labelpad=1, fontsize=SMALL)
    a.legend(loc='lower center', bbox_to_anchor=(0.55, 0.02), handlelength=2, borderpad=0.2, labelspacing=0.3)
    return fig


# --------------------------------------------------------------------------- overview and protocol
def _overview(ax, L, data, names, y0):
    S.text(ax, 20, y0 + 57, L('Input signal', 'Tín hiệu vào'), BASE, weight='bold')
    S.text(ax, 71, y0 + 57, L('Epoch encoder', 'Bộ mã hóa epoch'), BASE, weight='bold')
    S.text(ax, 113, y0 + 57, L('Sequence model', 'Mô hình chuỗi'), BASE, weight='bold')
    S.text(ax, 143, y0 + 57, L('Configuration', 'Cấu hình'), BASE, weight='bold')
    e = data['epochs']['N2']
    # rows: baseline family
    y = y0 + 42
    S.box(ax, 1.5, y - 8, 37, 16, fill='#FFFFFF')
    S.trace(ax, 3, y - 2, 34, 8.5, e['raw'], GREY, 0.35)
    S.text(ax, 20, y - 5.2, L('unfiltered', 'không lọc'), SMALL)
    S.arrow(ax, (38.5, y), (49, y))
    S.box(ax, 49, y - 9, 44, 18, fill=S.ENCODER, edge=BLUE)
    S.text(ax, 71, y + 6, L('15 CNNs', '15 CNN'), BASE, weight='bold', zorder=4)
    for i in range(3):
        for j in range(5):
            S.box(ax, 53 + i * 13, y + 2.2 - j * 1.5, 10, 1.1, fill='#FFFFFF', edge=BLUE, r=0.2, lw=0.4)
        S.text(ax, 58 + i * 13, y - 6.4, [L('previous', 'trước'), L('current', 'hiện tại'), L('next', 'sau')][i], SMALL, zorder=4)
    ax.plot([93, 98.5], [y, y], color=INK, lw=0.8)
    S.text(ax, 96.2, y + 1.8, '75', SMALL)
    for dy, model, name in ((5, 'BiLSTM', names['E0']), (-5, 'TCN', names['E1'])):
        S.arrow(ax, (98.5, y), (98.5, y + dy), (103, y + dy))
        S.box(ax, 103, y + dy - 3.8, 20, 7.6, model, S.SEQUENCE if model == 'TCN' else '#F3F3F3', ORANGE if model == 'TCN' else INK, BASE)
        S.arrow(ax, (123, y + dy), (128.5, y + dy))
        S.text(ax, 130, y + dy, name, SMALL, ha='left')
    # rows: ResNet family
    y = y0 + 13
    S.box(ax, 1.5, y - 13, 37, 26, fill='#FFFFFF')
    S.trace(ax, 3, y + 2.5, 34, 9, e['bandpass'], BLUE, 0.35)
    S.text(ax, 20, y - 5.3, L('unfiltered, one filter edge,\nband-pass, clip + scale,\nor $z$-score', 'không lọc, chỉ thông cao,\nchỉ thông thấp, thông dải,\ncắt + đổi thang, $z$-score'), SMALL)
    S.arrow(ax, (38.5, y), (49, y))
    S.box(ax, 49, y - 9, 44, 18, fill=S.ENCODER, edge=BLUE)
    S.text(ax, 71, y + 6, 'ResNet-1D', BASE, weight='bold', zorder=4)
    for i, c in enumerate(('32', '64', '128', '128')):
        S.box(ax, 52.5 + i * 10.2, y - 3, 6.4, 5.6, c, '#FFFFFF', BLUE, r=0.4)
        if i:
            S.arrow(ax, (48.7 + i * 10.2, y - 0.2), (52.5 + i * 10.2, y - 0.2), lw=0.6)
    S.text(ax, 71, y - 6.4, L('current epoch only', 'chỉ epoch hiện tại'), SMALL, zorder=4)
    S.arrow(ax, (93, y), (103, y))
    S.text(ax, 97.5, y + 1.8, '128', SMALL)
    S.box(ax, 103, y - 3.8, 20, 7.6, 'TCN', S.SEQUENCE, ORANGE, BASE)
    S.arrow(ax, (123, y), (128.5, y))
    S.text(ax, 130, y, names['resnet_list'], SMALL, ha='left')


def _protocol(ax, L, names, y0):
    S.text(ax, 3, y0 + 50, L('Sleep-EDF: 78 subjects, 153 recordings', 'Sleep-EDF: 78 người, 153 bản ghi'), BASE, ha='left', weight='bold')
    c = 3.6
    for r in range(10):
        for f in range(10):
            color = ORANGE if f == r else '#F0C9A0' if f == (r + 1) % 10 else '#DCE7F1'
            ax.add_patch(S.Rectangle((9 + f * c, y0 + 39.5 - r * c), c, c, fc=color, ec='white', lw=0.7))
        S.text(ax, 7.6, y0 + 39.5 - r * c + c / 2, str(r + 1), 6, ha='right', color=MUTED)
    S.text(ax, 27, y0 + 45.2, L('fold (whole subjects)', 'fold (theo người)'), SMALL)
    S.text(ax, 2.2, y0 + 25, L('rotation', 'vòng'), SMALL, rotation=90)
    for i, (color, label) in enumerate((('#DCE7F1', L('train', 'huấn luyện')), ('#F0C9A0', L('validation', 'kiểm định')), (ORANGE, L('test', 'kiểm thử')))):
        x = (3, 20.5, 37)[i]
        ax.add_patch(S.Rectangle((x, y0 + 2), 2.6, 2.6, fc=color, ec='none'))
        S.text(ax, x + 3.6, y0 + 3.2, label, SMALL, ha='left')
    S.arrow(ax, (47, y0 + 25), (55, y0 + 25))
    for i in range(3, -1, -1):
        S.box(ax, 55 + i * 1.3, y0 + 17.5 + i * 1.3, 21, 13, fill=S.ENCODER, edge=BLUE, z=2 + (3 - i) * 0.1)
    S.text(ax, 65.5, y0 + 24, L('10 models\nper training\nseed', '10 mô hình\nmỗi seed\nhuấn luyện'), SMALL, zorder=6)
    S.arrow(ax, (81, y0 + 25), (85, y0 + 25), (85, y0 + 39), (90, y0 + 39))
    S.arrow(ax, (81, y0 + 25), (85, y0 + 25), (85, y0 + 14), (90, y0 + 14))
    S.box(ax, 90, y0 + 32.5, 25, 13, L('Out-of-fold:\neach subject scored\nby one model', 'Ngoài fold: mỗi\nngười do một mô\nhình dự đoán'), '#FFFFFF')
    S.box(ax, 90, y0 + 7.5, 25, 13, L('Ensemble: mean\nprobability of the\n10 models', 'Tổ hợp: trung bình\nxác suất của\n10 mô hình'), '#FFFFFF')
    S.arrow(ax, (115, y0 + 39), (121, y0 + 39))
    S.box(ax, 121, y0 + 34, 33, 10, L('Sleep-EDF\n78 subjects', 'Sleep-EDF\n78 người'), '#F3F3F3')
    targets = [(L('SHHS1, first sample', 'SHHS1, mẫu thứ nhất'), L('180 participants', '180 người')),
               (L('SHHS1, holdout', 'SHHS1, mẫu xác nhận'), L('500 participants', '500 người')),
               (L('Sleep-EDF telemetry', 'Sleep-EDF telemetry'), L('22 subjects, 44 nights', '22 người, 44 đêm'))]
    ax.plot([115, 118, 118], [y0 + 14, y0 + 14, y0 + 14], color=INK, lw=0.8)
    ax.plot([118, 118], [y0 + 4.5, y0 + 23.5], color=INK, lw=0.8)
    for i, (a, b) in enumerate(targets):
        yy = y0 + 23.5 - i * 9.5
        S.arrow(ax, (118, yy), (121, yy))
        S.box(ax, 121, yy - 4.1, 33, 8.2, a + '\n' + b, S.SEQUENCE if i == 1 else '#F3F3F3', ORANGE if i == 1 else INK)


def overview(L, data, names):
    fig, ax = S.canvas(61)
    _overview(ax, L, data, names, 0.5)
    return fig


def protocol(L, data, names):
    fig, ax = S.canvas(54)
    _protocol(ax, L, names, 0.5)
    return fig


def study_design(L, data, names):
    fig, ax = S.canvas(127)
    S.panel(ax, 1, 124, 'a', L('Model configurations', 'Cấu hình mô hình'))
    _overview(ax, L, data, names, 60)
    S.panel(ax, 1, 56, 'b', L('Evaluation protocol', 'Giao thức đánh giá'))
    _protocol(ax, L, names, 0)
    return fig


# --------------------------------------------------------------------------- dilated convolutions
def dilation(L):
    fig, ax = S.canvas(50)
    x0, dx, n = 27, 5.05, 25
    levels = [(8, L('input', 'đầu vào'), 0), (20, '$d$ = 1', 1), (32, '$d$ = 2', 2), (44, '$d$ = 4', 4)]
    active = {3: {12}}
    for k in (3, 2, 1):
        d = levels[k][2]
        active[k - 1] = {i + o for i in active[k] for o in (-d, 0, d)}
        for i in range(n):
            for o in (-d, 0, d):
                if 0 <= i + o < n:
                    on = i in active[k]
                    ax.plot([x0 + (i + o) * dx, x0 + i * dx], [levels[k - 1][0], levels[k][0]], color=BLUE if on else '#E9E9E9',
                            lw=0.8 if on else 0.35, zorder=2 if on else 1)
    for k, (y, label, _) in enumerate(levels):
        S.text(ax, 21, y, label, BASE, ha='right')
        for i in range(n):
            ax.add_patch(S.plt.Circle((x0 + i * dx, y), 1.35, fc=(ORANGE if k == 3 else BLUE) if i in active[k] else 'white',
                                      ec=INK if i in active[k] else '#B5B5B5', lw=0.5, zorder=3))
    a, b = x0 + min(active[0]) * dx, x0 + max(active[0]) * dx
    ax.annotate('', (a - 1.5, 4.3), (b + 1.5, 4.3), arrowprops=dict(arrowstyle='<->', lw=0.7, color=INK, shrinkA=0, shrinkB=0))
    S.text(ax, (a + b) / 2, 1.8, L(f'receptive field: {len(active[0])} positions', f'trường tiếp nhận: {len(active[0])} vị trí'), SMALL)
    return fig


if __name__ == '__main__':
    # receptive field and lengths quoted in the figures
    assert shapes() == dict(stem=601, pooled=301, r1=301, r2=151, r3=76, c1=188, c2=12), shapes()
    assert 1 + 2 * 2 * sum((1, 2, 4, 8, 16, 32)) == 253
