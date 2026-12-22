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


# --------------------------------------------------------------------------- ResNet-1D-TCN
CURRENT = '#1E9E5A'  # the epoch being scored, in every architecture drawing


def resnet_tcn(L, data):
    n, H = shapes(), 152
    fig, ax = S.canvas(H)
    epoch = data['epochs']['N2']['raw']
    # (a) one recording from signal to stages
    S.panel(ax, 1, H - 3, 'a', L('Whole model', 'Toàn bộ mô hình'))
    cx, at = 21, 1 + 40 * data['n2_position']
    S.text(ax, 1, 142.5, L('EEG, $T$ epochs of 30 s', 'EEG, $T$ epoch 30 s'), SMALL, ha='left')
    night_strip(ax, data, 1, 127, 40, 13)
    S.frame(ax, at - 1.1, 126, 2.2, 15, CURRENT)
    S.dashed(ax, ((at - 1.1, 126), (9, 121)), ((at + 1.1, 126), (33, 121)))
    S.frame(ax, 9, 110, 24, 11, CURRENT, fill='white', z=2)
    S.trace(ax, 9.8, 110.8, 22.4, 9.4, epoch, '#27408B', 0.35)
    S.text(ax, cx + 1.8, 107.7, '1 × 3000', SMALL, ha='left')
    S.arrow(ax, (cx, 110), (cx, 105))
    S.container(ax, 5, 94, 32, 11, fill=S.ENCODER)
    S.text(ax, cx, 99.5, L('ResNet-1D\nencoder', 'Bộ mã hóa\nResNet-1D'), BASE)
    S.arrow(ax, (cx, 94), (cx, 89.5))
    S.dots(ax, 6, 84.7, 30, 4.8, edge=CURRENT, lw=1.1)
    S.text(ax, cx + 1.8, 92, '1 × 128', SMALL, ha='left')
    S.dashed(ax, ((6, 84.7), (18.7, 81)), ((36, 84.7), (23.3, 81)))
    for i in range(-3, 4):
        x = cx + i * 5.0 - 1.9
        S.frame(ax, x, 68, 3.8, 13, CURRENT if i == 0 else INK, lw=1.3 if i == 0 else 0.6, z=3 if i else 4, fill='white')
        for k in range(6):
            if k != 3:
                ax.plot(x + 1.9, 69.6 + k * 1.95, 'o', ms=1.4, color=INK, mew=0, zorder=5)
            else:
                ax.plot([x + 1.9] * 3, [69 + k * 1.95, 69.6 + k * 1.95, 70.2 + k * 1.95], 'o', ms=0.7, color=INK, mew=0, zorder=5)
    S.text(ax, cx + 1.8, 66, '$T$ × 128', SMALL, ha='left')
    S.arrow(ax, (cx, 68), (cx, 63.5))
    S.container(ax, 5, 52.5, 32, 11, fill=S.SEQUENCE)
    S.text(ax, cx, 58, L('TCN, 6 blocks\n253-epoch view', 'TCN, 6 khối,\nnhìn 253 epoch'), BASE)
    S.arrow(ax, (cx, 52.5), (cx, 48.2))
    mid, low = S.layers(ax, 9, 48.2, 24, [('dense', 'Linear 5'), ('soft', 'Softmax')])
    S.text(ax, 35, mid[1], '$T$ × 5', SMALL, ha='left')
    S.arrow(ax, (cx, low), (cx, low - 4.4))
    S.hypnogram(ax, 1, 21.5, 40, 11, data['night_labels'], 0.6, '#27408B')
    S.frame(ax, at - 1.1, 20.3, 2.2, 13.4, CURRENT)
    S.dashed(ax, ((at - 1.1, 20.3), (9, 14.5)), ((at + 1.1, 20.3), (33, 14.5)))
    S.box(ax, 7, 5, 28, 9.5, L('stage of the\nepoch: N2', 'giai đoạn của\nepoch: N2'), '#FFFFFF', CURRENT, SMALL, lw=1.1)

    # (b) encoder
    x, w, top = 54, 37, H - 1
    S.container(ax, x, 2, w, top - 2, fill=S.ENCODER)
    S.container(ax, x + w + 1, 2, 15.5, top - 2, fill=S.SHAPES)
    S.panel(ax, x + 1.5, top - 4, 'b', L('Epoch encoder', 'Bộ mã hóa epoch'))
    S.text(ax, x + w + 8.7, top - 4, L('Output', 'Đầu ra'), SMALL)
    S.dashed(ax, ((37, 105), (x, top)), ((37, 94), (x, 2)))
    bx, out = x + w / 2, x + w + 8.7
    S.frame(ax, x + 7, 135.5, 23, 8, CURRENT, fill='white', z=2)
    S.trace(ax, x + 7.6, 136, 21.8, 7, epoch, '#27408B', 0.35)
    S.text(ax, out, 139.5, '1 × 3000', SMALL)
    S.arrow(ax, (bx, 135.5), (bx, 132))
    S.container(ax, x + 3, 105.5, w - 6, 26.5, L('Stem', 'Khối đầu vào'))
    mid, low = S.layers(ax, x + 5, 126, w - 10, [('conv', 'Conv 50, /5, 32'), ('norm', 'BatchNorm'), ('act', 'ReLU'), ('pool', 'Max-pool 3, /2')])
    for y, t in zip(mid, [n['stem']] * 3 + [n['pooled']]):
        S.text(ax, out, y, f'32 × {t}', SMALL)
    S.arrow(ax, (bx, 105.5), (bx, 101))
    low = S.feature_map(ax, bx, 101, 32, n['pooled'])
    S.arrow(ax, (bx, low), (bx, low - 4.6))
    y = low - 4.6
    S.container(ax, x + 3, y - 31, w - 6, 31, L('Residual blocks', 'Các khối dư'))
    b = y - 6
    for i, (label, size) in enumerate((('64', f'64 × {n["r1"]}'), ('128, /2', f'128 × {n["r2"]}'), ('128, /2', f'128 × {n["r3"]}'))):
        S.box(ax, x + 5, b - 6, w - 10, 6, L(f'Block {i + 1}: ', f'Khối {i + 1}: ') + label, '#FFFFFF', '#2F6DA8', SMALL, lw=1.1, r=0.3, z=3)
        S.text(ax, out, b - 3, size, SMALL)
        if i == 1:
            second = b
        if i < 2:
            S.arrow(ax, (bx, b - 6), (bx, b - 8.6))
        b -= 8.6
    y -= 31
    S.arrow(ax, (bx, y), (bx, y - 4.4))
    low = S.feature_map(ax, bx, y - 4.4, 128, n['r3'], w=11, n=9)
    S.arrow(ax, (bx, low), (bx, low - 4))
    mid, low = S.layers(ax, x + 5, low - 4, w - 10, [('pool', L('Global average pool', 'Gộp trung bình'))])
    S.arrow(ax, (bx, low), (bx, low - 3))
    S.dots(ax, x + 5, low - 7.4, w - 10, 4.4, edge=CURRENT, lw=1.1)
    S.text(ax, out, low - 5.2, '128', SMALL)
    low -= 7.4
    S.arrow(ax, (bx, low), (bx, low - 2.8), color=GREY)
    S.box(ax, x + 3, low - 12.4, w - 6, 9.6, fill=S.INNER, edge=GREY, ls=(0, (3, 2)), r=0.3, z=0.9)
    S.text(ax, bx, low - 4.8, L('training only', 'chỉ khi huấn luyện'), 6.5, color=MUTED)
    mid, _ = S.layers(ax, x + 5, low - 6.5, w - 10, [('dense', 'Dropout 0.5, Linear 5')], h=4.4)
    S.text(ax, out, mid[0], '5', SMALL)

    ax.add_patch(S.Rectangle((x + 3.2, second - 7), w + 13.3, 8, fc='#B4D0EA', ec='none', zorder=0.9))
    # (c) residual block of the encoder
    x, w, y0 = 113, 41, 81
    S.container(ax, x, y0, w, top - y0, fill=S.INNER)
    S.panel(ax, x + 1.5, top - 4, 'c', L('Residual block', 'Khối dư'))
    S.dashed(ax, ((107.5, second + 1), (x, top)), ((107.5, second - 7), (x, y0)))
    lx, lw, c = x + 3, 20, x + 13
    S.arrow(ax, (c, top - 7), (c, top - 14))
    mid, low = S.layers(ax, lx, top - 14, lw, [('conv', 'Conv 7, /$s$'), ('norm', 'BatchNorm'), ('act', 'ReLU')], h=5.2)
    S.arrow(ax, (c, low), (c, low - 4.4))
    mid2, low = S.layers(ax, lx, low - 4.4, lw, [('conv', 'Conv 7'), ('norm', 'BatchNorm')], h=5.2)
    S.arrow(ax, (c, low), (c, low - 4))
    S.plus(ax, c, low - 5.7)
    sx = x + 32.5
    S.arrow(ax, (c, top - 10), (sx, top - 10), (sx, mid[2]))
    _, sb = S.layers(ax, sx - 7, mid[2], 14, [('conv', 'Conv 1, /$s$'), ('norm', 'BN')], h=5.2)
    S.arrow(ax, (sx, sb), (sx, low - 5.7), (c + 1.7, low - 5.7))
    S.arrow(ax, (c, low - 7.4), (c, low - 11.4))
    _, low = S.layers(ax, lx, low - 11.4, lw, [('act', 'ReLU')], h=5.2)
    S.arrow(ax, (c, low), (c, low - 5))

    # (d) TCN
    top = 78
    S.container(ax, x, 2, w, top - 2, fill=S.SEQUENCE)
    S.panel(ax, x + 1.5, top - 4, 'd', L('TCN', 'TCN'))
    lx, lw, c = x + 1.6, 13.5, x + 8.35
    _, low = S.layers(ax, lx, top - 8, lw, [('dense', 'Linear 128'), ('norm', 'LayerNorm'), ('act', 'GELU')], h=4.4, size=6.5)
    edge = []
    for d in (1, 2, 4, 8, 16, 32):
        S.arrow(ax, (c, low), (c, low - 2.6))
        S.box(ax, lx, low - 7.6, lw, 5, f'$d$ = {d}', '#FFFFFF', ORANGE, SMALL, lw=1.1, r=0.3, z=3)
        edge.append(low - 2.6)
        low -= 7.6
    S.arrow(ax, (c, low), (c, low - 2.8))
    S.text(ax, c, low - 4.2, '$T$ × 128', 6.5)
    gx, gw, gt, gb = x + 18.5, 21, top - 13, 7.5
    S.container(ax, gx, gb, gw, gt - gb, fill=S.INNER)
    S.dashed(ax, ((lx + lw, edge[2]), (gx, gt)), ((lx + lw, edge[2] - 5), (gx, gb)), z=1.2)
    bx, bw = gx + 1.4, 15
    c = bx + bw / 2
    S.arrow(ax, (c, gt + 4.5), (c, gt - 5.6))
    unit = [('conv', 'Conv 3, $d$'), ('norm', 'LayerNorm'), ('act', 'GELU'), ('drop', 'Dropout 0.2')]
    _, low = S.layers(ax, bx, gt - 5.6, bw, unit, h=4.3, size=6.5)
    S.arrow(ax, (c, low), (c, low - 3))
    _, low = S.layers(ax, bx, low - 3, bw, unit, h=4.3, size=6.5)
    S.arrow(ax, (c, low), (c, low - 3))
    S.plus(ax, c, low - 4.7)
    sx = gx + gw - 1.8
    S.arrow(ax, (c, gt - 2.6), (sx, gt - 2.6), (sx, low - 4.7), (c + 1.7, low - 4.7))
    S.arrow(ax, (c, low - 6.4), (c, gb - 3.6))
    return fig


# --------------------------------------------------------------------------- 15-CNN-BiLSTM
CONTEXT = dict(P='#D9762B', C=CURRENT, N='#B5485D')


def baseline(L, data):
    n, H = shapes(), 142
    fig, ax = S.canvas(H)
    five = [STAGE_COLOR[s] for s in STAGES]
    S.panel(ax, 1, H - 3, 'a', L('Whole model', 'Toàn bộ mô hình'))
    night_strip(ax, data, 8, 119, 80, 13)
    S.text(ax, 48, 134.5, L('EEG, $T$ epochs of 30 s', 'EEG, $T$ epoch 30 s'), SMALL)
    at = 8 + 80 * data['n2_position']
    groups = [('P', L('previous epoch', 'epoch trước'), 16, data['n2_previous'], -1), ('C', L('current epoch', 'epoch hiện tại'), 48, data['epochs']['N2']['raw'], 0),
              ('N', L('next epoch', 'epoch sau'), 80, data['n2_next'], 1)]
    for code, label, c, sig, k in groups:
        color = CONTEXT[code]
        rx = at + k * 2.9
        S.frame(ax, rx - 1.2, 118, 2.4, 15, color)
        S.dashed(ax, ((rx - 1.2, 118), (c - 12, 112)), ((rx + 1.2, 118), (c + 12, 112)), color=color)
        S.frame(ax, c - 12, 101.5, 24, 10.5, color, fill='white', z=2)
        S.trace(ax, c - 11.2, 102.2, 22.4, 9, sig, '#27408B', 0.35)
        S.arrow(ax, (c, 101.5), (c, 97))
        S.container(ax, c - 14.5, 61.5, 29, 35.5, f'{code}: {label}', S.ENCODER, SMALL)
        for j, stage in enumerate(STAGES):
            y = 90.6 - j * 5.7
            S.box(ax, c - 12.8, y - 4.6, 13.6, 4.6, f'CNN {stage}', '#FFFFFF', '#2F6DA8', SMALL, r=0.3, z=3, lw=0.8)
            S.arrow(ax, (c + 0.8, y - 2.3), (c + 3, y - 2.3), lw=0.6)
            S.dots(ax, c + 3, y - 3.9, 10.2, 3.2, five, frame='all', lw=0.5)
        S.arrow(ax, (c, 61.5), (c, 57.5))
        S.dots(ax, c - 13, 53, 26, 4.5, five, edge=color, lw=1.1)
        S.text(ax, c + 1.2, 59.6, '25', SMALL, ha='left')
        ax.plot([c, c], [53, 50], color=INK, lw=0.8)
        S.dots(ax, c - 13, 40, 26, 3.9, five, edge=color, lw=0.8)
    ax.plot([16, 80], [50, 50], color=INK, lw=0.8)
    S.arrow(ax, (48, 50), (48, 45.5))
    S.box(ax, 1.5, 38.4, 93, 7.1, fill='#FFFFFF', r=0.9, z=2, lw=0.9)
    S.text(ax, 50, 48, L('75 features per epoch', '75 đặc trưng mỗi epoch'), SMALL, ha='left')
    S.arrow(ax, (48, 38.4), (48, 34.6))
    ax.add_patch(S.Rectangle((34, 27.9), 28, 6.7, fc=S.SEQUENCE, ec=INK, lw=0.6, zorder=3))
    S.text(ax, 48, 31.2, 'BiLSTM 128 × 2', BASE, zorder=4)
    mid, low = S.layers(ax, 34, 27.8, 28, [('dense', 'Linear 5'), ('soft', 'Softmax')], h=4.4)
    S.text(ax, 63.5, 31.2, '$T$ × 256', SMALL, ha='left')
    S.text(ax, 63.5, mid[1], '$T$ × 5', SMALL, ha='left')
    S.text(ax, 32.5, 31.2, L('or the TCN', 'hoặc TCN'), SMALL, ha='right', color=MUTED)
    S.arrow(ax, (48, low), (48, low - 3.8))
    S.hypnogram(ax, 8, 3.5, 80, 10, data['night_labels'], 0.6, '#27408B')
    S.frame(ax, at - 1.2, 2.3, 2.4, 12.4, CURRENT)

    # (b) one CNN
    x, w, top = 100, 37.5, H - 1
    S.container(ax, x, 1.5, w, top - 1.5, fill=S.ENCODER)
    S.container(ax, x + w + 1, 1.5, 16, top - 1.5, fill=S.SHAPES)
    S.dashed(ax, ((94.5, 97), (x, top)), ((94.5, 61.5), (x, 1.5)))
    S.panel(ax, x + 1.5, top - 4, 'b', L('One CNN', 'Một CNN'))
    out, bx = x + w + 9, x + w / 2
    S.text(ax, out, top - 4, L('Output', 'Đầu ra'), SMALL)
    S.frame(ax, x + 7, 125.5, 23.5, 8, CURRENT, fill='white', z=2)
    S.trace(ax, x + 7.6, 126, 22.3, 7, data['epochs']['N2']['raw'], '#27408B', 0.35)
    S.text(ax, out, 129.5, '1 × 3000', SMALL)
    y = 125.5
    for i, (k, c, before, after, last) in enumerate(((55, 10, 3000, n['c1'], n['c1']), (25, 5, n['c1'], n['c2'], n['c2']))):
        S.arrow(ax, (bx, y), (bx, y - 3.2))
        y -= 3.2
        S.container(ax, x + 3, y - 25.6, w - 6, 25.6, L(f'Convolution stage {i + 1}', f'Tầng tích chập {i + 1}'))
        mid, _ = S.layers(ax, x + 5, y - 5.6, w - 10, [('conv', f'Conv {k}, {c}'), ('act', 'ReLU'), ('norm', 'BatchNorm'), ('pool', 'Max-pool 16, /16')])
        for m, length in zip(mid, (before, before, before, after)):
            S.text(ax, out, m, f'{c} × {length}', SMALL)
        y -= 25.6
        S.arrow(ax, (bx, y), (bx, y - 3))
        y = S.feature_map(ax, bx, y - 3, c, after, n=10 if i == 0 else 5, w=17 if i == 0 else 10, step=0.6, h=3.8)
    S.arrow(ax, (bx, y), (bx, y - 3))
    mid, y = S.layers(ax, x + 5, y - 3, w - 10, [('flat', L('Flatten', 'Làm phẳng'))])
    S.text(ax, out, mid[0], str(5 * n['c2']), SMALL)
    S.arrow(ax, (bx, y), (bx, y - 3))
    mid, y = S.layers(ax, x + 5, y - 3, w - 10, [('dense', 'Linear 10'), ('act', 'ReLU'), ('dense', 'Linear 5'), ('soft', 'Softmax')])
    for m, t in zip(mid, ('10', '10', '5', '5')):
        S.text(ax, out, m, t, SMALL)
    S.arrow(ax, (bx, y), (bx, y - 3))
    S.dots(ax, bx - 8, y - 7.2, 16, 4.2, five, frame='all')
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
              (bp, L('Band-pass 0.5–30 Hz', 'Lọc thông dải 0.5–30 Hz'), 'µV', BLUE, (-100, 100)),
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
    S.text(ax, 20, y - 5.3, L('unfiltered, one filter edge,\nband-pass, clip + scale,\nor $z$-score', 'không lọc, một cạnh lọc,\nthông dải, cắt + đổi thang,\nhoặc $z$-score'), SMALL)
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
    S.box(ax, 90, y0 + 32.5, 25, 13, L('Out-of-fold:\neach subject scored\nby one model', 'Ngoài fold: mỗi\nngười do một mô\nhình chấm'), '#FFFFFF')
    S.box(ax, 90, y0 + 7.5, 25, 13, L('Ensemble: mean\nprobability of the\n10 models', 'Tổ hợp: trung bình\nxác suất của\n10 mô hình'), '#FFFFFF')
    S.arrow(ax, (115, y0 + 39), (121, y0 + 39))
    S.box(ax, 121, y0 + 34, 33, 10, L('Sleep-EDF\n78 subjects', 'Sleep-EDF\n78 người'), '#F3F3F3')
    targets = [(L('SHHS1, first sample', 'SHHS1, mẫu thứ nhất'), L('180 participants', '180 người')),
               (L('SHHS1, holdout', 'SHHS1, mẫu giữ lại'), L('500 participants', '500 người')),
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
