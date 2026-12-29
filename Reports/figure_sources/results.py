"""Result figures. Values come from the locked tables transcribed in paper_en/figure_sources/results_figures.py,
from runs/cohort_psd/psd_summary.json, psd_telemetry.json and from figure_data.json; nothing is recomputed except row percentages."""
import json
import sys
from pathlib import Path

import numpy as np

import style as S
from style import BLUE, GREEN, GREY, INK, MUTED, ORANGE, SMALL, STAGE_COLOR, STAGES

REPORTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPORTS / 'paper_en' / 'figure_sources'))
import results_figures as V  # noqa: E402  (values only)

GRID = dict(color='#E8E8E8', lw=0.5, zorder=0)


def interval(a, y, est, lo, hi, color, marker, ms=4.2):
    if lo is not None:
        a.plot([lo, hi], [y, y], color=color, lw=1.1, solid_capstyle='butt', zorder=2)
    a.plot(est, y, marker, ms=ms, color=color, mfc=color if lo is not None else 'white', mew=0.9, zorder=3)


def signed(a, ticks):
    a.set_xticks(ticks)
    a.set_xticklabels(['0' if t == 0 else f'{t:+.2f}'.replace('-', '−') for t in ticks])


def holdout(L, data, n):
    fig = S.figure(98)
    a = S.axes_mm(fig, 36, 63, 116, 26)
    rows = [f'{n["E3"]} − {n["E0"]}', f'{n["E3"]} − {n["E6"]}', f'{n["E3"]} − {n["E2"]}']
    if L.lang == 'en':
        rows = [f'H{i + 1}: {r}' for i, r in enumerate(rows)]
    sets = ((V.FIRST, GREY, 'o', .25, L('first sample, seed 42', 'mẫu thứ nhất, seed 42')),
            (V.HOLD42, BLUE, 's', 0, L('holdout, seed 42', 'mẫu xác nhận, seed 42')),
            (V.HOLD123, ORANGE, 'D', -.25, L('holdout, seed 123', 'mẫu xác nhận, seed 123')))
    for values, color, marker, off, label in sets:
        for k, (e, lo, hi) in enumerate(values):
            interval(a, 2 - k + off, e, lo, hi, color, marker, 3.8 if marker == 'D' else 4.2)
        a.plot([], [], marker, color=color, ms=4, label=label)
    a.set(ylim=(-.5, 2.5), yticks=[2, 1, 0], yticklabels=rows, xlim=(-.032, .062))
    a.legend(loc='upper left', bbox_to_anchor=(0, 1.02), handletextpad=0.2, labelspacing=0.35, borderpad=0)
    S.axis_panel(a, 'a', L('Confirmatory contrasts', 'Các phép so sánh xác nhận'))
    b = S.axes_mm(fig, 36, 10, 116, 43)
    pair = f'{n["E4"]} − {n["E3"]}'
    names = [n[c] for c, *_ in V.SEEDS]
    rows = [(e, lo, hi) for _, e, lo, hi in V.SEEDS] + [(e, lo, hi) for _, e, lo, hi in V.E4E3]
    labels = [f'{c}, seed 42 − 123' for c in names] + [f'{pair}, seed {s}' for s, *_ in V.E4E3]
    b.axvspan(-.0279, .0279, color='#F6EFE8', lw=0, zorder=0)
    b.axvspan(-.0189, .0189, color='#E1EAF3', lw=0, zorder=0)
    top = len(rows) - 1
    for k, (e, lo, hi) in enumerate(rows):
        interval(b, top - k, e, lo, hi, INK if k < 6 else GREEN, 'o' if k < 6 else '^', 4 if k < 6 else 4.6)
    b.set(ylim=(-.6, top + .6), yticks=range(top, -1, -1), yticklabels=labels, xlim=(-.032, .062),
          xlabel=L('Difference in subject-mean macro-F1', 'Chênh lệch macro-F1 trung bình theo đối tượng'))
    b.annotate(L(f'five {n["E4"]} seeds', f'năm seed {n["E4"]}'), (.0189, 6.0), (.0325, 6.0), fontsize=SMALL, va='center', color=BLUE,
               arrowprops=dict(arrowstyle='-', lw=.6, color=BLUE))
    b.annotate(L(f'five {n["E2"]} seeds', f'năm seed {n["E2"]}'), (.0279, 4.6), (.0325, 4.6), fontsize=SMALL, va='center', color='#9A5A24',
               arrowprops=dict(arrowstyle='-', lw=.6, color='#9A5A24'))
    S.axis_panel(b, 'b', L('Differences between training seeds', 'Chênh lệch giữa các seed huấn luyện'))
    for q in (a, b):
        q.axvline(0, color=INK, lw=0.7, zorder=1)
        q.tick_params(axis='y', length=0)
        q.spines['left'].set_visible(False)
        signed(q, [-.03, -.02, -.01, 0, .01, .02, .03, .04, .05, .06])
    return fig


def seeds(L, data, n):
    fig = S.figure(68)
    order = ['E0', 'E1', 'E2', 'E3', 'E4', 'E6', 'E6R']
    k = len(order)
    panels = [(V.SEED_EDF, 'a', L('Sleep-EDF, out-of-fold', 'Sleep-EDF, ngoài fold'), L('Pooled macro-F1', 'Macro-F1 gộp'), (.715, .805), [.72, .74, .76, .78, .80], 26),
              (V.SEED_HOLD, 'b', L('SHHS1 holdout, ensemble', 'SHHS1 xác nhận, tổ hợp'), L('Subject-mean macro-F1', 'Macro-F1 trung bình theo đối tượng'), (.50, .59), [.50, .52, .54, .56, .58], 92)]
    for values, letter, title, xlabel, lim, ticks, x in panels:
        a = S.axes_mm(fig, x, 19, 60, 42)
        for i, row in enumerate(values):
            y = k - 1 - i
            if row is None:
                S.text(a, lim[0] + .002, y, L('not evaluated', 'không đánh giá'), SMALL, ha='left', color=MUTED)
                continue
            every = [row[0], row[1], *row[2]]
            a.plot([min(every), max(every)], [y, y], color='#CFCFCF', lw=2.2, solid_capstyle='round', zorder=1)
            a.plot(row[2], [y] * len(row[2]), 'o', ms=4, mfc='white', mec=INK, mew=.8, zorder=2)
            a.plot(row[0], y + .2, 'o', ms=4.6, color=BLUE, mec='white', mew=.4, zorder=4)
            a.plot(row[1], y - .2, 's', ms=4.2, color=ORANGE, mec='white', mew=.4, zorder=3)
        a.set(ylim=(-.6, k - .4), yticks=range(k - 1, -1, -1), yticklabels=[n[c] for c in order] if letter == 'a' else [], xlim=lim, xlabel=xlabel)
        a.set_xticks(ticks)
        a.set_xticklabels([f'{t:.2f}' for t in ticks])
        a.grid(axis='x', **GRID)
        a.set_axisbelow(True)
        a.tick_params(axis='y', length=0)
        a.spines['left'].set_visible(False)
        S.axis_panel(a, letter, title)
    h = [a.plot([], [], 'o', ms=4.6, color=BLUE)[0], a.plot([], [], 's', ms=4.2, color=ORANGE)[0], a.plot([], [], 'o', ms=4, mfc='white', mec=INK, mew=.8)[0]]
    fig.legend(h, ['Seed 42', 'Seed 123', L('Seeds 2025, 2027, 2029', 'Seed 2025, 2027, 2029')], loc='lower center', ncol=3, bbox_to_anchor=(.55, 0), handletextpad=.2, columnspacing=2)
    return fig


def psd(L, data, n):
    cohorts = json.loads((REPORTS.parent / 'runs/cohort_psd/psd_summary.json').read_text(encoding='utf8'))['cohorts']
    cohorts.update(json.loads((REPORTS.parent / 'runs/cohort_psd/psd_telemetry.json').read_text(encoding='utf8'))['cohorts'])
    fig = S.figure(66)
    for variant, letter, title, x in (('paper_raw_v1', 'a', L('Unfiltered input', 'Đầu vào không lọc'), 14), ('bandpass_v2', 'b', L('Band-pass input', 'Đầu vào lọc thông dải'), 87)):
        a = S.axes_mm(fig, x, 10, 65, 49)
        a.axvspan(.5, 30, color='#F3F5F8', lw=0)
        for key, color, label, ls in (('sleep_edf', BLUE, L('Sleep-EDF, Fpz-Cz\n($n$ = 153)', 'Sleep-EDF, Fpz-Cz\n($n$ = 153)'), '-'),
                                      ('shhs1_holdout', ORANGE, L('SHHS1 holdout, C4-A1\n($n$ = 500)', 'SHHS1 xác nhận, C4-A1\n($n$ = 500)'), (0, (5, 1.2))),
                                      ('telemetry', GREEN, L('Telemetry, Fpz-Cz\n($n$ = 44)', 'Telemetry, Fpz-Cz\n($n$ = 44)'), (0, (1.2, 1)))):
            d = cohorts[key][variant]
            f = np.array(d['frequency_hz'])
            m = f >= .1
            a.fill_between(f[m], np.array(d['psd_db_q25'])[m], np.array(d['psd_db_q75'])[m], color=color, alpha=.2, lw=0)
            a.plot(f[m], np.array(d['psd_db_median'])[m], color=color, ls=ls, label=label)
        a.set_xscale('log')
        a.set(xlim=(.1, 50), ylim=(-30, 42), xticks=[.1, .5, 1, 5, 10, 30], xticklabels=['0.1', '0.5', '1', '5', '10', '30'], xlabel=L('Frequency (Hz)', 'Tần số (Hz)'))
        a.minorticks_off()
        S.axis_panel(a, letter, title)
        if letter == 'a':
            a.set_ylabel(L('Power density (dB re 1 µV²/Hz)', 'Mật độ phổ (dB so với 1 µV²/Hz)'))
            a.legend(loc='lower left', bbox_to_anchor=(0.02, 0), labelspacing=.5)
        else:
            a.set_yticklabels([])
            S.text(a, 3.9, -27, L('pass-band 0.5–30 Hz', 'dải thông 0.5-30 Hz'), SMALL, color=MUTED)
    return fig


def confusion(L, data, n):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('b', ['#FFFFFF', '#C5DAEC', '#5B93C4', '#1F4E79'])
    fig = S.figure(75)
    for matrix, letter, title, x in ((V.EDF, 'a', L('Sleep-EDF, out-of-fold ($n$ = 78)', 'Sleep-EDF, ngoài fold ($n$ = 78)'), 16),
                                     (V.HOLDOUT, 'b', L('SHHS1 holdout ($n$ = 500)', 'SHHS1 xác nhận ($n$ = 500)'), 84)):
        a = S.axes_mm(fig, x, 11, 56, 56)
        m = np.array(matrix, float)
        p = 100 * m / m.sum(1, keepdims=True)
        im = a.imshow(p, cmap=cmap, vmin=0, vmax=100)
        for i in range(5):
            for j in range(5):
                S.text(a, j, i, f'{p[i, j]:.1f}', S.BASE, color='white' if p[i, j] > 55 else INK)
        a.set_xticks(np.arange(-.5, 5), minor=True)
        a.set_yticks(np.arange(-.5, 5), minor=True)
        a.grid(which='minor', color='white', lw=1.2)
        a.add_patch(S.Rectangle((1.5, 2.5), 1, 1, fc='none', ec=ORANGE, lw=1.6, zorder=5))
        a.tick_params(which='both', length=0, labelsize=S.BASE)
        a.set(xticks=range(5), xticklabels=STAGES, yticks=range(5), yticklabels=STAGES, xlabel=L('Predicted stage', 'Giai đoạn dự đoán'))
        if letter == 'a':
            a.set_ylabel(L('Reference stage', 'Giai đoạn tham chiếu'))
        for s in a.spines.values():
            s.set_visible(False)
        S.axis_panel(a, letter, title)
    c = fig.colorbar(im, cax=S.axes_mm(fig, 144, 11, 2.4, 56))
    c.outline.set_visible(False)
    c.set_ticks([0, 50, 100])
    c.ax.tick_params(length=0, pad=1.5)
    fig.text(145.2 / 155, 69.5 / 75, '%', fontsize=SMALL, ha='center')
    return fig


def amplitude(L, data, n):
    fig = S.figure(64)
    xs = [0, 1, 2, 3, 4]
    specs = [('a', L('N3 errors', 'Bỏ sót N3'), 13, [(V.N3_TO_N2, ORANGE, 's', L('N3 scored as N2', 'N3 dự đoán thành N2')), (V.N3_RECALL, BLUE, 'o', L('N3 recall', 'độ thu hồi N3')), (V.F1_N3, GREEN, '^', L('F1 of N3', 'F1 của N3'))]),
             ('b', L('Overall and other stages', 'Hiệu năng chung và giai đoạn khác'), 88, [(V.F1_W, ORANGE, 's', L('F1 of W', 'F1 của W')), (V.F1_REM, BLUE, 'o', L('F1 of REM', 'F1 của REM')), (V.MF1, GREEN, '^', 'macro-F1')])]
    for letter, title, x, series in specs:
        a = S.axes_mm(fig, x, 17, 62, 40)
        for v, color, marker, label in series:
            a.plot(xs, v[:5], '-' + marker, color=color, ms=4.4, label=label, mec='white', mew=.4)
            a.plot(5.4 + (.16 if v is V.F1_REM else -.16 if v is V.MF1 else 0), v[5], marker, color=color, ms=4.8, mec='white', mew=.4)
        a.axvline(4.7, color='#BDBDBD', lw=.7, ls=(0, (3, 2)))
        a.axvline(2, color='#DADADA', lw=.9, zorder=0)
        a.set(xlim=(-.3, 5.9), ylim=(0, 1), xticks=[*xs, 5.4], yticks=[0, .25, .5, .75, 1], xticklabels=['×0.5', '×0.75', '×1', '×1.5', '×2', 'AdaBN'])
        a.set_yticklabels(['0', '0.25', '0.50', '0.75', '1'] if letter == 'a' else [])
        a.set_xlabel(L('Input gain', 'Hệ số nhân đầu vào'), x=.43, labelpad=2)
        if letter == 'a':
            a.set_ylabel(L('Score', 'Giá trị'))
        S.axis_panel(a, letter, title)
        a.legend(loc='upper center', bbox_to_anchor=(.5, -.23), ncol=3, columnspacing=1.0, handletextpad=.3, handlelength=1.6)
    return fig


def speedup(L, data, n):
    """Values of the former speedup figure: V100 forward speed-up and macro-F1 at seed 42."""
    fig = S.figure(55)
    for letter, title, x, values, lim, ticks in (('a', L('Sleep-EDF, pooled', 'Sleep-EDF, gộp'), 17, (.7754, .7904, .7691), (.76, .80), [.76, .77, .78, .79, .80]),
                                                 ('b', L('SHHS1 first sample, subject mean', 'SHHS1 mẫu thứ nhất, theo đối tượng'), 93, (.5268, .5680, .5407), (.51, .59), [.51, .53, .55, .57, .59])):
        a = S.axes_mm(fig, x, 11, 58, 37)
        for sx, v, c, color, marker, ha, dx in ((1, values[0], 'E0', GREY, 'o', 'left', .16), (3.76, values[1], 'E3', BLUE, 's', 'right', -.16), (3.76, values[2], 'E6', ORANGE, 'D', 'right', -.16)):
            a.plot(sx, v, marker, ms=6, color=color, zorder=3)
            S.text(a, sx + dx, v, f'{n[c]}  {v:.4f}', SMALL, ha=ha)
        a.set(xlim=(.6, 4.1), ylim=lim, xticks=[1, 2, 3, 3.76], xticklabels=['1×', '2×', '3×', '3.76×'], xlabel=L(f'Forward-pass speed relative to {n["E0"]}', f'Tốc độ truyền xuôi so với {n["E0"]}'))
        a.set_yticks(ticks)
        a.set_yticklabels([f'{t:.2f}' for t in ticks])
        a.grid(**GRID)
        a.set_axisbelow(True)
        if letter == 'a':
            a.set_ylabel('Macro-F1')
        S.axis_panel(a, letter, title)
    return fig


def hypnograms(L, data, n):
    h = data['hypnogram']
    ref = np.array(h['reference'])
    hours = np.arange(len(ref) + 1) * 30 / 3600
    level = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}
    fig = S.figure(84)
    rows = [('a', L('Reference', 'Nhãn tham chiếu'), ref)] + [(c, f'{n[k]}, macro-F1 = {h["macro_f1"][k]:.3f}', np.array(h[k])) for c, k in (('b', 'E0'), ('c', 'E3'))]
    for i, (letter, title, y) in enumerate(rows):
        a = S.axes_mm(fig, 14, 61 - i * 26, 138, 18)
        v = np.array([level.get(int(q), np.nan) for q in y], float)
        a.stairs(np.nan_to_num(v, nan=4), hours, color='#7A7A7A', lw=.6, baseline=None)
        for code, stage in enumerate(STAGES):
            m = y == code
            a.hlines(np.full(m.sum(), level[code]), hours[:-1][m], hours[1:][m], color=STAGE_COLOR[stage], lw=2.4, zorder=3)
        if i:
            wrong = (y != ref) & (ref >= 0)
            a.vlines(hours[:-1][wrong], -1.15, -.65, color=INK, lw=.35)
            S.text(a, -.07, -.9, L('errors', 'sai'), 6, ha='right')
        a.set(xlim=(0, hours[-1]), ylim=(-1.25, 4.5), yticks=[4, 3, 2, 1, 0], yticklabels=['W', 'REM', 'N1', 'N2', 'N3'])
        a.tick_params(axis='y', length=0)
        a.spines['left'].set_visible(False)
        if i < 2:
            a.set_xticklabels([])
        else:
            a.set_xlabel(L('Time in the evaluation window (h)', 'Thời gian trong cửa sổ đánh giá (giờ)'), labelpad=2)
        S.axis_panel(a, letter, title, pad=3)
    return fig


def stage_examples(L, data, n):
    fig, ax = S.canvas(83)
    for i, stage in enumerate(STAGES):
        y = 72 - i * 15
        S.text(ax, 3, y, stage, S.TITLE, ha='left', weight='bold', color=STAGE_COLOR[stage] if stage != 'N1' else '#4C86B0')
        s = np.array(data['epochs'][stage]['raw'])
        ax.plot(np.linspace(14, 142, 3000), y + s * (14 / 200), color=INK, lw=.4)
    ax.plot([144, 144], [72 - 3.5, 72 + 3.5], color=INK, lw=1)
    S.text(ax, 145, 72, '100 µV', SMALL, ha='left')
    ax.plot([14, 14 + 128 / 6], [4.6, 4.6], color=INK, lw=1)
    S.text(ax, 14 + 64 / 6, 2.3, '5 s', SMALL)
    return fig
