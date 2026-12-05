"""Write PGFPlots sources for the cohort power-spectrum figure (English and Vietnamese).

Values are read without recomputation from runs/cohort_psd/psd_summary.json, written by
scripts/analyze_cohort_psd.py (post-hoc descriptive; median and interquartile range over recordings).

Run from this folder: python psd_figure.py
Then compile psd_en.tex with pdflatex and psd_vi.tex with xelatex and keep the PDFs beside the papers.
"""
import json
import math
from pathlib import Path

from results_figures import COLORS, TEXT, VI_OUT, header

HERE = Path(__file__).resolve().parent
SUMMARY = HERE.parents[2] / 'runs' / 'cohort_psd' / 'psd_summary.json'
XMIN = 0.1  # the 0.05 Hz bin adjoins the removed segment mean and is not shown
FLOOR = -32.0  # values below the plotted range are clamped so that the curves leave the axis cleanly

LABELS = {
    'en': dict(raw='(a) Unfiltered input', band='(b) Band-pass input', x='Frequency (Hz)',
               y='Power spectral density (dB re 1\\,$\\mu$V$^2$/Hz)',
               edf='Sleep-EDF, Fpz-Cz ($n=153$)', shhs='SHHS1 holdout, C4-A1 ($n=500$)',
               filtered='Sleep-EDF after SHHS1 resampling filter'),
    'vi': dict(raw='(a) Đầu vào không lọc', band='(b) Đầu vào lọc thông dải', x='Tần số (Hz)',
               y='Mật độ phổ công suất (dB so với 1\\,$\\mu$V$^2$/Hz)',
               edf='Sleep-EDF, Fpz-Cz ($n=153$)', shhs='Mẫu SHHS1 giữ lại, C4-A1 ($n=500$)',
               filtered='Sleep-EDF qua bộ lọc lấy mẫu lại của SHHS1'),
}


def resample_filter_db(frequency_hz, up=4, down=5, beta=5.0, source_hz=125.0):
    """Magnitude response in dB of the anti-aliasing filter of scipy.signal.resample_poly.

    Equals scipy.signal.firwin(2 * 10 * max(up, down) + 1, 1 / max(up, down), window=('kaiser', beta))
    evaluated with freqz at the upsampled rate; written out here so that this script needs no SciPy.
    """
    rate = max(up, down)
    half = 10 * rate
    taps = 2 * half + 1

    def bessel_i0(x):
        total, term = 1.0, 1.0
        for k in range(1, 60):
            term *= (x / (2 * k)) ** 2
            total += term
        return total

    h = []
    for n in range(taps):
        m = n - half
        ideal = 1 / rate if m == 0 else math.sin(math.pi * m / rate) / (math.pi * m)
        window = bessel_i0(beta * math.sqrt(1 - (2 * n / (taps - 1) - 1) ** 2)) / bessel_i0(beta)
        h.append(ideal * window)
    gain = sum(h)
    fs = source_hz * up
    re = sum(c * math.cos(2 * math.pi * frequency_hz * n / fs) for n, c in enumerate(h)) / gain
    im = sum(c * math.sin(2 * math.pi * frequency_hz * n / fs) for n, c in enumerate(h)) / gain
    return 20 * math.log10(math.hypot(re, im))


def points(frequencies, values):
    return ' '.join(f'({f},{max(v, FLOOR):.2f})' for f, v in zip(frequencies, values))


def cohort(summary, color, name, legend):
    keep = [i for i, value in enumerate(summary['frequency_hz']) if value >= XMIN]
    summary = {k: [v[i] for i in keep] for k, v in summary.items() if k.startswith(('frequency', 'psd'))}
    f = summary['frequency_hz']
    band = points(f, summary['psd_db_q75']) + ' ' + points(f[::-1], summary['psd_db_q25'][::-1])
    lines = [f'\\addplot[draw=none,fill={color},fill opacity=0.18,forget plot] coordinates {{{band}}} -- cycle;',
             f'\\addplot[{color},line width=1.2pt,forget plot] coordinates {{{points(f, summary["psd_db_median"])}}};']
    if legend:
        lines += [f'\\addlegendimage{{{color},line width=1.2pt}}', f'\\addlegendentry{{{name}}}']
    return lines


def filtered_reference(summary, name):
    """Sleep-EDF median after the SHHS1 resampling filter, drawn above 30 Hz where it can differ."""
    pairs = [(f, v + resample_filter_db(f)) for f, v in zip(summary['frequency_hz'], summary['psd_db_median'])
             if f >= 30]
    coords = ' '.join(f'({f},{max(v, FLOOR):.2f})' for f, v in pairs)
    return [f'\\addplot[sone,densely dotted,line width=1.1pt,forget plot] coordinates {{{coords}}};',
            '\\addlegendimage{sone,densely dotted,line width=1.1pt}', f'\\addlegendentry{{{name}}}']


def figure(lang, cohorts):
    s = LABELS[lang]
    common = ('width=7.6cm,height=5.8cm,xmode=log,xmin=0.1,xmax=50,ymin=-30,ymax=32,'
              'xtick={0.1,0.5,1,5,10,30,50},xticklabels={0.1,0.5,1,5,10,30,50},'
              'grid=major,major grid style={gridc},axis line style={muted},'
              'tick label style={font=\\footnotesize},label style={font=\\small},'
              'title style={font=\\small\\bfseries},'
              'legend style={font=\\footnotesize,draw=none,fill=white,fill opacity=0.85,text opacity=1},'
              'legend cell align=left')
    passband = ['\\draw[muted,dashed] (axis cs:0.5,-30) -- (axis cs:0.5,32);',
                '\\draw[muted,dashed] (axis cs:30,-30) -- (axis cs:30,32);']
    out = [header(lang, 'Median power spectra (interquartile range shaded) of both cohorts.')
           .replace('transcribed from locked tables', 'read from runs/cohort_psd/psd_summary.json')
           .replace('results_figures.py', 'psd_figure.py'),
           '\\begin{tikzpicture}',
           '\\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.1cm,yticklabels at=edge left},'
           + common + f',xlabel={{{s["x"]}}}]']
    for index, (variant, title) in enumerate((('paper_raw_v1', s['raw']), ('bandpass_v2', s['band']))):
        options = f'title={{{title}}}'
        if index == 0:
            options += f',ylabel={{{s["y"]}}},legend style={{at={{(0.03,0.04)}},anchor=south west}}'
        out.append(f'\\nextgroupplot[{options}]')
        out += cohort(cohorts['sleep_edf'][variant], 'sone', s['edf'], index == 0)
        out += cohort(cohorts['shhs1_holdout'][variant], 'stwo', s['shhs'], index == 0)
        if index == 0:
            out += filtered_reference(cohorts['sleep_edf'][variant], s['filtered'])
        out += passband
    out += ['\\end{groupplot}', '\\end{tikzpicture}', '\\end{document}', '']
    return '\n'.join(out)


def main():
    cohorts = json.loads(SUMMARY.read_text(encoding='utf8'))['cohorts']
    assert COLORS and TEXT
    (HERE / 'psd_en.tex').write_text(figure('en', cohorts), encoding='utf8')
    (VI_OUT / 'psd_vi.tex').write_text(figure('vi', cohorts), encoding='utf8')


if __name__ == '__main__':
    main()
