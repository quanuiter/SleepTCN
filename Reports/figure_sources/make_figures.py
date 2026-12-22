"""Draw every figure of the thesis (Vietnamese) or the paper (English) as vector PDF.

    python make_figures.py thesis            # -> Reports/thesis_vi/figures/fig_*.pdf
    python make_figures.py paper             # -> Reports/paper_en/figures/fig_*.pdf
    python make_figures.py thesis holdout    # one figure

Configuration names are defined once below: change them here and rerun.
"""
import sys
from pathlib import Path

import json

import results as R
import schematics as M
import style as S

HERE = Path(__file__).resolve().parent

NAMES = {
    'vi': dict(E0='Đối chứng', E1='CNN-TCN', E2='Không lọc', E3='Lọc+cắt', E4='Lọc', E6='Z bản ghi', E6R='Z cửa sổ',
               E4HP='Thông cao', E4LP='Thông thấp', E2RS='Lấy mẫu lại', unfiltered='Đối chứng, CNN-TCN, Không lọc',
               resnet_list='Không lọc, Lọc,\nLọc+cắt,\nThông cao,\nThông thấp,\nZ bản ghi, Z cửa sổ,\nLấy mẫu lại'),
    'en': dict(E0='E0', E1='E1', E2='E2', E3='E3', E4='E4', E6='E6', E6R='E6R', E4HP='E4HP', E4LP='E4LP', E2RS='E2RS',
               unfiltered='E0, E1, E2', resnet_list='E2, E2RS,\nE3, E4,\nE4HP, E4LP,\nE6, E6R'),
}


class Language:
    def __init__(self, lang):
        self.lang = lang

    def __call__(self, en, vi):
        return en if self.lang == 'en' else vi


FIGURES = {
    'overview': M.overview, 'protocol': M.protocol, 'study_design': M.study_design,
    'resnet_tcn': lambda L, d, n: M.resnet_tcn(L, d), 'encoder': lambda L, d, n: M.encoder(L, d), 'tcn': lambda L, d, n: M.tcn(L, d),
    'layers': lambda L, d, n: M.layers_detail(L, d), 'baseline': lambda L, d, n: M.baseline(L, d),
    'preprocessing': M.preprocessing, 'dilation': lambda L, d, n: M.dilation(L), 'stage_examples': R.stage_examples,
    'speedup': R.speedup, 'holdout': R.holdout, 'seeds': R.seeds, 'psd': R.psd, 'confusion': R.confusion,
    'amplitude': R.amplitude, 'hypnograms': R.hypnograms,
}
SETS = {
    'thesis': ('vi', HERE.parent / 'thesis_vi' / 'figures', [f for f in FIGURES if f not in ('study_design', 'layers')]),
    'paper': ('en', HERE.parent / 'paper_en' / 'figures',
              ['study_design', 'resnet_tcn', 'layers', 'preprocessing', 'holdout', 'seeds', 'psd', 'confusion', 'amplitude']),
}


def main():
    lang, out, names = SETS[sys.argv[1]]
    names = sys.argv[2:] or names
    data = json.loads((HERE / 'figure_data.json').read_text(encoding='utf8'))
    S.setup()
    for name in names:
        fig = FIGURES[name](Language(lang), data, NAMES[lang])
        fig.savefig(out / f'fig_{name}.pdf', metadata={'CreationDate': None})
        S.plt.close(fig)
        print(out / f'fig_{name}.pdf')


if __name__ == '__main__':
    main()
