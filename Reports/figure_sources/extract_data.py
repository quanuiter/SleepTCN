"""Extract the small set of real Sleep-EDF signals and predictions drawn in the figures.

Inputs (not in the working tree):
  --edf   SC4001E0-PSG.edf from PhysioNet sleep-edfx 1.0.0 (open data)
  --pred  folder with E{0,3,4}_{fold}.npz, copies of runs/v2/full/E*/fold_0*/seed_42/predictions/test.npz
          at commit a005df314980c23e0cc9ef7467c07482243e5898
Selection rules, so that no example is hand-picked:
  signal epochs   centre of the longest uninterrupted run of each stage in SC4001E, the first recording
  hypnogram       the recording with the median macro-F1 of E3 (seed 42, out-of-fold) among the 153
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

SPE = 3000


def read_edf(path, label):
    with open(path, 'rb') as stream:
        head = stream.read(256)
        ns, records, size = int(head[252:256]), int(head[236:244]), int(head[184:192])
        block, offset, fields = stream.read(ns * 256), 0, []
        for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
            fields.append([block[offset + i * width:offset + (i + 1) * width].decode('latin1').strip() for i in range(ns)])
            offset += ns * width
    names, _, _, pmin, pmax, dmin, dmax, _, count, _ = fields
    i, count = names.index(label), [int(c) for c in count]
    raw = np.fromfile(path, '<i2', offset=size).reshape(records, sum(count))
    digital = raw[:, sum(count[:i]):sum(count[:i + 1])].ravel().astype(float)
    lo, hi, dlo, dhi = (float(v[i]) for v in (pmin, pmax, dmin, dmax))
    return (digital - dlo) * (hi - lo) / (dhi - dlo) + lo


def macro_f1(y, p):
    keep = y >= 0
    y, p = y[keep], p[keep]
    return float(np.mean([2 * np.sum((y == c) & (p == c)) / max(np.sum(y == c) + np.sum(p == c), 1) for c in range(5)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--edf', required=True)
    parser.add_argument('--pred', required=True)
    args = parser.parse_args()
    keys = ('record_key', 'original_epoch_index', 'true_label', 'predicted_label')
    data = {}
    for name in ('E0', 'E3', 'E4'):
        folds = [np.load(Path(args.pred) / f'{name}_{f}.npz') for f in range(10)]
        data[name] = {k: np.concatenate([f[k] for f in folds]) for k in keys}

    signal = read_edf(args.edf, 'EEG Fpz-Cz')
    filtered = sosfiltfilt(butter(4, [0.5, 30], btype='bandpass', fs=100, output='sos'), signal)
    mean, std = filtered.mean(), filtered.std()
    here = data['E3']['record_key'] == 'SC4001E'
    index, labels = data['E3']['original_epoch_index'][here], data['E3']['true_label'][here]
    edges = np.flatnonzero(np.diff(labels)) + 1
    runs = list(zip(np.r_[0, edges], np.r_[edges, len(labels)]))
    epochs = {}
    for c, stage in enumerate(('W', 'N1', 'N2', 'N3', 'REM')):
        a, b = max((r for r in runs if labels[r[0]] == c), key=lambda r: r[1] - r[0])
        e = int(index[a + (b - a) // 2])
        part = slice(e * SPE, (e + 1) * SPE)
        epochs[stage] = dict(epoch=e, raw=np.round(signal[part], 1).tolist(), bandpass=np.round(filtered[part], 1).tolist())
    n2 = epochs['N2']['epoch']
    near = {k: np.round(signal[(n2 + d) * SPE:(n2 + d + 1) * SPE], 1).tolist() for k, d in (('n2_previous', -1), ('n2_next', 1))}
    # whole evaluation window as a min/max envelope, for thumbnails
    window = signal[index[0] * SPE:(index[-1] + 1) * SPE]
    chunk = window[:window.size // 600 * 600].reshape(600, -1)
    envelope = np.stack([chunk.min(1), chunk.max(1)], 1).ravel()

    records = np.unique(data['E3']['record_key'])
    score = {n: {r: macro_f1(d['true_label'][d['record_key'] == r], d['predicted_label'][d['record_key'] == r])
                 for r in records} for n, d in data.items()}
    median = sorted(records, key=lambda r: score['E3'][r])[len(records) // 2]
    pick = {n: d['record_key'] == median for n, d in data.items()}
    out = dict(
        source='Sleep-EDF Expanded 1.0.0, Sleep Cassette, EEG Fpz-Cz, 100 Hz, microvolts',
        record='SC4001E', epochs=epochs, **near, n2_position=(n2 + 0.5 - int(index[0])) / len(index), record_bandpass_mean=float(mean), record_bandpass_std=float(std),
        night_envelope=np.round(envelope, 1).tolist(), night_labels=labels.tolist(),
        hypnogram=dict(record=str(median), rule='median E3 macro-F1 of 153 recordings, seed 42, out-of-fold',
                       reference=data['E3']['true_label'][pick['E3']].tolist(),
                       macro_f1={n: round(score[n][median], 4) for n in data},
                       **{n: d['predicted_label'][pick[n]].tolist() for n, d in data.items()}),
        pooled_macro_f1={n: round(macro_f1(d['true_label'], d['predicted_label']), 4) for n, d in data.items()})
    path = Path(__file__).with_name('figure_data.json')
    path.write_text(json.dumps(out, separators=(',', ':')) + '\n', encoding='utf8')
    print(path, path.stat().st_size, median, out['pooled_macro_f1'], out['hypnogram']['macro_f1'], round(std, 2))


if __name__ == '__main__':
    main()
