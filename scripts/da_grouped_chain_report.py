"""Report progress and paired DA differences without ranking incomplete runs."""
from itertools import combinations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'experiments/da/aggregation'
MAIN = ['pt_rd', 'b_ablation', 'c_ablation', 'd_ablation', 'hap_rd', 'f1', 'f2', 'hap_rd_lite_q4']
GL = ['d_ablation', 'gl_gggg_gate', 'gl_glll_gelumlp', 'gl_glll_gate',
      'gl_lllg_gelumlp', 'hap_rd', 'gl_llll_gelumlp', 'gl_llll_gate']


def read(path):
    return json.loads(path.read_text())


def experiment(key):
    name = 'temporal_joint_grouped' if key == 'hap_rd' else 'grouped_chain_' + key
    return ROOT / f'20261215_{name}_s42'


def compare(rows, pairs):
    for a, b in pairs:
        if a not in rows or b not in rows:
            continue
        report = []
        for metric, scale in [('auc_percent', 1), ('eer', 100)]:
            old, new = [(y[metric]-x[metric])*scale for x, y in zip(rows[a], rows[b])]
            sign = '反转' if old*new < 0 else ('同向' if old*new > 0 else '持平项')
            report.append(f'{old:+.4f} → {new:+.4f} {sign}')
        print(f'{a} → {b}', *report, sep='  ')


def main():
    rows = {}
    print('各结构已评场景及已训练轮数，完成后显示单帧 → Grouped 的宏 AUC、EER（%）')
    for k in dict.fromkeys(MAIN + GL):
        p = experiment(k)
        status = read(p/'record.json')['status']
        scenes = read(p/'config.json')['scenes']
        done = sum((p/'results'/f'{s}.json').exists() for s in scenes)
        epochs = sum(len(read(t)) for t in (p/'results').glob('*_trajectory.json'))
        print(f'{k:23} {status:10} {done}/7  {epochs:3}/210', end='  ')
        if status != 'completed':
            print()
            continue
        assert done == 7 and epochs == 210
        prior = ROOT / f'20261215_temporal_chain_{k}_s42'
        base = read(prior/'results/summary.json')['macro']['base']
        native = read(p/'results/summary.json')['macro']['native']
        rows[k] = (base, native)
        print(f"{base['auc_percent']:.4f} → {native['auc_percent']:.4f}    "
              f"{100*base['eer']:.4f} → {100*native['eer']:.4f}")
    print('下列差值均为后者减前者，左列 AUC，右列 EER（百分点）')
    compare(rows, [*zip(MAIN, MAIN[1:]), ('pt_rd','hap_rd')])
    print('LGGD 两两比较')
    compare(rows, combinations(GL, 2))


if __name__ == '__main__':
    main()
