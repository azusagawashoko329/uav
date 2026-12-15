"""Report progress and paired DA differences without ranking incomplete runs."""
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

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


def progress(k):
    p = experiment(k)
    q = ROOT / f'20261215_grouped_split_{k}_s42'
    parent = read(p/'record.json')
    scenes = read(p/'config.json')['scenes']
    owners = dict.fromkeys(scenes, p)
    status = parent['status']
    if q.is_dir() and status != 'completed':
        child = read(q/'record.json')
        assigned = read(q/'config.json')['scenes']
        assert len(set(assigned)) == 2 and set(assigned) <= set(scenes)
        owners.update(dict.fromkeys(assigned, q))
        if status == 'cancelled' and parent.get('continuation') == str(q.relative_to(ROOT.parents[2])):
            status = child['status']
        elif child['status'] == 'failed':
            status = 'failed'
    done = epochs = 0
    for s, folder in owners.items():
        t = folder/'results'/f'{s}_trajectory.json'
        epochs += len(read(t)) if t.exists() else 0
        done += int((folder/'results'/f'{s}.json').exists())
    if status != 'completed':
        return status, done, epochs, None
    assert done == 7 and epochs == 210
    values = []
    for s, folder in owners.items():
        result = read(folder/'results'/f'{s}.json')
        ref = read(experiment('hap_rd')/'results'/f'{s}.json')
        assert result['test_fingerprint'] == ref['test_fingerprint']
        values.append(result['native'])
    return status, done, epochs, {m: mean(v[m] for v in values) for m in ('auc_percent','eer')}


def main():
    rows = {}
    print('各结构已评场景及已训练轮数，完成后显示单帧 → Grouped 的宏 AUC、EER（%）')
    for k in dict.fromkeys(MAIN + GL):
        status, done, epochs, native = progress(k)
        print(f'{k:23} {status:10} {done}/7  {epochs:3}/210', end='  ')
        if status != 'completed':
            print()
            continue
        prior = ROOT / f'20261215_temporal_chain_{k}_s42'
        base = read(prior/'results/summary.json')['macro']['base']
        rows[k] = (base, native)
        print(f"{base['auc_percent']:.4f} → {native['auc_percent']:.4f}    "
              f"{100*base['eer']:.4f} → {100*native['eer']:.4f}")
    print('下列差值均为后者减前者，左列 AUC，右列 EER（百分点）')
    compare(rows, [*zip(MAIN, MAIN[1:]), ('pt_rd','hap_rd')])
    print('LGGD 两两比较')
    compare(rows, combinations(GL, 2))


if __name__ == '__main__':
    main()
