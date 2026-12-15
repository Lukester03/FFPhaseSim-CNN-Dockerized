import json
import sys
from pathlib import Path

import pandas as pd


def headroom_report(d, gains, dithers, metric='steady'):
    """Best single SPGD setting vs the best setting per condition, for one scenario.
    Settings are chosen on even-numbered sequences and scored on odd-numbered ones,
    so sequence-to-sequence noise can't inflate the headroom (the winner's curse)."""
    cond, setting = ['r500', 'wind_scale', 'phi'], ['gain', 'dither']
    pick  = d[d.seq % 2 == 0].groupby(cond + setting)[metric].mean().reset_index()
    score = d[d.seq % 2 == 1].groupby(cond + setting)[metric].mean()
    g_fix = pick.groupby(setting)[metric].mean().idxmax()             # best single setting
    best = pick.loc[pick.groupby(cond)[metric].idxmax()]              # best setting per condition
    best_score = score.loc[[tuple(r) for r in best[cond + setting].to_numpy()]].droplevel(setting)
    fixed_score = score.xs(g_fix, level=setting)
    gap = best_score - fixed_score
    print(f"  best single setting: gain {g_fix[0]:g}, dither {g_fix[1]:g} -> {fixed_score.mean():.3f}")
    print(f"  best per condition: {best_score.mean():.3f}   headroom: {gap.mean():.4f}")
    print("  headroom by photon rate:", gap.groupby(level='phi').mean().round(4).to_dict())
    print("  headroom by r500:", gap.groupby(level='r500').mean().round(4).to_dict())
    print("  headroom by wind scale:", gap.groupby(level='wind_scale').mean().round(4).to_dict())
    edge = (best['gain'].isin([min(gains), max(gains)]) |
            best['dither'].isin([min(dithers), max(dithers)]))
    print(f"  best setting on the grid edge in {int(edge.sum())} of {len(best)} conditions")
    return gap


def best_maps(d, metric='steady'):
    """Which gain and dither win in each condition (all sequences, descriptive only)."""
    cond = ['r500', 'wind_scale', 'phi']
    m = d.groupby(cond + ['gain', 'dither'])[metric].mean().reset_index()
    best = m.loc[m.groupby(cond)[metric].idxmax()]
    for col in ('gain', 'dither'):
        print(f"  best {col} (rows: r500, wind scale; columns: photons/s)")
        table = best.pivot_table(index=['r500', 'wind_scale'], columns='phi', values=col)
        print('    ' + table.to_string().replace('\n', '\n    '))
    sel = d.merge(best[cond + ['gain', 'dither']])
    print("  largest |u| at the best settings, by photon rate:",
          sel.groupby('phi')['u_max'].max().round(1).to_dict())


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    show_maps = '--maps' in sys.argv[2:]
    df = pd.read_csv(path)
    gains, dithers = sorted(df['gain'].unique()), sorted(df['dither'].unique())
    metrics = [m for m in ('early', 'steady', 'full') if m in df.columns]

    cfg_path = path.parent / 'trace_config.json'
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        t_steps = int(round(cfg['T'] / cfg['dtc'])) + 1
        print(f"traces: {path.parent} | {t_steps} steps of {cfg['dtc'] * 1e3:g} ms "
              f"({cfg['T'] * 1e3:.1f} ms) | {df['scenario'].nunique()} scenarios x "
              f"{df['phi'].nunique()} photon rates x {len(gains) * len(dithers)} gain/dither settings per trace")
    settings_path = path.with_name(path.stem + '_settings.json')
    if settings_path.exists():
        settings = json.loads(settings_path.read_text())
        print("scenarios (each overrides base_hw):")
        for name, sc in settings['scenarios'].items():
            print(f"  {name}: {sc}")

    for sc_name, d in df.groupby('scenario', sort=False):
        for metric in metrics:
            print(f"\n== {sc_name}" + (f": {metric}" if len(metrics) > 1 else "") + " ==")
            headroom_report(d, gains, dithers, metric)
        print(f"  resets per channel per second (mean): {d['reset_rate'].mean():.1f}   "
              f"largest |u|: {d['u_max'].max():.1f} rad")
        if show_maps:
            best_maps(d)


if input("hi") == "hi":
    main()