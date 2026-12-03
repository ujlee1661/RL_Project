"""Tables and figures for the semi-synthetic evaluation. Reads results only; selects nothing.

  python scripts/analyze_semisynthetic.py --run results/semisynthetic_v1 --figures docs/semisynthetic/figures
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from rl_trading.experiment import interval

ROOT = Path(__file__).resolve().parents[1]
POLICY_LABEL = dict(baseline='Baseline', oracle='Oracle', estimated10='Est(W=10)',
                    estimated50='Est(W=50)', estimated100='Est(W=100)')
POLICY_COLOR = dict(baseline='#555555', oracle='#7136A8', estimated10='#DB7C1E',
                    estimated50='#237BB5', estimated100='#27966B')
POLICY_STYLE = dict(baseline='-', oracle='-', estimated10='--', estimated50='-.', estimated100=':')
ASSET_LABEL = dict(spx='S&P 500', samsung='Samsung Electronics', synthetic='Synthetic test')
ASSET_COLOR = dict(synthetic='#555555', spx='#257de0', samsung='#f47230')
ASSET_MARK = dict(synthetic='o', spx='s', samsung='^')


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def ci(values):
    m, lo, hi = interval(values)
    return dict(mean=m, ci_low=lo, ci_high=hi)


def seed_values(arr, mask=None):
    """arr (..., seed, window, draw) -> per-seed means over the selected windows and all draws."""
    if mask is not None:
        arr = arr[..., mask, :]
    return arr.mean(axis=(-1, -2))


# --------------------------------------------------------------------------- S1

def s1_tables(run, meta):
    sig, costs, pols, seeds = meta['sigma_ratios'], meta['costs'], meta['policies'], meta['seeds']
    bi = pols.index('baseline')
    cells, paired, overall, overall_paired, sub, vol = [], [], [], [], [], []
    data = {}
    for asset in meta['assets']:
        d = np.load(run/'s1'/f'{asset}.npz')
        windows = read_csv(run/'s1'/f'{asset}_windows.csv')
        data[asset] = (d, windows)
        for ci_, cost in enumerate(costs):
            for pi, p in enumerate(pols):
                per_sigma = []
                for si, s in enumerate(sig):
                    prof = seed_values(d['profit'][si, ci_, pi])
                    per_sigma.append(prof)
                    mse = d['estimate_mse'][si, ci_, pi]
                    cells.append(dict(asset=asset, cost=cost, sigma_ratio=s, policy=p,
                                      **{f'profit_{k}': v for k, v in ci(prof).items()},
                                      real_return_pct=100*float(d['real_profit'][si, ci_, pi].mean()),
                                      trades=float(d['trades'][si, ci_, pi].mean()),
                                      exposure=float(d['exposure'][si, ci_, pi].mean()),
                                      estimate_rmse=float(np.sqrt(np.nanmean(mse))) if not np.isnan(mse).all() else '',
                                      gaussian_bayes_profit=float(d['bayes_profit'][si, ci_].mean()),
                                      gaussian_bayes_real_return_pct=100*float(d['bayes_real_profit'][si, ci_].mean()),
                                      buyhold_profit=float(d['buyhold_profit'][si, ci_].mean()),
                                      buyhold_real_return_pct=100*float(d['buyhold_real_profit'][si, ci_].mean())))
                    if p != 'baseline':
                        gain = prof-seed_values(d['profit'][si, ci_, bi])
                        paired.append(dict(asset=asset, cost=cost, sigma_ratio=s, policy=p, reference='baseline',
                                           **ci(gain)))
                mean_over_sigma = np.mean(per_sigma, axis=0)
                real = d['real_profit'][:, ci_, pi].mean(axis=(0, 2, 3))
                overall.append(dict(asset=asset, cost=cost, policy=p,
                                    **{f'profit_{k}': v for k, v in ci(mean_over_sigma).items()},
                                    **{f'real_return_pct_{k}': 100*v for k, v in ci(real).items()},
                                    trades=float(d['trades'][:, ci_, pi].mean()),
                                    exposure=float(d['exposure'][:, ci_, pi].mean())))
                if p != 'baseline':
                    base = d['profit'][:, ci_, bi].mean(axis=(0, 2, 3))
                    overall_paired.append(dict(asset=asset, cost=cost, policy=p, reference='baseline',
                                               **ci(d['profit'][:, ci_, pi].mean(axis=(0, 2, 3))-base)))
                    labels = np.array([w['subperiod'] for w in windows])
                    scale = np.array([float(w['mean_scale']) for w in windows])
                    cuts = np.quantile(scale, [1/3, 2/3])
                    tercile = np.digitize(scale, cuts)
                    groups = [(k, labels == k) for k in ['gfc_2008', 'covid_2020', 'rates_2022', 'other']]
                    for name, mask in groups:
                        g = (seed_values(d['profit'][:, ci_, pi], mask)-seed_values(d['profit'][:, ci_, bi], mask)).mean(0)
                        sub.append(dict(asset=asset, cost=cost, policy=p, subperiod=name, windows=int(mask.sum()),
                                        **ci(g)))
                    for t, name in enumerate(['low_vol', 'mid_vol', 'high_vol']):
                        mask = tercile == t
                        g = (seed_values(d['profit'][:, ci_, pi], mask)-seed_values(d['profit'][:, ci_, bi], mask)).mean(0)
                        vol.append(dict(asset=asset, cost=cost, policy=p, volatility_tercile=name,
                                        windows=int(mask.sum()), mean_daily_vol_pct=100*float(scale[mask].mean()),
                                        **ci(g)))
    return dict(cells=cells, paired=paired, overall=overall, overall_paired=overall_paired,
                subperiods=sub, volatility_terciles=vol), data


def synthetic_reference():
    rows = read_csv(ROOT/'docs/main_experiment/test/paired.csv')
    out = {}
    for r in rows:
        if float(r['delta']) != 0.:
            continue
        p = r['comparison'].split('-')[0]
        out[(p, float(r['cost']), float(r['sigma_ratio']))] = (float(r['mean']), float(r['ci_low']), float(r['ci_high']))
    overall = {(r['policy'], float(r['cost'])): (float(r['mean_gain']), float(r['ci_low']), float(r['ci_high']))
               for r in read_csv(ROOT/'docs/main_experiment/test/overall_paired.csv') if float(r['delta']) == 0.}
    return out, overall


def comparison_rows(tables, meta):
    syn, syn_overall = synthetic_reference()
    rows = []
    for cost in meta['costs']:
        for p in meta['policies'][1:]:
            m, lo, hi = syn_overall[(p, cost)]
            row = dict(cost=cost, policy=p, synthetic=m, synthetic_low=lo, synthetic_high=hi)
            for r in tables['overall_paired']:
                if r['cost'] == cost and r['policy'] == p:
                    row.update({r['asset']: r['mean'], f"{r['asset']}_low": r['ci_low'], f"{r['asset']}_high": r['ci_high']})
            rows.append(row)
    return rows, syn


# --------------------------------------------------------------------------- figures

def setup_matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    global NullLocator
    from matplotlib.ticker import NullLocator
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e6e6e6', 'grid.linewidth': .6, 'axes.edgecolor': '#999999',
                         'axes.titlesize': 10, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'legend.fontsize': 8, 'legend.frameon': False, 'lines.linewidth': 2})
    return plt


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(folder/f'{name}.{ext}', dpi=160, bbox_inches='tight')


def fig_distribution(plt, run, folder):
    from scipy.stats import norm
    summary = json.loads((run/'data_summary.json').read_text())
    fig, axes = plt.subplots(1, len(summary), figsize=(5*len(summary), 3.4), squeeze=False)
    for ax, asset in zip(axes[0], summary):
        x = np.load(run/'s1'/f'{asset}.npz')['timeline_x'].ravel()
        bins = np.linspace(-9, 9, 73)
        ax.hist(x, bins=bins, density=True, color=ASSET_COLOR[asset], alpha=.55, label='Normalized real change')
        grid = np.linspace(-9, 9, 400)
        ax.plot(grid, norm.pdf(grid), color='#191919', lw=1.5, label='N(0, 1) used in training')
        ax.set_yscale('log')
        ax.set_ylim(1e-5, 1)
        n = summary[asset]['normalized']
        ax.set_title(f"{ASSET_LABEL[asset]}  (std {n['std']:.2f}, excess kurtosis {n['excess_kurtosis']:.1f})")
        ax.set_xlabel('x = r / EWMA volatility')
        ax.set_ylabel('Density (log scale)')
        ax.legend(loc='upper right')
    fig.tight_layout()
    save(fig, folder, 'normalized_return_distribution')
    plt.close(fig)


def fig_timeline(plt, data, meta, folder, sigmas=(0.5, 1.0, 2.0), costs=(0.3, 1.0)):
    pols = meta['policies']
    for asset, (d, _) in data.items():
        dates = np.array(d['timeline_dates'].ravel(), dtype='datetime64[D]')
        scale = d['timeline_scale'].ravel()
        fig, axes = plt.subplots(len(costs), len(sigmas), figsize=(4.4*len(sigmas), 3.2*len(costs)),
                                 sharex=True, squeeze=False)
        for r, cost in enumerate(costs):
            ci_ = meta['costs'].index(cost)
            for col, s in enumerate(sigmas):
                si = meta['sigma_ratios'].index(s)
                ax = axes[r, col]
                hold = 100*np.cumsum(d['timeline_buyhold'][si, ci_].ravel()*scale)
                ax.plot(dates, hold, color='#b0b0b0', lw=1.2, label='Buy & hold')
                bayes = 100*np.cumsum(d['timeline_bayes'][si, ci_].ravel()*scale)
                ax.plot(dates, bayes, color='#191919', lw=1.2, ls='--', label='Gaussian-Bayes')
                for pi, p in enumerate(pols):
                    daily = d['timeline'][si, ci_, pi].mean(0).ravel()*scale
                    ax.plot(dates, 100*np.cumsum(daily), color=POLICY_COLOR[p], ls=POLICY_STYLE[p],
                            lw=1.6, label=POLICY_LABEL[p])
                ax.axhline(0, color='#999999', lw=.7)
                ax.set_title(f'cost {cost:g} x daily vol, noise sigma/tau = {s:g}')
                if col == 0:
                    ax.set_ylabel('Cumulative log return (%)')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=7, bbox_to_anchor=(.5, -.03))
        fig.suptitle(f'{ASSET_LABEL[asset]}: real price path, signal = next-day change + noise '
                     f'(look-ahead by construction, NOT a tradable strategy)\n'
                     f'non-overlapping 100-day episodes chained (flat at each boundary), '
                     f'mean of 5 seeds x {meta["noise_draws"]} noise draws', fontsize=10)
        fig.tight_layout(rect=(0, .04, 1, 1))
        save(fig, folder, f'cumulative_timeline_{asset}')
        plt.close(fig)


def fig_comparison(plt, tables, syn, meta, folder):
    pols = meta['policies'][1:]
    sig = meta['sigma_ratios']
    fig, axes = plt.subplots(2, len(pols), figsize=(3.4*len(pols), 6), sharey='row', squeeze=False)
    for r, cost in enumerate((0.3, 1.0)):
        for col, p in enumerate(pols):
            ax = axes[r, col]
            series = {'synthetic': [syn[(p, cost, s)] for s in sig]}
            for asset in meta['assets']:
                rows = {x['sigma_ratio']: x for x in tables['paired']
                        if x['asset'] == asset and x['cost'] == cost and x['policy'] == p}
                series[asset] = [(rows[s]['mean'], rows[s]['ci_low'], rows[s]['ci_high']) for s in sig]
            for k, (name, vals) in enumerate(series.items()):
                y = np.array([v[0] for v in vals])
                err = np.array([[v[0]-v[1] for v in vals], [v[2]-v[0] for v in vals]])
                xs = np.array(sig)*(1+.06*(k-1))
                ax.errorbar(xs, y, yerr=err, marker=ASSET_MARK[name], ms=5, capsize=2, lw=1.4,
                            color=ASSET_COLOR[name], label=ASSET_LABEL[name])
            ax.axhline(0, color='#191919', lw=.8)
            ax.set_xscale('log')
            ax.set_xticks(sig, [f'{s:g}' for s in sig])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_title(f'{POLICY_LABEL[p]} - Baseline, cost {cost:g}')
            if r == 1:
                ax.set_xlabel('Noise sigma / tau')
            if col == 0:
                ax.set_ylabel('Profit gain per episode (tau units)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .04, 1, 1))
    save(fig, folder, 'semisyn_vs_synthetic_paired')
    plt.close(fig)


def fig_subperiods(plt, tables, meta, folder):
    pols = meta['policies'][1:]
    names = ['gfc_2008', 'covid_2020', 'rates_2022', 'other']
    nice = ['GFC 2008', 'COVID 2020', 'Rates 2022', 'Other']
    fig, axes = plt.subplots(len(meta['assets']), 2, figsize=(10, 3.3*len(meta['assets'])), squeeze=False)
    for r, asset in enumerate(meta['assets']):
        for col, cost in enumerate((0.3, 1.0)):
            ax = axes[r, col]
            width = .8/len(pols)
            for k, p in enumerate(pols):
                rows = {x['subperiod']: x for x in tables['subperiods']
                        if x['asset'] == asset and x['cost'] == cost and x['policy'] == p}
                y = np.array([rows[n]['mean'] for n in names])
                err = np.array([[rows[n]['mean']-rows[n]['ci_low'] for n in names],
                                [rows[n]['ci_high']-rows[n]['mean'] for n in names]])
                ax.bar(np.arange(len(names))+(k-(len(pols)-1)/2)*width, y, width*.9, yerr=err, capsize=2,
                       color=POLICY_COLOR[p], label=POLICY_LABEL[p], error_kw=dict(lw=.8))
            counts = {x['subperiod']: x['windows'] for x in tables['subperiods'] if x['asset'] == asset}
            ax.set_xticks(range(len(names)), [f'{l}\n({counts[n]} windows)' for l, n in zip(nice, names)])
            ax.axhline(0, color='#191919', lw=.8)
            ax.set_title(f'{ASSET_LABEL[asset]}, cost {cost:g}: gain over Baseline (mean over sigma)')
            if col == 0:
                ax.set_ylabel('Profit gain per episode (tau units)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .04, 1, 1))
    save(fig, folder, 'subperiod_gains')
    plt.close(fig)


# --------------------------------------------------------------------------- S2

def s2_tables(run, meta):
    rows = []
    pols = meta['policies']
    for asset in meta['assets']:
        d = np.load(run/'s2'/f'{asset}.npz')
        for i, (a, b) in enumerate(meta['scenarios']):
            for ci_, cost in enumerate(meta['costs']):
                for pi, p in enumerate(pols):
                    row = dict(asset=asset, scenario=f'{a:g}->{b:g}', cost=cost, policy=p)
                    for k in ('profit', 'pre', 'post', 'post20'):
                        v = d[f'episode_{k}'][i, ci_, pi].mean(-1)
                        base = d[f'episode_{k}'][i, ci_, pols.index('baseline')].mean(-1)
                        orc = d[f'episode_{k}'][i, ci_, pols.index('oracle')].mean(-1)
                        row.update({f'{k}_{x}': y for x, y in ci(v).items()})
                        row[f'{k}_minus_baseline'] = float((v-base).mean())
                        row[f'{k}_minus_oracle'] = float((v-orc).mean())
                        row[f'{k}_gaussian_bayes'] = float(d[f'bayes_{k}'][i, ci_].mean())
                    rows.append(row)
    return rows


def fig_s2(plt, run, meta, folder):
    pols, est = meta['policies'], meta['estimated_policies']
    H, sw = 100, meta['switch_step']
    t = np.arange(H)
    for asset in meta['assets']:
        d = np.load(run/'s2'/f'{asset}.npz')
        for cost in (0.3, 1.0):
            ci_ = meta['costs'].index(cost)
            fig, axes = plt.subplots(3, len(meta['scenarios']), figsize=(4.4*len(meta['scenarios']), 8.4),
                                     sharex=True, squeeze=False)
            for col, (a, b) in enumerate(meta['scenarios']):
                truth = np.array([a]*sw+[b]*(H-sw))
                ax = axes[0, col]
                ax.plot(t, truth, color='#7136A8', lw=2, label='True sigma (Oracle input)')
                for k, p in enumerate(est):
                    ax.plot(t, d['sigma_hat'][col, k], color=POLICY_COLOR[p], ls=POLICY_STYLE[p], label=POLICY_LABEL[p])
                ax.set_title(f'sigma/tau {a:g} -> {b:g} at day {sw}')
                ax.set_ylabel('Mean estimated sigma')
                ax = axes[1, col]
                ax.plot(t, np.cumsum(d['ref_step'][col, ci_]), color='#191919', ls='--', lw=1.2, label='Gaussian-Bayes')
                for pi, p in enumerate(pols):
                    ax.plot(t, np.cumsum(d['step_reward'][col, ci_, pi].mean(0)), color=POLICY_COLOR[p],
                            ls=POLICY_STYLE[p], label=POLICY_LABEL[p])
                ax.set_ylabel('Mean cumulative profit (tau)')
                ax = axes[2, col]
                for pi, p in enumerate(pols):
                    ax.plot(t, d['step_exposure'][col, ci_, pi].mean(0), color=POLICY_COLOR[p],
                            ls=POLICY_STYLE[p], label=POLICY_LABEL[p])
                ax.set_ylabel('Share of paths holding a position')
                ax.set_xlabel('Episode day')
                ax.set_ylim(-.02, 1.02)
                for row in axes[:, col]:
                    row.axvline(sw, color='#999999', lw=.8)
            for r in range(3):
                axes[r, 0].legend(loc='best')
            fig.suptitle(f'{ASSET_LABEL[asset]}, cost {cost:g}: reliability switch inside the episode', fontsize=10)
            fig.tight_layout()
            save(fig, folder, f'regime_switch_{asset}_c{cost:g}')
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='results/semisynthetic_v1')
    ap.add_argument('--figures', default='docs/semisynthetic/figures')
    args = ap.parse_args()
    run, folder = ROOT/args.run, ROOT/args.figures
    out = run/'analysis'
    plt = setup_matplotlib()
    results = {}
    if (run/'s1'/'complete.json').exists():
        meta = json.loads((run/'s1'/'meta.json').read_text())
        tables, data = s1_tables(run, meta)
        comp, syn = comparison_rows(tables, meta)
        tables['synthetic_comparison'] = comp
        for name, rows in tables.items():
            write_csv(out/f's1_{name}.csv', rows)
        results['s1'] = dict(meta=meta, **tables,
                             reproduction=json.loads((run/'s1'/'synthetic_reproduction.json').read_text())
                             if (run/'s1'/'synthetic_reproduction.json').exists() else None)
        fig_distribution(plt, run, folder)
        fig_timeline(plt, data, meta, folder)
        fig_comparison(plt, tables, syn, meta, folder)
        fig_subperiods(plt, tables, meta, folder)
    if (run/'s2'/'complete.json').exists():
        meta2 = json.loads((run/'s2'/'meta.json').read_text())
        rows = s2_tables(run, meta2)
        write_csv(out/'s2_summary.csv', rows)
        results['s2'] = dict(meta=meta2, summary=rows)
        fig_s2(plt, run, meta2, folder)
    (out/'results.json').write_text(json.dumps(results, indent=2, default=float)+'\n')
    print(f'Wrote {out} and {folder}')


if __name__ == '__main__':
    main()
