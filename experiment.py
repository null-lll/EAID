"""Run from the repository directory. All splits, fits and metrics run on CPU."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from dynamics import TorqueModel

OUT = Path('results')
SEEDS = [11, 23, 37, 53, 71]
BUDGETS = [1024, 4096]


def ridge(gram, rhs, penalty):
    system = gram.copy()
    system.flat[::len(system)+1] += penalty
    return solve(system, rhs, assume_a='pos', check_finite=False)


def scores(y, pred, scale):
    return np.sqrt(np.mean(((y-pred)/scale)**2, axis=0))


def split(x, groups, seed):
    def partition(ids, share):
        splitter = GroupShuffleSplit(1, test_size=share, random_state=seed)
        first, second = next(splitter.split(ids, groups=groups[ids]))
        return ids[first], ids[second]
    pool, test = partition(np.arange(len(x)), .2)
    train, valid = partition(pool, .2)
    rng = np.random.default_rng(seed)
    return rng.permutation(train), rng.permutation(valid)[:2048], test


def evaluate(x, y, train, valid, test, seed):
    model = TorqueModel(x[train], seed)
    scale = y[train].std(axis=0)
    accel = np.linalg.norm(x[:, 14:]/model.scale[14:], axis=1)
    tail = accel[test] > np.quantile(accel[train], .9)
    assert tail.any()
    rows = []

    def record(name, pred, param):
        for subset, mask in [('all', np.ones(len(test), bool)), ('tail', tail)]:
            values = scores(y[test][mask], pred[mask], scale)
            rows.append(dict(seed=seed, budget=len(train), model=name, subset=subset,
                             count=int(mask.sum()), mean_nrmse=values.mean(), param=str(param),
                             **{f'joint{i+1}': v for i, v in enumerate(values)}))

    for mode in ['linear', 'global', 'local', 'isotropic', 'pooled']:
        def features(ids):
            if mode == 'linear':
                return np.column_stack((np.ones(len(ids)), (x[ids]-model.mean)/model.scale))
            return model.features(x[ids], mode)
        design, validation = features(train), features(valid)
        gram, rhs = design.T @ design, design.T @ y[train]
        best = np.inf
        for penalty in [.03, .3, 3, 30]:
            coef = ridge(gram, rhs, penalty)
            loss = scores(y[valid], validation @ coef, scale).mean()
            if loss < best:
                best, selected, selected_coef = loss, penalty, coef
        preds = [features(chunk) @ selected_coef for chunk in np.array_split(test, (len(test)//512)+1)]
        record(mode, np.vstack(preds), selected)
        if mode == 'pooled' and len(train) == max(BUDGETS) and seed == SEEDS[0]:
            model.mode, model.coef = mode, selected_coef
            model.save(OUT/'model.npz')
            reloaded = TorqueModel.load(OUT/'model.npz')
            assert np.allclose(reloaded.predict(x[test[:8]]), preds[0][:8])
            sample = x[test[:8]].copy()
            mid = sample.copy()
            mid[:, 14:] = 0
            opposite = sample.copy()
            opposite[:, 14:] *= -1
            assert np.allclose(reloaded.predict(sample)+reloaded.predict(opposite),
                               2*reloaded.predict(mid))

    z = (x-model.mean)/model.scale
    dist = cdist(z[train], z[train], 'sqeuclidean')/z.shape[1]
    vdist = cdist(z[valid], z[train], 'sqeuclidean')/z.shape[1]
    best = np.inf
    intercept = y[train].mean(axis=0)
    for gamma in [.1, .5, 2]:
        kernel, vkernel = np.exp(-gamma*dist), np.exp(-gamma*vdist)
        for penalty in [.001, .03, .3]:
            coef = ridge(kernel, y[train]-intercept, penalty)
            loss = scores(y[valid], vkernel @ coef + intercept, scale).mean()
            if loss < best:
                best, params, best_coef = loss, (gamma, penalty), coef
    preds = []
    for chunk in np.array_split(test, len(test)//512+1):
        kernel = np.exp(-params[0]*cdist(z[chunk], z[train], 'sqeuclidean')/z.shape[1])
        preds.append(kernel @ best_coef + intercept)
    record('rbf', np.vstack(preds), params)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    files = [Path('data')/(name+'.mat') for name in ['sarcos_inv', 'sarcos_inv_test']]
    a, b = [loadmat(f)[f.stem] for f in files]
    assert a.shape == (44484, 28) and b.shape == (4449, 28) and np.isfinite(a).all()
    x, y = a[:, :21], a[:, 21:]
    keys = set(map(tuple, x))
    overlap = sum(tuple(row) in keys for row in b[:, :21])
    cells, groups = np.unique(np.floor(x[:, :3]/.25), axis=0, return_inverse=True)
    audit = dict(train_unique=len(keys), test_overlap=overlap, cells=len(cells),
                 sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (OUT/'audit.json').write_text(json.dumps(audit, indent=2))
    rows = []
    index = {}
    for seed in SEEDS:
        train, valid, test = split(x, groups, seed)
        assert not (set(groups[train]) & set(groups[test]) or set(groups[valid]) & set(groups[test])
                    or set(groups[valid]) & set(groups[train]))
        index.update({f'train_{seed}': train[:max(BUDGETS)], f'valid_{seed}': valid,
                      f'test_{seed}': test})
        for n in BUDGETS:
            assert len(train) >= n
            rows.extend(evaluate(x, y, train[:n], valid, test, seed))
            print(seed, n, flush=True)
    np.savez_compressed(OUT/'indices.npz', **index)
    with (OUT/'scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout='constrained')
    for ax, subset in zip(axes, ['all', 'tail']):
        for name in ['linear', 'rbf', 'global', 'local', 'isotropic', 'pooled']:
            vals = np.array([[r['mean_nrmse'] for r in rows if r['budget'] == n and
                             r['subset'] == subset and r['model'] == name] for n in BUDGETS])
            ax.plot(BUDGETS, vals.mean(axis=1), marker='o', label=name)
        ax.set(xticks=BUDGETS, xlabel='Training observations', title={'all':'Held-out poses',
               'tail':'High acceleration at held-out poses'}[subset])
    axes[0].set_ylabel('Mean joint NRMSE (lower is better)')
    axes[1].legend()
    fig.savefig(OUT/'comparison.png', dpi=180)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
