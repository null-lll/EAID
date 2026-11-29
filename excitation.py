"""Factorial test of the inertia identification mechanism with fresh simulation seeds."""
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from dynamics import TorqueModel
from experiment import ridge
from tracking import plant
import matplotlib.pyplot as plt


def run():
    rows = []
    for seed in range(100, 120):
        rng = np.random.default_rng(seed)
        q = rng.uniform(-1.1, 1.1, (512, 2))
        v = rng.normal(size=q.shape)
        base_accel = 2*rng.normal(size=q.shape)
        noise = rng.normal(size=q.shape)
        probe = rng.uniform([0, -1], [1, 1], (512, 2))
        mass, bias = plant(q, v)
        true_mass, _ = plant(probe, np.zeros_like(probe))
        base = np.column_stack((probe, np.zeros((len(probe), 4))))
        for independent_scale in [.05, .15, .5, 1.]:
            a = base_accel.copy()
            weak = q[:, 0] > 0
            a[weak, 1] = .8*a[weak, 0]+independent_scale*base_accel[weak, 1]
            x = np.column_stack((q, v, a))
            model = TorqueModel(x, seed, anchors=12)
            truth = np.einsum('nij,nj->ni', mass, a)+bias
            for mode in ['local', 'isotropic', 'pooled']:
                design = model.features(x, mode)
                changes = []
                for axis in range(2):
                    unit = base.copy()
                    unit[:, 4+axis] = 1
                    changes.append(model.features(unit, mode)-model.features(base, mode))
                for sigma in [.1, .6]:
                    coef = ridge(design.T @ design, design.T @ (truth+sigma*noise), .3)
                    estimated = np.stack([diff @ coef for diff in changes], axis=-1)
                    rows.append(dict(seed=seed, independent_scale=independent_scale,
                                     torque_noise=sigma, model=mode,
                                     mass_rmse=np.sqrt(np.mean((estimated-true_mass)**2))))
    dest = Path('results')
    dest.mkdir(exist_ok=True)
    with (dest/'excitation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4), layout='constrained')
    levels = [.05, .15, .5, 1.]
    for ax, sigma in zip(axes, [.1, .6]):
        for mode in ['local', 'isotropic', 'pooled']:
            samples = np.array([[r['mass_rmse'] for r in rows if r['model'] == mode and
                                 r['torque_noise'] == sigma and r['independent_scale'] == level]
                                for level in levels])
            ax.plot(levels, samples.mean(axis=1), marker='o', label=mode)
        ax.set(title=f'Torque noise SD = {sigma}', xlabel='Independent excitation scale')
    axes[0].set_ylabel('Mean inertia matrix RMSE')
    axes[1].legend()
    fig.savefig(dest/'excitation.png', dpi=180)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
