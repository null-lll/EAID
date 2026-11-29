"""Independent two-link plant with correlated training excitation and held-out tracking."""
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from dynamics import TorqueModel
from experiment import ridge


def plant(q, v):
    c, s = np.cos(q[..., 1]), np.sin(q[..., 1])
    matrix = np.empty(q.shape[:-1]+(2, 2))
    matrix[..., 0, 0] = 2.7 + 1.2*c
    matrix[..., 0, 1] = matrix[..., 1, 0] = .8 + .6*c
    matrix[..., 1, 1] = .8
    gravity = 4*np.cos(q.sum(axis=-1))
    bias = np.stack((12*np.cos(q[..., 0])+gravity-.6*s*v[..., 1]*(2*v[..., 0]+v[..., 1]),
                     gravity+.6*s*v[..., 0]**2), axis=-1) + .3*v
    return matrix, bias


def ref(t, phase):
    freq = np.array([1.3, 2.1])
    angle = freq*t + np.array([phase, -phase])
    q = .7*np.sin(angle)
    return q, .7*freq*np.cos(angle), -freq**2*q


def track(model, phase):
    dt = .01
    q, v, _ = ref(0., phase)
    errors = []
    for t in np.arange(0, 6, dt):
        goal, rate, accel = ref(t, phase)
        command = accel + 16*(goal-q) + 7*(rate-v)
        mass, bias = plant(q, v)
        if model == 'oracle':
            torque = mass @ command + bias
        elif model == 'pd':
            torque = 16*(goal-q)+7*(rate-v)
        else:
            torque = model.predict(np.r_[q, v, command])[0]
        errors.append((goal-q)**2)
        v += dt*np.linalg.solve(mass, torque.clip(-40, 40)-bias)
        q += dt*v
    return np.sqrt(np.mean(errors))


def run():
    rows = []
    for seed in [11, 23, 37, 53, 71]:
        rng = np.random.default_rng(seed)
        q = rng.uniform(-1.1, 1.1, (512, 2))
        v = rng.normal(size=q.shape)
        a = 2*rng.normal(size=q.shape)
        # In the right half of the workspace, the second joint is weakly excited independently.
        weak = q[:, 0] > 0
        a[weak, 1] = .8*a[weak, 0]+.15*a[weak, 1]
        mass, bias = plant(q, v)
        y = np.einsum('nij,nj->ni', mass, a)+bias+rng.normal(0, .6, size=q.shape)
        x = np.hstack((q, v, a))
        model = TorqueModel(x, seed, anchors=12)
        probe = rng.uniform([0, -1], [1, 1], (512, 2))
        true_mass, _ = plant(probe, np.zeros_like(probe))
        for mode in ['global', 'local', 'isotropic', 'pooled', 'pd', 'oracle']:
            mass_rmse = ''
            controller = mode
            if mode in ['global', 'local', 'isotropic', 'pooled']:
                features = model.features(x, mode)
                model.coef = ridge(features.T@features, features.T@y, .3)
                model.mode = mode
                controller = model
                base = np.hstack((probe, np.zeros((len(probe), 4))))
                columns = []
                for axis in range(2):
                    unit = base.copy()
                    unit[:, 4+axis] = 1
                    columns.append(model.predict(unit)-model.predict(base))
                mass_rmse = np.sqrt(np.mean((np.stack(columns, axis=-1)-true_mass)**2))
            for phase in [.1, 1.4, 2.7]:
                rows.append(dict(seed=seed, model=mode, phase=phase, mass_rmse=mass_rmse,
                                 tracking_rmse_rad=track(controller, phase)))
    dest = Path('results')
    dest.mkdir(exist_ok=True)
    with (dest/'tracking.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
