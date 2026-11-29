"""Pose-dependent effective inertia with excitation-aware partial pooling."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans


def bias_features(z):
    q, v, _ = np.hsplit(z, 3)
    i, j = np.triu_indices(v.shape[1])
    return np.column_stack((np.ones(len(z)), q, v, np.tanh(3*v), v[:, i]*v[:, j]))


class TorqueModel:
    def __init__(self, x, seed, anchors=24):
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1e-8)
        z = (x-self.mean)/self.scale
        q, v, a = np.hsplit(z, 3)
        self.centers = KMeans(anchors, n_init=3, random_state=seed).fit(q).cluster_centers_
        distances = cdist(q, self.centers, 'sqeuclidean')
        self.width = max(np.median(np.sort(distances, axis=1)[:, 2]), 1e-6)
        weights = self.weights(q)
        nuisance = np.column_stack((np.ones(len(q)), q, v))
        filters = []
        for w in weights.T:
            design = nuisance * np.sqrt(w[:, None])
            target = a * np.sqrt(w[:, None])
            residual = target - design @ np.linalg.lstsq(design, target, rcond=1e-8)[0]
            # Information (sum, not mean) measures both sample support and diversity.
            eigenvalues, axes = np.linalg.eigh(residual.T @ residual)
            gain = eigenvalues.clip(0)/(eigenvalues.clip(0)+20.)
            filters.append((axes * gain) @ axes.T)
        self.filters = np.array(filters)

    def weights(self, q):
        logits = -cdist(q, self.centers, 'sqeuclidean') / self.width
        weights = np.exp(logits-logits.max(axis=1, keepdims=True))
        return weights/weights.sum(axis=1, keepdims=True)

    def features(self, x, mode):
        z = (x-self.mean)/self.scale
        q, _, a = np.hsplit(z, 3)
        weights = self.weights(q)
        bias = (weights[:, :, None]*bias_features(z)[:, None, :]).reshape(len(x), -1)
        if mode == 'global':
            return np.column_stack((bias, a))
        if mode == 'pooled':
            local = np.einsum('ni,kij->nkj', a, self.filters)
        elif mode == 'isotropic':
            # Preserve each anchor's mean gain, discard its directional information.
            strength = np.trace(self.filters, axis1=1, axis2=2)/a.shape[1]
            local = a[:, None, :]*strength[None, :, None]
        elif mode == 'local':
            local = a[:, None, :]
        else:
            raise ValueError(mode)
        return np.column_stack((bias, a, (local*weights[:, :, None]).reshape(len(x), -1)))

    def predict(self, x):
        return self.features(np.atleast_2d(x), self.mode) @ self.coef

    def save(self, filename):
        np.savez_compressed(filename, **vars(self))

    @classmethod
    def load(cls, filename):
        obj = cls.__new__(cls)
        with np.load(filename, allow_pickle=False) as data:
            vars(obj).update({key: data[key] for key in data.files})
        obj.mode = str(obj.mode)
        return obj
