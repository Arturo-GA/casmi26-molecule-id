"""Exercise unmodified NPLinker IOKR math on a tiny explicitly synthetic fixture."""

import json
from pathlib import Path

import numpy as np

from upstream.iokr_opt import InputOutputKernelRegression, project_candidates_opt


class Fixture:
    """Two paired training objects and a separate query kernel vector."""

    data_size = 2
    gram = np.array([[1.0, 0.15], [0.15, 1.0]])
    fingerprints = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    query = np.array([0.95, 0.15])

    def get_kernel_matrix(self, indices):
        return self.gram[np.ix_(indices, indices)]

    def get_latent_vectors(self, indices):
        return self.get_latent_vectors_vec(indices)

    def get_latent_vectors_vec(self, indices):
        return self.fingerprints[list(indices)]

    def kernel_product_set(self, index, indices):
        assert index == self.data_size
        return self.query[list(indices)]


if __name__ == '__main__':
    data = Fixture()
    model = InputOutputKernelRegression(data)
    model.set_training_indices(_lambda=0.001)
    model.fit()
    novel = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    assert all(not np.array_equal(candidate, train) for candidate in novel for train in data.fingerprints)
    latent, kernels, basis, gamma = model.get_data_for_candidate_ranking(data.data_size)
    actual, _ = project_candidates_opt(data.data_size, novel, latent, kernels, basis, gamma)
    coefficients = np.linalg.solve(data.gram + 0.001 * np.eye(data.data_size), data.query)
    output_kernel = np.exp(-gamma * np.sum((novel[:, None, :] - data.fingerprints[None, :, :]) ** 2, axis=2))
    expected = output_kernel @ coefficients
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(model.rank_candidates_opt(data.data_size, novel), [0, 1])
    receipt = {'scope': 'synthetic Gram and fingerprints; no experimental query or chemistry scores',
               'novel_candidate_fingerprints': novel.tolist(), 'scores': list(actual), 'rank_indices': [0, 1],
               'maximum_absolute_difference_from_direct_solution': float(np.max(np.abs(expected - actual)))}
    (Path(__file__).parent / 'synthetic_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
