import unittest

import numpy as np
from sklearn.cluster import KMeans as KMeansSklearn
from sklearn.datasets import load_wine, make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from kmeans import KMeans


class TestKMeans(unittest.TestCase):
    def test_retrouve_des_groupes_bien_separes(self):
        X, y = make_blobs(150, centers=[[0, 0], [10, 10], [-10, 10]], random_state=0)
        self.assertEqual(adjusted_rand_score(y, KMeans(3).fit(X).groupes), 1.0)

    def test_inertie_ne_remonte_jamais(self):
        X = StandardScaler().fit_transform(load_wine().data)
        self.assertTrue((np.diff(KMeans(4).fit(X).historique) <= 1e-9).all())

    def test_meme_inertie_que_scikit_learn(self):
        X = StandardScaler().fit_transform(load_wine().data)
        reference = KMeansSklearn(3, n_init=10, random_state=0).fit(X).inertia_
        self.assertAlmostEqual(KMeans(3).fit(X).inertie, reference, delta=reference * 0.001)


if __name__ == "__main__":
    unittest.main()
