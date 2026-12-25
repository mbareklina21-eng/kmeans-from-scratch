"""K-means écrit avec NumPy, sans utiliser l'implémentation de scikit-learn."""
import numpy as np


class KMeans:
    def __init__(self, k, essais=10, max_iter=300, seed=42):
        self.k = k
        self.essais = essais      # plusieurs départs, car le résultat dépend de l'initialisation
        self.max_iter = max_iter
        self.seed = seed

    @staticmethod
    def _distances(X, centres):
        """Distance au carré entre chaque point (ligne) et chaque centre (colonne)."""
        return ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)

    def _initialiser(self, X, rng):
        """k-means++ : un point éloigné des centres déjà choisis a plus de chances d'être tiré."""
        centres = [X[rng.integers(len(X))]]
        while len(centres) < self.k:
            d = self._distances(X, np.array(centres)).min(axis=1)
            centres.append(X[rng.choice(len(X), p=d / d.sum())])
        return np.array(centres)

    def _un_essai(self, X, rng):
        centres = self._initialiser(X, rng)
        historique = []
        for _ in range(self.max_iter):
            # 1. chaque point rejoint le centre le plus proche
            d = self._distances(X, centres)
            groupes = d.argmin(axis=1)
            historique.append(d.min(axis=1).sum())
            # 2. chaque centre devient la moyenne de ses points (il ne bouge pas si le groupe est vide)
            nouveaux = np.array([
                X[groupes == j].mean(axis=0) if (groupes == j).any() else centres[j]
                for j in range(self.k)
            ])
            if np.allclose(nouveaux, centres):
                break
            centres = nouveaux
        return historique[-1], groupes, centres, historique

    def fit(self, X):
        """Garde l'essai qui a la plus petite inertie (somme des distances au carré)."""
        rng = np.random.default_rng(self.seed)
        resultats = [self._un_essai(X, rng) for _ in range(self.essais)]
        self.inertie, self.groupes, self.centres, self.historique = min(resultats, key=lambda r: r[0])
        return self
