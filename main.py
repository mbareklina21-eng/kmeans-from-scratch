"""Regroupe des vins selon leur composition chimique, sans utiliser leur catégorie.

Usage : python main.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # enregistre les graphiques sans ouvrir de fenêtre
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from kmeans import KMeans

RESULTATS = Path(__file__).parent / "results"


def main():
    RESULTATS.mkdir(exist_ok=True)
    vins = load_wine()
    X = StandardScaler().fit_transform(vins.data)
    print(f"{X.shape[0]} vins, {X.shape[1]} mesures chimiques\n")

    modeles = {k: KMeans(k).fit(X) for k in range(2, 9)}
    silhouettes = {k: silhouette_score(X, m.groupes) for k, m in modeles.items()}
    print(" k   inertie   silhouette")
    for k, m in modeles.items():
        print(f"{k:2d}   {m.inertie:7.1f}   {silhouettes[k]:.3f}")

    k = max(silhouettes, key=silhouettes.get)
    groupes = modeles[k].groupes
    print(f"\nk retenu : {k}")
    # Les vraies catégories ne servent qu'à vérifier le résultat, à la fin
    print(f"Accord avec les vraies catégories (ARI) : {adjusted_rand_score(vins.target, groupes):.3f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(list(modeles), [m.inertie for m in modeles.values()], marker="o")
    a.set(title="Méthode du coude", xlabel="k", ylabel="Inertie")
    b.plot(list(silhouettes), list(silhouettes.values()), marker="o")
    b.axvline(k, color="red", linestyle="--", label=f"k retenu = {k}")
    b.set(title="Score de silhouette", xlabel="k", ylabel="Silhouette moyenne")
    b.legend()
    fig.savefig(RESULTATS / "choix_k.png", dpi=130, bbox_inches="tight")

    # ACP : 13 dimensions ramenées à 2, uniquement pour l'affichage
    points = PCA(2).fit_transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, couleurs, titre in zip(axes, (groupes, vins.target), ("Groupes trouvés", "Vraies catégories")):
        ax.scatter(points[:, 0], points[:, 1], c=couleurs, cmap="viridis", s=22)
        ax.set(title=titre, xlabel="Composante 1", ylabel="Composante 2")
    fig.savefig(RESULTATS / "groupes.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
