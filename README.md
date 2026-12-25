# K-means from Scratch

The K-means clustering algorithm written with NumPy, then used to group 178 wines from their chemical composition, without using their real category.

## How it works

1. Pick k starting centers with k-means++ (spread out rather than fully random).
2. Assign each point to its nearest center.
3. Move each center to the mean of its points.
4. Repeat until the centers stop moving. Run this 10 times and keep the best result.

The features are standardized first, because K-means relies on distances.

## Results

| k | Inertia | Silhouette |
|---|---|---|
| 2 | 1659.0 | 0.268 |
| **3** | **1277.9** | **0.285** |
| 4 | 1175.7 | 0.252 |
| 5 | 1106.2 | 0.237 |

The silhouette score selects k = 3, which is the real number of categories. The groups agree closely with them: adjusted Rand index of 0.897, where 1 is a perfect match and 0 is chance. The silhouette values are low, so the groups are close to each other.

![Choice of k](results/choix_k.png)
![Clusters](results/groupes.png)

## How to run it

```bash
pip install -r requirements.txt
python main.py
python test_kmeans.py
```

The tests check that well-separated groups are found, that inertia never increases, and that the result matches scikit-learn's own K-means. scikit-learn is otherwise used only for the dataset, scaling, scores and 2D projection.

## Author

Lina Mbarek, Computer Science student at ISIMG, [LinkedIn](https://www.linkedin.com/in/lina-mbarek-824173386)
