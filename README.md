# `kneed_elbow`

A lightweight wrapper around [scikit-learn's `KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) and [kneed](https://github.com/arvkevi/kneed). Fits K-means across candidate cluster counts, calculates inertia, and uses `KneeLocator` to detect the elbow.

## Example

Install dependencies with `pip install scikit-learn kneed`, then run from the repository root:

```python
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from kneed_elbow.kneed_elbow import kneed_elbow

X, _ = make_blobs(n_samples=300, centers=3, random_state=42)

result = kneed_elbow(X, model=KMeans(random_state=42, n_init=10))
print(result.elbow)  # Suggested cluster count, or None
```

The function returns a `KneeLocator` object, including the detected elbow and inertia curve.
