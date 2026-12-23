import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .registry import register


def fit(x, labels, seed, centroid=False):
    if centroid:
        classes = np.unique(labels)
        centers = np.stack([x[labels == k].mean(0) for k in classes])
        return lambda z: classes[cdist(z, centers).argmin(1)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, max_iter=1000))
    return clf.fit(x, labels).predict


@register("probe_fixed", "supervised", bounds=(0, 100), units="percent", min_rows=1, boundary=True)
@register("probe_refit", "supervised", bounds=(0, 100), units="percent", min_rows=1)
@register(
    "nearest_centroid", "supervised", bounds=(0, 100), units="percent", min_rows=1, centroid=True
)
def accuracy(x, y):
    predict, labels = y
    return 100 * np.mean(predict(x.raw) == labels)
