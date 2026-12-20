"""Balanced clustering with weighted min-cost assignment."""

import warnings

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from k_means_constrained.sklearn_import.cluster.k_means_ import (
    KMeans,
    _init_centroids,
    _tolerance,
    _validate_center_shape,
)
from k_means_constrained.sklearn_import.metrics.pairwise import euclidean_distances
from k_means_constrained.sklearn_import.utils.extmath import (
    cartesian,
    row_norms,
    squared_norm,
)
from k_means_constrained.sklearn_import.utils.validation import (
    as_float_array,
    check_array,
    check_is_fitted,
    check_random_state,
)
from ortools.graph.python.min_cost_flow import SimpleMinCostFlow


def _validate_sample_weight(sample_weight, n_samples):
    if sample_weight is None:
        return np.ones(n_samples, dtype=np.float64)

    weights = np.asarray(sample_weight, dtype=np.float64)
    if weights.ndim != 1 or weights.shape[0] != n_samples:
        raise ValueError("sample_weight must be a 1D array with shape (n_samples,)")
    if np.any(weights < 0):
        raise ValueError("sample_weight must be non-negative")
    if float(weights.sum()) <= 0.0:
        raise ValueError("sample_weight must have positive total mass")
    return weights


def _weighted_centers_dense(X, labels, sample_weight, n_clusters):
    centers = np.zeros((n_clusters, X.shape[1]), dtype=np.float64)
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        if not mask.any():
            continue
        cluster_weights = sample_weight[mask]
        weight_sum = float(cluster_weights.sum())
        if weight_sum > 1e-12:
            centers[cluster_id] = np.average(X[mask], axis=0, weights=cluster_weights)
        else:
            centers[cluster_id] = X[mask].mean(axis=0)
    return centers


def _weighted_costs_to_int(cost_matrix, cost_scale):
    max_int = np.iinfo(np.int32).max
    scale = float(cost_scale)
    max_cost = float(cost_matrix.max()) if cost_matrix.size else 0.0
    if max_cost > 0.0 and max_cost * scale > max_int:
        scale = max_int / max_cost
    scaled = np.rint(cost_matrix.reshape(-1) * scale)
    scaled = np.clip(scaled, 0.0, float(max_int))
    return scaled.astype(np.int32)


def weighted_minimum_cost_flow_problem_graph(
    n_samples,
    n_clusters,
    weighted_cost_matrix,
    size_min,
    size_max,
    cost_scale=1000.0,
):
    x_ix = np.arange(n_samples)
    c_dummy_ix = np.arange(x_ix[-1] + 1, x_ix[-1] + 1 + n_clusters)
    c_ix = np.arange(c_dummy_ix[-1] + 1, c_dummy_ix[-1] + 1 + n_clusters)
    art_ix = c_ix[-1] + 1

    edges_x_c_dummy = cartesian([x_ix, c_dummy_ix])
    edges_c_dummy_c = np.stack([c_dummy_ix, c_ix], axis=1)
    edges_c_art = np.stack([c_ix, art_ix * np.ones(n_clusters)], axis=1)
    edges = np.concatenate([edges_x_c_dummy, edges_c_dummy_c, edges_c_art]).astype(
        np.int32
    )

    costs_x_c_dummy = _weighted_costs_to_int(weighted_cost_matrix, cost_scale)
    costs = np.concatenate(
        [costs_x_c_dummy, np.zeros(edges.shape[0] - len(costs_x_c_dummy), dtype=np.int32)]
    )

    capacities_c_dummy_c = size_max * np.ones(n_clusters, dtype=np.int32)
    cap_non = np.int32(n_samples)
    capacities = np.concatenate(
        [
            np.ones(edges_x_c_dummy.shape[0], dtype=np.int32),
            capacities_c_dummy_c,
            cap_non * np.ones(n_clusters, dtype=np.int32),
        ]
    )

    supplies_x = np.ones(n_samples, dtype=np.int32)
    supplies_c = (-1 * size_min * np.ones(n_clusters)).astype(np.int32)
    supplies_art = np.array([-1 * (n_samples - n_clusters * size_min)], dtype=np.int32)
    supplies = np.concatenate(
        [supplies_x, np.zeros(n_clusters, dtype=np.int32), supplies_c, supplies_art]
    )

    return edges, costs, capacities, supplies


def solve_weighted_min_cost_flow_graph(edges, costs, capacities, supplies, n_samples, n_clusters):
    min_cost_flow = SimpleMinCostFlow()
    min_cost_flow.add_arcs_with_capacity_and_unit_cost(
        edges[:, 0], edges[:, 1], capacities, costs
    )
    min_cost_flow.set_nodes_supplies(np.arange(len(supplies)), supplies)

    if min_cost_flow.solve() != min_cost_flow.OPTIMAL:
        raise RuntimeError("There was an issue with the weighted min cost flow input.")

    labels_matrix = np.array(
        [min_cost_flow.flow(i) for i in range(n_samples * n_clusters)]
    ).reshape(n_samples, n_clusters)
    return labels_matrix.argmax(axis=1).astype(np.int32)


def _labels_constrained_weighted(
    X,
    centers,
    sample_weight,
    size_min,
    size_max,
    distances,
    cost_scale=1000.0,
):
    n_samples = X.shape[0]
    n_clusters = centers.shape[0]
    sq_distances = euclidean_distances(X, centers, squared=True)
    weighted_cost_matrix = sq_distances * sample_weight[:, None]
    edges, costs, capacities, supplies = weighted_minimum_cost_flow_problem_graph(
        n_samples,
        n_clusters,
        weighted_cost_matrix,
        size_min,
        size_max,
        cost_scale=cost_scale,
    )
    labels = solve_weighted_min_cost_flow_graph(
        edges,
        costs,
        capacities,
        supplies,
        n_samples=n_samples,
        n_clusters=n_clusters,
    )
    distances[:] = sq_distances[np.arange(n_samples), labels]
    inertia = float(np.dot(sample_weight, distances))
    return labels, inertia


def weighted_kmeans_constrained_single(
    X,
    n_clusters,
    sample_weight=None,
    size_min=None,
    size_max=None,
    max_iter=300,
    init="k-means++",
    verbose=False,
    x_squared_norms=None,
    random_state=None,
    tol=1e-4,
    cost_scale=1000.0,
):
    if sp.issparse(X):
        raise NotImplementedError("Not implemented for sparse X")

    random_state = check_random_state(random_state)
    n_samples = X.shape[0]
    sample_weight = _validate_sample_weight(sample_weight, n_samples)

    best_labels, best_inertia, best_centers = None, None, None
    centers = _init_centroids(
        X, n_clusters, init, random_state=random_state, x_squared_norms=x_squared_norms
    )
    if verbose:
        print("Initialization complete")

    distances = np.zeros(shape=(n_samples,), dtype=X.dtype)

    if size_min is None:
        size_min = 0
    if size_max is None:
        size_max = n_samples

    if not (
        (size_min >= 0)
        and (size_min <= n_samples)
        and (size_max >= 0)
        and (size_max <= n_samples)
    ):
        raise ValueError(
            "size_min and size_max must be a positive number smaller "
            "than the number of data points or `None`"
        )
    if size_max < size_min:
        raise ValueError("size_max must be larger than size_min")
    if size_min * n_clusters > n_samples:
        raise ValueError(
            "The product of size_min and n_clusters cannot exceed the number of samples (X)"
        )
    if size_max * n_clusters < n_samples:
        raise ValueError(
            "The product of size_max and n_clusters must be larger than or equal the number of samples (X)"
        )

    for i in range(max_iter):
        centers_old = centers.copy()
        labels, _ = _labels_constrained_weighted(
            X,
            centers,
            sample_weight,
            size_min,
            size_max,
            distances=distances,
            cost_scale=cost_scale,
        )
        centers = _weighted_centers_dense(X, labels, sample_weight, n_clusters)
        current_sq_distances = np.sum(np.square(X - centers[labels]), axis=1)
        inertia = float(np.dot(sample_weight, current_sq_distances))

        if verbose:
            print(f"Iteration {i:2d}, weighted inertia {inertia:.3f}")

        if best_inertia is None or inertia < best_inertia:
            best_labels = labels.copy()
            best_centers = centers.copy()
            best_inertia = inertia

        center_shift_total = squared_norm(centers_old - centers)
        if center_shift_total <= tol:
            if verbose:
                print(
                    "Converged at iteration %d: center shift %e within tolerance %e"
                    % (i, center_shift_total, tol)
                )
            break

    if center_shift_total > 0:
        best_labels, best_inertia = _labels_constrained_weighted(
            X,
            centers,
            sample_weight,
            size_min,
            size_max,
            distances=distances,
            cost_scale=cost_scale,
        )
        best_centers = centers.copy()

    return best_labels, best_inertia, best_centers, i + 1


def weighted_k_means_constrained(
    X,
    n_clusters,
    sample_weight=None,
    size_min=None,
    size_max=None,
    init="k-means++",
    n_init=10,
    max_iter=300,
    verbose=False,
    tol=1e-4,
    random_state=None,
    copy_x=True,
    n_jobs=1,
    return_n_iter=False,
    cost_scale=1000.0,
):
    if sp.issparse(X):
        raise NotImplementedError("Not implemented for sparse X")
    if n_init <= 0:
        raise ValueError(f"Invalid number of initializations. n_init={n_init} must be bigger than zero.")
    random_state = check_random_state(random_state)
    if max_iter <= 0:
        raise ValueError(
            f"Number of iterations should be a positive number, got {max_iter} instead"
        )

    X = as_float_array(X, copy=copy_x)
    tol = _tolerance(X, tol)
    n_samples = X.shape[0]
    sample_weight = _validate_sample_weight(sample_weight, n_samples)

    if hasattr(init, "__array__"):
        init = check_array(init, dtype=X.dtype.type)
        _validate_center_shape(X, n_clusters, init)
        if n_init != 1:
            warnings.warn(
                "Explicit initial center position passed: performing only one init "
                f"in k-means instead of n_init={n_init}",
                RuntimeWarning,
                stacklevel=2,
            )
            n_init = 1

    if not sp.issparse(X):
        X_mean = X.mean(axis=0)
        X -= X_mean
        if hasattr(init, "__array__"):
            init -= X_mean

    x_squared_norms = row_norms(X, squared=True)
    best_labels, best_inertia, best_centers = None, None, None

    if n_jobs == 1:
        for _ in range(n_init):
            labels, inertia, centers, n_iter_ = weighted_kmeans_constrained_single(
                X,
                n_clusters,
                sample_weight=sample_weight,
                size_min=size_min,
                size_max=size_max,
                max_iter=max_iter,
                init=init,
                verbose=verbose,
                tol=tol,
                x_squared_norms=x_squared_norms,
                random_state=random_state,
                cost_scale=cost_scale,
            )
            if best_inertia is None or inertia < best_inertia:
                best_labels = labels.copy()
                best_centers = centers.copy()
                best_inertia = inertia
                best_n_iter = n_iter_
    else:
        seeds = random_state.randint(np.iinfo(np.int32).max, size=n_init)
        results = Parallel(n_jobs=n_jobs, verbose=0)(
            delayed(weighted_kmeans_constrained_single)(
                X,
                n_clusters,
                sample_weight=sample_weight,
                size_min=size_min,
                size_max=size_max,
                max_iter=max_iter,
                init=init,
                verbose=verbose,
                tol=tol,
                x_squared_norms=x_squared_norms,
                random_state=seed,
                cost_scale=cost_scale,
            )
            for seed in seeds
        )
        labels, inertia, centers, n_iters = zip(*results)
        best = np.argmin(inertia)
        best_labels = labels[best]
        best_inertia = inertia[best]
        best_centers = centers[best]
        best_n_iter = n_iters[best]

    if not sp.issparse(X):
        if not copy_x:
            X += X_mean
        best_centers += X_mean

    if return_n_iter:
        return best_centers, best_labels, best_inertia, best_n_iter
    return best_centers, best_labels, best_inertia


class WeightedKMeansConstrained(KMeans):
    def __init__(
        self,
        n_clusters=8,
        size_min=None,
        size_max=None,
        init="k-means++",
        n_init=10,
        max_iter=300,
        tol=1e-4,
        verbose=False,
        random_state=None,
        copy_x=True,
        n_jobs=1,
        cost_scale=1000.0,
    ):
        self.size_min = size_min
        self.size_max = size_max
        self.cost_scale = cost_scale
        super().__init__(
            n_clusters=n_clusters,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            random_state=random_state,
            copy_x=copy_x,
            n_jobs=n_jobs,
        )

    def fit(self, X, y=None, sample_weight=None):
        if sp.issparse(X):
            raise NotImplementedError("Not implemented for sparse X")

        random_state = check_random_state(self.random_state)
        X = self._check_fit_data(X)
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = (
            weighted_k_means_constrained(
                X,
                n_clusters=self.n_clusters,
                sample_weight=sample_weight,
                size_min=self.size_min,
                size_max=self.size_max,
                init=self.init,
                n_init=self.n_init,
                max_iter=self.max_iter,
                verbose=self.verbose,
                tol=self.tol,
                random_state=random_state,
                copy_x=self.copy_x,
                n_jobs=self.n_jobs,
                return_n_iter=True,
                cost_scale=self.cost_scale,
            )
        )
        return self

    def predict(self, X, size_min="init", size_max="init", sample_weight=None):
        if sp.issparse(X):
            raise NotImplementedError("Not implemented for sparse X")

        if size_min == "init":
            size_min = self.size_min
        if size_max == "init":
            size_max = self.size_max

        n_clusters = self.n_clusters
        n_samples = X.shape[0]
        check_is_fitted(self, "cluster_centers_")
        X = self._check_test_data(X)
        sample_weight = _validate_sample_weight(sample_weight, n_samples)
        distances = np.zeros(shape=(n_samples,), dtype=X.dtype)

        if size_min is None:
            size_min = 0
        if size_max is None:
            size_max = n_samples

        if not (
            (size_min >= 0)
            and (size_min <= n_samples)
            and (size_max >= 0)
            and (size_max <= n_samples)
        ):
            raise ValueError(
                "size_min and size_max must be a positive number smaller "
                "than the number of data points or `None`"
            )
        if size_max < size_min:
            raise ValueError("size_max must be larger than size_min")
        if size_min * n_clusters > n_samples:
            raise ValueError(
                "The product of size_min and n_clusters cannot exceed the number of samples (X)"
            )

        labels, _ = _labels_constrained_weighted(
            X,
            self.cluster_centers_,
            sample_weight,
            size_min,
            size_max,
            distances=distances,
            cost_scale=self.cost_scale,
        )
        return labels

    def fit_predict(self, X, y=None, sample_weight=None):
        return self.fit(X, y=y, sample_weight=sample_weight).labels_
