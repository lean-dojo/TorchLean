"""Reference values for the classical-model tests under ``TorchLeanTest/Models``.

Each section computes the inputs of one model's test from a fixed NumPy seed, then the values the
test expects, with scikit-learn, PyTorch or NumPy, and prints both as Lean literals. The tests
embed the printed values with a comment that names this script, the library versions and the seed.
It needs NumPy, scikit-learn and PyTorch; nothing is downloaded and nothing listens on a port.
Name the sections to print, all of them by default: linear, logistic, svm, knn, naive_bayes,
trees, pca, gmm, hmm, hopfield and classifier.

    python3 scripts/checks/classical_reference.py [section ...]
"""

import itertools
import sys
from fractions import Fraction

import numpy as np
import sklearn
import torch
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import polynomial_kernel, rbf_kernel
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def lean(value):
    """A float, or a nested list of floats, as a Lean literal that parses to the same double."""
    if isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim > 0):
        return "[" + ", ".join(lean(v) for v in value) + "]"
    return repr(float(value))


def show(name, value):
    print(f"  {name} := {lean(value)}")


def versions():
    print(f"-- numpy {np.__version__}, scikit-learn {sklearn.__version__}, torch {torch.__version__}")


def linear():
    """Linear regression, ridge, lasso, elastic net, polynomial features, RidgeRegression1D."""
    print("== linear (numpy.random.default_rng(0)) ==")
    rng = np.random.default_rng(0)
    # Eight rows over three features, rounded to two decimals so the literals are exact decimals.
    # The third true coefficient is zero, which lasso recovers exactly.
    X = np.round(rng.normal(size=(8, 3)), 2)
    y = np.round(X @ np.array([1.5, -2.0, 0.0]) + 0.3 + 0.1 * rng.normal(size=8), 2)
    show("input", X)
    show("target", y)

    # A fixed model away from the optimum, for values and gradients.
    w0 = np.array([0.5, -1.0, 2.0])
    b0 = 0.25
    l1, l2 = 0.2, 0.1
    pred = X @ w0 + b0
    mse = np.mean((pred - y) ** 2)
    show("predictions", pred)
    show("mse", mse)
    show("l1Norm", np.sum(np.abs(w0)))
    show("l2Norm", np.sum(w0 * w0))
    show("objective", mse + l1 * np.sum(np.abs(w0)) + l2 * np.sum(w0 * w0))
    show("rSquared", r2_score(y, pred))

    # PyTorch autograd of the same objective in float64, for every argument.
    t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for k, v in [("w", w0), ("b", b0), ("X", X), ("y", y), ("l1", l1), ("l2", l2)]}
    objective = (torch.mean((t["X"] @ t["w"] + t["b"] - t["y"]) ** 2)
                 + t["l1"] * t["w"].abs().sum() + t["l2"] * (t["w"] * t["w"]).sum())
    objective.backward()
    for k in ["w", "b", "X", "y", "l1", "l2"]:
        show(f"torchGrad_{k}", t[k].grad.numpy())

    # One torch.optim.SGD step of nn.Linear(3, 1) on the mean squared error at lr 0.1.
    layer = torch.nn.Linear(3, 1, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(w0).unsqueeze(0))
        layer.bias.copy_(torch.tensor([b0]))
    sgd = torch.optim.SGD(layer.parameters(), lr=0.1)
    loss = torch.nn.functional.mse_loss(layer(torch.tensor(X)).squeeze(1), torch.tensor(y))
    sgd.zero_grad()
    loss.backward()
    sgd.step()
    show("sgdWeight", layer.weight.detach().numpy()[0])
    show("sgdBias", layer.bias.detach().numpy()[0])

    # The minimizers, with sklearn's alpha mapped as the docstrings of LinearRegression.lean say.
    fit = LinearRegression().fit(X, y)
    show("olsWeight", fit.coef_)
    show("olsBias", fit.intercept_)
    show("olsMse", np.mean((fit.predict(X) - y) ** 2))
    ridge = Ridge(alpha=0.8, tol=1e-14).fit(X, y)  # lambda = alpha / n = 0.1
    show("ridgeWeight", ridge.coef_)
    show("ridgeBias", ridge.intercept_)
    lasso = Lasso(alpha=0.1, tol=1e-14, max_iter=10**6).fit(X, y)  # lambda = 2 alpha = 0.2
    show("lassoWeight", lasso.coef_)
    show("lassoBias", lasso.intercept_)
    enet = ElasticNet(alpha=0.1, l1_ratio=0.5, tol=1e-14, max_iter=10**6).fit(X, y)
    show("elasticNetWeight", enet.coef_)  # ours at alpha = 0.15, l1_ratio = 2/3
    show("elasticNetBias", enet.intercept_)
    # Our objectives at those minimizers, the floors that training approaches.
    def objective_at(fitted, l1, l2):
        w = fitted.coef_
        return np.mean((X @ w + fitted.intercept_ - y) ** 2) + l1 * np.abs(w).sum() + l2 * w @ w
    show("ridgeObjective", objective_at(ridge, 0.0, 0.1))
    show("lassoObjective", objective_at(lasso, 0.2, 0.0))
    show("elasticNetObjective", objective_at(enet, 0.1, 0.05))

    # Polynomial features: NumPy's column powers, every coordinate at power one, then two, ...
    x = np.array([-1.5, 0.0, 0.5])
    show("powers", np.concatenate([x ** k for k in (1, 2, 3)]))
    # The derivatives of w . features(x) + b in each coordinate, first and second.
    w = np.array([0.5, -1.0, 2.0, 0.25, 1.5, -0.75, 1.0, -2.0, 0.5])
    wk = w.reshape(3, 3)
    show("powerGradient", sum(wk[k] * (k + 1) * x ** k for k in range(3)))
    show("powerCurvature", sum(wk[k] * (k + 1) * k * x ** (k - 1) for k in range(1, 3)))
    # A noiseless quadratic on nine points; least squares on [x, x^2] recovers it exactly.
    xs = np.linspace(-1, 1, 9)
    ys = 1 - 2 * xs + 3 * xs ** 2
    show("quadraticTarget", ys)
    coef, *_ = np.linalg.lstsq(np.stack([xs, xs ** 2, np.ones(9)], 1), ys, rcond=None)
    show("quadraticFit", coef)

    # RidgeRegression1D's sample: the closed form in float32 and its bits, as the guide prints.
    xt = torch.tensor([1.0, 3.0])
    yt = torch.tensor([2.0, 4.0])
    w_hat = (xt @ yt) / (xt @ xt + 1.0 * 2.0)
    print(f"  ridge1DBits := {w_hat.view(torch.int32).item()}")


def logistic():
    """Logistic regression: logits, probabilities, the summed BCE, its gradients and the MLE."""
    print("== logistic (numpy.random.default_rng(4)) ==")
    rng = np.random.default_rng(4)
    # Twelve rows over two features with labels drawn from a logistic model, so the classes overlap,
    # the maximum-likelihood fit is finite, and it explains more than half of the initial loss.
    X = np.round(rng.normal(size=(12, 2)), 2)
    y = (rng.random(12) < 1 / (1 + np.exp(-(X @ np.array([4.0, -3.0]) + 0.5)))).astype(float)
    show("input", X)
    show("target", y)

    # A fixed model, for values and gradients.
    w0, b0 = np.array([1.0, -2.0]), 0.25
    t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for k, v in [("w", w0), ("b", b0), ("X", X), ("y", y)]}
    z = t["X"] @ t["w"] + t["b"]
    loss = torch.nn.BCEWithLogitsLoss(reduction="sum")(z, t["y"])
    loss.backward()
    show("logits", z.detach().numpy())
    show("probabilities", torch.sigmoid(z).detach().numpy())
    show("loss", loss.item())
    for k in ["w", "b", "X", "y"]:
        show(f"torchGrad_{k}", t[k].grad.numpy())

    # A confidently correct logit: the residual is -sigmoid(-40), which BCEWithLogitsLoss's backward
    # pass, sigmoid(z) - y, rounds to zero.
    z40 = torch.tensor([40.0], dtype=torch.float64, requires_grad=True)
    torch.nn.BCEWithLogitsLoss(reduction="sum")(z40, torch.ones(1, dtype=torch.float64)).backward()
    show("tailResidual", -1 / (1 + np.exp(40.0)))
    show("torchTailResidual", z40.grad.numpy()[0])
    # Two rows with the same feature and opposite labels: the gradient is 2 sigmoid(z) - 1.
    show("balancedGradient", np.tanh(1e-3 / 2))

    # scikit-learn's maximum-likelihood fit, without a penalty, and its summed loss.
    fit = LogisticRegression(penalty=None, tol=1e-14, max_iter=10**6).fit(X, y)
    zf = X @ fit.coef_[0] + fit.intercept_[0]
    show("mleWeight", fit.coef_[0])
    show("mleIntercept", fit.intercept_[0])
    show("mleLoss", np.sum(np.logaddexp(0, zf) - y * zf))
    show("mleAccuracy", fit.score(X, y))
    show("initialLoss", 12 * np.log(2))


def svm_objective(lam, u, v, scores, y):
    """Our SVM objective: the penalty sum((lam * (u / 2)) * v) plus the mean hinge."""
    return np.sum((lam * (u / 2)) * v) + np.mean(np.maximum(1 - scores * y, 0))


def svm_descend(features, gram, y, lam, lr, steps):
    """Full-batch subgradient descent from zero with relu'(0) = 0, as SVM.fit and
    SVM.KernelMachine.fit run it: features @ w + b scores, and the penalty's gradient lam * gram @ w
    (gram is the identity for the linear SVM). Returns the parameters, the objectives and the
    smallest distance of a margin from the kink after the first step."""
    n = len(y)
    w, b = np.zeros(features.shape[1]), 0.0
    history, closest = [svm_objective(lam, w, gram @ w, features @ w + b, y)], np.inf
    for step in range(steps):
        slack = 1 - (features @ w + b) * y
        if step > 0:
            closest = min(closest, np.abs(slack).min())
        g = -np.where(slack > 0, y, 0.0) / n
        w, b = w - lr * (lam * (gram @ w) + features.T @ g), b - lr * g.sum()
        history.append(svm_objective(lam, w, gram @ w, features @ w + b, y))
    return w, b, np.array(history), closest


def svm():
    """Linear and kernel SVMs: objectives, tape gradients, kernels, and SVC's optimum."""
    print("== svm, linear (numpy.random.default_rng(5)) ==")
    rng = np.random.default_rng(5)
    # Ten rows over two features, separable by the line x0 - 2 x1 + 0.3 = 0 with margin 0.65.
    X = np.round(rng.normal(size=(10, 2)), 2)
    y = np.where(X @ np.array([1.0, -2.0]) + 0.3 > 0, 1.0, -1.0)
    show("input", X)
    show("target", y)
    C, n = 10.0, 10
    lam = 1 / (C * n)

    # A fixed model, for values and gradients, whose margins are all at least 0.02 from the kink.
    w0, b0 = np.array([0.5, -1.0]), 0.1
    print(f"  -- distance of the margins at the fixed model from 1: "
          f"{np.abs(1 - (X @ w0 + b0) * y).min()}")
    t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for k, v in [("w", w0), ("b", b0), ("X", X), ("y", y), ("lam", lam)]}
    scores = t["X"] @ t["w"] + t["b"]
    objective = ((t["lam"] * (t["w"] / 2)) * t["w"]).sum() + torch.relu(1 - scores * t["y"]).mean()
    objective.backward()
    show("scores", scores.detach().numpy())
    show("objective", objective.item())
    for k in ["w", "b", "X", "y", "lam"]:
        show(f"torchGrad_{k}", t[k].grad.numpy())

    # scikit-learn's SVC optimum, our objective there, and the margins its support vectors have.
    fit = SVC(kernel="linear", C=C, tol=1e-12).fit(X, y)
    w, b = fit.coef_[0], fit.intercept_[0]
    margins = (X @ w + b) * y
    show("svcWeight", w)
    show("svcBias", b)
    show("svcObjective", svm_objective(lam, w, w, X @ w + b, y))
    show("svcMargins", margins)
    print(f"  svcSupport := {sorted(fit.support_.tolist())}")
    print(f"  heuristicSupport := {[i if abs(m - 1) < 0.1 else n for i, m in enumerate(margins)]}")
    show("zeroAccuracy", np.mean(y == -1))
    w, b, history, closest = svm_descend(X, np.eye(2), y, lam, 0.3, 300)
    print(f"  -- 300 steps at lr 0.3: objective {history[-1]}, largest rise "
          f"{np.max(np.diff(history))}, closest margin to the kink {closest}, accuracy "
          f"{np.mean(np.where(X @ w + b > 0, 1, -1) == y)}")

    print("== svm, kernels ==")
    x, z = X[0], X[1]
    show("x", x)
    show("z", z)
    # scikit-learn takes degrees from 1; degree 0 is the constant 1.
    for degree in range(1, 4):
        show(f"polynomial{degree}", polynomial_kernel([x], [z], degree=degree, gamma=1, coef0=0.5)[0, 0])
    show("rbf", rbf_kernel([x], [z], gamma=0.7)[0, 0])
    # Derivatives of the cubic polynomial kernel in x, z and c, and of the RBF kernel in x, z and
    # gamma, from PyTorch's float64 autograd.
    tx, tz = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (x, z))
    tc = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    torch.pow(tx @ tz + tc, 3).backward()
    show("polynomialGrad_x", tx.grad.numpy())
    show("polynomialGrad_z", tz.grad.numpy())
    show("polynomialGrad_c", tc.grad.numpy())
    tx, tz = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (x, z))
    tg = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    torch.exp(-tg * ((tx - tz) ** 2).sum()).backward()
    show("rbfGrad_x", tx.grad.numpy())
    show("rbfGrad_z", tz.grad.numpy())
    show("rbfGrad_gamma", tg.grad.numpy())
    # The overflow branch: at x = 2^514, z = -2^514 the squared distance 2^1030 overflows, and with
    # gamma = 2^-1031 the weighted square (gamma d) d is exactly 1/2, so the kernel is exp(-1/2).
    show("rbfOverflow", np.exp(-0.5))

    print("== svm, kernel machine (numpy.random.default_rng(6)) ==")
    rng = np.random.default_rng(6)
    # Twelve rows in four clusters of three around (+-1, +-1), labelled by the sign of x0 x1: the
    # XOR problem, which no hyperplane separates.
    centers = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]], float).repeat(3, 0)
    X = np.round(centers + 0.3 * rng.normal(size=(12, 2)), 2)
    y = np.where(X[:, 0] * X[:, 1] > 0, 1.0, -1.0)
    show("input", X)
    show("target", y)
    C, n = 10.0, 12
    lam = 1 / (C * n)
    K = rbf_kernel(X, X, gamma=1.0)
    show("gram", K)

    # A fixed machine, for values and gradients, with three rows inside the margin and every margin
    # at least 0.01 from the kink.
    a0, b0 = 0.5 * y, 0.1
    print(f"  -- distance of the margins at the fixed machine from 1: "
          f"{np.abs(1 - (K @ a0 + b0) * y).min()}")
    t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for k, v in [("a", a0), ("b", b0), ("K", K), ("y", y), ("lam", lam)]}
    product = t["K"] @ t["a"]
    objective = (((t["lam"] * (t["a"] / 2)) * product).sum()
                 + torch.relu(1 - (product + t["b"]) * t["y"]).mean())
    objective.backward()
    scores = (product + t["b"]).detach().numpy()
    show("scores", scores)
    print(f"  -- rows inside the margin: {np.flatnonzero(scores * y < 1).tolist()}")
    show("objective", objective.item())
    for k in ["a", "b", "K", "y", "lam"]:
        show(f"torchGrad_{k}", t[k].grad.numpy())
    # The same objective as a function of the training rows and gamma, through PyTorch's own Gram
    # matrix exp(-gamma sum (x_i - x_j)^2).
    tX = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    tg = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    gram = torch.exp(-tg * ((tX[:, None, :] - tX[None, :, :]) ** 2).sum(-1))
    product = gram @ torch.tensor(a0)
    objective = (((lam * (torch.tensor(a0) / 2)) * product).sum()
                 + torch.relu(1 - (product + b0) * torch.tensor(y)).mean())
    objective.backward()
    show("torchGrad_input", tX.grad.numpy())
    show("torchGrad_gamma", tg.grad.numpy())

    # SVC's optimum with the RBF kernel at gamma 1 and the polynomial kernel (x.z + 1)^2, with its
    # dual coefficients scattered over the rows, and our objective there.
    for name, kernel, gram, steps, lr in [
            ("rbf", dict(kernel="rbf", gamma=1.0), K, 300, 0.3),
            ("polynomial", dict(kernel="poly", degree=2, gamma=1.0, coef0=1.0),
             polynomial_kernel(X, X, degree=2, gamma=1.0, coef0=1.0), 300, 0.01)]:
        fit = SVC(C=C, tol=1e-12, **kernel).fit(X, y)
        a = np.zeros(n)
        a[fit.support_] = fit.dual_coef_[0]
        b = fit.intercept_[0]
        show(f"{name}SvcObjective", svm_objective(lam, a, gram @ a, gram @ a + b, y))
        print(f"  -- SVC decision values vs K a + b: "
              f"{np.abs(fit.decision_function(X) - (gram @ a + b)).max()}")
        a, b, history, closest = svm_descend(gram, gram, y, lam, lr, steps)
        grid = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)
        cross = rbf_kernel(grid, X, gamma=1.0) if name == "rbf" else polynomial_kernel(
            grid, X, degree=2, gamma=1.0, coef0=1.0)
        print(f"  -- {steps} steps at lr {lr}: objective {history[-1]}, closest margin to the kink "
              f"{closest}, accuracy {np.mean(np.where(gram @ a + b > 0, 1, -1) == y)}, "
              f"labels of the corners {np.where(cross @ a + b > 0, 1, -1)}")


def knn():
    """k-nearest neighbors: scikit-learn's classifier and regressor, and PyTorch's derivative of
    the distance-weighted prediction in the query."""
    print("== knn (numpy.random.default_rng(7)) ==")
    rng = np.random.default_rng(7)
    # Thirty training rows in three clusters of ten, and twelve held-out queries drawn the same
    # way, rounded to two decimals; the regression target is a noisy plane.
    centers = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.7]])
    X = np.round(centers.repeat(10, 0) + 0.6 * rng.normal(size=(30, 2)), 2)
    labels = np.arange(3).repeat(10)
    order = rng.permutation(30)
    X, labels = X[order], labels[order]
    targets = np.round(X @ np.array([1.0, 2.0]) + 0.1 * rng.normal(size=30), 2)
    query_labels = rng.integers(0, 3, size=12)
    Q = np.round(centers[query_labels] + 0.6 * rng.normal(size=(12, 2)), 2)
    show("points", X)
    print(f"  labels := {labels.tolist()}")
    show("targets", targets)
    show("queries", Q)
    print(f"  queryLabels := {query_labels.tolist()}")
    # The held-out squared error of the constant prediction, the mean training target.
    show("meanTargetError", np.mean((targets.mean() - Q @ np.array([1.0, 2.0])) ** 2))

    metrics = {"euclidean": lambda a, b: np.sqrt(((a - b) ** 2).sum(-1)),
               "manhattan": lambda a, b: np.abs(a - b).sum(-1)}
    for name, distance in metrics.items():
        d = distance(Q[:, None, :], X[None, :, :])
        ranked = np.sort(d, axis=1)
        # Neither the k-th neighbor nor a vote is tied, so scikit-learn's order on equal distances
        # and its smallest-label rule on equal votes do not enter.
        gaps = {k: float((ranked[:, k] - ranked[:, k - 1]).min()) for k in (1, 4, 5)}
        assert min(gaps.values()) > 1e-6, (name, gaps)
        print(f"  -- {name}: smallest gap after the k-th neighbor {gaps}")
        # The k-d tree computes each distance from the differences, as Tensor.dist
        # does, where brute force expands the square and loses a few ulps.
        for k in (1, 5):
            fit = KNeighborsClassifier(n_neighbors=k, metric=name, algorithm="kd_tree").fit(
                X, labels)
            proba = fit.predict_proba(Q)
            assert all(np.sort(p)[-1] > np.sort(p)[-2] for p in proba), (name, k)
            print(f"  {name}Labels{k} := {fit.predict(Q).tolist()}")
            show(f"{name}Share{k}", proba.max(1))
            print(f"  -- held-out accuracy {np.mean(fit.predict(Q) == query_labels)}, training "
                  f"accuracy {fit.score(X, labels)}")
        for weights in ("uniform", "distance"):
            fit = KNeighborsRegressor(n_neighbors=4, weights=weights, metric=name,
                                      algorithm="kd_tree").fit(X, targets)
            show(f"{name}{weights.capitalize()}", fit.predict(Q))
            # The held-out squared error against the noiseless plane.
            plane = Q @ np.array([1.0, 2.0])
            show(f"{name}{weights.capitalize()}Error", np.mean((fit.predict(Q) - plane) ** 2))

    # PyTorch's derivative of the distance-weighted prediction in the query, at each query, over
    # its four nearest neighbors. A query at a training row is an exact match, without one.
    d = metrics["euclidean"](Q[:, None, :], X[None, :, :])
    print(f"  -- exact matches (query, row): {np.argwhere(d == 0).tolist()}")
    nearest = np.argsort(d, axis=1)[:, :4]
    def weighted(q, idx):
        w = 1 / np.sqrt(((q - X[idx]) ** 2).sum(-1))
        return (w * targets[idx]).sum() / w.sum()
    rows, error = [], 0.0
    for q, idx in zip(Q, nearest):
        if (q == X).all(1).any():
            continue
        tq = torch.tensor(q, dtype=torch.float64, requires_grad=True)
        w = 1 / torch.sqrt(((tq - torch.tensor(X[idx])) ** 2).sum(-1))
        ((w * torch.tensor(targets[idx])).sum() / w.sum()).backward()
        rows.append(tq.grad.numpy())
        for j, e in enumerate(np.eye(2)):
            central = (weighted(q + 1e-6 * e, idx) - weighted(q - 1e-6 * e, idx)) / 2e-6
            error = max(error, abs(central - rows[-1][j]))
    show("distanceGradient", np.array(rows))
    print(f"  -- central differences at step 1e-6 are within {error} of PyTorch")

    # Past the range of squares: at distances 2^-1000 and 2^-999 the inverse-distance weights
    # 2^1000 and 2^999 times the targets 2^40 and 2^42 overflow, and the weighted mean is 2^41.
    # scikit-learn squares the differences, which underflow to zero, so it sees two exact matches
    # and returns their mean 2.5 * 2^40.
    tiny = np.array([[2.0 ** -1000], [2.0 ** -999]])
    fit = KNeighborsRegressor(n_neighbors=2, weights="distance").fit(tiny, [2.0 ** 40, 2.0 ** 42])
    print(f"  -- scikit-learn at 2^-1000, 2^-999: {fit.predict([[0.0]])[0] / 2.0 ** 40} * 2^40")


def naive_bayes():
    """Multinomial naive Bayes: scikit-learn's MultinomialNB(alpha=1) with TorchLean's smoothed
    class prior (count + 1) / (N + classes) passed as class_prior."""
    print("== naive_bayes (numpy.random.default_rng(8)) ==")
    rng = np.random.default_rng(8)
    # Three classes over six words, each class with its own word distribution, twelve training
    # documents of four to seven words and six held-out documents.
    words = ["ball", "goal", "vote", "law", "cell", "gene"]
    classes = ["sport", "politics", "science"]
    word_probs = np.array([[0.4, 0.4, 0.05, 0.05, 0.05, 0.05],
                           [0.05, 0.05, 0.4, 0.4, 0.05, 0.05],
                           [0.05, 0.05, 0.05, 0.05, 0.4, 0.4]])

    def draw(n):
        docs = []
        for _ in range(n):
            c = rng.integers(3)
            docs.append((list(rng.choice(words, size=rng.integers(4, 8), p=word_probs[c])),
                         classes[c]))
        return docs

    train, held = draw(12), draw(6)
    for name, docs in [("training", train), ("heldOut", held)]:
        print(f"  {name} := #[" + ",\n    ".join(
            "{ features := #[" + ", ".join(f'"{w}"' for w in d) + f'], label := "{c}" }}'
            for d, c in docs) + "]")
    # The vocabulary is the training words, so every held-out word must occur in training.
    vocab = sorted({w for d, _ in train for w in d})
    assert all(w in vocab for d, _ in held for w in d)

    def counts(docs):
        return np.array([[d.count(w) for w in vocab] for d, _ in docs], float)

    X, y = counts(train), [c for _, c in train]
    order = sorted(set(y))  # scikit-learn's class order
    n_class = np.array([y.count(c) for c in order], float)
    prior = (n_class + 1) / (len(y) + len(order))
    fit = MultinomialNB(alpha=1.0, class_prior=prior).fit(X, y)
    print(f"  -- vocabulary {vocab}, class order {order}, smoothed prior {prior.tolist()}")
    for name, docs in [("training", train), ("heldOut", held)]:
        Xd = counts(docs)
        jll = fit.predict_joint_log_proba(Xd)
        show(f"{name}Scores", jll)
        print(f"  {name}Predictions := #[" + ", ".join(f'"{c}"' for c in fit.predict(Xd)) + "]")
        log_proba = fit.predict_log_proba(Xd)
        target = [order.index(c) for _, c in docs]
        show(f"{name}NegLogLikelihood", -log_proba[np.arange(len(docs)), target].sum())
        print(f"  -- {name} accuracy {np.mean(fit.predict(Xd) == np.array([c for _, c in docs]))}")
    # Before any document is seen, every class has probability 1/3 for every document.
    show("uninformed", len(train) * np.log(3))


def left_sum(xs):
    """A sum taken left to right from zero, as `Array.foldl` takes it."""
    s = 0.0
    for x in xs:
        s += x
    return s


def tree_sse(ys):
    """`DecisionTree.sse`: squared deviations from the mean, each sum taken left to right."""
    if not ys:
        return 0.0
    mu = left_sum(ys) / len(ys)
    return left_sum((y - mu) * (y - mu) for y in ys)


def tree_mean(ys):
    """`DecisionTree.meanOrZero`: the mean target of a leaf under `Criterion.squaredError`."""
    return left_sum(ys) / len(ys)


def gini_weighted(ys):
    """`DecisionTree.giniWeighted`: the rational (n^2 - sum_c c^2) / n, rounded once."""
    n = len(ys)
    return float(Fraction(n * n - sum(ys.count(c) ** 2 for c in set(ys)), n)) if ys else 0.0


def majority(ys):
    """`DecisionTree.majorityLabel`: the most frequent label, the first one on ties."""
    best = ys[0]
    for c in dict.fromkeys(ys):
        if ys.count(c) > ys.count(best):
            best = c
    return best


def cart(X, y, rows, depth, impurity, leaf, margins, features=None, node=0):
    """TorchLean's greedy CART as preorder nodes: thresholds are observed values, `x > t` goes
    right, the first strictly best split in feature then row order wins, and a node splits only
    when that strictly lowers its impurity. Node `node` searches `features(node)`, every feature by
    default, and its children are `2 node + 1` and `2 node + 2`. At every impure node that
    searches, `margins` gets the gap from the best score to the best score of a different
    partition, and the parent's decrease."""
    ys = [y[i] for i in rows]
    if depth == 0:
        return [("leaf", leaf(ys))]
    best, scores = None, {}
    for f in (range(X.shape[1]) if features is None else features(node)):
        for t in [X[i, f] for i in rows]:
            left = tuple(i for i in rows if not X[i, f] > t)
            right = tuple(i for i in rows if X[i, f] > t)
            if not left or not right:
                continue
            score = impurity([y[i] for i in left]) + impurity([y[i] for i in right])
            scores.setdefault(frozenset((left, right)), score)
            if best is None or best[0] > score:
                best = (score, f, t, left, right)
    if best is None:
        return [("leaf", leaf(ys))]
    score, f, t, left, right = best
    parent = impurity(ys)
    if parent > 0:
        others = [v for part, v in scores.items() if part != frozenset((left, right))]
        margins.append((min(others, default=np.inf) - score, parent - score))
    if not parent > score:
        return [("leaf", leaf(ys))]
    return ([("split", f, t)]
            + cart(X, y, list(left), depth - 1, impurity, leaf, margins, features, 2 * node + 1)
            + cart(X, y, list(right), depth - 1, impurity, leaf, margins, features, 2 * node + 2))


def sklearn_nodes(model, X, classes=None):
    """A fitted scikit-learn tree as preorder nodes with TorchLean's thresholds: the largest value
    of the node's rows at or below scikit-learn's midpoint, which splits the rows the same way."""
    tree = model.tree_
    paths = model.decision_path(X.astype(np.float32)).toarray().astype(bool)
    nodes = []

    def visit(node):
        if tree.children_left[node] < 0:
            if classes is None:
                nodes.append(("leaf", tree.value[node][0][0]))
            else:
                counts = tree.value[node][0]
                assert np.sum(counts == counts.max()) == 1, "a tied leaf"
                nodes.append(("leaf", classes[int(np.argmax(counts))]))
            return
        f = tree.feature[node]
        values = X[paths[:, node], f]
        nodes.append(("split", int(f), values[values <= tree.threshold[node]].max()))
        visit(tree.children_left[node])
        visit(tree.children_right[node])

    visit(0)
    return nodes


def same_nodes(a, b, tol):
    return len(a) == len(b) and all(
        u[0] == v[0] and (u[1:] == v[1:] if u[0] == "split" or tol is None
                          else abs(u[1] - v[1]) <= tol)
        for u, v in zip(a, b))


def check_margins(margins, gap):
    for other, decrease in margins:
        assert other > gap and decrease > gap, f"a near tie: {other}, {decrease}"


def show_nodes(name, nodes):
    def one(node):
        if node[0] == "split":
            return f".split {node[1]} ({float(node[2])!r})"
        return f'.leaf "{node[1]}"' if isinstance(node[1], str) else f".leaf ({float(node[1])!r})"
    print(f"  {name} := #[" + ", ".join(one(n) for n in nodes) + "]")


def show_labels(name, labels):
    print(f"  {name} := #[" + ", ".join(f'"{c}"' for c in labels) + "]")


def tree_predict(nodes, x):
    """TorchLean's forward pass over preorder nodes."""
    def size(i):
        if nodes[i][0] == "leaf":
            return 1
        left = size(i + 1)
        return 1 + left + size(i + 1 + left)

    i = 0
    while nodes[i][0] == "split":
        _, f, t = nodes[i]
        i = i + 1 + size(i + 1) if x[f] > t else i + 1
    return nodes[i][1]


MASK64 = (1 << 64) - 1


def splitmix64(x):
    """`TorchLean.Random.splitmix64`, one SplitMix64 step on a 64-bit word."""
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def key_of(seed, counter):
    """`TorchLean.Random.keyOf`: SplitMix64 of `seed + counter * counterStep` modulo 2^64."""
    return splitmix64((seed + counter * 0xD1B54A32D192ED03) & MASK64)


def sample_nat(key, index, denom):
    """`TorchLean.Random.sampleNat`."""
    return splitmix64((key + index) & MASK64) % denom


def bootstrap_indices(seed, tree, batch):
    """`TorchLean.RandomForest.bootstrapIndices`: `batch` draws with replacement for one tree."""
    key = key_of(seed, 2 * tree)
    return [sample_nat(key, i, batch) for i in range(batch)]


def permutation(key, n, count):
    """`TorchLean.Random.permutation`, the first `count` positions of a partial Fisher-Yates."""
    indices = list(range(n))
    for i in range(min(count, n)):
        j = i + sample_nat(key, i, n - i)
        indices[i], indices[j] = indices[j], indices[i]
    return indices[:min(count, n)]


def sample_features(seed, tree, node, n, count):
    """`TorchLean.RandomForest.sampleFeatures`: the sorted candidate features of one node."""
    return sorted(permutation(key_of(key_of(seed, 2 * tree + 1), node), n, count))


def show_ints(name, value):
    """A nested list of naturals as a Lean array literal."""
    def one(v):
        return "#[" + ", ".join(one(u) for u in v) + "]" if isinstance(v, list) else str(int(v))
    print(f"  {name} := {one(value)}")


def trees():
    """CART regression and classification trees against scikit-learn's DecisionTreeRegressor and
    DecisionTreeClassifier, least-squares boosting against GradientBoostingRegressor, and random
    forests whose trees are scikit-learn's trees on TorchLean's bootstrap samples. Each fit is also
    run through TorchLean's rules in `cart`, which must give scikit-learn's trees, with no near tie
    between different partitions and no near-zero decrease at a split."""
    print("== trees (numpy.random.default_rng(9), numpy.random.default_rng(14)) ==")
    rng = np.random.default_rng(9)
    # Sixteen rows over two features with a smooth target, rounded to two decimals.
    X = np.round(rng.uniform(-2, 2, size=(16, 2)), 2)
    y = np.round(np.sin(1.5 * X[:, 0]) + 0.5 * X[:, 1] + 0.1 * rng.normal(size=16), 2)
    show("input", X)
    show("target", y)
    show("variance", np.mean((y - y.mean()) ** 2))
    for depth in (1, 2, 3):
        margins = []
        ours = cart(X, list(y), list(range(16)), depth, tree_sse, tree_mean, margins)
        check_margins(margins, 1e-9)
        fit = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, y)
        nodes = sklearn_nodes(fit, X)
        assert same_nodes(ours, nodes, 1e-14)
        show_nodes(f"regressionTree{depth}", nodes)
        show(f"regressionMse{depth}", np.mean((y - fit.predict(X.astype(np.float32))) ** 2))
    show("regressionPredictions", fit.predict(X.astype(np.float32)))

    # Three classes in axis-aligned regions, three training labels changed to the next class.
    rng = np.random.default_rng(14)
    Z = np.round(rng.uniform(-2, 2, size=(36, 2)), 2)
    labels = np.where(Z[:, 0] < -0.6, "a", np.where(Z[:, 1] > 0.4, "b", "c"))
    for i in rng.choice(24, size=3, replace=False):
        labels[i] = {"a": "b", "b": "c", "c": "a"}[labels[i]]
    train, held = list(labels[:24]), list(labels[24:])
    show("classInput", Z[:24])
    show_labels("classLabels", train)
    show("heldOutInput", Z[24:])
    show_labels("heldOutLabels", held)
    margins = []
    ours = cart(Z[:24], train, list(range(24)), 3, gini_weighted, majority, margins)
    check_margins(margins, 1e-9)
    fit = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=0).fit(Z[:24], train)
    nodes = sklearn_nodes(fit, Z[:24], list(fit.classes_))
    assert same_nodes(ours, nodes, None)
    show_nodes("classifierTree", nodes)
    for name, rows, target in [("Training", Z[:24], train), ("HeldOut", Z[24:], held)]:
        predicted = list(fit.predict(rows.astype(np.float32)))
        # TorchLean's observed thresholds label the rows as scikit-learn's midpoints do.
        assert predicted == [tree_predict(ours, x) for x in rows]
        show_labels(f"classifier{name}", predicted)
        print(f"  -- {name} accuracy {np.mean(np.array(predicted) == np.array(target))}")

    # Least-squares boosting of depth-2 trees on the regression data, from the target mean.
    lr, stages = 0.3, 12
    fit = GradientBoostingRegressor(n_estimators=stages, learning_rate=lr, max_depth=2,
                                    criterion="squared_error", random_state=0).fit(X, y)
    show("boostInit", fit.init_.constant_[0][0])
    prediction = np.full(16, left_sum(y) / 16)
    staged = list(fit.staged_predict(X.astype(np.float32)))
    margins, splits = [], np.zeros(2)
    for m in range(stages):
        ours = cart(X, list(y - prediction), list(range(16)), 2, tree_sse, tree_mean, margins)
        nodes = sklearn_nodes(fit.estimators_[m, 0], X)
        assert same_nodes(ours, nodes, 1e-12)
        if m == 0:
            show_nodes("boostFirstTree", nodes)
        for node in nodes:
            if node[0] == "split":
                splits[node[1]] += 1
        prediction = prediction + lr * np.array([tree_predict(ours, x) for x in X])
        assert np.max(np.abs(prediction - staged[m])) < 1e-12
    check_margins(margins, 1e-9)
    show("boostLosses", [np.mean((y - fit.init_.constant_[0][0]) ** 2)]
         + [np.mean((y - p) ** 2) for p in staged])
    show("boostPredictions", staged[-1])
    show("boostImportance", splits / splits.sum())

    # Forests: tree t is fitted to the rows `bootstrap_indices(seed, t, batch)` draws. A tree's
    # prediction follows scikit-learn's nodes with TorchLean's observed thresholds, and a row out of
    # its bootstrap sample can fall between the two, so scikit-learn's own `predict` is not used.
    # The first and third outputs of Vigna's SplitMix64 from the state 0, whose state 2 * gamma
    # wraps modulo 2^64: `python/torchlean/_artifact.py` writes the first as a constant.
    assert splitmix64(0) == 0xE220A8397B1DCDAF
    assert splitmix64(2 * 0x9E3779B97F4A7C15 & MASK64) == 0x06C45D188009454F
    seed, count, margins, predictions, disagree = 1, 5, [], np.zeros(16), 0
    show_ints("forestBootstrap0", bootstrap_indices(seed, 0, 16))
    show_ints("permutationOfFive", permutation(key_of(seed, 1), 5, 5))
    for t in range(count):
        rows = bootstrap_indices(seed, t, 16)
        ours = cart(X[rows], list(y[rows]), list(range(16)), 2, tree_sse, tree_mean, margins)
        fit = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X[rows], y[rows])
        nodes = sklearn_nodes(fit, X[rows])
        assert same_nodes(ours, nodes, 1e-14)
        show_nodes(f"forestTree{t}", nodes)
        tree = np.array([tree_predict(nodes, x) for x in X])
        disagree += int(np.sum(tree != fit.predict(X.astype(np.float32))))
        predictions = predictions + tree
    check_margins(margins, 1e-9)
    predictions = predictions / count
    show("forestPredictions", predictions)
    show("forestMse", np.mean((y - predictions) ** 2))
    print(f"  -- scikit-learn's predict differs from the observed thresholds at {disagree} "
          "tree rows")

    # The same forest with one sampled candidate feature at each node, through `cart` alone.
    margins, predictions = [], np.zeros(16)
    show_ints("sampledFeatures", [[sample_features(seed, t, k, 2, 1) for k in range(7)]
                                  for t in range(count)])
    for t in range(count):
        rows = bootstrap_indices(seed, t, 16)
        ours = cart(X[rows], list(y[rows]), list(range(16)), 2, tree_sse, tree_mean, margins,
                    lambda node, t=t: sample_features(seed, t, node, 2, 1))
        predictions = predictions + np.array([tree_predict(ours, x) for x in X])
    check_margins(margins, 1e-9)
    predictions = predictions / count
    show("sampledPredictions", predictions)
    show("sampledMse", np.mean((y - predictions) ** 2))

    # A classification forest votes with its trees, each vote counting once and a tie going to the
    # label of the earliest tree among the tied, TorchLean's rule.
    seed, margins, votes = 10, [], []
    for t in range(count):
        rows = bootstrap_indices(seed, t, 24)
        labels = [train[i] for i in rows]
        ours = cart(Z[:24][rows], labels, list(range(24)), 3, gini_weighted, majority, margins)
        fit = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=0)
        fit.fit(Z[:24][rows], labels)
        nodes = sklearn_nodes(fit, Z[:24][rows], list(fit.classes_))
        assert same_nodes(ours, nodes, None)
        show_nodes(f"voteTree{t}", nodes)
        votes.append([tree_predict(nodes, x) for x in Z])
    check_margins(margins, 1e-9)
    voted = [majority([v[i] for v in votes]) for i in range(36)]
    for name, rows, target in [("Training", range(24), train), ("HeldOut", range(24, 36), held)]:
        show_labels(f"vote{name}", [voted[i] for i in rows])
        accuracy = np.mean(np.array([voted[i] for i in rows]) == np.array(target))
        print(f"  -- {name} accuracy {accuracy}")


def pca_error(components, mean, x):
    """`PCA.squaredError`: the squared norm of `x` minus its reconstruction from `components`."""
    residual = x - ((x - mean) @ components.T) @ components - mean
    return torch.sum(residual * residual)


def pca():
    """PCA: the leading component, transforms, tape gradients and descent on the error."""
    print("== pca (numpy.random.default_rng(15)) ==")
    rng = np.random.default_rng(15)
    # Ten rows over three features along (2, 1, -0.5) plus noise of scale 0.3: the leading
    # component explains 98% of the variance and the second eigenvalue is 1.5% of the first, so
    # power iteration converges to machine precision in a few dozen steps.
    z = rng.normal(size=(10, 1))
    X = np.round(z @ np.array([[2.0, 1.0, -0.5]]) + 0.3 * rng.normal(size=(10, 3))
                 + np.array([1.0, -0.5, 0.2]), 2)
    show("input", X)
    full = PCA(n_components=3).fit(X)
    show("mean", full.mean_)
    show("explainedVariances", full.explained_variance_)
    # scikit-learn fixes each sign by its largest coordinate; that of the first component is its
    # first, positive, so it is also `fitLeadingComponent`'s.
    assert full.components_[0][0] > 0
    show("components", full.components_)
    show("leadingTransform", full.transform(X)[:, 0])
    one = PCA(n_components=1).fit(X)
    show("leadingInverse", one.inverse_transform(one.transform(X)))
    residual = X - one.inverse_transform(one.transform(X))
    errors = np.sum(residual * residual, axis=1)
    show("leadingErrors", errors)
    show("leadingTotalError", np.sum(errors))
    show("residualVarianceTimesNine", 9 * np.sum(full.explained_variance_[1:]))
    show("totalVarianceTimesNine", 9 * np.sum(full.explained_variance_))
    two = PCA(n_components=2).fit(X)
    show("twoTransform", two.transform(X))
    show("twoCumulative", np.cumsum(two.explained_variance_))

    # A fixed model of two components away from any fit, for gradients.
    C0 = np.array([[0.6, 0.3, -0.2], [0.1, -0.5, 0.7]])
    mu0 = np.array([0.9, -0.4, 0.3])
    g = np.array([0.7, -1.3])
    t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for k, v in [("C", C0), ("mu", mu0), ("x", X[0])]}
    error = pca_error(t["C"], t["mu"], t["x"])
    error.backward()
    show("fixedError", error.item())
    for k in ["C", "mu", "x"]:
        show(f"torchGrad_{k}", t[k].grad.numpy())
    t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for k, v in [("C", C0), ("mu", mu0), ("x", X[0])]}
    projection = t["C"] @ (t["x"] - t["mu"])
    show("fixedProjection", projection.detach().numpy())
    (projection @ torch.tensor(g)).backward()
    for k in ["C", "mu", "x"]:
        show(f"torchProjectGrad_{k}", t[k].grad.numpy())

    # Gradient descent on the mean reconstruction error of one component, the mean fixed at the
    # data mean, 300 steps at lr 0.02 from a seeded start, with PyTorch's float64 gradients. The
    # Hessian at the optimum has its largest eigenvalue near 4 * 7.0, so lr 0.02 is stable; at
    # 0.05 the iterates oscillate.
    c0 = 0.5 * rng.normal(size=(1, 3))
    show("descentStart", c0)
    c = torch.tensor(c0, dtype=torch.float64, requires_grad=True)
    rows = torch.tensor(X)
    mean = torch.tensor(full.mean_)
    losses = []
    for _ in range(300):
        loss = sum(pca_error(c, mean, row) for row in rows) / 10
        losses.append(loss.item())
        c.grad = None
        loss.backward()
        with torch.no_grad():
            c -= 0.02 * c.grad
    losses.append((sum(pca_error(c, mean, row) for row in rows) / 10).item())
    show("descentLosses", [losses[0], losses[-1]])
    show("descentMaxRise", max(np.diff(losses)))
    show("descentEnd", c.detach().numpy())
    distance = np.abs(c.detach().numpy()[0] + full.components_[0]).max()
    print(f"  -- distance to -components[0]: {distance}")
    show("descentOptimum", 9 / 10 * np.sum(full.explained_variance_[1:]))

def gmm_model(weights, means, covariances):
    """A scikit-learn `GaussianMixture` with the given parameters and TorchLean's jitter `1e-6`."""
    model = GaussianMixture(n_components=len(weights), covariance_type="full", reg_covar=1e-6)
    model.weights_ = np.array(weights, dtype=float)
    model.means_ = np.array(means, dtype=float)
    model.covariances_ = np.array(covariances, dtype=float)
    model.precisions_cholesky_ = _compute_precision_cholesky(model.covariances_, "full")
    return model


def gmm_scores(weights, means, covariances, x):
    """`GMM.scores` in PyTorch: `log w_k - (q_k + log det S_k + d log 2 pi) / 2` with
    `q_k = v^T S_k^-1 v`, `v = x - mu_k`. `solve` and `logdet` treat the entries of `S_k` as
    independent, as the tape does, so the covariance gradient is not symmetrized."""
    d = x.shape[0]
    rows = []
    for k in range(weights.shape[0]):
        v = x - means[k]
        q = v @ torch.linalg.solve(covariances[k], v)
        rows.append(torch.log(weights[k])
                    - 0.5 * (q + torch.logdet(covariances[k]) + d * np.log(2 * np.pi)))
    return torch.stack(rows)


def gmm_em_step(model, X):
    """One EM step of scikit-learn's `GaussianMixture`: `_e_step`, then `_m_step`."""
    _, log_resp = model._e_step(X)
    model._m_step(X, log_resp)
    model.precisions_cholesky_ = _compute_precision_cholesky(model.covariances_, "full")
    return model


def gmm():
    """Gaussian mixtures: scores, responsibilities and likelihoods against scikit-learn and
    PyTorch, tape gradients, and EM against scikit-learn."""
    print("== gmm (numpy.random.default_rng(16)) ==")
    # Two fixed mixtures: two components over two features, and over three, where the
    # elimination of each 3 x 3 covariance takes two steps.
    fixed = {
        "two": ([0.4, 0.6], [[0.1, -0.2], [1.0, 0.5]],
                [[[1.0, 0.3], [0.3, 2.0]], [[0.5, -0.1], [-0.1, 0.8]]], [0.3, -0.4]),
        "three": ([0.3, 0.7], [[0.2, -0.1, 0.4], [1.0, 0.5, -0.3]],
                  [[[1.2, 0.3, -0.2], [0.3, 0.9, 0.1], [-0.2, 0.1, 0.7]],
                   [[0.6, -0.1, 0.05], [-0.1, 0.8, 0.2], [0.05, 0.2, 1.1]]], [0.5, -0.3, 0.2]),
    }
    g = np.array([0.7, -1.3])
    for name, (w, mu, cov, x) in fixed.items():
        model = gmm_model(w, mu, cov)
        X = np.array([x])
        show(f"{name}Scores", model._estimate_weighted_log_prob(X)[0])
        show(f"{name}Responsibilities", model.predict_proba(X)[0])
        show(f"{name}LogLikelihood", model.score_samples(X)[0])
        show(f"{name}Determinants", [np.linalg.det(np.array(c)) for c in cov])
        t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
             for k, v in [("w", w), ("mu", mu), ("cov", cov), ("x", x)]}
        scores = gmm_scores(t["w"], t["mu"], t["cov"], t["x"])
        show(f"{name}TorchScores", scores.detach().numpy())
        (scores @ torch.tensor(g)).backward()
        for k in ["w", "mu", "cov", "x"]:
            show(f"{name}TorchGrad_{k}", t[k].grad.numpy())
        t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
             for k, v in [("w", w), ("mu", mu), ("cov", cov), ("x", x)]}
        torch.logsumexp(gmm_scores(t["w"], t["mu"], t["cov"], t["x"]), 0).backward()
        for k in ["w", "mu", "cov", "x"]:
            show(f"{name}LikelihoodGrad_{k}", t[k].grad.numpy())

    # Twenty rows from two clusters in the plane, at (0, 0) and (3, 2), with correlated noise.
    rng = np.random.default_rng(16)
    A = np.round(rng.multivariate_normal([0.0, 0.0], [[0.5, 0.2], [0.2, 0.3]], size=10), 2)
    B = np.round(rng.multivariate_normal([3.0, 2.0], [[0.4, -0.15], [-0.15, 0.6]], size=10), 2)
    order = rng.permutation(20)
    X = np.concatenate([A, B])[order]
    labels = np.array([0] * 10 + [1] * 10)[order]
    show("data", X)
    show_ints("clusters", labels.tolist())
    # The start: equal weights, a mean on each side of the gap and covariances 0.5 I.
    start = ([0.5, 0.5], [[-1.0, 1.0], [4.0, 0.0]], [(0.5 * np.eye(2)).tolist()] * 2)
    show("startMeans", start[1])
    model = gmm_model(*start)
    show("startNegLogLikelihood", -np.sum(model.score_samples(X)))
    show("startResponsibilities", model.predict_proba(X))
    gmm_em_step(model, X)
    show("stepWeights", model.weights_)
    show("stepMeans", model.means_)
    show("stepCovariances", model.covariances_)
    show("stepNegLogLikelihood", -np.sum(model.score_samples(X)))
    nll = [-np.sum(gmm_model(*start).score_samples(X))]
    model = gmm_model(*start)
    for _ in range(30):
        gmm_em_step(model, X)
        nll.append(-np.sum(model.score_samples(X)))
    show("trainedWeights", model.weights_)
    show("trainedMeans", model.means_)
    show("trainedCovariances", model.covariances_)
    show("trainedNegLogLikelihood", nll[-1])
    print(f"  -- negative log-likelihood after 0, 1, 2, 5, 10, 30 steps: "
          f"{[float(nll[i]) for i in [0, 1, 2, 5, 10, 30]]}")
    print(f"  -- largest rise of the negative log-likelihood: {float(max(np.diff(nll)))}")
    print(f"  -- predicted clusters: {model.predict(X).tolist()}")
    print(f"  -- cluster means of the data: {A.mean(0).tolist()}, {B.mean(0).tolist()}")


def hmm_joint(pi, A, B, obs):
    """Every hidden path of `obs` with its exact joint probability P(z, o), as fractions of the
    doubles of the parameters."""
    for z in itertools.product(range(len(pi)), repeat=len(obs)):
        p = pi[z[0]] * B[z[0]][obs[0]]
        for t in range(1, len(obs)):
            p *= A[z[t - 1]][z[t]] * B[z[t]][obs[t]]
        yield z, p


def exact(values):
    """Nested floats as nested fractions of their doubles."""
    if isinstance(values, (list, tuple, np.ndarray)):
        return [exact(v) for v in values]
    return Fraction(float(values))


def hmm_filtered(pi, A, B, obs):
    """By enumeration: the filtered posteriors P(z_t | o_0..t), the scales P(o_t | o_0..t-1) and the
    likelihood P(o), exactly."""
    pi, A, B = exact(pi), exact(A), exact(B)
    messages, scales, previous = [], [], Fraction(1)
    for t in range(len(obs)):
        mass = [Fraction(0)] * len(pi)
        for z, p in hmm_joint(pi, A, B, obs[:t + 1]):
            mass[z[t]] += p
        total = sum(mass)
        messages.append([m / total for m in mass])
        scales.append(total / previous)
        previous = total
    return messages, scales, previous


def hmm_posteriors(pi, A, B, obs):
    """By enumeration: the expected counts gamma_0, sum_t xi_t and the per-symbol sums of gamma_t,
    normalized as one Baum-Welch step normalizes them, exactly."""
    pi, A, B = exact(pi), exact(A), exact(B)
    S, O = len(pi), len(B[0])
    first = [Fraction(0)] * S
    moves = [[Fraction(0)] * S for _ in range(S)]
    emits = [[Fraction(0)] * O for _ in range(S)]
    for z, p in hmm_joint(pi, A, B, obs):
        first[z[0]] += p
        for t in range(1, len(obs)):
            moves[z[t - 1]][z[t]] += p
        for t, o in enumerate(obs):
            emits[z[t]][o] += p
    return ([f / sum(first) for f in first], [[m / sum(row) for m in row] for row in moves],
            [[e / sum(row) for e in row] for row in emits])


def hmm_log_likelihood(pi, A, B, obs):
    """The log-likelihood by the forward recursion in log space, with `logsumexp`."""
    a = torch.log(pi) + torch.log(B[:, obs[0]])
    for o in obs[1:]:
        a = torch.logsumexp(a[:, None] + torch.log(A), 0) + torch.log(B[:, o])
    return torch.logsumexp(a, 0)


def hmm_gradient(pi, A, B, sequences):
    """The summed log-likelihood of the sequences and its float64 gradients by autograd."""
    params = [torch.tensor(p, dtype=torch.float64, requires_grad=True) for p in (pi, A, B)]
    total = sum(hmm_log_likelihood(*params, list(o)) for o in sequences)
    return total.item(), [g.numpy() for g in torch.autograd.grad(total, params)]


def hmm_em_epoch(pi, A, B, sequences):
    """One Baum-Welch epoch by the Fisher identity: the expected counts of a parameter are the
    parameter times the gradient of the log-likelihood, since the likelihood is a sum over paths of
    monomials in the parameters. The counts are normalized as in the M-step."""
    total, (gpi, gA, gB) = hmm_gradient(pi, A, B, sequences)
    cpi, cA, cB = np.asarray(pi) * gpi, np.asarray(A) * gA, np.asarray(B) * gB
    return (cpi / cpi.sum(), cA / cA.sum(1, keepdims=True), cB / cB.sum(1, keepdims=True)), total


def hmm_scaled(pi, A, B, obs):
    """TorchLean's scaled forward pass in float64: the messages and the scales."""
    raw = np.asarray(pi) * np.asarray(B)[:, obs[0]]
    messages, scales = [], []
    for t in range(len(obs)):
        if t > 0:
            raw = np.asarray(B)[:, obs[t]] * (messages[-1] @ np.asarray(A))
        c = raw.sum()
        messages.append(raw / c)
        scales.append(c)
    return np.array(messages), np.array(scales)


def hmm_sample(rng, pi, A, B, length):
    """A hidden path and its observations drawn from the model."""
    z = [rng.choice(len(pi), p=pi)]
    for _ in range(length - 1):
        z.append(rng.choice(len(pi), p=A[z[-1]]))
    return z, [int(rng.choice(len(B[0]), p=B[s])) for s in z]


def hmm():
    """HMM: the forward pass and likelihoods by path enumeration, the log-likelihood's gradients,
    Baum-Welch steps by enumeration and epochs by the Fisher identity."""
    print("hmm")
    small = ([0.6, 0.4], [[0.7, 0.3], [0.2, 0.8]], [[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
    smallObs = [0, 1, 2, 2, 0, 1]
    messages, scales, likelihood = hmm_filtered(*small, smallObs)
    show("smallMessages", [[float(m) for m in row] for row in messages])
    show("smallScales", [float(c) for c in scales])
    show("smallLikelihood", float(likelihood))
    show("smallLogLikelihood", float(np.log(float(likelihood))))
    # The rounding of the scaled pass in float64, for the tolerances.
    emulated, emulatedScales = hmm_scaled(*small, smallObs)
    print(f"  -- scaled pass vs enumeration: messages "
          f"{np.abs(emulated - np.array(messages, dtype=float)).max():.2e}, scales "
          f"{np.abs(emulatedScales - np.array(scales, dtype=float)).max():.2e}, likelihood "
          f"{abs(np.prod(emulatedScales) - float(likelihood)) / float(likelihood):.2e} relative")
    first, moves, emits = hmm_posteriors(*small, smallObs)
    show("smallStepInitial", [float(f) for f in first])
    show("smallStepTransition", [[float(m) for m in row] for row in moves])
    show("smallStepEmission", [[float(e) for e in row] for row in emits])
    total, grads = hmm_gradient(*small, [smallObs])
    show("smallTorchLogLikelihood", total)
    show("smallGradInitial", grads[0])
    show("smallGradTransition", grads[1])
    show("smallGradEmission", grads[2])
    # Central differences of the log-likelihood in float64 at step 1e-6, for the tolerance.
    flat = np.concatenate([np.ravel(p) for p in small])
    def at(v):
        pi, A, B = v[:2], v[2:6].reshape(2, 2), v[6:].reshape(2, 3)
        return float(np.sum(np.log(hmm_scaled(pi, A, B, smallObs)[1])))
    fd = [(at(flat + 1e-6 * e) - at(flat - 1e-6 * e)) / 2e-6 for e in np.eye(len(flat))]
    print(f"  -- central differences at 1e-6 vs autograd: "
          f"{np.abs(np.array(fd) - np.concatenate([np.ravel(g) for g in grads])).max():.2e}")

    wide = ([0.5, 0.3, 0.2], [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]],
            [[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]])
    wideObs = [1, 0, 0, 1, 1]
    messages, scales, likelihood = hmm_filtered(*wide, wideObs)
    show("wideMessages", [[float(m) for m in row] for row in messages])
    show("wideScales", [float(c) for c in scales])
    show("wideLikelihood", float(likelihood))
    first, moves, emits = hmm_posteriors(*wide, wideObs)
    show("wideStepInitial", [float(f) for f in first])
    show("wideStepTransition", [[float(m) for m in row] for row in moves])
    show("wideStepEmission", [[float(e) for e in row] for row in emits])

    long = [t % 3 for t in range(1000)]
    total, _ = hmm_gradient(*small, [long])
    show("longLogLikelihood", total)
    emulated = float(np.sum(np.log(hmm_scaled(*small, long)[1])))
    print(f"  -- long sequence: scaled pass vs logsumexp {abs(emulated - total):.2e}, "
          f"product of scales {float(np.prod(hmm_scaled(*small, long)[1]))}")

    rng = np.random.default_rng(18)
    true = ([0.5, 0.5], [[0.95, 0.05], [0.05, 0.95]], [[0.95, 0.04, 0.01], [0.01, 0.04, 0.95]])
    paths, sequences = zip(*(hmm_sample(rng, *true, 25) for _ in range(4)))
    show_ints("states", [list(map(int, p)) for p in paths])
    show_ints("sequences", list(sequences))
    # The start: a weak preference of state 0 for symbol 0 and of state 1 for symbol 2.
    start = ([0.6, 0.4], [[0.7, 0.3], [0.4, 0.6]], [[0.4, 0.35, 0.25], [0.25, 0.35, 0.4]])
    model, lls = start, []
    for epoch in range(30):
        update, total = hmm_em_epoch(*model, sequences)
        lls.append(total)
        if epoch == 0:
            show("epochInitial", update[0])
            show("epochTransition", update[1])
            show("epochEmission", update[2])
        model = update
    lls.append(hmm_gradient(*model, sequences)[0])
    show("startLogLikelihood", lls[0])
    show("trainedLogLikelihood", lls[-1])
    show("trainedInitial", model[0])
    show("trainedTransition", model[1])
    show("trainedEmission", model[2])
    print(f"  -- log-likelihood after 0, 1, 2, 5, 10, 30 epochs: "
          f"{[lls[i] for i in [0, 1, 2, 5, 10, 30]]}")
    print(f"  -- largest fall of the log-likelihood: {-min(np.diff(lls)):.2e}")
    print(f"  -- true model's log-likelihood: {hmm_gradient(*true, sequences)[0]}")
    for name, m in [("start", start), ("trained", model), ("true", true)]:
        right = sum(int(np.argmax(row)) == s for p, o in zip(paths, sequences)
                    for row, s in zip(hmm_scaled(*m, o)[0], p))
        print(f"  -- filtering accuracy of the {name} model: {right}/100")


def hop_state(index, n):
    """The `±1` activations of the state whose unit `i` is on when bit `i` of `index` is set."""
    return np.array([1 if index >> i & 1 else -1 for i in range(n)])


def hop_index(x):
    """The bitmask of the units that are on."""
    return sum(1 << i for i, v in enumerate(x) if v > 0)


def hop_update(W, theta, x, u):
    """`Hopfield.updateAt`: unit `u` turns on when its net input reaches its threshold."""
    y = x.copy()
    y[u] = 1 if W[u] @ x >= theta[u] else -1
    return y


def hop_energy(W, theta, x):
    """`Hopfield.energy`: `-x W x / 2 + theta x`."""
    return -0.5 * x @ W @ x + theta @ x


def hop_sweep(W, theta, x):
    """`Hopfield.cycleUpdate`: the units updated one at a time in increasing order."""
    for u in range(len(x)):
        x = hop_update(W, theta, x, u)
    return x


def hop_settle(W, theta, x):
    """Sweeps until a sweep changes nothing: the fixed point and the number of changing sweeps."""
    sweeps = 0
    while not np.array_equal(hop_sweep(W, theta, x), x):
        x, sweeps = hop_sweep(W, theta, x), sweeps + 1
    return x, sweeps


def hopfield():
    """Hopfield networks: net inputs, updates, energies, sweeps and a schedule on a small network
    with weights in quarters, where every value is exact in float64, and Hebbian storage and recall.
    The integer tables are scaled to integers: the weights and nets by 4, the energies by 8."""
    print("hopfield")
    rng = np.random.default_rng(19)
    n = 5
    upper = np.triu(rng.integers(-4, 5, size=(n, n)), 1)
    W4 = upper + upper.T
    theta4 = rng.integers(-2, 3, size=n)
    W, theta = W4 / 4, theta4 / 4
    show_ints("weightsTimesFour", W4.tolist())
    show_ints("thresholdsTimesFour", theta4.tolist())
    states = [hop_state(k, n) for k in range(2 ** n)]
    show_ints("netsTimesFour", [[int(W4[u] @ x) for u in range(n)] for x in states])
    show_ints("energiesTimesEight", [int(8 * hop_energy(W, theta, x)) for x in states])
    show_ints("updates",
              [[hop_index(hop_update(W, theta, x, u)) for u in range(n)] for x in states])
    # The updates at a tie, net input equal to the threshold, of the 160.
    show_ints("ties", sum(int(W4[u] @ x) == theta4[u] for x in states for u in range(n)))
    settled = [hop_settle(W, theta, x) for x in states]
    show_ints("fixedPoints", [hop_index(x) for x, _ in settled])
    show_ints("sweeps", [k for _, k in settled])
    print(f"  -- distinct fixed points: {sorted(set(hop_index(x) for x, _ in settled))}")
    schedule = rng.integers(0, n, size=40)
    x, path = hop_state(0, n), [0]
    for u in schedule:
        x = hop_update(W, theta, x, u)
        path.append(hop_index(x))
    show_ints("schedule", schedule.tolist())
    show_ints("schedulePath", path)

    # Hebbian storage of three patterns of 16 units, W = sum of outer products, zero diagonal. The
    # patterns are three rows of the Sylvester-Hadamard matrix of order 16 other than the first,
    # with the columns permuted and each row's sign flipped at random: they are orthogonal, so the
    # net input at a pattern is (n - m) times it, and a corruption of k units moves it by at most
    # 2 m k, which the margin n - m = 13 survives for k = 1 and k = 2.
    n, m = 16, 3
    hadamard = np.array([[1]])
    while len(hadamard) < n:
        hadamard = np.block([[hadamard, hadamard], [hadamard, -hadamard]])
    rows = rng.choice(np.arange(1, n), size=m, replace=False)
    signs = rng.choice([-1, 1], size=(m, 1))
    patterns = signs * hadamard[rows][:, rng.permutation(n)]
    H = patterns.T @ patterns - m * np.eye(n, dtype=int)
    show_ints("patterns", [[int(v > 0) for v in p] for p in patterns])
    show_ints("hebbianWeights", H.tolist())
    zero = np.zeros(n)
    show_ints("patternEnergiesTimesTwo", [int(2 * hop_energy(H, zero, p)) for p in patterns])
    stable = [bool(np.array_equal(hop_sweep(H, zero, p), p)) for p in patterns]
    print(f"  -- patterns stable: {stable}")
    recovered = []
    for flips in (1, 2, 3):
        count, worst = 0, 0
        for p in patterns:
            for units in itertools.combinations(range(n), flips):
                x = p.copy()
                x[list(units)] *= -1
                y, k = hop_settle(H, zero, x)
                count += int(np.array_equal(y, p))
                worst = max(worst, k)
        recovered.append(count)
        print(f"  -- {flips}-unit corruptions: {count} of "
              f"{m * len(list(itertools.combinations(range(n), flips)))} recovered, "
              f"at most {worst} sweeps")
    show_ints("recovered", recovered)


def classifier_logits(W1, b1, W2, b2, x):
    """`classifier features 3` in PyTorch: `Linear(4, 6)`, `tanh` and a reshape to `(2, 3)` as the
    features, then the classifier's flatten back to six and `Linear(6, 3)`."""
    h = torch.tanh(x @ W1.T + b1).reshape(*x.shape[:-1], 2, 3)
    return h.flatten(-2) @ W2.T + b2


def classifier():
    """`nn.Sequential.classifier`: logits, the cross-entropy's gradients and full-batch SGD."""
    print("== classifier (numpy.random.default_rng(20)) ==")
    rng = np.random.default_rng(20)
    # Twelve inputs over four features, four around each of three centres with noise of scale
    # 0.3, rounded to two decimals.
    centres = np.array([[1.0, 0.0, -1.0, 0.5], [-1.0, 1.0, 0.0, -0.5], [0.0, -1.0, 1.0, 0.0]])
    labels = np.repeat(np.arange(3), 4)
    X = np.round(centres[labels] + 0.3 * rng.normal(size=(12, 4)), 2)
    show("input", X)
    show_ints("labels", labels.tolist())
    # A start drawn as `torch.nn.Linear` draws one, uniform in plus or minus one over the square
    # root of the fan-in, rounded to two decimals.
    W1 = np.round(rng.uniform(-0.5, 0.5, (6, 4)), 2)
    b1 = np.round(rng.uniform(-0.5, 0.5, 6), 2)
    W2 = np.round(rng.uniform(-0.4, 0.4, (3, 6)), 2)
    b2 = np.round(rng.uniform(-0.4, 0.4, 3), 2)
    for name, value in [("startW1", W1), ("startB1", b1), ("startW2", W2), ("startB2", b2)]:
        show(name, value)
    start = [torch.tensor(v, dtype=torch.float64) for v in (W1, b1, W2, b2)]
    startLogits = classifier_logits(*start, torch.tensor(X)).numpy()
    show("startLogits", startLogits)
    show_ints("startCorrect", int((startLogits.argmax(-1) == labels).sum()))
    # The cross-entropy of the first input against its one-hot target, written as the soft-target
    # formula that `Loss.crossEntropy` computes against weights, and its float64 gradients with
    # respect to the state, the input and the target.
    t = [v.clone().requires_grad_(True) for v in start]
    x = torch.tensor(X[0], requires_grad=True)
    target = torch.eye(3, dtype=torch.float64)[labels[0]].requires_grad_(True)
    loss = -(target * torch.log_softmax(classifier_logits(*t, x), -1)).sum()
    loss.backward()
    show("sampleLoss", loss.item())
    for name, v in zip(["W1", "b1", "W2", "b2", "x", "target"], t + [x, target]):
        show(f"torchGrad_{name}", v.grad.numpy())
    sampleGradient = np.concatenate([np.ravel(v.grad.numpy()) for v in t + [x, target]])
    # Full-batch SGD on the mean cross-entropy over the twelve inputs, 100 steps at lr 0.5, with
    # the loss before each step as the trainer reports it.
    lr, steps = 0.5, 100
    t = [v.clone().requires_grad_(True) for v in start]
    inputs, classes = torch.tensor(X), torch.tensor(labels)
    losses = []
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(classifier_logits(*t, inputs), classes)
        losses.append(loss.item())
        for v in t:
            v.grad = None
        loss.backward()
        with torch.no_grad():
            for v in t:
                v -= lr * v.grad
    with torch.no_grad():
        logits = classifier_logits(*t, inputs)
        final = torch.nn.functional.cross_entropy(logits, classes).item()
    show("trainingLosses", [losses[k] for k in range(0, steps, 10)])
    show("trainedLoss", final)
    for name, v in zip(["trainedW1", "trainedB1", "trainedW2", "trainedB2"], t):
        show(name, v.detach().numpy())
    show("trainedLogits", logits.numpy())
    show_ints("trainedPredictions", logits.argmax(-1).tolist())
    print(f"  -- loss from {losses[0]} to {final}, largest rise {max(np.diff(losses + [final]))}, "
          f"accuracy {int((logits.argmax(-1) == classes).sum())}/12")
    # Central differences of the sample loss at step 1e-6, for the tolerance.
    flat = np.concatenate([np.ravel(v) for v in (W1, b1, W2, b2, X[0], np.eye(3)[labels[0]])])
    def at(v):
        parts = [torch.tensor(v[:24].reshape(6, 4)), torch.tensor(v[24:30]),
                 torch.tensor(v[30:48].reshape(3, 6)), torch.tensor(v[48:51])]
        logits = classifier_logits(*parts, torch.tensor(v[51:55]))
        return -(torch.tensor(v[55:]) * torch.log_softmax(logits, -1)).sum().item()
    fd = np.array([(at(flat + 1e-6 * e) - at(flat - 1e-6 * e)) / 2e-6 for e in np.eye(len(flat))])
    print(f"  -- central differences at 1e-6 vs autograd: {np.abs(fd - sampleGradient).max():.2e}")


SECTIONS = {"linear": linear, "logistic": logistic, "svm": svm, "knn": knn,
            "naive_bayes": naive_bayes, "trees": trees, "pca": pca, "gmm": gmm,
            "hmm": hmm, "hopfield": hopfield, "classifier": classifier}


def main(argv):
    if "--help" in argv or "-h" in argv:
        print(__doc__)
        return
    versions()
    for name in argv or list(SECTIONS):
        if name not in SECTIONS:
            raise SystemExit(f"unknown section {name!r}; expected one of {sorted(SECTIONS)}")
        SECTIONS[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
