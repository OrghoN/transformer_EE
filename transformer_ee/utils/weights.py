"""
Calculate the weights for the loss function.
"""

import numpy as np


class NullWeights:
    """
    A null weighter.
    """

    def getweight(self, _):
        """
        Return 1 for all weights.
        """
        return 1.0


class FlatSpectraWeights:
    """
    Initialize the weights with an array, then return the weights (as array) for a given value x.
    The weighter will calculate the weight based on the following function using the histogram count:
        w = 1 / (count + alpha * max (count))
    In addition, the weighter will normalize the weights to have a mean of 1 and clip the weights to a given range.
    """

    def __init__(  # pylint: disable=W0622
        self, array, bins=50, range=None, maxweight=np.inf, minweight=-np.inf, alpha=0
    ) -> None:
        self.hist = np.histogram(array, bins=bins, range=range)
        _alpha = max(self.hist[0]) * alpha
        if _alpha < 1:
            _alpha = 1
        self.weights = 1 / (
            self.hist[0] + _alpha
        )  # Add _alpha > 0 to avoid division by zero
        self.weights = self.weights / np.mean(self.weights)
        self.bins = self.hist[1]
        self.weights[self.weights > maxweight] = maxweight
        self.weights[self.weights < minweight] = minweight
        self.bins[0] = -np.inf
        self.bins[-1] = np.inf

    def getweight(self, x):
        return self.weights[np.digitize(x, self.bins) - 1]


class TargetSpectrumWeights:
    """
    Event weights that reshape the training spectrum of the weighted target (the first target,
    e.g. trueLepE) into a chosen target density, flat PER GeV:

        w_b = d_b * width_b / (count_b + floor),   floor = max(alpha * max(count), 1)

    d_b = 1 for bins inside focus_range and tail_level outside it. Dividing by the count
    flattens the spectrum; width_b makes it flat per GeV with variable bin widths; alpha
    limits the weight of nearly empty bins. The weights are normalised to a mean of 1 over the
    events with x > 0 and then clipped at max_weight (relative to that mean).

    Events with x <= 0 or non-finite x (the trueLepE = -0.5 placeholder of events without a
    primary electron) get placeholder_weight, not a bin weight. Events above the last edge get
    the last bin's weight.

    Bin edges: either "edges" (explicit list, GeV) or a fine linear part
    "edges_lin" = [start, stop, step] followed by the coarser "edges_tail" list.
    Defaults: 0-1.5 GeV in 0.05 GeV bins, then 2, 3, 5, 10 GeV.
    """

    def __init__(  # pylint: disable=R0913
        self,
        array,
        edges=None,
        edges_lin=(0.0, 1.5, 0.05),
        edges_tail=(2.0, 3.0, 5.0, 10.0),
        focus_range=(0.1, 1.5),
        tail_level=0.3,
        alpha=0.05,
        max_weight=20.0,
        placeholder_weight=1.0,
    ) -> None:
        if edges is None:
            start, stop, step = (float(v) for v in edges_lin)
            n_lin = int(round((stop - start) / step))
            lin = np.linspace(start, start + n_lin * step, n_lin + 1)
            edges = np.concatenate([lin, [e for e in edges_tail if e > lin[-1]]])
        self.edges = np.asarray(edges, dtype=float)
        if self.edges.ndim != 1 or len(self.edges) < 2 or np.any(np.diff(self.edges) <= 0):
            raise ValueError(f"TargetSpectrumWeights: bin edges must increase strictly, got {self.edges}")
        self.placeholder_weight = float(placeholder_weight)

        x = np.asarray(array, dtype=float)
        x = x[np.isfinite(x) & (x > 0)]
        counts = np.histogram(np.clip(x, self.edges[0], self.edges[-1]), bins=self.edges)[0]
        widths = np.diff(self.edges)
        lo, hi = float(focus_range[0]), float(focus_range[1])
        eps = 1e-9
        in_focus = (self.edges[:-1] >= lo - eps) & (self.edges[1:] <= hi + eps)
        density = np.where(in_focus, 1.0, float(tail_level))
        floor = max(alpha * counts.max(), 1.0) if counts.size else 1.0
        w = density * widths / (counts + floor)
        n_valid = counts.sum()
        mean_w = (counts * w).sum() / n_valid if n_valid > 0 else 1.0
        w = w / mean_w
        self.n_clipped_bins = int(np.sum(w > max_weight))
        self.weights = np.minimum(w, max_weight)
        self.counts = counts

        print("TargetSpectrumWeights: bin [GeV], training events, weight")
        for b in range(len(widths)):
            print(f"  {self.edges[b]:6.3f}-{self.edges[b + 1]:6.3f}  {counts[b]:9d}  {self.weights[b]:8.4f}"
                  f"{'  (clipped)' if w[b] > max_weight else ''}")
        print(f"  x <= 0 (placeholder) events get weight {self.placeholder_weight}")

    def getweight(self, x):
        x = np.asarray(x, dtype=float)
        idx = np.clip(np.digitize(x, self.edges) - 1, 0, len(self.weights) - 1)
        w = self.weights[idx].astype(float)
        w[~(np.isfinite(x) & (x > 0))] = self.placeholder_weight
        return w


def create_weighter(config: dict, array):
    """
    Create a weighter from a config.
    Args:
        "config":
        {
            "weight":
            {
                name: the name of weighter.
                kwargs: the arguments of weighter.
                    For FlatSpectraWeights, kwargs should be:
                    {
                        "bins": the number of bins for the histogram.
                        "range": the range of the histogram. eg. (0, 5)
                        ...
                    }
            ...
            }
        }
    """
    if "weight" not in config:
        return NullWeights()

    _kwgs = config["weight"].get("kwargs", {})
    if config["weight"]["name"] == "FlatSpectraWeights":
        weighter = FlatSpectraWeights(array, **_kwgs)
    elif config["weight"]["name"] == "TargetSpectrumWeights":
        weighter = TargetSpectrumWeights(array, **_kwgs)
    else:
        raise ValueError(f"Unsupported weighter: {config['weight']['name']}")
    return weighter
