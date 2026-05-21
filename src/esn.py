from typing import Optional, Tuple

import warnings

import numpy as np


class EchoStateNetwork:
    """Echo State Network for time-series regression.

    Uses an extended readout [bias; inputs; reservoir states] following
    Lukosevicius (2012).
    """
    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        n_reservoir: int = 300,
        spectral_radius: float = 0.9,
        sparsity: float = 0.1,
        input_scale: float = 0.5,
        leak_rate: float = 1.0,
        ridge_alpha: float = 1e-4,
        washout: int = 50,
        include_inputs_in_readout: bool = True,
        random_state: int = 42,
    ) -> None:
        """Initialize ESN parameters.

        Args:
            n_inputs: Number of input features.
            n_outputs: Number of output targets.
            n_reservoir: Reservoir size.
            spectral_radius: Desired reservoir spectral radius.
            sparsity: Fraction of reservoir connections that are ACTIVE (e.g., 0.9 =
                90% of connections active, giving a dense reservoir; 0.1 = 10%
                active, giving a sparse reservoir as in standard ESN literature).
                The search space typically spans 0.1 – 0.95.
            input_scale: Scale of input weights.
            leak_rate: Leaky integrator rate.
            ridge_alpha: Ridge regularization coefficient for readout.
            washout: Number of initial steps to discard.
            include_inputs_in_readout: Include raw inputs in readout features.
            random_state: Random seed.
        """
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.n_reservoir = n_reservoir
        self.spectral_radius = spectral_radius
        if self.spectral_radius > 1.0:
            warnings.warn(
                f"spectral_radius={self.spectral_radius:.2f} > 1.0. The Echo State "
                "Property is not guaranteed for the autonomous system. This may still "
                "work in practice with inputs present (Yildiz et al., 2012).",
                UserWarning,
                stacklevel=2,
            )
        self.sparsity = sparsity
        self.input_scale = input_scale
        self.leak_rate = leak_rate
        self.ridge_alpha = ridge_alpha
        self.washout = washout
        self.include_inputs_in_readout = include_inputs_in_readout
        self.random_state = random_state
        self._rng = np.random.RandomState(random_state)

        # Initialise these BEFORE _init_reservoir_weights so that method can
        # write to them without them being overwritten by later assignments.
        self.W_out: Optional[np.ndarray] = None
        self.last_state_: Optional[np.ndarray] = None
        self.spectral_radius_actual_: Optional[float] = None
        self.sparsity_actual_: Optional[float] = None

        self.W_in = self._init_input_weights()
        self.W = self._init_reservoir_weights()

    def _init_input_weights(self) -> np.ndarray:
        return self._rng.uniform(
            -self.input_scale, self.input_scale, size=(self.n_reservoir, self.n_inputs + 1)
        )

    def _init_reservoir_weights(self) -> np.ndarray:
        W = self._rng.uniform(-1.0, 1.0, size=(self.n_reservoir, self.n_reservoir))
        mask = self._rng.rand(self.n_reservoir, self.n_reservoir) > (1.0 - self.sparsity)
        W[~mask] = 0.0
        radius = np.max(np.abs(np.linalg.eigvals(W)))
        if radius == 0:
            radius = 1.0
        W *= self.spectral_radius / radius
        radius_scaled = np.max(np.abs(np.linalg.eigvals(W)))
        self.spectral_radius_actual_ = float(radius_scaled)
        nonzero = np.count_nonzero(W)
        total = W.size
        self.sparsity_actual_ = float(1.0 - nonzero / total)
        return W

    def _update_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        u_aug = np.concatenate([np.ones(1), u])
        pre_activation = self.W_in @ u_aug + self.W @ x
        x_new = (1.0 - self.leak_rate) * x + self.leak_rate * np.tanh(pre_activation)
        return x_new

    def _run(
        self, X: np.ndarray, initial_state: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_samples = X.shape[0]
        states = np.zeros((n_samples, self.n_reservoir))
        x = np.zeros(self.n_reservoir) if initial_state is None else initial_state.copy()
        for t in range(n_samples):
            x = self._update_state(x, X[t])
            states[t] = x
        return states, x

    def _compute_features(self, X: np.ndarray, states: np.ndarray) -> np.ndarray:
        """
        Returns the ESN feature vector for the readout.
        With include_inputs_in_readout=True this is [1; u(n); x(n)]. Including raw
        inputs alongside reservoir states improves performance when direct
        input-output linear relationships coexist with dynamic contributions
        (Lukosevicius, 2012, Section 4.7). With include_inputs_in_readout=False the
        vector is [1; x(n)]. W_out maps this vector to the output.
        """
        bias = np.ones((X.shape[0], 1))
        if self.include_inputs_in_readout:
            return np.hstack([bias, X, states])
        return np.hstack([bias, states])

    def collect_states(
        self, X: np.ndarray, initial_state: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return reservoir states and final state for input sequence X."""
        return self._run(X, initial_state=initial_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EchoStateNetwork":
        states, last_state = self._run(X)
        features = self._compute_features(X, states)
        if self.washout > 0:
            features = features[self.washout :]
            y = y[self.washout :]
        reg = self.ridge_alpha * np.eye(features.shape[1])
        A = features.T @ features + reg
        B = features.T @ y
        self.W_out = np.linalg.solve(A, B)
        self.last_state_ = last_state
        return self

    def predict(
        self, X: np.ndarray, initial_state: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.W_out is None:
            raise ValueError("Model is not fitted. Call fit() before predict().")
        states, last_state = self._run(X, initial_state=initial_state)
        features = self._compute_features(X, states)
        y_pred = features @ self.W_out
        return y_pred, last_state

    def get_params(self) -> dict:
        return {
            "n_inputs": self.n_inputs,
            "n_outputs": self.n_outputs,
            "n_reservoir": self.n_reservoir,
            "spectral_radius": self.spectral_radius,
            "spectral_radius_actual": self.spectral_radius_actual_,
            "sparsity": self.sparsity,
            "sparsity_actual": self.sparsity_actual_,
            "input_scale": self.input_scale,
            "leak_rate": self.leak_rate,
            "ridge_alpha": self.ridge_alpha,
            "washout": self.washout,
            "include_inputs_in_readout": self.include_inputs_in_readout,
            "random_state": self.random_state,
        }
