
# Implements a log-space Gaussian Hidden Markov Model (GHMM) from scratch to model latent market regimes, including prepare_daily_observation_vectors
# (loads .npz representation matrices, optionally adds log_vol and vol_delta_7d volume features, applies exponential moving average smoothing, and 
#  standardizes strictly on training statistics with no data leakage), GHMMParams (holds initial probabilities $\pi$, transition matrix $A$, 
#  per-state Gaussian means $\mu_k$, and covariances $\Sigma_k$), CustomGaussianHMM (computes multivariate Gaussian log-densities with diagonal 
#  regularization via reg_covar, runs log-space Forward-Backward with logsumexp, trains parameters via Baum-Welch / Expectation-Maximization in .fit(), 
#  and decodes optimal hidden state sequences via Viterbi in .predict()), and fit_multistart_ghmm (runs multiple EM initializations across seeds, filters 
#  out underpopulated states, and selects the model with maximum training log-likelihood).

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def prepare_daily_observation_vectors(
    npz_path: str | Path,
    add_volume_features: bool = True,
    ema_span: int | None = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Încarcă reprezentarea zilnică (.npz) și construiește vectorii de observație X_t
    standardizați strict pe setul de train (fără data leakage).
    """
    data = np.load(npz_path, allow_pickle=True)
    X_svd = data["X"].astype(np.float64)            # (546, 8)
    days = data["days"]                              # (546,)
    n_tweets = data["n_tweets"].astype(np.float64)   # (546,)
    is_train = data["is_train"].astype(bool)         # (546,)

    feature_names = [f"svd_{i}" for i in range(X_svd.shape[1])]
    blocks = [X_svd]

    if add_volume_features:
        s_vol = pd.Series(n_tweets)
        log_vol = np.log1p(s_vol.to_numpy())
        roll_7d = pd.Series(log_vol).rolling(window=7, min_periods=1).mean().to_numpy()
        vol_delta_7d = log_vol - roll_7d

        vol_mat = np.column_stack([log_vol, vol_delta_7d])
        blocks.append(vol_mat)
        feature_names.extend(["log_vol", "vol_delta_7d"])

    X_raw = np.hstack(blocks)  # (T, D)

    # Netezire temporală opțională (EMA) pentru a reduce zgomotul zilnic
    if ema_span is not None and ema_span > 1:
        X_raw = pd.DataFrame(X_raw).ewm(span=ema_span, adjust=False).mean().to_numpy()

    # Standardizare fit-uită DOAR pe train
    mean_train = X_raw[is_train].mean(axis=0, keepdims=True)
    std_train = X_raw[is_train].std(axis=0, keepdims=True)
    std_train = np.where(std_train < 1e-8, 1.0, std_train)

    X_scaled = (X_raw - mean_train) / std_train
    return X_scaled, days, n_tweets, is_train, feature_names


@dataclass
class GHMMParams:
    pi: np.ndarray      # (K,) probabilități inițiale
    A: np.ndarray       # (K, K) matrice de tranziție: A[i, j] = P(z_t = j | z_{t-1} = i)
    means: np.ndarray   # (K, D) medii gaussiene pe fiecare stare
    covars: np.ndarray  # (K, D, D) covarianțe gaussiene pe fiecare stare


class CustomGaussianHMM:
    """
    Implementare de la zero a unui Gaussian Hidden Markov Model (GHMM)
    în spațiu logaritmic:
      - Log-densitate gaussiană multivariată
      - Forward-Backward (în log-spațiu)
      - Baum-Welch (Expectation-Maximization)
      - Viterbi (decodare secvență optimă de stări)
    """

    def __init__(
        self,
        n_states: int = 3,
        n_iter: int = 150,
        tol: float = 1e-4,
        reg_covar: float = 1e-5,
        cov_type: str = "diag",  # "diag" (recomandat pe 365 zile) sau "full"
        seed: int = 42,
    ):
        if cov_type not in {"diag", "full"}:
            raise ValueError("cov_type trebuie să fie 'diag' sau 'full'.")
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.cov_type = cov_type
        self.seed = seed
        self.params_: GHMMParams | None = None
        self.log_likelihood_history_: list[float] = []

    def _init_params(self, X: np.ndarray) -> GHMMParams:
        rng = np.random.default_rng(self.seed)
        T, D = X.shape
        K = self.n_states

        # Inițializare ușor persistentă pentru matricea de tranziție
        A = rng.uniform(0.05, 0.25, size=(K, K))
        np.fill_diagonal(A, rng.uniform(2.0, 4.0, size=K))
        A = A / A.sum(axis=1, keepdims=True)

        pi = rng.dirichlet(np.full(K, 2.0))

        # Alegem K puncte distincte din X ca medii inițiale
        idx = rng.choice(T, size=K, replace=False)
        means = X[idx].copy()

        base_cov = np.cov(X, rowvar=False)
        if D == 1:
            base_cov = np.array([[float(np.var(X)) + self.reg_covar]])
        else:
            base_cov = base_cov + self.reg_covar * np.eye(D)

        covars = np.zeros((K, D, D), dtype=np.float64)
        for k in range(K):
            if self.cov_type == "diag":
                covars[k] = np.diag(np.diag(base_cov))
            else:
                covars[k] = base_cov.copy()

        return GHMMParams(pi=pi, A=A, means=means, covars=covars)

    def _log_gaussian_prob(self, X: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
        """
        Calculează log N(x_t | mu_k, Sigma_k) pentru toți t și k.
        Returnează matrice de formă (T, K).
        """
        T, D = X.shape
        K = self.n_states
        log_prob = np.empty((T, K), dtype=np.float64)

        for k in range(K):
            cov = covars[k] + self.reg_covar * np.eye(D)
            sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0:
                cov = np.eye(D) * (1.0 + self.reg_covar)
                _, logdet = np.linalg.slogdet(cov)

            diff = X - means[k]  # (T, D)
            # Rezolvăm cov * sol = diff^T -> sol^T = diff * cov^{-1}
            sol = np.linalg.solve(cov, diff.T).T  # (T, D)
            maha = np.sum(diff * sol, axis=1)     # (T,)
            log_prob[:, k] = -0.5 * (D * np.log(2.0 * np.pi) + logdet + maha)

        return log_prob

    def _forward_log(self, log_pi: np.ndarray, log_A: np.ndarray, log_B: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Algoritmul Forward în log-spațiu:
        log_alpha[t, k] = log P(x_0..x_t, z_t = k)
        """
        T, K = log_B.shape
        log_alpha = np.empty((T, K), dtype=np.float64)

        log_alpha[0] = log_pi + log_B[0]
        for t in range(1, T):
            # Pentru fiecare stare curentă k: logsumexp_j(log_alpha[t-1, j] + log_A[j, k]) + log_B[t, k]
            prev = log_alpha[t - 1][:, None] + log_A  # (K, K) -> prev[j, k]
            log_alpha[t] = logsumexp(prev, axis=0) + log_B[t]

        total_log_likelihood = float(logsumexp(log_alpha[-1]))
        return total_log_likelihood, log_alpha

    def _backward_log(self, log_A: np.ndarray, log_B: np.ndarray) -> np.ndarray:
        """
        Algoritmul Backward în log-spațiu:
        log_beta[t, j] = log P(x_{t+1}..x_{T-1} | z_t = j)
        """
        T, K = log_B.shape
        log_beta = np.empty((T, K), dtype=np.float64)

        log_beta[-1] = 0.0  # log(1) = 0
        for t in range(T - 2, -1, -1):
            # log_beta[t, j] = logsumexp_k(log_A[j, k] + log_B[t+1, k] + log_beta[t+1, k])
            nxt = log_A + (log_B[t + 1] + log_beta[t + 1])[None, :]  # (K, K) -> nxt[j, k]
            log_beta[t] = logsumexp(nxt, axis=1)

        return log_beta

    def _compute_posteriors_log(
        self,
        log_A: np.ndarray,
        log_B: np.ndarray,
        log_alpha: np.ndarray,
        log_beta: np.ndarray,
        log_ll: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculează gamma[t, k] = P(z_t = k | X) și log_xi[t, j, k] = log P(z_t = j, z_{t+1} = k | X).
        """
        T, K = log_B.shape
        log_gamma = log_alpha + log_beta - log_ll
        gamma = np.exp(log_gamma)
        gamma /= np.sum(gamma, axis=1, keepdims=True)

        log_xi = np.empty((T - 1, K, K), dtype=np.float64)
        for t in range(T - 1):
            # log_xi[t, j, k] = log_alpha[t, j] + log_A[j, k] + log_B[t+1, k] + log_beta[t+1, k] - log_ll
            mat = (
                log_alpha[t][:, None]
                + log_A
                + (log_B[t + 1] + log_beta[t + 1])[None, :]
                - log_ll
            )
            log_xi[t] = mat

        return gamma, log_xi

    def fit(self, X: np.ndarray) -> "CustomGaussianHMM":
        """Antrenează modelul prin algoritmul Baum-Welch (Expectation-Maximization)."""
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        K = self.n_states

        params = self._init_params(X)
        self.log_likelihood_history_ = []

        eps = 1e-12
        prev_ll = -np.inf

        for _ in range(self.n_iter):
            log_pi = np.log(np.clip(params.pi, eps, 1.0))
            log_A = np.log(np.clip(params.A, eps, 1.0))
            log_B = self._log_gaussian_prob(X, params.means, params.covars)

            # E-step
            ll, log_alpha = self._forward_log(log_pi, log_A, log_B)
            log_beta = self._backward_log(log_A, log_B)
            gamma, log_xi = self._compute_posteriors_log(log_A, log_B, log_alpha, log_beta, ll)

            self.log_likelihood_history_.append(ll)

            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

            # M-step
            gamma_sum = np.sum(gamma, axis=0) + eps  # (K,)
            pi_new = gamma[0] + eps
            pi_new /= np.sum(pi_new)

            xi_sum = np.exp(logsumexp(log_xi, axis=0))  # (K, K) sumă peste t=0..T-2
            A_new = xi_sum + eps
            A_new /= np.sum(A_new, axis=1, keepdims=True)

            means_new = np.empty((K, D), dtype=np.float64)
            covars_new = np.empty((K, D, D), dtype=np.float64)

            for k in range(K):
                w = gamma[:, k]
                w_sum = gamma_sum[k]
                mu_k = np.sum(w[:, None] * X, axis=0) / w_sum
                means_new[k] = mu_k

                diff = X - mu_k  # (T, D)
                cov_k = (diff * w[:, None]).T @ diff / w_sum
                if self.cov_type == "diag":
                    cov_k = np.diag(np.diag(cov_k))
                cov_k = cov_k + self.reg_covar * np.eye(D)
                covars_new[k] = cov_k

            params = GHMMParams(pi=pi_new, A=A_new, means=means_new, covars=covars_new)

        self.params_ = params
        return self

    def score(self, X: np.ndarray) -> float:
        """Calculează log-likelihood-ul secvenței X sub modelul antrenat."""
        if self.params_ is None:
            raise RuntimeError("Modelul nu este antrenat. Apelează .fit(X) mai întâi.")
        X = np.asarray(X, dtype=np.float64)
        eps = 1e-12
        log_pi = np.log(np.clip(self.params_.pi, eps, 1.0))
        log_A = np.log(np.clip(self.params_.A, eps, 1.0))
        log_B = self._log_gaussian_prob(X, self.params_.means, self.params_.covars)
        ll, _ = self._forward_log(log_pi, log_A, log_B)
        return ll

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Algoritmul Viterbi în log-spațiu:
        găsește cea mai probabilă secvență de stări ascunse z_0..z_{T-1}.
        """
        if self.params_ is None:
            raise RuntimeError("Modelul nu este antrenat. Apelează .fit(X) mai întâi.")
        X = np.asarray(X, dtype=np.float64)
        T, _ = X.shape
        K = self.n_states
        eps = 1e-12

        log_pi = np.log(np.clip(self.params_.pi, eps, 1.0))
        log_A = np.log(np.clip(self.params_.A, eps, 1.0))
        log_B = self._log_gaussian_prob(X, self.params_.means, self.params_.covars)

        delta = np.empty((T, K), dtype=np.float64)
        psi = np.zeros((T, K), dtype=np.int64)

        delta[0] = log_pi + log_B[0]
        for t in range(1, T):
            # scores[j, k] = delta[t-1, j] + log_A[j, k]
            scores = delta[t - 1][:, None] + log_A  # (K, K)
            psi[t] = np.argmax(scores, axis=0)
            delta[t] = np.max(scores, axis=0) + log_B[t]

        states = np.empty(T, dtype=np.int64)
        states[-1] = int(np.argmax(delta[-1]))
        for t in range(T - 2, -1, -1):
            states[t] = psi[t + 1, states[t + 1]]

        return states


def fit_multistart_ghmm(
    X_train: np.ndarray,
    n_states: int = 3,
    n_restarts: int = 30,
    cov_type: str = "diag",
) -> CustomGaussianHMM:
    """Rulează mai multe inițializări EM (Baum-Welch) și alege modelul cu log-likelihood maxim."""
    best_model: CustomGaussianHMM | None = None
    best_score = -np.inf

    for seed in range(n_restarts):
        model = CustomGaussianHMM(
            n_states=n_states,
            n_iter=150,
            tol=1e-4,
            reg_covar=1e-5,
            cov_type=cov_type,
            seed=seed,
        ).fit(X_train)

        # Evităm soluțiile degenerate în care o stare are prea puține zile decodate pe train
        states_train = model.predict(X_train)
        _, counts = np.unique(states_train, return_counts=True)
        if len(counts) < n_states or counts.min() < 10:
            continue

        ll = model.score(X_train)
        if ll > best_score:
            best_score = ll
            best_model = model

    if best_model is None:
        raise RuntimeError("Nicio inițializare nu a produs un model valid cu toate stările populate.")
    return best_model