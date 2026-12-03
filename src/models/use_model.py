# Loads daily_tfidf_svd_8d.npz, builds standardized observation vectors with volume features and 3-day EMA smoothing
# (prepare_daily_observation_vectors), fits a 3-state diagonal-covariance CustomGaussianHMM on the training split across 30 restarts
# (fit_multistart_ghmm), decodes train/test state sequences via Viterbi (.predict()), and prints the feature list, train/test log-likelihoods, transition matrix A,
# and test state counts.

from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.custom_ghmm import prepare_daily_observation_vectors, fit_multistart_ghmm

npz_path = PROJECT_ROOT / "data" / "representation" / "daily_tfidf_svd_8d.npz"

X, days, n_tweets, is_train, feat_names = prepare_daily_observation_vectors(
    npz_path=npz_path,
    add_volume_features=True,
    ema_span=3,
)

X_train = X[is_train]
X_test = X[~is_train]

hmm = fit_multistart_ghmm(X_train, n_states=3, n_restarts=30, cov_type="diag")

train_states = hmm.predict(X_train)
test_states = hmm.predict(X_test)

print("Features used:", feat_names)
print("Train log-likelihood:", round(hmm.score(X_train), 2))
print("Test log-likelihood :", round(hmm.score(X_test), 2))
print("Transition matrix A:\n", np.round(hmm.params_.A, 3))
print("Test state counts   :", np.bincount(test_states, minlength=3))