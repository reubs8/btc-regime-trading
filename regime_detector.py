from typing import Dict, Optional

import numpy as np
import pandas as pd
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler

FEATURES = ["Returns", "Range", "Volume_Volatility"]
BULL_LABEL = "Bull Run"
BEAR_LABEL = "Bear/Crash"


class RegimeDetector:
    def __init__(self, n_components: int = 7) -> None:
        self.n = n_components
        self.scaler = StandardScaler()
        self.model = hmm.GaussianHMM(
            n_components=n_components,
            covariance_type="full",
            n_iter=200,
            tol=1e-3,
            random_state=42,
            verbose=False,
        )
        self.labels: Dict[int, str] = {}
        self.bull_state: Optional[int] = None
        self.bear_state: Optional[int] = None

    def fit(self, df: pd.DataFrame) -> "RegimeDetector":
        X = self.scaler.fit_transform(df[FEATURES].values)
        self.model.fit(X)
        self._assign_labels()
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        X = self.scaler.transform(df[FEATURES].values)
        states = self.model.predict(X)
        return pd.Series(
            [self.labels[s] for s in states],
            index=df.index,
            name="Regime_Label",
        )

    def _assign_labels(self) -> None:
        # Rank states by their mean Return (first HMM feature dimension)
        means = self.model.means_[:, 0]
        self.bull_state = int(np.argmax(means))
        self.bear_state = int(np.argmin(means))
        neutral_n = 0
        for i in range(self.n):
            if i == self.bull_state:
                self.labels[i] = BULL_LABEL
            elif i == self.bear_state:
                self.labels[i] = BEAR_LABEL
            else:
                self.labels[i] = f"Neutral-{neutral_n}"
                neutral_n += 1

    def state_means_df(self) -> pd.DataFrame:
        return (
            pd.DataFrame(
                {
                    "State": list(self.labels.values()),
                    "Scaled Mean Return": [
                        round(float(self.model.means_[i, 0]), 4)
                        for i in range(self.n)
                    ],
                }
            )
            .sort_values("Scaled Mean Return", ascending=False)
            .reset_index(drop=True)
        )
