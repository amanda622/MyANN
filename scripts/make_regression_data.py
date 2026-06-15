"""Generate a small synthetic regression dataset (reproducible, fixed seed).

Replaces the missing `fake_reg.csv` the original notebook referenced via a
hard-coded absolute path. Run from the project root:

    python scripts/make_regression_data.py

writes `data/regression.csv` with columns: feature1, feature2, price.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 500


def make_dataframe(seed: int = SEED, n_rows: int = N_ROWS) -> pd.DataFrame:
    """Build a noisy linear relationship: price = 3*f1 + 2*f2 + 50 + noise."""
    rng = np.random.default_rng(seed)
    feature1 = rng.uniform(0, 100, n_rows)
    feature2 = rng.uniform(0, 100, n_rows)
    noise = rng.normal(0, 10, n_rows)
    price = 3.0 * feature1 + 2.0 * feature2 + 50.0 + noise
    return pd.DataFrame(
        {
            "feature1": feature1.round(3),
            "feature2": feature2.round(3),
            "price": price.round(3),
        }
    )


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "data" / "regression.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    make_dataframe().to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
