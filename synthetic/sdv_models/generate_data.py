"""Generate synthetic data from a trained SDV model."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

SYNTHESIZER_MAP = {
    "ctgan": CTGANSynthesizer,
    "tvae": TVAESynthesizer,
    "gaussian_copula": GaussianCopulaSynthesizer,
}


def generate_data(
    model_path: str,
    num_rows: int,
    output_path: str,
    synthesizer_type: str = "ctgan",
) -> pd.DataFrame:
    """Load a saved synthesizer and sample rows to parquet."""
    cls = SYNTHESIZER_MAP.get(synthesizer_type, CTGANSynthesizer)
    synthesizer = cls.load(model_path)
    synthetic_df = synthesizer.sample(num_rows=num_rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_parquet(out, index=False)
    return synthetic_df
