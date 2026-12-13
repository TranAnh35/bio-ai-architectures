"""Stage 5 Biological Validation Tests (Synthetic CI-Safe + Optional Real Rupprecht 2024 TIFFs)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.candidate1_mgdan.bio_validation import (
    evaluate_recording_bio_predictions,
    extract_territory_dff,
    run_rupprecht2024_validation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUPPRECHT_DIR = REPO_ROOT / "data" / "rupprecht2024"


def test_bio_validation_synthetic_ar1_ca2_contraction_and_ko4() -> None:
    """Synthetic AR(1) Ca2+ movie must satisfy CT1 exponential contraction > null AND Intact > KO4_IP3R2."""
    torch.manual_seed(42)
    T, H, W = 240, 16, 16
    # Generate 16 spatial territories with slow AR(1) Ca2+ transients (tau ~ 10 frames)
    mov = torch.full((T, H, W), 100.0)
    ca = torch.zeros(16)
    for t in range(T):
        # Sparse bursts on 3/16 territories
        burst = torch.zeros(16)
        if t % 25 == 0:
            burst[:4] = 1.0
        ca = 0.90 * ca + 0.10 * burst + 0.005 * torch.randn(16).abs()
        for r in range(4):
            for c in range(4):
                mov[t, r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4] += 50.0 * ca[r * 4 + c]

    dff = extract_territory_dff(mov, grid_rows=4, grid_cols=4)
    assert dff.shape == (T, 16)
    res = evaluate_recording_bio_predictions(dff, seed=0)
    assert res["tau_1e_median"] >= 3.0
    assert res["exp_r2_real"] > res["exp_r2_null"]
    assert res["locked_frac_intact"] > res["locked_frac_ko4"]


@pytest.mark.skipif(not RUPPRECHT_DIR.is_dir() or not list(RUPPRECHT_DIR.glob("*.tif")), reason="Rupprecht 2024 TIFFs absent")
def test_bio_validation_real_rupprecht2024_sample() -> None:
    """Verify Stage 5 pipeline runs cleanly on real Rupprecht 2024 2-photon recordings when present."""
    res = run_rupprecht2024_validation(data_dir=str(RUPPRECHT_DIR), max_files=2)
    assert res["num_recordings"] == 2
    assert res["tau_1e_median"] > 5.0
    assert res["locked_frac_intact_mean"] > res["locked_frac_ko4_mean"]
