"""mini-isp: a small, readable image signal processor for teaching.

Modules:
    bayer    -- black-level correction, CFA masks, mosaic/demosaic
    color    -- white-balance gains and colour-correction matrices
    tone     -- exposure, gamma / sRGB encoding, histogram statistics
    pipeline -- runs every stage and records intermediates + timings
    raw_io   -- loads .npy / PNG Bayer frames (or simulates one from an RGB photo)
    metrics  -- PSNR / SSIM against a reference image
    viz      -- histogram and stage-strip renderers
"""

from isp.pipeline import ISPParams, ISPResult, run_pipeline

__all__ = ["ISPParams", "ISPResult", "run_pipeline"]
__version__ = "1.0.0"
