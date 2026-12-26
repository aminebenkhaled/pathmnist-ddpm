"""FID between two image folders, through pytorch-fid."""

import inspect
from pathlib import Path

import numpy as np
import scipy.linalg

if "disp" not in inspect.signature(scipy.linalg.sqrtm).parameters:
    # Recent SciPy versions dropped the `disp` argument that pytorch-fid 0.3.0 still passes.
    _sqrtm = scipy.linalg.sqrtm

    def _sqrtm_with_disp(matrix, disp=True):
        root = _sqrtm(matrix)
        return root if disp else (root, np.nan)

    scipy.linalg.sqrtm = _sqrtm_with_disp

from pytorch_fid.fid_score import calculate_fid_given_paths  # noqa: E402


def compute_fid(real_dir: Path, fake_dir: Path, device: str, dims: int = 2048) -> float:
    paths = [str(real_dir), str(fake_dir)]
    return float(calculate_fid_given_paths(paths, batch_size=50, device=device, dims=dims))
