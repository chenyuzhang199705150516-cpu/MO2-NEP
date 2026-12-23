"""Train joint-spectrum LNEP from scratch on the local SnO2 dataset.

Uses nep_accuracy.in: 3000 epochs, two stages, and a persistent 144/16 split.
No pretrained potential is loaded. An existing output checkpoint resumes;
pass --fresh for a new optimizer/model or --output for a separate experiment.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, *HERE.parents) if (p / "torchnep" / "__init__.py").is_file()), None)
if ROOT is not None:
    sys.path.insert(0, str(ROOT))

from torchnep import run_training

if __name__ == "__main__":
    run_training("nep_generalization.in", "train.xyz", "output",
                 # Keep this long CUDA/DDP run on eager kernels.  In the
                 # Python 3.11 + PyTorch 2.7.1 environment used here,
                 # Inductor-backed training can eventually corrupt None's
                 # refcount and abort with ``none_dealloc`` during backward.
                 # Re-enable only after the Python/PyTorch compiler stack is
                 # upgraded and the long-run compile path has been verified.
                 base_dir=HERE, device="cuda", use_compile=False)
