"""AdeSEG research APIs.

Two independent backbones:
  MedSAM2 Hiera-T/512 -> native video propagation
  Lean-SAM2 Hiera-B+  -> learned multiscale channel-value refinement

Training-only objectives live in adeseg.losses, not the inference pipeline.
"""
__version__ = "0.1.0"
