"""The CUDA source of the GPU-free OptiX tests."""

from __future__ import annotations

import warp as wp


def cuda_source(module: wp.Module) -> str:
  """The module's CUDA source as Warp's build would generate it (private Warp API: test only)."""
  from warp._src.context import ModuleBuilder

  options = module.resolve_options(wp.config, block_dim=256) | {"output_arch": None, "block_dim": 256}
  return ModuleBuilder(module, options).codegen("cuda")
