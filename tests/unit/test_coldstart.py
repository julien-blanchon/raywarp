"""The first start: texture mip chains, the warm-up of the first frame, OptiX's PTX compiles."""

import numpy as np
import pytest
import warp as wp
from conftest import make_scene

import raywarp as rw
from raywarp.core.pipeline import warmup
from raywarp.core.pipeline.textures import uploader

_XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" castshadow="true"/>
    <light pos="1 1 2" dir="0 0 -1" castshadow="true"/>
    <camera name="cam" pos="0 -3 1.2" xyaxes="1 0 0 0 0.35 1"/>
    <geom type="plane" size="3 3 0.1" rgba="0.7 0.7 0.7 1"/>
    <geom type="sphere" pos="0 0 0.5" size="0.5" rgba="0.8 0.3 0.2 1"/>
    <geom type="box" pos="0.9 0.3 0.3" size="0.2 0.2 0.3" rgba="0.2 0.4 0.9 1"/>
  </worldbody>
</mujoco>
"""


def _warp_chain(img: np.ndarray) -> list[np.ndarray]:
  """Warp's own host mip chain of `img`."""
  t = wp.Texture2D.__new__(wp.Texture2D)
  t._ndim = 2
  t._mip_shapes = wp.Texture2D._compute_mip_shapes((img.shape[1], img.shape[0], 1), 2, 0)
  t._num_mip_levels = len(t._mip_shapes)
  return wp.Texture2D._generate_mipmap_chain(t, img)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16])
@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (8, 1), (32, 64), (256, 128)])
def test_mip_chain_matches_warp(dtype, shape):
  """Power-of-two mip filters retain Warp's texels bit for bit, including 1-texel axes."""
  rng = np.random.default_rng(0)
  img = (
    rng.integers(0, 256, (*shape, 4)).astype(np.uint8)
    if dtype == np.uint8
    else (rng.random((*shape, 4)) * 3.0).astype(np.float16)
  )
  fast = uploader.box_chain(img)  # pyrefly: ignore[bad-argument-type]  # a uint8 or float16 image
  ref = _warp_chain(img)
  assert len(ref) == len(fast)
  for a, b in zip(ref, fast, strict=True):
    assert a.shape == b.shape and a.dtype == b.dtype
    np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))


_GI = rw.settings.GI(enabled=True)


@pytest.mark.parametrize(
  ("settings", "listed", "absent"),
  [
    ({}, ("pipeline.cameras", "pipeline.worlds.validator_kernels"), ("kernels.abi.rays",)),
    (
      {"gi": _GI, "lighting": rw.settings.Lights(light_grid=True), "outputs": rw.Outputs.of("rgb", "motion")},
      ("trace.accel.bounds", "shade.lights.pack", "shade.lights.flood", "post.temporal.history"),
      ("shade.gi.relight", "trace.accel.lbvh"),
    ),
    (
      {"gi": _GI, "per_world": rw.PerWorld(material=["color"], pose=["*"]), "nworld": 2},
      ("shade.gi.relight", "shade.gi.slots", "trace.accel.lbvh"),
      (),
    ),
  ],
  ids=["plain", "indirect light, light grid and motion", "random worlds"],
)
def test_the_warm_up_lists_the_modules_of_the_first_frames(settings, listed, absent) -> None:
  """Each module once, with kernels; a missing one compiles alone in a frame, one too many is a
  compile for nothing."""
  s = make_scene(_XML, cam_res=(16, 16), performance=rw.settings.Performance(traversal="software"), **settings)
  names = [m.name for m in warmup.first_frame(s.r.context(), s.r._backend)]
  assert len(names) == len(set(names)), names
  assert all(wp.get_module(n).kernels for n in names), names
  assert {f"raywarp.core.{m}" for m in listed} <= set(names)
  assert not {f"raywarp.core.{m}" for m in absent} & set(names)


def _optix_available() -> bool:
  if not wp.is_cuda_available():
    return False
  from raywarp.core.pipeline.platform.device import device_caps

  return device_caps("cuda:0").optix.available


@pytest.mark.skipif(not _optix_available(), reason="OptiX backend unavailable (CUDA / driver OptiX / SDK headers)")
def test_cold_optix_build_compiles_each_program_once(tmp_path, monkeypatch):
  """With empty caches every program's PTX compiles once, and the frame matches the software
  traversal."""
  from raywarp.core.trace.optix import ptx

  compiled = []
  compile_ptx = ptx.compile_ptx

  def counted(module):
    compiled.append(module.name)
    return compile_ptx(module)

  monkeypatch.setattr(ptx, "_PTX", {})
  monkeypatch.setattr(ptx, "compile_ptx", counted)
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  kw = {"cam_res": (24, 16), "outputs": rw.Outputs.of("rgb")}
  optix = make_scene(_XML, performance=rw.settings.Performance(traversal="optix"), **kw).render()
  assert compiled and len(set(compiled)) == len(compiled)
  software = make_scene(_XML, performance=rw.settings.Performance(traversal="software"), **kw).render()
  np.testing.assert_allclose(optix.rgb(), software.rgb(), atol=3 / 255)


def test_warmup_compile_error_is_raised_by_wait(monkeypatch):
  """A compile error on a warm-up thread is raised by `wait` (it was dropped)."""
  s = make_scene(_XML, cam_res=(16, 16), performance=rw.settings.Performance(traversal="software"))

  def failing(device, mods):
    raise RuntimeError("compile failed")

  monkeypatch.setattr(warmup.Warmup, "_run", staticmethod(failing))
  w = warmup.start(s.r.context(), s.r._backend)
  with pytest.raises(RuntimeError, match="compile failed"):
    w.wait()


@pytest.mark.parametrize("backend_name", ["software", "optix"])
def test_backend_close_drains_owned_warmup_threads(monkeypatch, backend_name):
  """Closing either backend waits for actual warmup workers and their predecessor chain."""
  import threading
  from concurrent.futures import ThreadPoolExecutor

  from raywarp.core.trace.optix_backend import OptixBackend
  from raywarp.core.trace.software_backend import SoftwareBackend

  with wp.ScopedDevice("cpu"):
    s = make_scene(
      _XML, cam_res=(2, 2), gi=rw.settings.GI(enabled=False), performance=rw.settings.Performance(traversal="software")
    )
  s.r._backend.prepare(s.r.context(), wait=True)
  backend = SoftwareBackend() if backend_name == "software" else OptixBackend()
  entered, release, close_started = threading.Event(), threading.Event(), threading.Event()

  def blocked(device, mods):
    entered.set()
    if not release.wait(3):
      raise RuntimeError("test did not release compilation")

  monkeypatch.setattr(warmup.Warmup, "_run", staticmethod(blocked))
  first = warmup.start(s.r.context(), s.r._backend)
  last = warmup.start(s.r.context(), s.r._backend, after=first)
  backend.warm = last

  def close():
    close_started.set()
    backend.close()

  try:
    assert entered.wait(3)
    with ThreadPoolExecutor(max_workers=1) as pool:
      future = pool.submit(close)
      try:
        assert close_started.wait(3)
        with pytest.raises(TimeoutError):
          future.result(timeout=0.05)
      finally:
        release.set()
      future.result(timeout=3)
    assert backend.warm is None
    assert all(not pending._thread.is_alive() for pending in (first, last))
    backend.close()
  finally:
    release.set()
    last.join()
    s.r.close()
