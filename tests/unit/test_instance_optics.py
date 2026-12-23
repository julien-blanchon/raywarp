"""The instances' optics (`pipeline/upload/optics.py`): every world sees the same glass, and a
per-world material choice that would change it raises."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import NO_SHADOW
from raywarp.core.pipeline.gpu_scene.gpu_scene import shadow_free
from raywarp.scene.model.types import AlphaMode, InstanceFlags


def _room(*, glass: bool, blend: bool = False) -> rw.Scene:
  """A floor plane and three boxes ("table", "cup", "vase") of opaque materials; with `glass` the
  vase is solid glass, with `blend` the cup an alpha-blended tint (see-through, not
  transmissive)."""
  b = rw.SceneBuilder()
  red = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.1)))
  blue = b.add_material(rw.Material(base_color=(0.1, 0.2, 0.8)))
  cup = blue
  if blend:
    cup = b.add_material(
      rw.Material(base_color=(0.3, 0.6, 0.9), geometry_opacity=0.4, ext=rw.scene.RaywarpExt(alpha_mode=AlphaMode.BLEND))
    )
  vase = b.add_material(rw.Material(transmission_weight=1.0, specular_ior=1.5)) if glass else red
  eye = np.eye(3)
  b.add_instance("plane", material=red, size=(3.0, 3.0, 0.1), path="floor")
  for k, (name, m) in enumerate((("table", red), ("cup", cup), ("vase", vase))):
    b.add_instance("box", material=m, size=(0.2, 0.2, 0.2), xform=np.c_[eye, [float(k), 0.0, 0.3]], path=name)
  b.add_light(rw.Light.sun((0.4, 0.2, -0.9), illuminance=5.0))
  return b.build()


def _renderer(scene: rw.Scene, material: list[str]) -> rw.Renderer:
  """A 2-world renderer on the CPU declaring `material` per world."""
  settings = rw.RenderSettings(outputs=rw.Outputs.of("hdr"), gi=rw.settings.GI(enabled=False))
  per_world = rw.PerWorld(material=material)
  return rw.Renderer(
    rw.upload(scene, "cpu"),
    nworld=2,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(8, 8),
    settings=settings,
    per_world=per_world,
  )


def _choose(r: rw.Renderer, instance: int, material: int) -> None:
  """Gives world 1's `instance` the material `material` and renders until the check is read."""
  table = r.per_world["instance.material"]
  ids = table.numpy()
  ids[1, instance] = material
  table.assign(ids)
  for _ in range(3):
    r.render()


def test_a_world_may_choose_among_opaque_materials_beside_glass() -> None:
  """Materials of the same optics swap per world in a scene with glass, and share its scenery."""
  with wp.ScopedDevice("cpu"), _renderer(_room(glass=True), ["instance.material", "base_color"]) as r:
    _choose(r, 1, 1)
    assert not r.layout.per_world.any()


@pytest.mark.parametrize(("instance", "material"), [(1, 2), (3, 0)])
def test_glass_in_one_world_only_raises(instance: int, material: int) -> None:
  """An opaque table turned glass, or the glass vase turned opaque, in one world: an error."""
  with wp.ScopedDevice("cpu"), _renderer(_room(glass=True), ["instance.material"]) as r:
    with pytest.raises(ValueError, match="every world has the same glass"):
      _choose(r, instance, material)


def test_a_refraction_index_per_world_needs_a_scene_without_glass() -> None:
  """`specular_ior` per world: refused beside solid glass, accepted without."""
  with wp.ScopedDevice("cpu"):
    with pytest.raises(ValueError, match="same glass"):
      _renderer(_room(glass=True), ["specular_ior"])
    _renderer(_room(glass=False, blend=True), ["specular_ior"]).close()


def _glass_on(shape: str) -> rw.Scene:
  """One solid glass instance of type `shape` (a primitive, or "mesh": a closed tetrahedron) over
  an opaque box."""
  b = rw.SceneBuilder()
  glass = b.add_material(rw.Material(transmission_weight=1.0, specular_ior=1.5, specular_roughness=0.0))
  opaque = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.1)))
  eye = np.eye(3)
  at = np.c_[eye, [0.0, 0.0, 0.3]]
  if shape == "mesh":
    tet = b.add_mesh([[0, 0, 0], [0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    b.add_instance("mesh", mesh=tet, material=glass, xform=at)
  else:
    b.add_instance(shape, material=glass, size=(0.25, 0.25, 0.25), xform=at)
  b.add_instance("box", material=opaque, size=(1.0, 1.0, 0.05), xform=np.c_[eye, [0.0, 0.0, -0.05]])
  b.add_light(rw.Light.sun((0.4, 0.2, -0.9), illuminance=5.0))
  return b.build()


def test_glass_shapes_resolve_from_solid_glass_spheres_and_boxes_on_optix() -> None:
  """`Features.glass_shapes`: on with a solid glass primitive, off with solid glass meshes only;
  the wavefront build-word bit carries the scene's value."""
  from raywarp.core.build.variants import resolve, tiers
  from raywarp.core.kernels.abi import toggles
  from raywarp.core.kernels.wf_common import WAVEFRONT_FEATURES
  from raywarp.core.pipeline.platform.device import DeviceCaps, OptixSupport
  from raywarp.core.pipeline.worlds import sharing

  optix_dev = DeviceCaps(
    alias="cuda:0",
    kind="cuda",
    arch=120,
    rt_cores=True,
    graphs=True,
    pinned=True,
    device_textures=True,
    parallel_launch=True,
    blackwell_rtx=True,
  )
  optix_dev.__dict__["optix"] = OptixSupport(available=True, reason=None)
  sw_dev = DeviceCaps(
    alias="cuda:0",
    kind="cuda",
    arch=80,
    rt_cores=False,
    graphs=True,
    pinned=True,
    device_textures=True,
    parallel_launch=True,
    blackwell_rtx=False,
  )
  sw_dev.__dict__["optix"] = OptixSupport(available=False, reason="no RT cores")
  s_optix = rw.RenderSettings(performance=rw.settings.Performance(traversal="optix"))
  s_sw = rw.RenderSettings(performance=rw.settings.Performance(traversal="software"))
  for shape, expect in (("sphere", True), ("box", True), ("capsule", True), ("ellipsoid", True), ("mesh", False)):
    with wp.ScopedDevice("cpu"):
      gpu = rw.upload(_glass_on(shape))
    caps = resolve.RenderCaps(
      scene=gpu,
      layout=sharing.decide(gpu, gpu.binding, spec=None, slots=gpu.tables),
      ncam=1,
      bundle=False,
      distortion=False,
    )
    res = resolve.resolve_features(s_optix, caps, None, optix_dev, casters=1)
    assert res.effective.refraction and res.effective.glass_shapes is expect, shape
    assert bool(tiers.word(WAVEFRONT_FEATURES, res.effective) & toggles.high(toggles.GLASS_SHAPES)) is expect, shape
    soft = resolve.resolve_features(s_sw, caps, None, sw_dev, casters=1)
    assert soft.effective.refraction and soft.effective.glass_shapes is expect, shape
    assert bool(tiers.word(WAVEFRONT_FEATURES, soft.effective) & toggles.high(toggles.GLASS_SHAPES)) is expect, shape


def test_an_instance_that_casts_no_shadow_carries_the_no_shadow_bit() -> None:
  """An instance without `InstanceFlags.CAST_SHADOW` (USD `primvars:doNotCastShadows`): the
  `NO_SHADOW` bit in the instance bits (the shadow queries skip it), its shadow transmittance
  unchanged (no translucent-caster walk for it)."""
  b = rw.SceneBuilder()
  blend = b.add_material(
    rw.Material(base_color=(0.3, 0.6, 0.9), geometry_opacity=0.4, ext=rw.scene.RaywarpExt(alpha_mode=AlphaMode.BLEND))
  )
  opaque = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.1)))
  eye = np.eye(3)
  free = int(InstanceFlags.DEFAULT & ~InstanceFlags.CAST_SHADOW)
  b.add_instance("box", material=blend, size=(0.2, 0.2, 0.2), xform=np.c_[eye, [0.0, 0.0, 0.3]])
  b.add_instance("box", material=opaque, size=(0.2, 0.2, 0.2), xform=np.c_[eye, [1.0, 0.0, 0.3]], flags=free)
  b.add_instance("box", material=opaque, size=(0.2, 0.2, 0.2), xform=np.c_[eye, [2.0, 0.0, 0.3]])
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())
    np.testing.assert_array_equal(shadow_free(gpu), [False, True, False])
    np.testing.assert_array_equal(gpu.instance_shadow_transmit[1:], 0.0)
    np.testing.assert_array_equal((gpu.instance_twosided & NO_SHADOW) != 0, [False, True, False])
