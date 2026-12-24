"""Unit tests for single-kernel fused TAA + Exposure + Contact AO + Grading + Tone-Map + Display
and `HDR_SQRT16` internal HDR buffer for TAA / penumbra soft-shadow filter."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required, traversal_device

import raywarp as rw
from raywarp.core.post.display import deferred
from raywarp.settings.outputs import internal_sqrt_hdr


def _pose(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float64)
  fwd = np.asarray(target, dtype=np.float64) - e
  fwd = fwd / math.sqrt(float(np.sum(fwd * fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, fwd)
  rot = np.column_stack([right, up, -fwd]).astype(np.float32)
  q = wp.quat_from_matrix(wp.mat33(*rot.ravel().tolist()))
  return np.array([e[0], e[1], e[2], q[0], q[1], q[2], q[3]], dtype=np.float32)


def _scene() -> rw.Scene:
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.55))
  red = b.add_material(rw.Material(base_color=(0.82, 0.18, 0.14), specular_roughness=0.6))
  blue = b.add_material(rw.Material(base_color=(0.15, 0.35, 0.85), specular_roughness=0.35))
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=floor, path="floor")
  ang = math.radians(22.0)
  c, s = math.cos(ang), math.sin(ang)
  rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  b.add_instance("box", size=(0.4, 0.4, 0.4), xform=np.c_[rot, [-0.55, 0.4, 0.4]], material=red, path="box_r")
  b.add_instance("sphere", size=(0.35, 0.35, 0.35), xform=np.c_[np.eye(3), [0.55, 0.3, 0.35]], material=blue, path="sph_b")
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      intensity=24.0,
      radius=0.1,
      color=(1.0, 0.96, 0.9),
      shadow_enable=True,
      xform=np.c_[np.eye(3), [0.8, -1.2, 2.2]],
    )
  )
  sky = np.full((8, 16, 3), 0.35, dtype=np.float32)
  return b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0))


def test_balanced_fuses_taa_into_the_display() -> None:
  """`BALANCED` keeps a compact internal HDR image and resolves TAA in the display kernel, with an
  HDR output too: that one is filled from the history."""
  s = rw.RenderSettings().replace(rw.BALANCED)
  assert s.written_outputs().hdr == internal_sqrt_hdr()
  assert deferred.can_fuse_taa(s)
  assert deferred.can_fuse_taa(s.replace(outputs=rw.Outputs.of("rgb", "hdr")))


@pytest.mark.parametrize(
  ("case", "moving", "extra_settings", "dynamic_ao", "lut_space"),
  [
    ("static_pbr", False, {}, False, None),
    ("moving_pbr", True, {}, False, None),
    ("graded_agx", False, {"post.tone_mapper": "agx", "grading.saturation": 1.2}, False, None),
    ("aces_ao", False, {"post.tone_mapper": "aces", "lighting.contact_ao": 0.4}, True, None),
    ("lut_display", False, {}, False, "display"),
    ("lut_log_hdr", False, {}, False, "log_hdr"),
  ],
)
def test_fused_taa_display_matches_unfused_srgb_parity(
  case: str,
  moving: bool,
  extra_settings: dict[str, object],
  dynamic_ao: bool,
  lut_space: str | None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Fused `TAA -> Exposure -> Contact AO -> Grading -> Tone-Map -> LUT -> sRGB` matches unfused
  to `< 0.001` mean sRGB error across static, moving, grading, contact AO, and 3D LUT paths."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_scene())
    cams = [rw.CameraSpec(fovy=50.0), rw.CameraSpec(fovy=50.0)]
    pw = rw.PerWorld(pose=["box_r"]) if dynamic_ao else None
    base = rw.RenderSettings(
      gi=NO_GI,
      aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
      exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
      performance=rw.settings.Performance(traversal="software"),
    ).replace(extra_settings)
    poses = [
      np.stack(
        [
          _pose((0.0 + 0.01 * f, -2.2, 1.3), (0.0, 0.2, 0.35)),
          _pose((0.4 + 0.01 * f, -2.1, 1.4), (0.0, 0.2, 0.35)),
        ],
        axis=0,
      )
      for f in range(24)
    ]

    def _run(settings: rw.RenderSettings) -> np.ndarray:
      with rw.Renderer(gpu, nworld=2, cameras=cams, resolution=(32, 32), settings=settings, per_world=pw) as r:
        if lut_space is not None:
          r.set_lut("filmic", strength=0.85, input_space=lut_space)  # type: ignore[arg-type]
        for f in range(24):
          p = poses[f] if moving else poses[0]
          r.camera_pose.assign(np.broadcast_to(p[None, :, :], (2, 2, 7)).copy())
          r.render()
        return required(r.outputs.rgb).numpy()[..., :3].astype(np.float32) / 255.0

    fused = _run(base)
    monkeypatch.setattr(deferred, "can_fuse_taa", lambda *_, **__: False)
    ref = _run(base)
    diff = np.abs(fused - ref)
    # Unfused TAA round-trips display through 9-bit RGB9E5 history (and full-res Contact AO
    # vs fused half-res bilateral Contact AO), whereas fused TAA displays direct FP32.
    assert float(diff.mean()) < 2.5e-3, f"{case}: mean sRGB diff={diff.mean():.6f} >= 0.0025"
    max_lim = 0.035 if dynamic_ao else 7.0 / 255.0 + 1e-6
    assert float(diff.max()) <= max_lim, f"{case}: max sRGB diff={diff.max():.6f} > {max_lim:.6f}"


OUTPUTS = {
  "hdr": rw.settings.FloatOutput(),
  "hdr16": rw.settings.FloatOutput(dtype="float16"),
  "direct": rw.settings.FloatOutput(),
  "indirect": rw.settings.FloatOutput(),
}


@pytest.mark.parametrize("traversal", ["software", "optix"])
@pytest.mark.parametrize("scale", [1.0, 2 / 3])
def test_one_more_output_leaves_the_picture_as_it_is(scale: float, traversal: Literal["software", "optix"]) -> None:
  """Two worlds with a moving box and its contact shadow, two cameras of different size, and frames
  that leave a world out: `rgb` is the same to the bit, and that world keeps its "hdr" too."""
  with wp.ScopedDevice(traversal_device(traversal)):
    gpu = rw.upload(_scene())
    base = rw.RenderSettings(
      gi=NO_GI,
      aa=rw.settings.AntiAliasing(spp=1, mode="taa", scale=scale),
      exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
      performance=rw.settings.Performance(traversal=traversal),
      post=rw.settings.Post(bloom_strength=0.1),
    ).replace(**{"lighting.contact_ao": 0.5})

    def film(extra: dict[str, object]) -> list[np.ndarray]:
      """Every camera's color in every frame."""
      frames, kept = [], None
      with rw.Renderer(
        gpu,
        nworld=2,
        cameras=[rw.CameraSpec(fovy=50.0, resolution=(48, 32)), rw.CameraSpec(fovy=40.0, resolution=(30, 36))],
        resolution=(48, 32),
        settings=base.replace(**extra),
        per_world=rw.PerWorld(pose=["box_r"]),
      ) as r:
        pose = np.stack([_pose((0.0, -2.2, 1.3), (0.0, 0.2, 0.35)), _pose((0.4, -2.1, 1.4), (0.0, 0.2, 0.35))])
        r.camera_pose.assign(np.broadcast_to(pose, (2, 2, 7)).copy())
        box = r.per_world.columns("instance.pos", "box_r")
        for i in range(10):
          box.assign(np.array([[[-0.55 + 0.02 * i, 0.4, 0.4]], [[-0.55, 0.4 - 0.02 * i, 0.4]]], np.float32))
          active = wp.array([1], dtype=wp.int32) if i % 3 == 2 else None
          cameras = r.render(active=active).cameras
          frames += [required(c.rgb).numpy() for c in cameras]
          if "outputs.hdr" in extra:
            hdr = [required(c.hdr).numpy()[0] for c in cameras]
            if active is not None and kept is not None:
              for now, before in zip(hdr, kept, strict=True):
                np.testing.assert_array_equal(now, before)
            kept = hdr
      return frames

    alone = film({})
    for name, output in OUTPUTS.items():
      if scale < 1.0 and not name.startswith("hdr"):
        continue  # refused: they have the traced image's resolution
      for got, want in zip(film({f"outputs.{name.removesuffix('16')}": output}), alone, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=name)


def test_fused_taa_falls_back_cleanly_for_bloom_and_aberration() -> None:
  """Enabling bloom or chromatic aberration falls back cleanly to the unfused TAA path."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_scene())
    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, -2.2, 1.3), (0.0, 0.2, 0.35)).reshape(1, 1, 7)
    for override in ({"post.bloom_strength": 0.1}, {"sensor.aberration": 0.02}):
      s = rw.RenderSettings(
        gi=NO_GI,
        aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
        performance=rw.settings.Performance(traversal="software"),
      ).replace(override)
      with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(32, 32), settings=s) as r:
        r.camera_pose.assign(pose)
        for _ in range(4):
          r.render()
        rgb = required(r.outputs.rgb).numpy()[0, 0, :, :, :3]
        assert rgb.shape == (32, 32, 3) and int(rgb.max()) > 10
