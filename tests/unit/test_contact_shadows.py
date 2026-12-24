"""Contact occlusion and its stand-in shapes."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import warp as wp
from conftest import NO_GI
from fixtures.poses import add_box, at, look_at, look_at_pose, rgb8

import raywarp as rw
from raywarp.core.shade.ao import contact as contact_lib
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.lights import EnvironmentLight, LightKind
from raywarp.scene.model.material import Material
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import InstanceKind
from raywarp.scene.model.xform import quat_from_matrix


def _make_room_scene(n_lights: int = 1) -> rw.GpuScene:
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.65, 0.62, 0.58), specular_roughness=0.8))
  wall = b.add_material(rw.Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.85))
  accent = b.add_material(rw.Material(base_color=(0.85, 0.25, 0.20), specular_roughness=0.4))
  add_box(b, (-3.0, -3.0, -0.1), (3.0, 3.0, 0.0), floor)
  add_box(b, (-3.0, 1.2, 0.0), (3.0, 1.4, 2.5), wall)
  xf = np.c_[np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
  xf[:, 3] = (0.0, 0.15, 0.35)
  b.add_instance("box", size=(0.35, 0.35, 0.35), xform=xf, material=accent, path="dyn")
  if n_lights >= 1:
    b.add_light(Light.sun((-0.4, 0.3, -0.85), illuminance=40000.0, color=(1.0, 0.96, 0.92)))
  b.add_environment(EnvironmentLight(intensity=1200.0, color=(0.6, 0.75, 1.0)))
  return rw.upload(b.build(), device="cpu")


def _make_equirect_rays(width: int, height: int) -> np.ndarray:
  """360x180 equirectangular camera-frame rays (`u=0.5 -> -z`, `u=0.75 -> +x`, `u=0/1 -> +z`)."""
  u = (np.arange(width).astype(np.float32) + 0.5) / float(width)
  v = (np.arange(height).astype(np.float32) + 0.5) / float(height)
  uu, vv = np.meshgrid(u, v)
  yaw = (uu - 0.5) * (2.0 * np.pi)
  pitch = (0.5 - vv) * np.pi
  cp = np.cos(pitch)
  rays = np.zeros((height, width, 2, 3), dtype=np.float32)
  rays[..., 1, 0] = np.sin(yaw) * cp
  rays[..., 1, 1] = np.sin(pitch)
  rays[..., 1, 2] = -np.cos(yaw) * cp
  return rays


def test_contact_ao_inside_proxy_continues_other_proxies() -> None:
  """Being inside proxy 0 skips proxy 0 only and still applies occlusion from proxy 1."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(proxies: contact_lib.Proxies, out: wp.array1d[float]):
    both = wp.uint64(3)
    out[0] = contact_lib._visibility(proxies, 0, 0, 0, both, wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.0, 1.0, 0.0))

  with wp.ScopedDevice("cpu"):
    proxies = contact_lib.Proxies()
    proxies.count = 2
    # Proxy 0: large box enclosing p=(0,0,-2). Proxy 1: sphere right above p at (0, 0.6, -2).
    proxies.centre = wp.array([[wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.0, 0.6, -2.0)]], dtype=wp.vec3)
    reach2 = [contact_lib.REACH**2 * 3.0 * half**2 for half in (2.0, 0.3)]
    proxies.centre_reach2 = wp.array([[wp.vec4(0.0, 0.0, -2.0, reach2[0]), wp.vec4(0.0, 0.6, -2.0, reach2[1])]], dtype=wp.vec4)
    eye3 = wp.mat33(np.eye(3, dtype=np.float32))
    proxies.axes = wp.array([[eye3, eye3]], dtype=wp.mat33)
    proxies.half = wp.array([[wp.vec3(2.0, 2.0, 2.0), wp.vec3(0.3, 0.3, 0.3)]], dtype=wp.vec3)
    proxies.kind = wp.array([[contact_lib.KIND_BOX, contact_lib.KIND_SPHERE]], dtype=int)
    proxies.bins = wp.array([[2, 0, 1]], dtype=wp.int16)
    out = wp.zeros(1, dtype=float)
    wp.launch(_k, dim=1, inputs=[proxies, out])
    assert out.numpy()[0] < 0.95


def test_pre_taa_contact_ao_temporally_stable_at_crease() -> None:
  """Pre-TAA jitter-matched Contact AO darkens the floor-wall crease AND stays temporally stable
  across Halton-jittered TAA frames."""
  scene = _make_room_scene()
  pose = look_at_pose((0.0, -1.8, 0.8), (0.0, 0.4, 0.15)).reshape(1, 1, 7)
  base = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    exposure=rw.settings.Exposure(mode="manual", ev100=12.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    performance=rw.settings.Performance(traversal="software"),
  ).replace({"lighting.contact_ao": 0.8})
  frames = []
  with rw.Renderer(
    scene,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(48, 36),
    settings=base,
    per_world=rw.PerWorld(pose=["dyn"]),
  ) as r:
    assert r._display.proxies is not None and r._display.proxies.count > 0
    r.camera_pose.assign(pose)
    for _ in range(10):
      r.render()
      wp.synchronize()
      frames.append(rgb8(r.outputs.rgb)[0, 0])
  # Frame-to-frame stability once converged (jitter-matched pre-TAA AO).
  assert float(np.mean(np.abs(frames[-1] - frames[-2]))) < 1.5
  # Verify AO visibly darkens vs contact_ao=0.0.
  no_ao = base.replace({"lighting.contact_ao": 0.0})
  with rw.Renderer(
    scene,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(48, 36),
    settings=no_ao,
    per_world=rw.PerWorld(pose=["dyn"]),
  ) as r0:
    r0.camera_pose.assign(pose)
    for _ in range(10):
      r0.render()
    wp.synchronize()
    ref = rgb8(r0.outputs.rgb)[0, 0]
  # Verify AO visibly darkens the contact region vs contact_ao=0.0.
  assert float(np.max(ref - frames[-1])) > 5.0
  assert float(frames[-1].mean()) < float(ref.mean()) - 0.1


def test_contact_ao_10k_dynamic_instances_bounded_and_preserves_foreground_ao() -> None:
  """At `10,000` dynamic instances, Contact AO caps active proxies at `MAX_PROXIES` (`1024`), culls
  behind-camera groups, never writes `-1` tile overflow sentinels, and still darkens the floor
  beneath a foreground dynamic cube."""
  n_bg = 9_999
  b = SceneBuilder()
  mat_floor = b.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  mat_obj = b.add_material(Material(base_color=(0.7, 0.3, 0.2), specular_roughness=0.7))

  # Static floor plane at z = 0.
  b.add_instance(
    InstanceKind.PLANE, material=mat_floor, size=(100.0, 100.0, 0.1), xform=np.eye(4, dtype=np.float32)[:3], path="/World/floor"
  )

  # Instance 1: Foreground dynamic cube resting right on the floor directly in front of camera.
  xf_fg = np.eye(4, dtype=np.float32)[:3]
  xf_fg[:, 3] = [0.0, 0.0, 0.30]
  b.add_instance(InstanceKind.BOX, material=mat_obj, size=(0.30, 0.30, 0.30), xform=xf_fg, path="/World/dyn_fg")

  # 9,999 tiny distant / behind-camera dynamic distractors.
  rng = np.random.default_rng(42)
  xs = rng.uniform(-25.0, 25.0, size=n_bg).astype(np.float32)
  ys = rng.uniform(18.0, 45.0, size=n_bg).astype(np.float32)
  # Put half behind the camera (y < -5.0) to verify behind-camera culling too!
  ys[: n_bg // 2] = rng.uniform(-30.0, -6.0, size=n_bg // 2).astype(np.float32)
  zs = rng.uniform(0.5, 8.0, size=n_bg).astype(np.float32)
  eye3 = np.eye(3, dtype=np.float32)
  for i in range(n_bg):
    xf = np.empty((3, 4), dtype=np.float32)
    xf[:, :3] = eye3
    xf[:, 3] = [xs[i], ys[i], zs[i]]
    b.add_instance(InstanceKind.BOX, material=mat_obj, size=(0.04, 0.04, 0.04), xform=xf, path=f"/World/dyn_{i}")

  b.add_light(Light(kind=LightKind.SPHERE, treat_as_point=True, intensity=8.0, xform=np.c_[eye3, [2.0, -3.0, 4.0]]))
  b.add_camera("cam", Camera(xform=look_at((0.0, -2.5, 1.3), (0.0, 0.0, 0.2))))

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())

  pw = rw.PerWorld(pose=["/World/dyn_*"])
  base_cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      **{
        "performance.traversal": "software",
        "gi.enabled": False,
        "lighting.fill": 0.08,
        "exposure.mode": "manual",
        "exposure.ev100": 0.0,
        "outputs": rw.Outputs.of("rgb", "depth"),
      }
    )
  )
  cfg_ao = base_cfg.replace(**{"lighting.contact_ao": 0.9})
  cfg_no_ao = base_cfg.replace(**{"lighting.contact_ao": 0.0})

  with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_ao, per_world=pw) as r_ao:
    assert r_ao._display.proxies is not None
    assert r_ao._display.proxies.raw_count == 10_000
    assert any(name.startswith("gpu.contact_ao(under the 1024") for name in r_ao.scene.report.approximated)
    assert r_ao._display.proxies.count == contact_lib.MAX_PROXIES

    out_ao = r_ao.render()
    assert out_ao.rgb is not None
    rgb_ao = out_ao.rgb.numpy()[0, 0].astype(np.float32)

    # Verify ZERO `-1` tile overflow sentinels anywhere in `bins`.
    bins = r_ao._display.proxies.proxies.bins.numpy()[0]
    counts = bins[:: contact_lib.BIN]
    assert int(counts.min()) >= 0, f"Contact AO tile bin overflowed to -1! min={counts.min()}"
    assert int(counts.max()) <= contact_lib.BIN - 1

  with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_no_ao, per_world=pw) as r_no:
    out_no = r_no.render()
    assert out_no.rgb is not None
    rgb_no = out_no.rgb.numpy()[0, 0].astype(np.float32)

  # The foreground cube must still darken the floor pixels around it compared to contact_ao=0!
  diff = rgb_no[..., :3].mean(axis=-1) - rgb_ao[..., :3].mean(axis=-1)
  assert float(diff.max()) > 3.0, f"foreground contact AO lost under 10k distractors: max diff={diff.max()}"


def test_contact_ao_broadcast_pose_multiworld_warp_debug() -> None:
  """`contact.gather_kernel`, `score_proxies_kernel`, and `gather_compact_kernel` wrap axis-0 of
  broadcast `(1, N)` poses and cameras cleanly under `wp.config.mode='debug'`."""
  code = r"""
import numpy as np
import warp as wp
wp.config.mode = "debug"
wp.init()
from raywarp._base.types import ColorRule, ShapeType
from raywarp.core.kernels.abi.structs import Lens, lens_coefficients
from raywarp.core.shade.ao import contact

dev = wp.get_device("cpu")
nworld, ncam, ninst = 4, 2, 2
inst_type = wp.array([int(ShapeType.SPHERE), int(ShapeType.BOX)], dtype=int, device=dev)
inst_mesh = wp.full((1, ninst), -1, dtype=int, device=dev)
inst_size = wp.full((1, ninst), wp.vec3(0.3, 0.3, 0.3), dtype=wp.vec3, device=dev)
inst_mat = wp.full((1, ninst), -1, dtype=int, device=dev)
inst_col = wp.full((1, ninst), wp.vec4(1.0, 1.0, 1.0, 1.0), dtype=wp.vec4, device=dev)
mat_base = wp.full((1, 1), wp.vec4(1.0, 1.0, 1.0, 1.0), dtype=wp.vec4, device=dev)
vis_slot = wp.zeros(ninst, dtype=int, device=dev)
inst_vis = wp.ones((1, ninst), dtype=int, device=dev)
mesh_c = wp.zeros(1, dtype=wp.vec3, device=dev)
mesh_h = wp.zeros(1, dtype=wp.vec3, device=dev)
mesh_r = wp.zeros(1, dtype=int, device=dev)
kinds = wp.array([contact.KIND_SPHERE, contact.KIND_BOX], dtype=int, device=dev)

# Broadcast (1, N) poses & (1, 1) cameras with nworld=4, ncam=2!
inst_pos = wp.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=wp.vec3, device=dev)
inst_rot = wp.array([[np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)]], dtype=wp.mat33, device=dev)
cam_pos = wp.array([[[0.0, 0.0, 3.0]]], dtype=wp.vec3, device=dev)
cam_rot = wp.array([[np.eye(3, dtype=np.float32)]], dtype=wp.mat33, device=dev)
ids = wp.array([0, 1], dtype=int, device=dev)
cols = wp.array([0, 1], dtype=int, device=dev)
ref = wp.zeros(nworld, dtype=wp.vec3, device=dev)
reach_lim = wp.vec3(1.0e9, 1.0e9, 0.0)

centre = wp.zeros((nworld, ncam * ninst), dtype=wp.vec3, device=dev)
cr2 = wp.zeros((nworld, ncam * ninst), dtype=wp.vec4, device=dev)
axes = wp.zeros((nworld, ncam * ninst), dtype=wp.mat33, device=dev)
half = wp.zeros((nworld, ncam * ninst), dtype=wp.vec3, device=dev)
er = wp.zeros((nworld, ncam * ninst), dtype=float, device=dev)
kind_out = wp.zeros((nworld, ncam * ninst), dtype=int, device=dev)
rect = wp.zeros((nworld, ncam * ninst), dtype=wp.vec4, device=dev)
one = Lens()
one.znear = 0.01
lens = wp.array([one] * ncam, dtype=Lens, device=dev)
sizes = wp.full(ncam, wp.vec2i(64, 48), dtype=wp.vec2i, device=dev)
proxies = contact.Proxies()
proxies.count = ninst
proxies.fovy = wp.ones((1, ncam), dtype=float, device=dev)
proxies.intrinsics = wp.zeros((1, ncam), dtype=wp.vec4, device=dev)
proxies.distortion = wp.zeros((1, ncam), dtype=lens_coefficients, device=dev)

proxies.centre, proxies.centre_reach2, proxies.axes, proxies.half = centre, cr2, axes, half
proxies.ellipsoid_r, proxies.kind, proxies.proxy_rects = er, kind_out, rect
inst = contact.Instances()
inst.color_rule, inst.type, inst.mesh, inst.size = int(ColorRule.TINT), inst_type, inst_mesh, inst_size
inst.material, inst.color, inst.material_base_color = inst_mat, inst_col, mat_base
inst.mesh_centre, inst.mesh_half, inst.mesh_round, inst.kinds = mesh_c, mesh_h, mesh_r, kinds
inst.visible_slot, inst.visible, inst.pos, inst.rot = vis_slot, inst_vis, inst_pos, inst_rot
inst.camera_pos, inst.camera_rot, inst.ids, inst.columns = cam_pos, cam_rot, ids, cols
inst.reference, inst.reach_limits = ref, reach_lim

wp.launch(contact.gather_kernel, dim=(nworld, ncam, ninst), inputs=[inst, lens, sizes], outputs=[proxies], device=dev)
hist = wp.zeros((nworld, ncam, contact._SCORE_BUCKETS), dtype=wp.int32, device=dev)
bucket = wp.zeros((nworld, ncam, ninst), dtype=wp.int32, device=dev)
wp.launch(contact.score_proxies_kernel, dim=(nworld, ncam, ninst), inputs=[inst], outputs=[hist, bucket], device=dev)
cutoff = wp.zeros((nworld, ncam), dtype=wp.vec3i, device=dev)
flags = wp.zeros((2, nworld, ncam, ninst), dtype=wp.int32, device=dev)
rank = wp.zeros_like(flags)
wp.launch(contact.select_cutoff_kernel, dim=(nworld, ncam), inputs=[hist, ninst], outputs=[cutoff], device=dev)
wp.launch(contact.flag_kernel, dim=(nworld, ncam, ninst), inputs=[bucket, cutoff], outputs=[flags], device=dev)
wp.utils.array_scan(flags.flatten(), rank.flatten(), inclusive=False)
half.zero_()
wp.launch(
  contact.gather_compact_kernel,
  dim=(nworld, ncam, ninst),
  inputs=[inst, bucket, cutoff, rank, lens, sizes],
  outputs=[proxies],
  device=dev,
)
assert (np.linalg.norm(half.numpy(), axis=-1) > 0.0).all()
x0, y0, x1, y1 = np.moveaxis(rect.numpy(), -1, 0)
assert (x0 < x1).all() and (y0 < y1).all() and (x0[:, 0] < 32).all() and (x1[:, 0] > 32).all()
print("CONTACT_AO_DEBUG_OK")
"""
  res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
  assert "CONTACT_AO_DEBUG_OK" in res.stdout


def test_contact_ao_skips_reach_culled_instance_no_ghost_shadow() -> None:
  """When a dynamic instance is parked beyond `reach.NEAR_RADIUS` and culled by traversal, Contact
  AO must also skip it (`reach.drawn_in == False`) so it NEVER casts a ghost shadow."""
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=1.0))
  obj_m = b.add_material(rw.Material(base_color=(0.9, 0.3, 0.1), specular_roughness=0.5))
  # Infinite analytic ground plane covers even x = 1500 m.
  b.add_instance("plane", size=(1.0, 1.0, 0.1), material=floor_m, xform=at((0.0, 0.0, 0.0)), path="ground")
  # Two dynamic anchor boxes near origin so world reference stays near 0 and near_radius = 1000 m.
  b.add_instance("box", size=(0.2, 0.2, 0.2), material=obj_m, xform=at((-0.5, 0.0, 0.2)), path="anchor_a")
  b.add_instance("box", size=(0.2, 0.2, 0.2), material=obj_m, xform=at((0.5, 0.0, 0.2)), path="anchor_b")
  # Third dynamic box that will be teleported to x = 1500 m (> 1000 m NEAR_RADIUS).
  parked = b.add_instance("box", size=(0.4, 0.4, 0.4), material=obj_m, xform=at((0.0, 0.5, 0.4)), path="parked")
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
  # Camera aimed straight down at the floor around x = 1500 m (where `parked` gets teleported).
  b.add_camera("far_cam", rw.scene.Camera(xform=look_at((1500.0, -2.5, 1.5), (1500.0, 0.0, 0.0)), focal_length=18.0))

  gpu = rw.upload(b.build(), device="cpu")
  base_settings = rw.RenderSettings(
    gi=NO_GI,
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.0),
    outputs=rw.Outputs.of("rgb", "seg", "depth"),
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(pose=["anchor_a", "anchor_b", "parked"])

  def _render(ao_strength: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with rw.Renderer(
      gpu,
      nworld=1,
      cameras=["far_cam"],
      resolution=(32, 32),
      settings=base_settings.replace(**{"lighting.contact_ao": ao_strength}),
      per_world=pw,
    ) as r:
      parked_pos = r.per_world.columns("instance.pos", "parked")
      # Park the 3rd dynamic box at (1500, 0, 0.4): > NEAR_RADIUS (1000 m) from origin anchors.
      parked_pos.assign(np.array([[[1500.0, 0.0, 0.4]]], dtype=np.float32))
      r.render()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      half = (
        r._display.proxies.proxies.half.numpy().copy() if r._display.proxies is not None else np.zeros((1, 1, 3), np.float32)
      )
      return r.outputs.rgb.numpy()[0, 0].copy(), r.outputs.seg.numpy()[0, 0].copy(), half

  rgb_no_ao, seg_no_ao, _ = _render(0.0)
  rgb_ao, seg_ao, proxy_half = _render(0.95)
  # Culled object must not appear in seg.
  assert not np.any(seg_no_ao == int(parked))
  assert not np.any(seg_ao == int(parked))
  # The culled proxy's gathered half-extent must be zeroed out.
  assert np.all(proxy_half[0, 2] == 0.0), f"expected culled proxy half=0, got {proxy_half[0, 2]}"
  # Zero ghost Contact AO darkening on the floor!
  np.testing.assert_array_equal(rgb_ao, rgb_no_ao)


def test_equirect_360_bundle_camera_contact_ao_accurate_all_around() -> None:
  """`CameraSpec(rays=...)` sets `proxies.is_bundle == 1` (bypassing `fast_pinhole`), leaves
  dynamic box faces unoccluded (no phantom pinhole shadow), and produces accurate Contact AO at
  0 deg, +/-95 deg off-axis, and 180 deg rear in both full-res and half-res TAA modes."""
  r_cam = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
  q = quat_from_matrix(r_cam)
  pose = np.array([[[0.0, 0.0, 0.5, q[0], q[1], q[2], q[3]]]], dtype=np.float32)

  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.65, 0.65, 0.65), specular_weight=0.0, specular_roughness=1.0))
  box_m = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.2), specular_weight=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(6.0, 6.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=floor_m)
  ang = float(np.radians(95.0))
  b.add_instance("box", size=(0.18, 0.18, 0.18), xform=at((0.0, 1.2, 0.18)), material=box_m, path="box_front")
  b.add_instance(
    "box",
    size=(0.18, 0.18, 0.18),
    xform=at((1.2 * np.sin(ang), 1.2 * np.cos(ang), 0.18)),
    material=box_m,
    path="box_right95",
  )
  b.add_instance(
    "box",
    size=(0.18, 0.18, 0.18),
    xform=at((-1.2 * np.sin(ang), 1.2 * np.cos(ang), 0.18)),
    material=box_m,
    path="box_left95",
  )
  b.add_instance("box", size=(0.18, 0.18, 0.18), xform=at((0.0, -1.2, 0.18)), material=box_m, path="box_rear")
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
  scene = rw.upload(b.build(), device="cpu")

  width, height = 128, 64
  cam = rw.CameraSpec(rays=_make_equirect_rays(width, height))
  dyn_names = ["box_front", "box_right95", "box_left95", "box_rear"]

  def _run(ao: float, taa: bool) -> tuple[np.ndarray, np.ndarray, int]:
    cfg = rw.RenderSettings(
      outputs=rw.Outputs.of("rgb", "seg"),
      gi=NO_GI,
      aa=rw.settings.AntiAliasing(spp=1, mode="taa" if taa else "none"),
      lighting=rw.settings.Lights(camera_light=False, contact_ao=ao),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(
      scene,
      nworld=1,
      cameras=[cam],
      resolution=(width, height),
      settings=cfg,
      per_world=rw.PerWorld(pose=dyn_names),
    ) as r:
      r.camera_pose.assign(pose)
      r.render()
      wp.synchronize()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      is_bundle = r._display.proxies.proxies.is_bundle if r._display.proxies is not None else 0
      return r.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float32), r.outputs.seg.numpy()[0, 0].copy(), is_bundle

  u = (np.arange(width) + 0.5) / float(width)
  yaw_deg = (u - 0.5) * 360.0
  front_cols = np.abs(yaw_deg) < 30.0
  side_cols = (np.abs(yaw_deg) > 75.0) & (np.abs(yaw_deg) < 115.0)
  rear_cols = np.abs(yaw_deg) > 155.0

  for taa in (False, True):
    off, seg, _ = _run(0.0, taa)
    on, _, is_bundle = _run(1.0, taa)
    assert is_bundle == 1, f"Bundle camera must set proxies.is_bundle=1 (taa={taa})"
    diff = off - on
    box_mask = seg >= 1
    floor_mask = seg == 0
    if not taa:
      # Full-res Contact AO must never paint phantom pinhole shadow onto dynamic box faces.
      np.testing.assert_array_equal(on[box_mask], off[box_mask])
    front_dark = float(diff[:, front_cols][floor_mask[:, front_cols]].max())
    side_dark = float(diff[:, side_cols][floor_mask[:, side_cols]].max())
    rear_dark = float(diff[:, rear_cols][floor_mask[:, rear_cols]].max())
    assert front_dark >= 10.0, f"Front Contact AO missing (taa={taa}): {front_dark}"
    assert side_dark >= 10.0, f"+/-95 deg Contact AO missing (taa={taa}): {side_dark}"
    assert rear_dark >= 10.0, f"Rear 180 deg Contact AO missing (taa={taa}): {rear_dark}"

  # Sanity check: regular pinhole camera keeps `is_bundle == 0`.
  cfg_pin = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    lighting=rw.settings.Lights(camera_light=False, contact_ao=1.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(
    scene,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(32, 32),
    settings=cfg_pin,
    per_world=rw.PerWorld(pose=["box_front"]),
  ) as r_pin:
    r_pin.camera_pose.assign(pose)
    r_pin.render()
    wp.synchronize()
    assert r_pin._display.proxies is not None and r_pin._display.proxies.proxies.is_bundle == 0
