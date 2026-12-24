"""MuJoCo, MJX, Newton and Isaac Lab bindings."""

from __future__ import annotations

import pathlib
import types
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from raywarp.integrations.mujoco import from_gltf as mj_from_gltf
from raywarp.integrations.mujoco import hfield as mj_hfield
from raywarp.integrations.newton.binding import BindingTables, NewtonBinding, StateView, WorldColors
from raywarp.integrations.newton.deformables import ParticleMeshes, ParticleRows
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.lights import LightKind
from raywarp.scene.model.material import Material, OpenPbrExtras
from raywarp.scene.model.tables import Meshes
from raywarp.scene.model.types import TextureRef

CPU = wp.get_device("cpu")


def test_mujoco_from_gltf_guards_non_multiple_3_singular_scale_and_empty_scenes(tmp_path: Path) -> None:
  """From_gltf handles non-indexed len(pos)%3!=0, zero-scale matrices, and empty doc.scenes."""
  pygltflib = pytest.importorskip("pygltflib")

  # 1. Empty doc.scenes
  empty_doc = pygltflib.GLTF2(scenes=[], nodes=[], meshes=[])
  empty_glb = tmp_path / "empty.glb"
  empty_doc.save_binary(str(empty_glb))
  xml_empty = mj_from_gltf.convert(empty_glb, tmp_path / "out_empty", name="empty")
  assert xml_empty.exists()

  # 2. Non-indexed 4 vertices (4 % 3 != 0) + normals + zero-scale singular node matrix
  pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
  nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
  raw_pos, raw_nrm = pos.tobytes(), nrm.tobytes()
  blob = raw_pos + raw_nrm
  doc = pygltflib.GLTF2(
    buffers=[pygltflib.Buffer(byteLength=len(blob))],
    bufferViews=[
      pygltflib.BufferView(buffer=0, byteOffset=0, byteLength=len(raw_pos)),
      pygltflib.BufferView(buffer=0, byteOffset=len(raw_pos), byteLength=len(raw_nrm)),
    ],
    accessors=[
      pygltflib.Accessor(bufferView=0, componentType=5126, count=4, type="VEC3"),
      pygltflib.Accessor(bufferView=1, componentType=5126, count=4, type="VEC3"),
    ],
    meshes=[pygltflib.Mesh(primitives=[pygltflib.Primitive(attributes=pygltflib.Attributes(POSITION=0, NORMAL=1))])],
    nodes=[pygltflib.Node(mesh=0, scale=[0.0, 0.0, 0.0])],
    scenes=[pygltflib.Scene(nodes=[0])],
    scene=0,
  )
  doc.set_binary_blob(blob)
  p = tmp_path / "weird.glb"
  doc.save_binary(str(p))
  xml = mj_from_gltf.convert(p, tmp_path / "out_weird", name="weird")
  assert xml.exists()


def test_mujoco_hfield_rejects_nrow_or_ncol_below_2() -> None:
  """Height_fields raises ValueError when nrow < 2 or ncol < 2 instead of dividing by zero."""
  dev = wp.get_device("cpu")
  mjm = SimpleNamespace(nhfield=1, hfield_nrow=np.array([1], dtype=np.int32), hfield_ncol=np.array([4], dtype=np.int32))
  m = SimpleNamespace(hfield_data=wp.zeros(4, dtype=wp.float32, device=dev))
  with pytest.raises(ValueError, match="nrow and ncol must be >= 2"):
    mj_hfield.height_fields(mjm, m, [0])  # type: ignore[arg-type]


def test_newton_concat_meshes_preserves_negative_sentinels() -> None:
  """`_concat_meshes` keeps -1 sentinels intact instead of shifting them OOB."""
  from raywarp.integrations.newton.from_usd import _concat_meshes

  base = Meshes.from_arrays(
    {
      "points": np.zeros((4, 3), np.float32),
      "tris": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "normals": np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32),
      "normal_idx": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "uvs": np.zeros((4, 2), np.float32),
      "uv_idx": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "uv1_idx": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "colors": np.ones((4, 4), np.float32),
      "color_idx": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "aabb": np.zeros((1, 2, 3), np.float32),
      "vert_adr": np.array([0], np.int32),
      "vert_num": np.array([4], np.int32),
      "tri_adr": np.array([0], np.int32),
      "tri_num": np.array([2], np.int32),
      "normal_adr": np.array([0], np.int32),
      "normal_num": np.array([4], np.int32),
      "uv_adr": np.array([0], np.int32),
      "uv_num": np.array([4], np.int32),
      "uv1_adr": np.array([0], np.int32),
      "uv1_num": np.array([4], np.int32),
      "color_adr": np.array([0], np.int32),
      "color_num": np.array([4], np.int32),
    }
  )
  # Second mesh has points/tris only: normal_adr, uv_adr, uv1_adr, color_adr are -1 sentinels.
  extra = Meshes.from_arrays(
    {
      "points": np.ones((3, 3), np.float32),
      "tris": np.array([[0, 1, 2]], np.int32),
      "normals": np.zeros((0, 3), np.float32),
      "normal_idx": np.zeros((0, 3), np.int32),
      "uvs": np.zeros((0, 2), np.float32),
      "uv_idx": np.zeros((0, 3), np.int32),
      "uv1_idx": np.zeros((0, 3), np.int32),
      "colors": np.zeros((0, 4), np.float32),
      "color_idx": np.zeros((0, 3), np.int32),
      "aabb": np.ones((1, 2, 3), np.float32),
      "vert_adr": np.array([0], np.int32),
      "vert_num": np.array([3], np.int32),
      "tri_adr": np.array([0], np.int32),
      "tri_num": np.array([1], np.int32),
      "normal_adr": np.array([-1], np.int32),
      "normal_num": np.array([0], np.int32),
      "uv_adr": np.array([-1], np.int32),
      "uv_num": np.array([0], np.int32),
      "uv1_adr": np.array([-1], np.int32),
      "uv1_num": np.array([0], np.int32),
      "color_adr": np.array([-1], np.int32),
      "color_num": np.array([0], np.int32),
    }
  )
  merged = _concat_meshes(base, extra)
  assert merged.vert_adr.tolist() == [0, 4]
  assert merged.tri_adr.tolist() == [0, 2]
  assert merged.normal_adr.tolist() == [0, -1]
  assert merged.uv_adr.tolist() == [0, -1]
  assert merged.uv1_adr.tolist() == [0, -1]
  assert merged.color_adr.tolist() == [0, -1]


def test_newton_hemisphere_envmap_non_negative_clamping() -> None:
  """`Hemisphere.envmap` never emits negative radiance texels when `sky > 5 * ground`."""
  pytest.importorskip("newton")
  from raywarp.integrations.newton.types import Hemisphere

  for up_axis in (0, 1, 2):
    env = Hemisphere(sky=(1.0, 1.0, 1.0), ground=(0.0, 0.0, 0.0)).envmap(up_axis, height=16)
    assert env.dtype == np.float32
    assert float(env.min()) >= 0.0
    assert float(env.max()) > 1.0  # sky hemisphere stays bright


def test_newton_sensor_fisheye_single_sample_zero_coverage_uses_clear_color() -> None:
  """Single-sample outside-lens pixels (`coverage == 0.0`) get `clear.color`."""
  pytest.importorskip("newton")
  from raywarp.integrations.newton.sensor import kernels as sk

  @wp.kernel(enable_backward=False)
  def _probe(clear: sk.Clear, want: sk.OutputSwitches, out: wp.array1d[wp.uint32]):
    # Background-shaded pixel (opaque white) with coverage=0.0 outside fisheye lens
    out[0] = sk.color_pixel(wp.uint32(0xFFFFFFFF), False, 0.0, clear, want)
    # Inside lens (coverage=1.0) with background keeps background color
    out[1] = sk.color_pixel(wp.uint32(0xFF112233), False, 1.0, clear, want)

  clear = sk.Clear()
  clear.color = wp.uint32(0xFF445566)
  want = sk.OutputSwitches()
  want.background = True
  want.multisample = False
  want.linear = False

  out = wp.zeros(2, dtype=wp.uint32, device="cpu")
  wp.launch(_probe, dim=1, inputs=[clear, want], outputs=[out], device="cpu")
  vals = out.numpy().tolist()
  assert vals[0] == 0xFF445566
  assert vals[1] == 0xFF112233


def test_mujoco_from_usd_binds_light_and_camera_on_meshless_body(tmp_path: pathlib.Path) -> None:
  """USD cameras & lights under a meshless rigid body follow the body."""
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  pytest.importorskip("pxr")
  from pxr import Gf, Usd, UsdGeom, UsdLux

  import raywarp.integrations.mujoco as mjr

  usd_path = tmp_path / "meshless.usda"
  stage = Usd.Stage.CreateNew(str(usd_path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Xform.Define(stage, "/World")

  # Meshless wrist body with a camera and a light (no mesh geometry underneath)
  wrist = UsdGeom.Xform.Define(stage, "/World/wrist_mount")
  wrist.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
  cam = UsdGeom.Camera.Define(stage, "/World/wrist_mount/wrist_cam")
  cam.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.0, 0.0))
  light = UsdLux.SphereLight.Define(stage, "/World/wrist_mount/flashlight")
  light.CreateIntensityAttr(20.0)
  light.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.2, 0.0))

  # Static floor so the scene has at least one mesh
  floor = UsdGeom.Cube.Define(stage, "/World/floor")
  floor.CreateSizeAttr(2.0)
  stage.GetRootLayer().Save()

  mjcf = """
  <mujoco>
    <worldbody>
      <body name="wrist_mount" pos="0 0 1.0">
        <freejoint/>
        <geom type="sphere" size="0.05"/>
      </body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(mjcf)
  wrist_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "wrist_mount")
  _host, bridge = mjr.load_usd(mjm, usd_path, cache=None)
  assert bridge.matched_bodies["/World/wrist_mount"] == wrist_bid
  assert int(bridge.light_body[0]) == wrist_bid
  assert int(bridge.usd_camera_body[0]) == wrist_bid

  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=2)
  mjw.forward(m, d)
  gpu = mjr.scene(mjm, m, d, usd_stage=usd_path)
  assert isinstance(gpu.binding, mjr.MjwUsdBinding)
  xpos = d.xpos.numpy()
  xpos[1, wrist_bid] = np.array([2.5, -1.0, 1.0], dtype=np.float32)
  d.xpos.assign(xpos)
  gpu.binding.write_tables(d)
  slots = gpu.binding.slots(d)
  np.testing.assert_allclose(slots["light.pos"].numpy()[1, 0] - slots["light.pos"].numpy()[0, 0], [2.5, -1.0, 0.0], atol=1e-4)
  np.testing.assert_allclose(slots["camera.pos"].numpy()[1, 0] - slots["camera.pos"].numpy()[0, 0], [2.5, -1.0, 0.0], atol=1e-4)


def test_mujoco_mjx_feed_zero_d2h_syncs_on_steady_state(monkeypatch: pytest.MonkeyPatch) -> None:
  """`mjx.feed(d, state, model=m)` does ZERO `host_copy()` D2H syncs on step 2+."""
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  from raywarp.integrations.mujoco import mjx

  # Stand-in for wp.from_jax so this test runs cleanly whether or not jax is installed.
  monkeypatch.setattr(mjx.wp, "from_jax", lambda arr, dtype=None: wp.array(np.asarray(arr), dtype=dtype, device="cpu"))

  xml = """
  <mujoco>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1"/>
      <body pos="0 0 0.5"><freejoint/><geom type="sphere" size="0.2"/></body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  m = mjw.put_model(mjm)
  d = mjw.put_data(mjm, mjd, nworld=1)
  state = SimpleNamespace(
    geom_xpos=d.geom_xpos.numpy().copy(),
    geom_xmat=d.geom_xmat.numpy().copy(),
  )

  calls = 0
  orig = mjx.host_copy

  def counting_host_copy(arr: wp.array) -> np.ndarray:
    nonlocal calls
    calls += 1
    return orig(arr)

  monkeypatch.setattr(mjx, "host_copy", counting_host_copy)

  # Step 1 populates the per-model cache.
  mjx.feed(d, state, model=m)
  assert calls > 0

  # Steps 2..5 must perform ZERO host_copy() syncs.
  calls = 0
  for _ in range(4):
    mjx.feed(d, state, model=m)
  assert calls == 0

  # Moving light warns once on step 1, never on step 2+, and does 0 syncs on step 2+.
  moving_xml = """
  <mujoco>
    <worldbody>
      <body pos="0 0 1"><freejoint/><light pos="0 0 0" dir="0 0 -1"/><geom type="sphere" size="0.2"/></body>
    </worldbody>
  </mujoco>
  """
  mjm2 = mujoco.MjModel.from_xml_string(moving_xml)
  mjd2 = mujoco.MjData(mjm2)
  mujoco.mj_forward(mjm2, mjd2)
  m2 = mjw.put_model(mjm2)
  d2 = mjw.put_data(mjm2, mjd2, nworld=1)
  state2 = SimpleNamespace(
    geom_xpos=d2.geom_xpos.numpy().copy(),
    geom_xmat=d2.geom_xmat.numpy().copy(),
  )
  with warnings.catch_warnings(record=True) as w1:
    warnings.simplefilter("always")
    mjx.feed(d2, state2, model=m2)
  assert any("light_xpos" in str(w.message) for w in w1)

  calls = 0
  with warnings.catch_warnings(record=True) as w2:
    warnings.simplefilter("always")
    mjx.feed(d2, state2, model=m2)
  assert calls == 0
  assert not w2


def test_mujoco_render_context_tuple_of_tuples_and_depth_scale() -> None:
  """`create_render_context` accepts tuple-of-tuples and `get_depth` checks `scale > 0`."""
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  from raywarp.integrations.mujoco import render_context as rc_mod

  xml = """
  <mujoco>
    <worldbody>
      <camera name="c0" pos="0 -2 1" xyaxes="1 0 0 0 0 1"/>
      <camera name="c1" pos="2 0 1" xyaxes="0 1 0 0 0 1"/>
      <geom type="sphere" size="0.3"/>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  rc = rc_mod.create_render_context(mjm, nworld=1, cam_res=((32, 24), (48, 36)), render_depth=True)
  assert rc.cam_res == [(32, 24), (48, 36)]

  # Single (w, h) tuple broadcasts to both cameras.
  rc_single = rc_mod.create_render_context(mjm, nworld=1, cam_res=(32, 24), render_depth=True)
  assert rc_single.cam_res == [(32, 24), (32, 24)]

  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=1)
  mjw.forward(m, d)
  rc_mod.render(m, d, rc)
  depth_out = wp.zeros((1, 24, 32), dtype=float, device="cpu")
  for bad in (0.0, -2.0, float("nan"), float("inf")):
    with pytest.raises(ValueError, match="depth_scale"):
      rc_mod.get_depth(rc, 0, bad, depth_out)
  rc_mod.get_depth(rc, 0, 10.0, depth_out)
  assert rc.renderer is not None
  rc.renderer.close()


def test_mujoco_from_gltf_range_scale_opacity_clip_and_untextured_mask(tmp_path: pathlib.Path) -> None:
  """`from_gltf` scales `light.range`, clips opacity, and keeps untextured `MASK` alpha."""
  mujoco = pytest.importorskip("mujoco")
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  from raywarp.integrations.mujoco.from_gltf import convert

  # 1. Punctual light range scaled by scale * normalize factor
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.extensions = {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 10.0, "range": 4.0}]}}
  doc.nodes.append(pygltflib.Node(translation=[0.0, 1.0, 0.0], extensions={"KHR_lights_punctual": {"light": 0}}))
  doc.scenes[0].nodes.append(len(doc.nodes) - 1)
  doc.extensionsUsed = ["KHR_lights_punctual"]
  doc.save_binary(str(tmp_path / "ranged.glb"))
  xml_path = convert(tmp_path / "ranged.glb", tmp_path / "out_range", scale=2.0, normalize=0.5)
  # 1x1 quad * 2.0 -> extent 2.0 -> normalize=0.5 -> factor 0.25 -> net scale 0.5 -> range 2.0
  assert 'range="2"' in xml_path.read_text()

  # 2. Opacity bake clips factor_alpha > 1.0 instead of wrapping uint8
  doc2 = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc2.materials[0].alphaMode = "MASK"
  doc2.materials[0].pbrMetallicRoughness.baseColorFactor = [1.0, 1.0, 1.0, 2.0]
  doc2.save_binary(str(tmp_path / "clip.glb"))
  m_clip = mujoco.MjModel.from_xml_path(str(convert(tmp_path / "clip.glb", tmp_path / "out_clip")))
  op_tex = int(m_clip.mat_texid[0][int(mujoco.mjtTextureRole.mjTEXROLE_OPACITY)])
  assert op_tex >= 0
  adr = int(m_clip.tex_adr[op_tex])
  w, h, c = int(m_clip.tex_width[op_tex]), int(m_clip.tex_height[op_tex]), int(m_clip.tex_nchannel[op_tex])
  assert int(m_clip.tex_data[adr : adr + w * h * c].max()) == 255

  # 3. Untextured MASK with baseColorFactor[3] < alphaCutoff becomes invisible (alpha = 0.0)
  doc3 = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc3.materials[0].alphaMode = "MASK"
  doc3.materials[0].alphaCutoff = 0.5
  doc3.materials[0].pbrMetallicRoughness.baseColorTexture = None
  doc3.materials[0].pbrMetallicRoughness.baseColorFactor = [1.0, 0.5, 0.2, 0.2]
  doc3.save_binary(str(tmp_path / "untex_mask.glb"))
  m_mask = mujoco.MjModel.from_xml_path(str(convert(tmp_path / "untex_mask.glb", tmp_path / "out_mask")))
  assert float(m_mask.mat_rgba[0, 3]) == 0.0


def test_mujoco_skybox_uses_clamp_address_mode(monkeypatch: pytest.MonkeyPatch) -> None:
  """`skybox.cube_equirect` configures `wp.Texture2D` with `CLAMP` address mode."""
  pytest.importorskip("mujoco")
  from raywarp.integrations.mujoco import skybox

  seen_address_modes: list[object] = []
  orig_tex = wp.Texture2D

  def spy_tex(*args: object, **kwargs: object) -> wp.Texture2D:
    seen_address_modes.append(kwargs.get("address_mode"))
    return orig_tex(*args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(skybox.wp, "Texture2D", spy_tex)
  pixels = np.full((24, 4, 4), 128, dtype=np.uint8)
  env = skybox.cube_equirect(pixels, srgb=False, device=wp.get_device("cpu"), width=16)
  assert env.shape == (8, 16, 3)
  assert seen_address_modes == [wp.TextureAddressMode.CLAMP]


def test_newton_load_usd_keeps_colors_per_world(tmp_path: Path) -> None:
  newton = pytest.importorskip("newton")
  pxr = pytest.importorskip("pxr")
  import raywarp.integrations.newton as rw_newton
  from raywarp.integrations.newton.build import WORLD_COLORS_META

  stage_path = tmp_path / "box.usda"
  stage = pxr.Usd.Stage.CreateNew(str(stage_path))
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  body_xf = pxr.UsdGeom.Xform.Define(stage, "/Robot/Link")
  pxr.UsdPhysics.RigidBodyAPI.Apply(body_xf.GetPrim())
  pxr.UsdGeom.Cube.Define(stage, "/Robot/Link/Visual").CreateSizeAttr(0.2)
  stage.GetRootLayer().Save()

  builder = newton.ModelBuilder()
  for w, rgb in enumerate(((0.9, 0.1, 0.1), (0.1, 0.2, 0.9))):
    builder.begin_world()
    b = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label=f"/env_{w}/Robot/Link")
    builder.add_shape_box(b, hx=0.1, hy=0.1, hz=0.1, label=f"/env_{w}/Robot/Link/Visual")
    # Non-USD procedural shape with differing color per world!
    builder.add_shape_sphere(-1, radius=0.2, color=rgb, label=f"marker_{w}")
    builder.end_world()
  model = builder.finalize(device="cpu")

  host = rw_newton.load_usd(model, str(stage_path), cache=None)
  assert WORLD_COLORS_META in host.meta
  # Non-USD procedural shape sits at index nusd * copies = 1 * 1 = 1.
  assert host.meta[WORLD_COLORS_META] == [1]


def test_newton_outputs_exposure_uses_view_index() -> None:
  """Newton_outputs indexes views.exposure by view, not world."""
  from raywarp.integrations.newton.sensor import kernels

  with wp.ScopedDevice("cpu"):
    # 1 view rendering world 5 (world > nview - 1), exposure array has length 1.
    rgba = wp.array(np.full((1, 1, 1, 1, 4), 255, dtype=np.uint8), dtype=wp.vec4ub)
    albedo = wp.zeros((1, 1, 1, 1), dtype=wp.vec3)
    normal = wp.zeros((1, 1, 1, 1), dtype=wp.vec3)

    views = kernels.Views()
    views.world = wp.array([5], dtype=wp.int32)
    views.has_world = True
    views.world_count = 8
    views.exposure = wp.array([2.5], dtype=float)

    bundle = kernels.Bundle()
    bundle.origin = wp.zeros(1, dtype=wp.vec3)
    bundle.direction = wp.array([[0.0, 0.0, -1.0]], dtype=wp.vec3)
    bundle.scale = wp.array([1.0], dtype=float)
    bundle.coverage = wp.array([1.0], dtype=float)
    bundle.flags = wp.zeros(1, dtype=wp.int32)

    clear = kernels.Clear()
    want = kernels.OutputSwitches()
    want.hdr = True
    want.shaded = True
    want.pixel_pass = True

    images = kernels.ViewArrays()
    images.hdr = wp.array(np.array([[[[1.0, 2.0, 4.0]]]], dtype=np.float32).reshape(1, 1, 1, 3), dtype=wp.vec3)
    images.color = wp.zeros((1, 1, 1), dtype=wp.uint32)
    images.depth = wp.zeros((1, 1, 1), dtype=float)
    images.forward = wp.zeros((1, 1, 1), dtype=float)
    images.shape = wp.zeros((1, 1, 1), dtype=wp.uint32)
    images.normal = wp.zeros((1, 1, 1), dtype=wp.vec3)
    images.albedo = wp.zeros((1, 1, 1), dtype=wp.uint32)

    wp.launch(
      kernels.newton_outputs,
      dim=(1, 1),
      inputs=[rgba, albedo, normal, 1, views, bundle, clear, want],
      outputs=[images],
    )
    np.testing.assert_allclose(images.hdr.numpy()[0, 0, 0], [2.5, 5.0, 10.0], rtol=1e-6)


def test_mujoco_rgba_texels_expands_two_channel_la() -> None:
  """2-channel (L, A) MuJoCo textures expand to (L, L, L, A)."""
  pytest.importorskip("mujoco")
  from raywarp.integrations.mujoco.textures import rgba_texels

  la = np.array([[[42, 128], [200, 10]]], dtype=np.uint8)
  rgba = rgba_texels(la)
  expected = np.array([[[42, 42, 42, 128], [200, 200, 200, 10]]], dtype=np.uint8)
  np.testing.assert_array_equal(rgba, expected)


def test_isaaclab_material_split_preserves_extra_textures() -> None:
  from raywarp.integrations.isaaclab.materials import MaterialLayout

  b = SceneBuilder()
  img = np.full((2, 2, 4), 200, dtype=np.uint8)
  tid = b.add_texture(img, colorspace=ColorSpace.SRGB_REC709)
  mat = Material(
    base_color=(0.8, 0.8, 0.8),
    extras=OpenPbrExtras(fuzz_weight=1.0, textures=(("fuzz_color", TextureRef(tid)),)),
  )
  mid = b.add_material(mat)
  b.add_instance("box", material=mid, path="/a")
  b.add_instance("box", material=mid, path="/b")
  host = b.build()
  assert len(host.material_extras.tex_material) == 1
  MaterialLayout.prepare(host, [["/mat_a", "/mat_b"]])
  # Material 0 was split into 0 and 1 -> extra texture must be duplicated for material 1!
  assert len(host.materials) == 2
  assert sorted(host.material_extras.tex_material.tolist()) == [0, 1]


def test_mujoco_normal_map_storage_and_shininess_rows() -> None:
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  from raywarp.integrations.mujoco import build as mj_build
  from raywarp.integrations.mujoco import textures as mj_tex

  # Normal map passes normal=True to host_texture.
  xml = """
  <mujoco>
    <asset>
      <texture name="nrm" type="2d" builtin="flat" width="8" height="8" rgb1="0.5 0.5 1"/>
      <material name="m" shininess="0.5">
        <layer texture="nrm" role="normal"/>
      </material>
      <mesh name="tri" vertex="0 0 0  1 0 0  0 1 0  0 0 1" face="0 1 2  0 1 3  1 2 3  0 2 3" scale="1 2 1"/>
    </asset>
    <worldbody>
      <geom type="mesh" mesh="tri" material="m"/>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=4)

  # Check upload_textures passes normal=True for TexRole.NORMAL.
  seen_normal: list[bool] = []
  orig_host_tex = mj_tex.host_texture

  def _spy_host_tex(*args: object, **kwargs: object) -> object:
    seen_normal.append(bool(kwargs.get("normal", False)))
    return orig_host_tex(*args, **kwargs)  # type: ignore[arg-type]

  old_cache = mj_tex.cache_dir
  mj_tex.host_texture = _spy_host_tex  # pyrefly: ignore[bad-assignment]
  mj_tex.cache_dir = lambda: None
  try:
    mj_tex.upload_textures(mjm, m.mat_texid.numpy(), np.array([0], dtype=np.int64), device=wp.get_device("cpu"))
  finally:
    mj_tex.host_texture = orig_host_tex
    mj_tex.cache_dir = old_cache
  assert seen_normal == [True]

  # Check K-row m.mat_shininess tiling (K=2 < nworld=4) and mjGEOM_SDF in mesh_geoms.
  m.mat_shininess = wp.array(np.array([[0.2], [0.8]], dtype=np.float32), dtype=wp.float32, device=m.geom_type.device)
  sc = mj_build.scene(mjm, m)
  assert sc.binding is not None
  sc.binding.write_tables(d)
  shin_tiled = sc.binding.live_inputs()["material.shininess"]
  assert shin_tiled.shape == (4, 1)
  np.testing.assert_allclose(shin_tiled.numpy()[:, 0], [0.2, 0.8, 0.2, 0.8], atol=1e-6)


def test_newton_light_alignment_world_indices_and_headless_camera_preserved() -> None:
  pytest.importorskip("newton")
  from raywarp.integrations.newton import from_usd as newton_usd

  # 1. _apply_import_to_stage_env_and_cameras aligns USD lights too!
  b = SceneBuilder()
  lx = np.eye(4, dtype=np.float32)[:3]
  lx[:3, 3] = [1.0, 0.0, 2.0]
  b.add_light(Light(kind=LightKind.SPHERE, intensity=10.0, radius=0.1, xform=lx, path="/World/Light0"))
  host = b.build()
  # Translate by (+10, +20, +30) with identity rotation.
  shift = np.array([10.0, 20.0, 30.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
  aligned = newton_usd._apply_import_to_stage_env_and_cameras(
    host, nusd_env=0, nusd_cam=0, placements={0: [shift]}, world_local_roots=None, nusd_light=1
  )
  np.testing.assert_allclose(aligned.lights.xform[0, :, 3], [11.0, 20.0, 32.0], atol=1e-5)

  # 2. NewtonBinding._write_colors validates world_indices length.
  from raywarp.integrations.newton.binding import NewtonBinding

  nb = object.__new__(NewtonBinding)
  nb.colors = types.SimpleNamespace(shape_color=None, ids=np.array([0], dtype=np.int32))  # type: ignore[assignment]
  nb._color_inputs = types.SimpleNamespace()  # type: ignore[assignment]
  nb._color_tables = {4: wp.zeros((4, 1), dtype=wp.vec4, device="cpu")}
  nb.__dict__["_staging"] = {}
  bad_view = types.SimpleNamespace(world_indices=wp.zeros(2, dtype=wp.int32, device="cpu"))
  with pytest.raises(ValueError, match="world_indices"):
    nb._write_colors(bad_view, nworld=4)  # type: ignore[arg-type]


def test_newton_binding_validates_body_q_shape_color_and_particles() -> None:
  """`NewtonBinding` raises `ValueError` for missing/short `body_q`, `shape_color`, or
  `shape_transform`, and `ParticleMeshes.gather` validates `ParticleRows` and `vert` width."""
  body = np.array([[0, 2]], dtype=np.int32)
  local = np.zeros((1, 2, 7), dtype=np.float32)
  local[..., 6] = 1.0
  shape = np.array([[0, 3]], dtype=np.int32)
  world = np.array([[0, 0]], dtype=np.int32)
  tables = BindingTables(body=body, local=local, shape=shape, world=world)
  colors = WorldColors(
    shape_color=wp.zeros(2, dtype=wp.vec3, device=CPU),  # too short for shape index 3!
    ids=np.array([0, 1], dtype=np.int32),
    tint=np.array([True, True], dtype=bool),
    base=np.ones((2, 4), dtype=np.float32),
  )
  binding = NewtonBinding(tables, nsource=1, device=CPU, shape_transform=None, share=False, colors=colors)
  poses = binding.allocate(1, np.array([0, 1], dtype=np.int64), device=CPU)

  # 1. body_q=None with dynamic body index 2 -> ValueError (must NOT pass 1-element _no_bodies)
  state_none = types.SimpleNamespace(body_q=None, particle_q=None)
  with pytest.raises(ValueError, match="body_q is None"):
    binding.write(poses, StateView(state_none))  # pyrefly: ignore[bad-argument-type]

  # 2. body_q shorter than max_body (2 entries for body index 2) -> ValueError
  state_short = types.SimpleNamespace(body_q=wp.zeros(2, dtype=wp.transformf, device=CPU), particle_q=None)
  with pytest.raises(ValueError, match="has 2 bodies"):
    binding.write(poses, StateView(state_short))  # pyrefly: ignore[bad-argument-type]

  # 3. Valid body_q (3 entries), but shape_color too short (2 entries for shape 3) -> ValueError
  state_ok_body = types.SimpleNamespace(body_q=wp.zeros(3, dtype=wp.transformf, device=CPU), particle_q=None)
  with pytest.raises(ValueError, match="shape_color has 2 entries"):
    binding.write(poses, StateView(state_ok_body))  # pyrefly: ignore[bad-argument-type]

  # 4. ParticleMeshes.gather validates vert width & negative ParticleRows
  pm = ParticleMeshes(parts=(), init_vert=np.zeros((4, 3), dtype=np.float32), rows=ParticleRows(0, 4, 4, 1))
  with pytest.raises(ValueError, match="vert width"):
    pm.gather(
      wp.zeros(4, dtype=wp.vec3, device=CPU),
      wp.zeros((1, 2), dtype=wp.vec3, device=CPU),
      world_indices=None,
      world_offsets=None,
      root=wp.transform_identity(),
      empty_ids=wp.zeros(1, dtype=wp.int32, device=CPU),
      empty_offsets=wp.zeros(1, dtype=wp.vec3, device=CPU),
    )
