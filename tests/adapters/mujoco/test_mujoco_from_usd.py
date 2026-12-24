"""CPU integration tests for MuJoCo / mjlab <-> OpenUSD visual fidelity bridge (`from_usd`)."""

from __future__ import annotations

from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import required

pxr = pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

import raywarp as rw
import raywarp.integrations.mujoco as mjr
from raywarp._base.types import NO_SHADOW, TWO_SIDED
from raywarp.core.pipeline.gpu_scene.binding import PoseBuffers


def _make_usd_stage(path: Path) -> Path:
  """Authors an OpenUSD stage with RigidBodyAPI, UsdPreviewSurface, emissive, UsdLux, Camera,
  doubleSided, doNotCastShadows, and UsdSemantics."""
  stage = Usd.Stage.CreateNew(str(path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Xform.Define(stage, "/World")

  # Static floor shifted by stage offset (-1, 0, 0) -> consensus T_import should shift by (+1, 0, 0)
  floor = UsdGeom.Cube.Define(stage, "/World/floor")
  floor.CreateSizeAttr(2.0)
  floor.AddTranslateOp().Set(Gf.Vec3d(-1.0, 0.0, -0.5))
  floor.AddScaleOp().Set(Gf.Vec3f(4.0, 4.0, 0.1))

  # Dynamic RigidBody #1: /World/robot/arm_link (matches MuJoCo body "entity/arm_link")
  arm_xf = UsdGeom.Xform.Define(stage, "/World/robot/arm_link")
  UsdPhysics.RigidBodyAPI.Apply(arm_xf.GetPrim())
  arm_xf.AddTranslateOp().Set(Gf.Vec3d(-1.0, 0.0, 0.5))
  arm_cube = UsdGeom.Cube.Define(stage, "/World/robot/arm_link/visual")
  arm_cube.CreateSizeAttr(0.4)
  arm_cube.CreateDoubleSidedAttr(True)
  arm_cube.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

  # Material with red diffuse + emissiveColor
  mat = UsdShade.Material.Define(stage, "/World/Looks/RedMat")
  sh = UsdShade.Shader.Define(stage, "/World/Looks/RedMat/Preview")
  sh.CreateIdAttr("UsdPreviewSurface")
  sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.1, 0.1))
  sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.2, 0.0, 0.0))
  sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.3)
  mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
  UsdShade.MaterialBindingAPI.Apply(arm_cube.GetPrim()).Bind(mat)

  # Body-attached UsdLux SphereLight under arm_link
  light = UsdLux.SphereLight.Define(stage, "/World/robot/arm_link/wrist_light")
  light.CreateIntensityAttr(50.0)
  light.CreateRadiusAttr(0.05)
  light.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.3))

  # Dynamic RigidBody #2: /World/box_a (matches MuJoCo body "box-a" via mujoco-usd normalization)
  box_xf = UsdGeom.Xform.Define(stage, "/World/box_a")
  UsdPhysics.RigidBodyAPI.Apply(box_xf.GetPrim())
  box_xf.AddTranslateOp().Set(Gf.Vec3d(-0.5, 0.4, 0.5))
  box_cube = UsdGeom.Cube.Define(stage, "/World/box_a/geom")
  box_cube.CreateSizeAttr(0.3)

  # Authored USD Camera (merged after MuJoCo cameras)
  cam = UsdGeom.Camera.Define(stage, "/World/usd_overview")
  cam.AddTranslateOp().Set(Gf.Vec3d(-1.0, -3.0, 1.5))
  cam.AddRotateXOp().Set(65.0)

  stage.GetRootLayer().Save()
  return path


MJCF = """
<mujoco>
  <worldbody>
    <camera name="mj_front" pos="0 -2.5 0.8" xyaxes="1 0 0 0 0.2 0.98" fovy="55"/>
    <body name="entity/arm_link" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.2 0.2 0.2"/>
    </body>
    <body name="box-a" pos="0.5 0.4 0.5">
      <freejoint/>
      <geom type="box" size="0.15 0.15 0.15"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_mujoco_usd_bridge_matching_t_import_lights_cameras_and_batched_render(tmp_path: Path) -> None:
  usd_path = _make_usd_stage(tmp_path / "scene.usda")
  mjm = mujoco.MjModel.from_xml_string(MJCF)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=2)
    mjw.forward(m, d)

  _host, bridge = mjr.load_usd(mjm, usd_path, cache=None)
  # Both mjlab-prefixed ("entity/arm_link") and mujoco-usd normalized ("box-a") bodies matched!
  assert bridge.matched_bodies["/World/robot/arm_link"] == mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "entity/arm_link")
  assert bridge.matched_bodies["/World/box_a"] == mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "box-a")
  # Consensus T_import shifts USD x=-1 -> MuJoCo x=0 (+1, 0, 0)
  np.testing.assert_allclose(bridge.import_transform[:3], [1.0, 0.0, 0.0], atol=1e-4)
  # Body-attached UsdLux light matched to arm_link
  assert int(bridge.light_body[0]) == bridge.matched_bodies["/World/robot/arm_link"]

  # Build via `mujoco.scene(..., usd_stage=...)`
  gpu = mjr.scene(mjm, m, d, usd_stage=usd_path)
  assert isinstance(gpu.binding, mjr.MjwUsdBinding)
  # The model's own look is not drawn: its options do not pass unnoticed.
  for adapter in (mjr.Options(geom_groups=(0,)), mjr.Options(use_skybox=False), mjr.Options(unset_roughness=0.5)):
    with pytest.raises(ValueError, match="usd_stage= the stage is drawn instead"):
      mjr.scene(mjm, m, d, usd_stage=usd_path, adapter=adapter)
  # Merged cameras: MuJoCo camera first (idx 0), then USD camera (idx 1)
  assert gpu.camera_names[0] == "mj_front"
  assert any("usd_overview" in name for name in gpu.camera_names[1:])
  # doubleSided & doNotCastShadows preserved on arm_link visual!
  arm_idx = next(i for i, n in enumerate(gpu.instance_names) if "arm_link" in n)
  assert (int(gpu.instance_twosided[arm_idx]) & TWO_SIDED) != 0
  assert (int(gpu.instance_twosided[arm_idx]) & NO_SHADOW) != 0

  # Move world 1's arm_link to a very different position in d.xpos
  arm_body = bridge.matched_bodies["/World/robot/arm_link"]
  xpos = d.xpos.numpy()
  xpos[1, arm_body] = np.array([1.2, 0.0, 0.5], dtype=np.float32)
  d.xpos.assign(xpos)

  settings = rw.RenderSettings(outputs=rw.Outputs.of("rgb", "depth"))
  with rw.Renderer(gpu, nworld=2, cameras=[0, 1], resolution=(32, 24), settings=settings) as r:
    out = r.render(d)
    assert out.rgb is not None and out.depth is not None
    rgb = out.rgb.numpy()
    depth = out.depth.numpy()
    assert rgb.shape == (2, 2, 24, 32, 4)
    # World 0 and World 1 MUST differ because arm_link moved per world
    assert np.abs(depth[0, 0] - depth[1, 0]).max() > 0.1
    # Body-attached light moved in world 1!
    slots = gpu.binding.slots(d)
    lpos = slots["light.pos"].numpy()
    np.testing.assert_allclose(lpos[1, 0] - lpos[0, 0], [1.2, 0.0, 0.0], atol=1e-4)
    assert lpos.shape[1] == gpu.source_lights

    # slots(None) declares live moving-light and merged camera slots (not baked as static).
    slots_none = gpu.binding.slots(None)
    assert "light.pos" in slots_none and "light.dir" in slots_none and "light.axis" in slots_none
    assert slots_none["light.pos"].shape == (1, gpu.source_lights)
    assert "camera.pos" in slots_none and slots_none["camera.pos"].shape == (1, len(gpu.camera_names))
    assert gpu.tables["camera.pos"].shape == (1, len(gpu.camera_names))

    # sim=None render works with merged cameras and t=0 world poses
    out_none = r.render()
    assert out_none.depth is not None and np.isfinite(out_none.depth.numpy()).all()

  # Zero MuJoCo cameras + USD camera: write_tables reuses pre-allocated dummy buffers.
  xml_nocam = """
  <mujoco>
    <worldbody>
      <body name="entity/arm_link" pos="0 0 0.5">
        <freejoint/>
        <geom type="box" size="0.2 0.2 0.2"/>
      </body>
      <body name="box-a" pos="0.5 0.4 0.5">
        <freejoint/>
        <geom type="box" size="0.15 0.15 0.15"/>
      </body>
    </worldbody>
  </mujoco>
  """
  mjm_nc = mujoco.MjModel.from_xml_string(xml_nocam)
  with wp.ScopedDevice("cpu"):
    m_nc = mjw.put_model(mjm_nc)
    d_nc = mjw.make_data(mjm_nc, nworld=2)
    mjw.forward(m_nc, d_nc)
    gpu_nc = mjr.scene(mjm_nc, m_nc, d_nc, usd_stage=usd_path)
    assert isinstance(gpu_nc.binding, mjr.MjwUsdBinding)
    gpu_nc.binding.write_tables(d_nc)
    assert gpu_nc.binding.slots(d_nc)["camera.pos"].shape == (2, len(gpu_nc.camera_names))


def test_a_renderers_buffers_never_take_the_columns_of_freed_ones(tmp_path: Path) -> None:
  """Python gives a freed object's `id()` to the next one: buffers allocated in the place of freed
  ones whose position array is still held keep their own columns when that array goes too."""
  usd_path = _make_usd_stage(tmp_path / "scene.usda")
  mjm = mujoco.MjModel.from_xml_string(MJCF)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=1)
    mjw.forward(m, d)
  gpu = mjr.scene(mjm, m, d, usd_stage=usd_path)
  arm = next(i for i, name in enumerate(gpu.instance_names) if "arm_link" in name)
  columns = np.array([arm], np.int32)

  def allocate() -> PoseBuffers[int, int]:
    return required(gpu.binding.allocate(1, columns, device=gpu.device))

  made: list[PoseBuffers[int, int]] = []
  held: list[wp.array[wp.vec3, [int, int]]] = []
  freed: set[int] = set()
  while not freed & {id(p) for p in made}:  # until new buffers have the id of freed ones
    old = allocate()
    held.append(old.pos)
    freed.add(id(old))
    del old
    made.append(allocate())
    assert len(made) < 1000
  held.clear()
  for poses in made:
    poses.pos.fill_(wp.vec3(9.0))
    gpu.binding.write(poses, d)
    assert np.abs(poses.pos.numpy()).max() < 9.0
