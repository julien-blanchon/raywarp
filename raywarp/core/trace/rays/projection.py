"""Camera projection: the image window a pinhole / orthographic / intrinsics camera sees.

Vendored from MuJoCo Warp (google-deepmind/mujoco_warp@6c33934b3cc0), whose `compute_ray` holds
both the window and the ray through a pixel. Here the window is its own function, shared by the
rays (`camera.camera_frame_ray`) and their inverse (`camera.project`, temporal reprojection).
"""

from __future__ import annotations

import warp as wp

from raywarp._base.types import ProjectionType

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.func
def camera_window(
  # In:
  projection: int,
  fovy: float,
  sensorsize: wp.vec2,
  intrinsic: wp.vec4,
  img_w: int,
  img_h: int,
  znear: float,
) -> wp.vec4:
  """(left, right, top, bottom) of a camera's image window.

  Perspective: on the plane z = -znear, from fovy or, when the sensor height is set, the
  intrinsics (fx, fy, cx, cy) cropped to the image's aspect; orthographic: on the camera plane,
  `fovy` being the window height.
  """
  inv_img_h = 1.0 / float(img_h)
  aspect = float(img_w) * inv_img_h
  if projection == ProjectionType.ORTHOGRAPHIC:
    sensor_h = fovy
    sensor_w = sensor_h * aspect
    left = -0.5 * sensor_w
    top = 0.5 * sensor_h
    return wp.vec4(left, left + sensor_w, top, -top)
  sensor_h = sensorsize[1]
  # Check if we have intrinsics (sensorsize[1] != 0)
  if sensor_h != 0.0:
    fx = intrinsic[0]
    fy = intrinsic[1]
    cx = intrinsic[2]
    cy = intrinsic[3]
    sensor_w = sensorsize[0]

    target_aspect = aspect
    sensor_aspect = sensor_w / sensor_h
    if target_aspect > sensor_aspect:
      sensor_h = sensor_w / target_aspect
    elif target_aspect < sensor_aspect:
      sensor_w = sensor_h * target_aspect

    inv_fx_znear = znear / fx
    inv_fy_znear = znear / fy
    half_sensor_w = 0.5 * sensor_w
    half_sensor_h = 0.5 * sensor_h
    return wp.vec4(
      -inv_fx_znear * (half_sensor_w - cx),
      inv_fx_znear * (half_sensor_w + cx),
      inv_fy_znear * (half_sensor_h - cy),
      -inv_fy_znear * (half_sensor_h + cy),
    )
  fovy_rad = fovy * wp.static(wp.pi / 180.0)
  half_height = znear * wp.tan(0.5 * fovy_rad)
  half_width = half_height * aspect
  return wp.vec4(-half_width, half_width, half_height, -half_height)
