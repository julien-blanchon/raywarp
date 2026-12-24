"""Material texture maps at a hit: the texture footprint, the texel fetch and the sampled maps.

  make_footprint    the ray cone's footprint in UV space (`Footprint`)
  make_fetch        a texel averaged over the footprint (isotropic, or anisotropic taps)
  make_sample_maps  base color, ORM / occlusion / roughness / metallic, diffuse roughness, the
                    layered roles, opacity, emissive (each texel through its role's texel map)
(the texture frame: `uv_frame.py`; the normal maps and all maps at a hit's texture frame:
`uv_maps.py`). Texels are read at the mip level of the hit's ray cone (`texture.texture_lod`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import warp as wp

from raywarp._base.types import TEX_LAYOUT_BC5_NORMAL, TexRole, tex_affine
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.tables import table_row, texture_id
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.materials import texture
from raywarp.core.shade.materials.material import MaterialTables, Surface
from raywarp.scene.images.colorspace import REC709_Y

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_ROLE_RGB: Final = int(TexRole.RGB)


@wp.struct
class Footprint:
  """A hit's texture footprint: the ray cone on the surface (an ellipse) in UV space.

  Attributes:
    cone: isotropic width (anisotropy 1: sets the mip level, `texture.texture_lod`).
    major: UV vector of the ellipse's major axis (its full length; anisotropic filtering).
    minor: UV vector of its minor axis (its full length); zero when the frame is degenerate (the
      isotropic tap then).
    taps: the most taps along the major axis (1: the isotropic tap; `make_fetch`).
  """

  cone: float
  major: wp.vec2
  minor: wp.vec2
  taps: int


type FetchTexel = Callable[[MaterialTables, int, wp.vec2, Footprint, float], wp.vec4]


@wp.func
def surface_to_uv(
  # In:
  d: wp.vec3,
  tangent: wp.vec3,
  bitangent: wp.vec3,
) -> wp.vec2:
  """UV offset of the surface step `d`: d = T du + B dv in the least-squares sense (zero for a
  degenerate frame)."""
  tt = wp.dot(tangent, tangent)
  tb = wp.dot(tangent, bitangent)
  bb = wp.dot(bitangent, bitangent)
  det = tt * bb - tb * tb
  if det <= 1.0e-20 or not wp.isfinite(det):
    return wp.vec2(0.0)
  rt = wp.dot(tangent, d)
  rb = wp.dot(bitangent, d)
  return wp.vec2(bb * rt - tb * rb, tt * rb - tb * rt) / det


@specialize
def make_footprint(anisotropy: int):
  """footprint(cone, width, local_dir, local_normal, tangent, bitangent) -> Footprint."""

  @wp.func
  def footprint(
    # In:
    cone: float,
    width: float,
    local_dir: wp.vec3,
    local_normal: wp.vec3,
    tangent: wp.vec3,
    bitangent: wp.vec3,
  ) -> Footprint:
    """The footprint of a ray cone of `width` hitting the surface along `local_dir`.

    Isotropic (anisotropy 1): one tap of `cone`, the geometric mean of the footprint's axes
    (width across the view, width / |n.d| along it). Anisotropic: the ellipse's axes in UV
    space through the dual basis of (tangent, bitangent) = (dp/du, dp/dv); `make_fetch` spreads
    its taps along the axis that is longer in texels.
    """
    fp = Footprint()
    fp.taps = wp.static(anisotropy)
    fp.cone = cone
    fp.major = wp.vec2(0.0)
    fp.minor = wp.vec2(0.0)
    if wp.static(anisotropy > 1):
      nod = wp.max(wp.abs(wp.dot(local_normal, local_dir)), wp.static(texture.MIN_NOD))
      along = local_dir - local_normal * wp.dot(local_dir, local_normal)
      if wp.length_sq(along) <= 1.0e-12:  # seen head-on: a circle, any in-plane axes
        along = tangent - local_normal * wp.dot(tangent, local_normal)
      if wp.length_sq(along) > 1.0e-12:
        a = wp.normalize(along)
        fp.major = surface_to_uv(a * (width / nod), tangent, bitangent)
        fp.minor = surface_to_uv(wp.cross(local_normal, a) * width, tangent, bitangent)
    return fp

  return footprint


@wp.func
def vary_uv(
  # In:
  v: wp.vec4,
  uv: wp.vec2,
  tangent: wp.vec3,
  bitangent: wp.vec3,
) -> tuple[wp.vec2, wp.vec3, wp.vec3]:
  """`uv` and its frame (tangent, bitangent) = (dp/du, dp/dv) through a material's texture
  variation `v` (`material.tex_variation`: offset, then rotation about the texture's centre);
  unchanged without one.

  The varied coordinates are w = R (uv - c) + c, so their frame is dp/dw = (dp/du) R^T: the
  footprint (`surface_to_uv`) and the normal map's tangent frame follow the rotation (a UV
  rotation by +theta shows the texture, and its relief, turned by -theta).
  """
  uv = uv + wp.vec2(v[0], v[1])
  if v[2] != 0.0:
    c = wp.cos(v[2])
    s = wp.sin(v[2])
    uv = _rotate(uv - wp.vec2(0.5), c, s) + wp.vec2(0.5)
    t = tangent * c - bitangent * s
    bitangent = tangent * s + bitangent * c
    tangent = t
  return uv, tangent, bitangent


@wp.func
def _rotate(
  # In:
  p: wp.vec2,
  c: float,
  s: float,
) -> wp.vec2:
  """`p` rotated by the angle of cosine `c` and sine `s`."""
  return wp.vec2(c * p[0] - s * p[1], s * p[0] + c * p[1])


@wp.func
def ellipse_axes(
  # In:
  major: wp.vec2,
  minor: wp.vec2,
  size: wp.vec2,
) -> tuple[wp.vec2, float, float]:
  """Principal UV axis and texel lengths of an ellipse spanned by `major` / `minor`.

  UV transforms and non-square textures need not preserve perpendicular axes. Eigenvectors of
  A A^T, A = [size * major, size * minor], describe the same ellipse in texture space. Computing
  the short length from |det A| / long avoids cancellation for highly elongated footprints.
  """
  a = wp.cw_mul(major, size)
  b = wp.cw_mul(minor, size)
  if wp.dot(a, b) == 0.0:  # Perpendicular axes are already principal: their lengths directly.
    la = wp.length(a)
    lb = wp.length(b)
    return wp.where(la >= lb, major, minor), wp.max(la, lb), wp.min(la, lb)
  # Covariance squares lengths, and its discriminant squares them again. Scale first so
  # finite large footprints do not overflow.
  scale = wp.max(wp.max(wp.abs(a[0]), wp.abs(a[1])), wp.max(wp.abs(b[0]), wp.abs(b[1])))
  a = a / scale
  b = b / scale
  xx = a[0] * a[0] + b[0] * b[0]
  yy = a[1] * a[1] + b[1] * b[1]
  xy = a[0] * a[1] + b[0] * b[1]
  delta = wp.sqrt((xx - yy) * (xx - yy) + 4.0 * xy * xy)
  longest = 0.5 * (xx + yy + delta)
  if longest <= 0.0:
    return wp.vec2(0.0), 0.0, 0.0
  if delta == 0.0:  # A circle has no preferred axis; the one-tap path only needs its size.
    return major, wp.sqrt(longest) * scale, wp.sqrt(longest) * scale
  direction = wp.vec2(longest - yy, xy)
  if yy > xx:
    direction = wp.vec2(xy, longest - xx)
  longer = wp.sqrt(longest)
  axis = wp.cw_div(wp.normalize(direction) * (longer * scale), size)
  shorter = wp.abs(a[0] * b[1] - a[1] * b[0]) / longer
  return axis, longer * scale, shorter * scale


@specialize
def make_fetch(anisotropy: int):
  """fetch(mats, tex_id, uv, fp, uv_per_length) -> texel averaged over the footprint's taps
  (`anisotropy`: the most compiled in, `Footprint.taps` the settings' up to it, 1 the isotropic
  tap)."""

  @wp.func
  @device_generic
  def fetch[M: MaterialTables](
    # Model:
    mats: M,
    # In:
    tex_id: int,
    uv: wp.vec2,
    fp: Footprint,
    uv_per_length: float,
  ) -> wp.vec4:
    """Texel of texture `tex_id` around `uv` over the footprint (`uv` / `fp` already varied:
    `vary_uv`).

    Isotropic: one tap at the mip level of `fp.cone`. Anisotropic (the hardware scheme, in this
    texture's texels): the ellipse's principal axes measured in texels (a non-square texture or
    UV mapping can also shear the spanning axes), up to `anisotropy` taps along the longer one,
    each at the mip level of the longer axis / taps (at least the shorter axis); a footprint
    less than 2:1 in texels takes one tap at the axes' geometric mean.
    """
    size = mats.tex_size[tex_id]
    layout = mats.tex_layout[tex_id]
    if wp.static(anisotropy == 1):
      return texture.sample_layout(mats.textures[tex_id], layout, uv, texture.texture_lod(fp.cone, uv_per_length, size))
    ntap = int(1)
    step = wp.vec2(0.0)
    lod = float(0.0)
    axis = wp.vec2(0.0)
    longer = float(0.0)
    shorter = float(0.0)
    if fp.taps > 1:
      axis, longer, shorter = ellipse_axes(fp.major, fp.minor, size)
    if longer <= 0.0 or shorter <= 0.0:
      lod = texture.texture_lod(fp.cone, uv_per_length, size)
    elif longer <= 2.0 * shorter:
      # Nearly round: one tap at the axes' geometric mean (the isotropic filter's size).
      lod = wp.log2(wp.max(wp.sqrt(longer * shorter), 1.0e-8))
    else:
      # The ratio is capped before the int conversion (a needle footprint's can exceed the int
      # range); the int min keeps the loop's trip count bounded by `taps` for the compiler.
      ntap = wp.min(int(wp.ceil(wp.min(longer / shorter, float(fp.taps)))), fp.taps)
      step = axis / float(ntap)
      lod = wp.log2(wp.max(wp.max(longer / float(ntap), shorter), 1.0e-8))
    texel = wp.vec4(0.0)
    two_channel_normal = (layout & wp.static(TEX_LAYOUT_BC5_NORMAL)) != 0
    for k in range(ntap):
      along = float(k) - 0.5 * float(ntap - 1)
      tap = texture.sample(mats.textures[tex_id], uv + step * along, lod)
      if two_channel_normal:
        tap = texture.bc5_normal(tap)
      texel += tap
    texel = texel / float(ntap)
    if two_channel_normal:
      return texel
    return texture.stored_channels(texel, layout)

  return fetch


@wp.func
def texel_map(
  # In:
  affine: tex_affine,
  texel: wp.vec4,
) -> wp.vec4:
  """`texel` through a material's texel map of its role: scale * texel + bias."""
  return wp.cw_mul(affine[0], texel) + affine[1]


@wp.func
def _cbrt_pos(
  # In:
  x: float,
) -> float:
  """Cube root for non-negative x (0 at x <= 0)."""
  if x <= 0.0:
    return 0.0
  return wp.pow(x, wp.static(1.0 / 3.0))


@wp.func
def rotate_hue(
  # In:
  rgb_in: wp.vec3,
  hue: float,
) -> wp.vec3:
  """Luminance-preserving Oklab/OKLCH hue rotation of linear RGB `rgb_in` by `hue` [rad], with
  luminance-preserving gamut mapping."""
  if hue == 0.0:
    return rgb_in
  v = wp.max(rgb_in, wp.vec3(0.0))
  # Linear Rec.709 / sRGB -> LMS -> cube root -> Oklab (Ottosson 2020).
  l_ = _cbrt_pos(0.4122214708 * v[0] + 0.5363325363 * v[1] + 0.0514459929 * v[2])
  m_ = _cbrt_pos(0.2119034982 * v[0] + 0.6806995451 * v[1] + 0.1073969566 * v[2])
  s_ = _cbrt_pos(0.0883024619 * v[0] + 0.2817188376 * v[1] + 0.6299787005 * v[2])
  ok_l = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
  ok_a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
  ok_b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
  # Rotate (a, b) in the OKLCH plane at constant perceptual lightness L and chroma C.
  c = wp.cos(hue)
  sn = wp.sin(hue)
  a2 = ok_a * c - ok_b * sn
  b2 = ok_a * sn + ok_b * c
  # Oklab -> LMS' -> cube -> linear Rec.709 / sRGB.
  l2_ = ok_l + 0.3963377774 * a2 + 0.2158037573 * b2
  m2_ = ok_l - 0.1055613458 * a2 - 0.0638541728 * b2
  s2_ = ok_l - 0.0894841775 * a2 - 1.2914855480 * b2
  l2 = l2_ * l2_ * l2_
  m2 = m2_ * m2_ * m2_
  s2 = s2_ * s2_ * s2_
  rgb = wp.vec3(
    4.0767416621 * l2 - 3.3077115913 * m2 + 0.2309699292 * s2,
    -1.2684380046 * l2 + 2.6097574011 * m2 - 0.3413193965 * s2,
    -0.0041960863 * l2 - 0.7034186147 * m2 + 1.7076147010 * s2,
  )
  # Pull out-of-gamut channels toward achromatic grey along constant Rec.709 luminance (no hard
  # channel clipping that boosts brightness or creates albedos > 1).
  y = wp.max(wp.dot(rgb, wp.static(wp.vec3(*REC709_Y))), 0.0)
  min_c = wp.min(rgb[0], wp.min(rgb[1], rgb[2]))
  max_c = wp.max(rgb[0], wp.max(rgb[1], rgb[2]))
  alpha = float(1.0)
  if min_c < 0.0 and y > 0.0:
    alpha = wp.min(alpha, y / (y - min_c))
  in_unit = wp.max(v[0], wp.max(v[1], v[2])) <= 1.0
  if in_unit and max_c > 1.0:
    if y < 1.0:
      alpha = wp.min(alpha, (1.0 - y) / (max_c - y))
    else:
      alpha = 0.0
  r = wp.max(wp.vec3(y) + (rgb - wp.vec3(y)) * alpha, wp.vec3(0.0))
  if in_unit:
    r = wp.min(r, wp.vec3(1.0))
  return r


@wp.func
def widen_roughness(
  # In:
  perceptual_roughness: float,
  alpha2_extra: float,
) -> float:
  """Perceptual roughness whose GGX α² is increased by `alpha2_extra` (capped at 1)."""
  pr = wp.clamp(perceptual_roughness, 0.0, 1.0)
  a2 = wp.min(pr * pr * pr * pr + alpha2_extra, 1.0)
  return wp.sqrt(wp.sqrt(a2))


@wp.func
def role_bit(
  # In:
  role: int,
) -> int:
  """The bit of texture role `role` in a word of roles."""
  return 1 << role


def _roles(*roles: TexRole) -> int:
  return sum(1 << int(r) for r in roles)


_COLOR_ROLES: Final = _roles(TexRole.RGB, TexRole.RGBA, TexRole.EMISSIVE, TexRole.FUZZ, TexRole.SPECULAR_COLOR)
_BASE_ROLES: Final = _roles(TexRole.RGB, TexRole.RGBA)
NORMAL_ROLES: Final = _roles(TexRole.NORMAL, TexRole.COAT_NORMAL)


@specialize
def make_sampled_roles(f: Features):
  """sampled_roles(bits, bits2) -> the word of the texture roles this build reads: those of `f`
  whose class and slot bits (`toggles.CLASS_*`, `MAP_*`) are on; a constant once they are bound."""
  base = _BASE_ROLES if f.base_color_map else 0
  orm = _roles(TexRole.ORM, TexRole.OCCLUSION, TexRole.ROUGHNESS, TexRole.METALLIC) if f.orm_map else 0
  normal = _roles(TexRole.NORMAL) if f.normal_map else 0
  opacity = _roles(TexRole.OPACITY) if f.opacity_map else 0
  emissive = _roles(TexRole.EMISSIVE) if f.emissive_map else 0
  diffuse = _roles(TexRole.DIFFUSE_ROUGHNESS) if f.diffuse_roughness_map else 0
  layers = (_roles(TexRole.ANISOTROPY) if f.layered_maps and f.specular_anisotropy else 0) | (
    _roles(TexRole.FUZZ) if f.layered_maps and f.fuzz else 0
  )
  layers |= NORMAL_ROLES if f.coat_normal_map else 0
  gate = toggles.bound_on(f.bound)
  field = toggles.bound_on(f.bound, high=True)

  @wp.func
  def sampled_roles(
    # In:
    bits: int,
    bits2: int,
  ) -> int:
    """The roles read (see `make_sampled_roles`)."""
    on = int(0)
    if gate(bits, wp.static(toggles.CLASS_BASE_MAP)):
      on = on | wp.static(base)
    if gate(bits, wp.static(toggles.CLASS_MAPS)):
      if field(bits2, wp.static(toggles.MAP_ORM)):
        on = on | wp.static(orm)
      if field(bits2, wp.static(toggles.MAP_NORMAL)):
        on = on | wp.static(normal)
      if field(bits2, wp.static(toggles.MAP_OPACITY)):
        on = on | wp.static(opacity)
      if field(bits2, wp.static(toggles.MAP_EMISSIVE)):
        on = on | wp.static(emissive)
      if field(bits2, wp.static(toggles.MAP_DIFFUSE_ROUGHNESS)):
        on = on | wp.static(diffuse)
    if gate(bits, wp.static(toggles.CLASS_LAYER_MAPS)):
      on = on | wp.static(layers)
    if field(bits2, wp.static(toggles.SURF_EXT)):
      on = on | wp.static(_roles(TexRole.SPECULAR_COLOR))
    return on

  return sampled_roles


@specialize
def make_bound_roles(f: Features):
  """bound_roles(mats, bits2, worldid, mat_id) -> the word of the roles read (`make_sampled_roles`)
  that material `mat_id` binds a texture to in world `worldid`. The color without opacity wins
  against the one with it, the packed map against its parts."""
  sampled_roles = make_sampled_roles(f)

  @wp.func
  @device_generic
  def bound_roles[M: MaterialTables](
    # Model:
    mats: M,
    # In:
    bits2: int,
    worldid: int,
    mat_id: int,
  ) -> int:
    """The material's maps (see `make_bound_roles`)."""
    ids = mats.material_texture
    row = table_row(worldid, ids.shape[0])
    on = sampled_roles(mats.bits, bits2)
    bound = int(0)
    for role in range(wp.static(len(TexRole))):
      if (on >> role) & 1 != 0 and role < ids.shape[2]:
        if ids[row, mat_id, role] >= 0:
          bound = bound | (1 << role)
    if bound & wp.static(_roles(TexRole.RGB)) != 0:
      bound = bound & ~wp.static(_roles(TexRole.RGBA))
    if bound & wp.static(_roles(TexRole.ORM)) != 0:
      bound = bound & ~wp.static(_roles(TexRole.OCCLUSION, TexRole.ROUGHNESS, TexRole.METALLIC))
    return bound

  return bound_roles


@specialize
def make_sample_maps(f: Features, fetch: FetchTexel):  # noqa: C901, PLR0915 (one branch per role)
  """sample_maps(...) -> (surface, emission, normal texel, coat normal texel) with the maps of the
  material's `roles` (`make_bound_roles`), read one after the other: the code holds one texture
  fetch and one color rotation, whatever the number of maps. The normal maps' texels come back as
  they are (`uv_maps.normal_map` applies them last)."""
  sampled_roles = make_sampled_roles(f)
  specular_aa = f.specular_aa

  @wp.func
  @device_generic
  def sample_maps[M: MaterialTables](  # noqa: C901, PLR0915 (one branch per role)
    # Model:
    mats: M,
    # In:
    roles: int,
    mat_world: int,
    affine_world: int,
    mat_id: int,
    uv: wp.vec2,
    fp: Footprint,
    uv_per_length: float,
    hue: float,
    surface: Surface,
    emission: float,
  ) -> tuple[Surface, float, wp.vec4, wp.vec4]:
    """`surface` (and its emission strength, 0 once an emissive map took it) with the maps.

    `mat_world` / `affine_world`: the rows of the texture and texel-map tables of the hit's world;
    `uv` / `fp`: varied (`vary_uv`); `hue`: the color roles' hue rotation.
    """
    on = sampled_roles(mats.bits, surface.bits2)
    normal = wp.vec4(0.0)
    coat_normal = wp.vec4(0.0)
    if roles & wp.static(_BASE_ROLES) == 0 and hue != 0.0:
      if mats.material_tex_affine[affine_world, mat_id, wp.static(_ROLE_RGB)][1][3] != 0.0:
        surface.base_color = rotate_hue(surface.base_color, hue)
    left = roles
    role = int(-1)
    while left != 0:
      role += 1
      here = left & 1
      left = left >> 1
      if here == 0:
        continue
      texel = fetch(
        mats, texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, role), uv, fp, uv_per_length
      )
      bit = role_bit(role) & on
      if bit == wp.static(_roles(TexRole.NORMAL)):
        normal = texel
        continue
      if bit == wp.static(_roles(TexRole.COAT_NORMAL)):
        coat_normal = texel
        continue
      own = float(0.0)
      if role < mats.material_tex_affine.shape[2]:
        affine = mats.material_tex_affine[affine_world, mat_id, role]
        texel = texel_map(affine, texel)
        own = affine[0][3]  # a packed map's: takes a carried normal spread back out of its roughness
      if bit & wp.static(_COLOR_ROLES) != 0:
        if hue != 0.0:
          turned = rotate_hue(wp.vec3(texel[0], texel[1], texel[2]), hue)
          texel = wp.vec4(turned[0], turned[1], turned[2], texel[3])
      else:
        texel = wp.vec4(
          wp.clamp(texel[0], 0.0, 1.0), wp.clamp(texel[1], 0.0, 1.0), wp.clamp(texel[2], 0.0, 1.0), wp.clamp(texel[3], 0.0, 1.0)
        )
      color = wp.vec3(texel[0], texel[1], texel[2])
      if bit & wp.static(_BASE_ROLES) != 0:
        surface.base_color = wp.cw_mul(surface.base_color, color)
        surface.alpha = surface.alpha * texel[3]
      elif bit == wp.static(_roles(TexRole.ORM)):
        surface.occlusion = texel[0]
        surface.perceptual_roughness = surface.perceptual_roughness * texel[1]
        surface.own_roughness = surface.own_roughness * texel[1] * own
        if wp.static(not specular_aa):  # bounces read the map's own roughness
          surface.perceptual_roughness = surface.perceptual_roughness * own
        surface.metallic = surface.metallic * texel[2]
      elif bit == wp.static(_roles(TexRole.OCCLUSION)):
        surface.occlusion = texel[0]
      elif bit == wp.static(_roles(TexRole.ROUGHNESS)):
        surface.perceptual_roughness = surface.perceptual_roughness * texel[0]
        surface.own_roughness = surface.own_roughness * texel[0]
      elif bit == wp.static(_roles(TexRole.METALLIC)):
        surface.metallic = surface.metallic * texel[0]
      elif bit == wp.static(_roles(TexRole.OPACITY)):
        surface.alpha = surface.alpha * texel[0]
      elif bit == wp.static(_roles(TexRole.EMISSIVE)):
        surface.emissive = color * emission
        emission = 0.0
      elif bit == wp.static(_roles(TexRole.DIFFUSE_ROUGHNESS)):
        surface.diffuse_roughness = surface.diffuse_roughness * texel[0]
      elif bit == wp.static(_roles(TexRole.ANISOTROPY)):
        surface.anisotropy = surface.anisotropy * texel[0]
      elif bit == wp.static(_roles(TexRole.FUZZ)):
        surface.fuzz_color = wp.cw_mul(surface.fuzz_color, color)
        surface.fuzz_alpha = surface.fuzz_alpha * wp.clamp(texel[3], 0.0, 1.0)
      elif bit == wp.static(_roles(TexRole.SPECULAR_COLOR)):
        if not surface.has_specular_color:
          surface.specular_color = wp.vec3(1.0)
          surface.has_specular_color = True
        surface.specular_color = wp.cw_mul(surface.specular_color, color)
    return surface, emission, normal, coat_normal

  return sample_maps
