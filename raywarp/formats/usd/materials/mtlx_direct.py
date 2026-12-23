"""MaterialX OpenPBR, Standard Surface and unlit networks read directly from USD.

A surface shader whose inputs are constants, images (with their UV transform) or simple maths on
them becomes an OpenPBR `Material` without the MaterialX package or the MDL SDK. Nothing is dropped
silently: any other node or input makes `convert` return None, and the network goes through the
MaterialX library's MDL generator (`materialx.py`).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Final, final

import numpy as np
from pxr import Usd, UsdShade

from raywarp.formats.usd import util
from raywarp.formats.usd.materials import udim
from raywarp.formats.usd.materials.context import (
  IDENTITY_UV,
  MTLX_UNLIT,
  UV_PRIMVARS,
  MeshNeeds,
  ShadeContext,
  UvMatrix,
  blend_subsurface,
  compose_uv,
  set_ext,
  uv_matrix,
  uv_primvar_set,
  uv_rows,
)
from raywarp.scene.images import colorspace
from raywarp.scene.images import decode as imaging
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.images.decode import UdimSet
from raywarp.scene.model import normal_map, openpbr
from raywarp.scene.model.material import INPUTS, TEXTURE_SLOTS, Material, OpenPbrExtras
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import (
  CHANNEL_RGB,
  NO_TEXTURE,
  AlphaMode,
  MaterialFlags,
  Slot,
  TextureId,
  TextureRef,
  Wrap,
)

# raywarp's extension inputs on a MaterialX surface shader prim (applied after conversion).
EXT_INPUTS: Final = ("ext:wrap", "ext:anisotropy_rotation")

_OPEN_PBR: Final = "ND_open_pbr_surface_surfaceshader"
_STANDARD_SURFACE: Final = "ND_standard_surface_surfaceshader"

# The OpenPBR input each surface input sets.
_OPEN_PBR_INPUTS: Final = {
  name: name
  for name in INPUTS
  if name not in ("coat_roughness_anisotropy", "geometry_tangent", "geometry_coat_tangent")  # the library reports them
}
_STANDARD_SURFACE_INPUTS: Final = {
  "base": "base_weight",
  "base_color": "base_color",
  "diffuse_roughness": "base_diffuse_roughness",
  "metalness": "base_metalness",
  "specular": "specular_weight",
  "specular_color": "specular_color",
  "specular_roughness": "specular_roughness",
  "specular_IOR": "specular_ior",
  "specular_anisotropy": "specular_roughness_anisotropy",
  "transmission": "transmission_weight",
  "transmission_color": "transmission_color",
  "transmission_depth": "transmission_depth",
  "transmission_scatter": "transmission_scatter",
  "transmission_scatter_anisotropy": "transmission_scatter_anisotropy",
  "coat": "coat_weight",
  "coat_color": "coat_color",
  "coat_roughness": "coat_roughness",
  "coat_IOR": "coat_ior",
  "coat_affect_color": "coat_darkening",
  "sheen": "fuzz_weight",
  "sheen_color": "fuzz_color",
  "emission_color": "emission_color",
  "emission": "emission_luminance",
  "opacity": "geometry_opacity",
  "thin_walled": "geometry_thin_walled",
  "normal": "geometry_normal",
  "coat_normal": "geometry_coat_normal",
}
_UNLIT_INPUTS: Final = {
  "emission_color": "emission_color",
  "emission": "emission_luminance",
  "opacity": "geometry_opacity",
}
# Standard Surface's defaults that differ from OpenPBR's (ASWF MaterialX 1.39.4's translation).
_STANDARD_SURFACE_DEFAULT: Final = Material(
  specular_roughness=0.2,
  coat_roughness=0.1,
  coat_ior=1.5,
  extras=OpenPbrExtras(fuzz_roughness=0.3**0.4, coat_darkening=0.0),
)
# The OpenPBR inputs a texture may drive here: those with a slot, and these extra ones.
_TEXTURED: Final = frozenset(TEXTURE_SLOTS) | {
  "base_diffuse_roughness",
  "specular_color",
  "specular_roughness_anisotropy",
  "fuzz_color",
  "fuzz_roughness",
  "geometry_coat_normal",
}
_NORMALS: Final = ("geometry_normal", "geometry_coat_normal")
# Every OpenPBR input's default value; the ones `OpenPbrExtras` holds.
_EXTRAS: Final = {f.name: f.default for f in dataclasses.fields(OpenPbrExtras)}
_DEFAULTS: Final = {**{f.name: f.default for f in dataclasses.fields(Material)}, **_EXTRAS}
# A dielectric fraction below this shows no specular weight (Standard Surface).
_PURE_METAL: Final = 0.999

# MaterialX address modes.
_WRAPS: Final = {
  "": Wrap.REPEAT,
  "periodic": Wrap.REPEAT,
  "clamp": Wrap.CLAMP,
  "mirror": Wrap.MIRROR,
  "constant": Wrap.BLACK,
}
_MAX_DEPTH: Final = 16
# Channel names of `swizzle`, and of the outputs of `separate3` / `separate4` ("outr").
_CHANNELS: Final = {"r": 0, "g": 1, "b": 2, "a": 3, "x": 0, "y": 1, "z": 2, "w": 3}
_CONSTANTS: Final = {"0": 0.0, "1": 1.0}

type Vec4 = tuple[float, float, float, float]
type Inputs = dict[str, UsdShade.Input]


class _UnsupportedError(Exception):
  """A node or input this reader does not cover (`convert` returns None)."""


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Texture:
  """An image driving an input: `(texel * scale + bias) ** power` of `channel`."""

  path: str
  channel: int
  wrap: tuple[int, int]
  colorspace: ColorSpace | None
  uv: UvMatrix
  uv_set: int
  uv_name: str | None
  tiles: UdimSet | None
  scale: Vec4 = (1.0, 1.0, 1.0, 1.0)
  bias: Vec4 = (0.0, 0.0, 0.0, 0.0)
  power: float = 1.0


# What an input evaluates to: a constant, a texture, or None (nothing authored: the default).
type _Value = tuple[float, ...] | _Texture | None


def _vec4(values: tuple[float, ...], fill: float) -> Vec4:
  """`values` as 4 floats: one repeated, others completed with their last (alpha: `fill`)."""
  if len(values) == 1:
    return (values[0], values[0], values[0], values[0])
  r, g = values[0], values[1]
  return (r, g, values[2] if len(values) > 2 else g, values[3] if len(values) > 3 else fill)


def _affine(tex: _Texture, scale: tuple[float, ...] = (1.0,), bias: tuple[float, ...] = (0.0,)) -> _Texture:
  """`tex * scale + bias`."""
  s, b = _vec4(scale, 1.0), _vec4(bias, 0.0)
  return dataclasses.replace(
    tex,
    scale=(tex.scale[0] * s[0], tex.scale[1] * s[1], tex.scale[2] * s[2], tex.scale[3] * s[3]),
    bias=(tex.bias[0] * s[0] + b[0], tex.bias[1] * s[1] + b[1], tex.bias[2] * s[2] + b[2], tex.bias[3] * s[3] + b[3]),
  )


def _component(value: _Value, i: int) -> tuple[float] | _Texture:
  """Component `i` of a value (0 past a constant's last)."""
  if value is None or not 0 <= i <= 3:
    raise _UnsupportedError
  if isinstance(value, tuple):
    return (value[i] if i < len(value) else 0.0,)
  s, b = value.scale[i], value.bias[i]
  return dataclasses.replace(value, channel=i, scale=(s, s, s, s), bias=(b, b, b, b))


def _require_constant(inputs: Inputs, *names: str) -> None:
  """Raises `_UnsupportedError` when one of `names` is connected to a shader output."""
  if any(name in inputs and util.connected_output(inputs[name]) is not None for name in names):
    raise _UnsupportedError


def _token(inputs: Inputs, name: str) -> str:
  """The value of token input `name` ("": none)."""
  value = util.input_value(inputs, name)
  return "" if value is None else str(value)


def _integer(inputs: Inputs, name: str) -> int:
  """The value of integer input `name` (0: none)."""
  value = util.input_value(inputs, name)
  return 0 if value is None else int(util.as_float(value))


def _pair(values: tuple[float, ...]) -> tuple[float, float]:
  """A vector2, or one value for both components."""
  return (values[0], values[1]) if len(values) > 1 else (values[0], values[0])


def _read_uv(prim: Usd.Prim, depth: int) -> tuple[UvMatrix, int, str | None]:
  """(transform, UV set, primvar) of an image's `texcoord` network."""
  if depth > _MAX_DEPTH:
    raise _UnsupportedError
  node = str(UsdShade.Shader(prim).GetShaderId() or "")
  inputs = util.shader_inputs(prim)
  if node.startswith("ND_geompropvalue"):
    _require_constant(inputs, "geomprop")
    name = _token(inputs, "geomprop")
    index = uv_primvar_set(name)
    if index is None:
      raise _UnsupportedError
    return IDENTITY_UV, index, name
  if node.startswith("ND_texcoord"):
    _require_constant(inputs, "index")
    index = _integer(inputs, "index")
    if index not in (0, 1):
      raise _UnsupportedError
    return IDENTITY_UV, index, None
  if not node.startswith("ND_place2d"):
    raise _UnsupportedError
  _require_constant(inputs, "operationorder", "scale", "rotate", "offset", "pivot")
  if _integer(inputs, "operationorder") != 0:
    raise _UnsupportedError
  sx, sy = (1.0 / s if abs(s) > 1e-12 else 1.0 for s in _pair(util.input_floats(inputs, "scale", (1.0,))))
  rotation = -util.input_floats(inputs, "rotate", (0.0,))[0]
  ox, oy = _pair(util.input_floats(inputs, "offset", (0.0,)))
  px, py = _pair(util.input_floats(inputs, "pivot", (0.0,)))
  to_pivot = uv_matrix((1.0, 1.0), 0.0, (-px, -py))
  from_pivot = uv_matrix((1.0, 1.0), 0.0, (px, py))
  placed = compose_uv(from_pivot, compose_uv(uv_matrix((sx, sy), rotation, (-ox, -oy)), to_pivot))
  uv, uv_set, name = _texcoord(inputs, depth + 1)
  return compose_uv(placed, uv), uv_set, name


def _texcoord(inputs: Inputs, depth: int) -> tuple[UvMatrix, int, str | None]:
  """`_read_uv` of a node's `texcoord` input (unconnected: UV set 0)."""
  source = util.connected_output(inputs["texcoord"]) if "texcoord" in inputs else None
  return (IDENTITY_UV, 0, None) if source is None else _read_uv(source.GetPrim(), depth)


def _tiled(inputs: Inputs) -> UvMatrix:
  """The UV transform of a `tiledimage` node's own inputs."""
  _require_constant(inputs, "uvtiling", "uvoffset", "realworldimagesize", "realworldtilesize")
  if any(util.input_floats(inputs, name, (1.0, 1.0)) != (1.0, 1.0) for name in ("realworldimagesize", "realworldtilesize")):
    raise _UnsupportedError
  ox, oy = _pair(util.input_floats(inputs, "uvoffset", (0.0,)))
  return uv_matrix(_pair(util.input_floats(inputs, "uvtiling", (1.0,))), 0.0, (-ox, -oy))


@final
class _Surface:
  """A surface shader read as OpenPBR inputs: their constant values and textures.

  Reading changes nothing outside it: textures join the scene, and its report the read's, in
  `material`.
  """

  def __init__(self, ctx: ShadeContext, shader: UsdShade.Shader) -> None:
    """A surface with nothing read yet."""
    self.ctx = ctx
    self.report = LoadReport(describe=ctx.report.describe)
    self.prim = shader.GetPrim()
    self.inputs = util.shader_inputs(self.prim)
    self.base = Material()
    self.values: dict[str, float | tuple[float, float, float]] = {}
    self.textures: dict[str, _Texture] = {}
    self.anisotropy_rotation = 0.0
    self.subsurface: tuple[tuple[float, float, float], float] | None = None  # color, weight

  # Networks -------------------------------------------------------------------------------------

  def evaluate(self, inputs: Inputs, name: str, *, color: bool = False, depth: int = 0) -> _Value:
    """What input `name` of `inputs` evaluates to; a constant `color` in linear Rec.709."""
    if name not in inputs:
      return None
    value, attr = util.producing(inputs[name])
    if attr is not None and attr.GetName().startswith("outputs:"):
      return self._node(attr, color=color, depth=depth)
    if value is None:
      return None
    numbers = util.floats(value)
    space = util.colorspace_name(attr) if color and len(numbers) >= 3 else ""
    if space in ("", "lin_rec709", "linear"):
      return numbers
    source = util.colorspace_named(space, report=self.report, where=self.prim)
    if source is None:
      return numbers
    return (*colorspace.to_lin_rec709((numbers[0], numbers[1], numbers[2]), source), *numbers[3:])

  def _node(self, output: Usd.Attribute, *, color: bool, depth: int) -> _Value:
    """What a shader node's `output` evaluates to."""
    if depth > _MAX_DEPTH:
      raise _UnsupportedError
    prim = output.GetPrim()
    node = str(UsdShade.Shader(prim).GetShaderId() or "")
    inputs = util.shader_inputs(prim)
    evaluate = functools.partial(self.evaluate, inputs, color=color, depth=depth + 1)
    if node.startswith(("ND_image_", "ND_tiledimage_")):
      return self._image(prim, node, inputs, color=color)
    if node.startswith("ND_normalmap"):
      return _normal_map(inputs, evaluate("in", color=False))
    if node.startswith(("ND_separate3_", "ND_separate4_")):
      return _component(evaluate("in", color=False), _CHANNELS.get(output.GetBaseName().removeprefix("out"), -1))
    if node.startswith("ND_extract_"):
      return _component(evaluate("in", color=False), _integer(inputs, "index"))
    if node.startswith("ND_swizzle_"):
      return _swizzle(evaluate("in"), _token(inputs, "channels").strip().lower())
    if node.startswith(("ND_convert_", "ND_dot_")):
      return evaluate("in")
    if node.startswith("ND_constant_"):
      return evaluate("value")
    if node.startswith("ND_multiply_"):
      return _product(evaluate("in1"), evaluate("in2"))
    if node.startswith("ND_add_"):
      return _sum(evaluate("in1"), evaluate("in2"))
    if node.startswith(("ND_absval_", "ND_abs_")):  # MaterialX 1.38, 1.39
      value = evaluate("in")
      if isinstance(value, tuple):
        return tuple(abs(v) for v in value)
    if node.startswith("ND_atan2_"):
      y, x = ("iny", "inx") if "iny" in inputs or "inx" in inputs else ("in1", "in2")  # 1.39, 1.38
      return _atan2(evaluate(y, color=False), evaluate(x, color=False))
    raise _UnsupportedError

  def _image(self, prim: Usd.Prim, node: str, inputs: Inputs, *, color: bool) -> _Value:
    """The texture of an `image` / `tiledimage` node; its `default` when it has no file."""
    _require_constant(inputs, "layer", "uaddressmode", "vaddressmode")
    if _token(inputs, "layer"):
      raise _UnsupportedError
    image = udim.image_file(self.ctx, UsdShade.Shader(prim), (0.0, 0.0, 0.0, 1.0), self.report, "mtlx.image")
    if not image.path:
      return util.input_floats(inputs, "default", (0.0,))
    uv, uv_set, uv_name = _texcoord(inputs, 1)
    if node.startswith("ND_tiledimage"):
      uv = compose_uv(_tiled(inputs), uv)
    modes = _token(inputs, "uaddressmode"), _token(inputs, "vaddressmode")
    if any(mode not in _WRAPS for mode in modes):
      raise _UnsupportedError
    is_color = color and ("color3" in node or "color4" in node)
    return _Texture(
      path=image.path,
      channel=0 if node.endswith("_float") else CHANNEL_RGB,
      wrap=(_WRAPS[modes[0]], _WRAPS[modes[1]]),
      colorspace=util.colorspace_of(image.attribute, report=self.report, where=prim) if is_color else ColorSpace.LIN_REC709,
      uv=image.place(uv),
      uv_set=uv_set,
      uv_name=uv_name,
      tiles=image.tiles,
    )

  # Inputs ---------------------------------------------------------------------------------------

  def read(self, names: dict[str, str], *others: str) -> None:
    """Reads the inputs `names` maps to OpenPBR's; any other one authored but `others` and
    raywarp's is unsupported."""
    for name, inp in self.inputs.items():
      known = name in names or name in others or name.startswith("ext:")
      if not known and (inp.GetAttr().HasAuthoredValue() or inp.HasConnectedSource()):
        raise _UnsupportedError
    for name, target in names.items():
      if name in self.inputs:
        self._read(name, target)

  def _read(self, name: str, target: str) -> None:
    """Reads input `name` as OpenPBR's `target`."""
    default = _DEFAULTS.get(target)
    value = self.evaluate(self.inputs, name, color=isinstance(default, tuple))
    if value is None:
      return
    if target in _NORMALS and not (isinstance(value, _Texture) and normal_map.outward(value.scale, value.bias)):
      raise _UnsupportedError
    if isinstance(value, _Texture):
      if target not in _TEXTURED:
        raise _UnsupportedError
      self.textures[target] = value
      if target not in _NORMALS:  # the factor of the texture
        self.values[target] = (1.0, 1.0, 1.0) if isinstance(default, tuple) else 1.0
    elif isinstance(default, tuple):
      self.values[target] = _vec4(value, 1.0)[:3]
    elif isinstance(default, bool):
      self.values[target] = bool(value[0])
    elif target == "geometry_opacity" and len(value) >= 3:
      self.values[target] = sum(value[:3]) / 3.0
    else:
      self.values[target] = value[0]

  def constant(self, name: str, *, color: bool = False) -> tuple[float, ...] | None:
    """The constant value of input `name` (None: not authored)."""
    value = self.evaluate(self.inputs, name, color=color)
    if isinstance(value, _Texture):
      raise _UnsupportedError
    return value

  def read_subsurface(self, weight: str, default: tuple[float, float, float]) -> None:
    """Reads the constant subsurface inputs (`blend_subsurface`)."""
    w, color = self.constant(weight), self.constant("subsurface_color", color=True)
    if w is not None and w[0] > 0.0:
      self.subsurface = (default if color is None else _vec4(color, 1.0)[:3], w[0])

  # The material ---------------------------------------------------------------------------------

  def material(self) -> tuple[Material, MeshNeeds]:
    """The material (its textures added to the scene) and the UV primvars they read."""
    ctx = self.ctx
    ctx.report.merge(self.report)
    ctx.report.count("mtlx.direct")
    slots, extra_textures = [], []
    primvars: dict[int, str | None] = {0: None}  # by UV set: the first one named
    for target, tex in self.textures.items():
      texture = self._add_texture(target, tex)
      if texture == NO_TEXTURE:
        continue
      primvars[tex.uv_set] = primvars.get(tex.uv_set) or tex.uv_name
      baked = tex.power != 1.0
      ref = TextureRef(
        texture,
        channel=0 if baked else tex.channel,
        scale=(1.0, 1.0, 1.0, 1.0) if baked else tex.scale,
        bias=(0.0, 0.0, 0.0, 0.0) if baked else tex.bias,
        uv_xform=uv_rows(tex.uv),
        uv_set=tex.uv_set,
      )
      if target in TEXTURE_SLOTS:
        slots.append((TEXTURE_SLOTS[target], ref))
      else:
        extra_textures.append((target, ref))
    values = {k: v for k, v in self.values.items() if k not in _EXTRAS}
    mat = dataclasses.replace(self.base, textures=tuple(sorted(slots)), **values)  # pyrefly: ignore[bad-argument-type]
    values = {k: v for k, v in self.values.items() if k in _EXTRAS}
    if values or extra_textures:
      textures = tuple(sorted(extra_textures))
      extras = dataclasses.replace(mat.extras or OpenPbrExtras(), textures=textures, **values)  # pyrefly: ignore[bad-argument-type]
      mat = dataclasses.replace(mat, extras=extras)
    if mat.texture(Slot.GEOMETRY_OPACITY) is not None:
      mat = set_ext(mat, alpha_mode=AlphaMode.AUTO)
    elif mat.geometry_opacity < 1.0:
      mat = set_ext(mat, alpha_mode=AlphaMode.BLEND)
    if self.anisotropy_rotation != 0.0:
      mat = set_ext(mat, anisotropy_rotation=self.anisotropy_rotation)
    if self.subsurface is not None:
      mat = blend_subsurface(mat, *self.subsurface)
      ctx.report.approx("mtlx.subsurface(its color blended into the base color)", self.prim)
    mat = openpbr.clamp_material(mat, report=ctx.report, where=self.prim)
    return extensions(self.inputs, mat), MeshNeeds(tuple(primvars[i] or UV_PRIMVARS[i] for i in sorted(primvars)))

  def _add_texture(self, target: str, tex: _Texture) -> TextureId:
    """The scene texture of `tex`, on OpenPBR input `target`."""
    ctx = self.ctx
    if tex.power == 1.0:
      return ctx.texture(tex.path, TEXTURE_SLOTS.get(target, Slot.BASE_COLOR), tex.colorspace, tex.wrap, image=tex.tiles)
    channel = max(tex.channel, 0)
    parameters = (channel, tex.scale[channel], tex.bias[channel], tex.power)
    image = ctx.builder.add_derived_image(
      imaging.Derived(
        sources=(imaging.ImageSource(path=tex.path, max_size=ctx.max_texture_size, transfer="linear"),),
        fn=functools.partial(_power, *parameters),
        channels=1,
        encoding="linear",
        key=("mtlx_pow", tex.path, *parameters, ctx.max_texture_size),
      )
    )
    return NO_TEXTURE if image < 0 else ctx.builder.add_texture(image, colorspace=ColorSpace.LIN_REC709, wrap=tex.wrap)


def _power(channel: int, scale: float, bias: float, power: float, images: list[np.ndarray]) -> np.ndarray:
  """`(texel * scale + bias) ** power` of one channel of an (h, w, c) image."""
  (image,) = images
  plane = image[..., min(channel, image.shape[2] - 1)].astype(np.float32)
  return np.power(np.clip(plane * scale + bias, 0.0, 1.0), power).astype(np.float32)[..., None]


# Nodes ------------------------------------------------------------------------------------------


def _product(a: _Value, b: _Value) -> _Value:
  """`a * b`, one of them constant."""
  if isinstance(a, tuple) and isinstance(b, tuple):
    return tuple(x * y for x, y in zip(_vec4(a, 1.0), _vec4(b, 1.0), strict=True))[: max(len(a), len(b))]
  if isinstance(a, _Texture) and isinstance(b, tuple):
    return _affine(a, scale=b)
  if isinstance(b, _Texture) and isinstance(a, tuple):
    return _affine(b, scale=a)
  raise _UnsupportedError


def _sum(a: _Value, b: _Value) -> _Value:
  """`a + b`, one of them constant."""
  if isinstance(a, tuple) and isinstance(b, tuple):
    return tuple(x + y for x, y in zip(_vec4(a, 0.0), _vec4(b, 0.0), strict=True))[: max(len(a), len(b))]
  if isinstance(a, _Texture) and isinstance(b, tuple):
    return _affine(a, bias=b)
  if isinstance(b, _Texture) and isinstance(a, tuple):
    return _affine(b, bias=a)
  raise _UnsupportedError


def _atan2(y: _Value, x: _Value) -> _Value:
  """`atan2(y, x)` of constants (defaults 0 and 1)."""
  y, x = (0.0,) if y is None else y, (1.0,) if x is None else x
  if isinstance(y, _Texture) or isinstance(x, _Texture):
    raise _UnsupportedError
  return tuple(math.atan2(a, b) for a, b in zip(_vec4(y, 0.0), _vec4(x, 1.0), strict=True))[: max(len(y), len(x))]


def _swizzle(value: _Value, channels: str) -> _Value:
  """`value`'s components picked by `channels` (MaterialX 1.38): of a texture, one component, or
  its own order with a constant alpha."""
  if value is None or not channels or any(c not in _CHANNELS and c not in _CONSTANTS for c in channels):
    raise _UnsupportedError
  if isinstance(value, tuple):
    padded = (*value, *(1.0 if i == 3 else 0.0 for i in range(len(value), 4)))
    return tuple(_CONSTANTS[c] if c in _CONSTANTS else padded[_CHANNELS[c]] for c in channels)
  if all(c in _CONSTANTS for c in channels):
    return tuple(_CONSTANTS[c] for c in channels)
  color, alpha = channels[:3], channels[3:]
  if len(set(color)) == 1 and color[0] in _CHANNELS and alpha in ("", color[0], *_CONSTANTS):
    picked = _component(value, _CHANNELS[color[0]])
  elif color in ("rgb", "xyz") and alpha in ("", "a", "w", *_CONSTANTS):
    picked = dataclasses.replace(value, channel=CHANNEL_RGB)
  else:
    raise _UnsupportedError
  if alpha in _CONSTANTS and isinstance(picked, _Texture):
    return dataclasses.replace(picked, scale=(*picked.scale[:3], 0.0), bias=(*picked.bias[:3], _CONSTANTS[alpha]))
  return picked


def _normal_map(inputs: Inputs, value: _Value) -> _Texture:
  """The tangent-space normals a `normalmap` node decodes from its texture."""
  _require_constant(inputs, "space", "scale", "normal", "tangent")
  if _token(inputs, "space") not in ("", "tangent") or not isinstance(value, _Texture) or value.channel != CHANNEL_RGB:
    raise _UnsupportedError
  scale, bias = normal_map.unpack(_pair(util.input_floats(inputs, "scale", (1.0,))))
  return _affine(value, scale, bias)


# Surfaces ---------------------------------------------------------------------------------------


def _read_standard_surface(surface: _Surface) -> None:
  """Reads a Standard Surface by ASWF MaterialX 1.39.4's translation to OpenPBR."""
  surface.base = _STANDARD_SURFACE_DEFAULT
  surface.read(
    _STANDARD_SURFACE_INPUTS,
    "specular_rotation",
    "transmission_dispersion",
    "thin_film_thickness",
    "thin_film_IOR",
    "sheen_roughness",
    "subsurface",
    "subsurface_color",
    "subsurface_scale",
    "subsurface_radius",
    "subsurface_anisotropy",
  )
  values, textures = surface.values, surface.textures
  metalness = values.get("base_metalness", 0.0)
  if isinstance(metalness, float) and metalness >= _PURE_METAL and "base_metalness" not in textures:
    values["specular_weight"] = 1.0  # `specular` does not scale metals
    textures.pop("specular_weight", None)
  if (rotation := surface.constant("specular_rotation")) is not None:
    surface.anisotropy_rotation = rotation[0] * 2.0 * math.pi
  dispersion = surface.constant("transmission_dispersion")
  if dispersion is not None and dispersion[0] > 0.0:
    values["transmission_dispersion_scale"] = 1.0
    values["transmission_dispersion_abbe_number"] = dispersion[0]
  thickness, ior = surface.constant("thin_film_thickness"), surface.constant("thin_film_IOR")
  if thickness is not None:
    values["thin_film_thickness"] = max(thickness[0], 0.0) * 0.001  # nm -> um
    values["thin_film_weight"] = 1.0 if thickness[0] > 0.0 else 0.0
    values["thin_film_ior"] = 1.5
  if ior is not None:
    values["thin_film_ior"] = ior[0]
  roughness = surface.evaluate(surface.inputs, "sheen_roughness")
  if isinstance(roughness, tuple):
    values["fuzz_roughness"] = max(roughness[0], 0.0) ** 0.4
  elif roughness is not None:
    if roughness.tiles is not None:
      raise _UnsupportedError
    textures["fuzz_roughness"] = dataclasses.replace(roughness, power=0.4)
    values["fuzz_roughness"] = 1.0
  surface.read_subsurface("subsurface", (1.0, 1.0, 1.0))


def _read_open_pbr(surface: _Surface) -> None:
  """Reads an OpenPBR surface."""
  surface.read(
    _OPEN_PBR_INPUTS,
    "subsurface_weight",
    "subsurface_color",
    "subsurface_radius",
    "subsurface_radius_scale",
    "subsurface_scatter_anisotropy",
  )
  surface.read_subsurface("subsurface_weight", (0.8, 0.8, 0.8))


def _read_unlit(surface: _Surface) -> None:
  """Reads an unlit surface: its emission is its color, there is no base to light."""
  unlit = Material(base_color=(0.0, 0.0, 0.0), emission_luminance=1.0)
  surface.base = set_ext(unlit, flags=int(MaterialFlags.UNLIT))
  surface.read(_UNLIT_INPUTS)


# By nodedef name prefix.
_READERS: Final = {
  _OPEN_PBR: _read_open_pbr,
  _STANDARD_SURFACE: _read_standard_surface,
  MTLX_UNLIT: _read_unlit,
}


def is_surface(shader: UsdShade.Shader) -> bool:
  """Whether `shader` is a MaterialX surface this module reads (unless its network needs the
  library)."""
  return str(shader.GetShaderId() or "").startswith(tuple(_READERS))


def read(ctx: ShadeContext, shader: UsdShade.Shader) -> _Surface | None:
  """The surface of a MaterialX shader; None when it or an upstream node needs the library."""
  node = str(shader.GetShaderId() or "")
  reader = next((reader for prefix, reader in _READERS.items() if node.startswith(prefix)), None)
  if reader is None:
    return None
  surface = _Surface(ctx, shader)
  try:
    reader(surface)
  except _UnsupportedError:
    return None
  return surface


def convert(ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[Material, MeshNeeds] | None:
  """(material, mesh attributes it reads) of a MaterialX shader; None when it or an upstream node
  needs the library (nothing added to the scene)."""
  surface = read(ctx, shader)
  return None if surface is None else surface.material()


def extensions(inputs: Inputs, mat: Material) -> Material:
  """`mat` with raywarp's constant extension inputs of its MaterialX surface shader."""
  for name in EXT_INPUTS:
    value = util.input_value(inputs, name)
    if value is not None:
      field, x = name.removeprefix("ext:"), util.as_float(value)
      mat = set_ext(mat, **{field: min(max(x, 0.0), 1.0) if field == "wrap" else x})
  return mat
