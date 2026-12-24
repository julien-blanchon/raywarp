"""The build word of a frame (`word`): one bit per effect, material map, layer or shape its
`Features` use. The programs compile every effect and read the bits at run time
(`kernels/abi/toggles.py`)."""

from __future__ import annotations

from typing import Final

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features

# The settings, each a bit of the word's second half and the same bit of `Toggles.flags`.
SETTING_FIELDS: Final = {
  "shadows": toggles.SHADOWS,
  "reflection_shadows": toggles.REFLECTION_SHADOWS,
  "fog": toggles.FOG,
  "backface_culling": toggles.BACKFACE_CULLING,
  "transparency": toggles.TRANSPARENCY,
}

# The fields inside a class (`_class_bits`), on the word's second half.
FIELD_BITS: Final = {
  "diffuse_roughness": toggles.high(toggles.MAT_DIFFUSE_ROUGHNESS),
  "specular_weight": toggles.high(toggles.MAT_SPECULAR_WEIGHT),
  "vertex_colors": toggles.high(toggles.MAT_VERTEX_COLORS),
  "unlit_emission": toggles.high(toggles.MAT_UNLIT),
  "normal_map": toggles.high(toggles.MAP_NORMAL),
  "orm_map": toggles.high(toggles.MAP_ORM),
  "emissive_map": toggles.high(toggles.MAP_EMISSIVE),
  "opacity_map": toggles.high(toggles.MAP_OPACITY),
  "diffuse_roughness_map": toggles.high(toggles.MAP_DIFFUSE_ROUGHNESS),
  "uv_maps": toggles.high(toggles.MAP_UV_SETS),
  "world_uv": toggles.high(toggles.MAP_WORLD_UV),
  "live_material_uv": toggles.high(toggles.MAP_LIVE_UV),
  "specular_anisotropy": toggles.high(toggles.LAYER_ANISOTROPY),
  "fuzz": toggles.high(toggles.LAYER_FUZZ),
  "transmissive": toggles.high(toggles.SURF_TRANSMISSIVE),
  "glass_shapes": toggles.high(toggles.GLASS_SHAPES),
}

# Every field with a bit of its own.
_BITS: Final = {
  "gi": toggles.SETTING_GI,
  "env_lit": toggles.SETTING_ENV_LIT,
  "visible_lights": toggles.SCENE_VISIBLE_LIGHTS,
  "has_spot": toggles.SCENE_SPOT,
  "two_sided": toggles.SCENE_TWO_SIDED,
  "horizon_fade": toggles.SCENE_HORIZON_FADE,
  "ies": toggles.CLASS_IES,
  "headlight": toggles.CLASS_HEADLIGHT,
  "culling": toggles.CLASS_CULLING,
  "clearcoat": toggles.CLASS_COAT,
  "layered": toggles.CLASS_LAYERS,
  "base_color_map": toggles.CLASS_BASE_MAP,
  "flex_materials": toggles.FLEX_MATERIALS,
  **FIELD_BITS,
  **{name: toggles.high(bit) for name, bit in SETTING_FIELDS.items()},
}


def _class_bits(f: Features) -> int:
  """The bits of the classes that several fields turn on."""
  maps = f.normal_map or f.orm_map or f.emissive_map or f.opacity_map or f.diffuse_roughness_map
  classes = {
    toggles.CLASS_AREA: f.area_lights or f.light_panels,
    toggles.CLASS_LAYER_MAPS: f.coat_normal_map or f.layered_maps,
    toggles.CLASS_MAPS: maps or f.scaled_normal_map or f.uv_maps or f.world_uv,
    toggles.CLASS_MATERIALS: f.diffuse_roughness or f.specular_weight or f.vertex_colors or f.unlit_emission,
    toggles.CLASS_GLASS: f.refraction or f.glass_shapes,
    toggles.FLEX: int(ShapeType.FLEX) in f.shape_types,
  }
  return sum(bit for bit, used in classes.items() if used)


def word(f: Features) -> int:
  """The build word of `f`, without the bits of the scene's structures (`geometry_bits`)."""
  bits = _class_bits(f)
  for name, bit in _BITS.items():
    if getattr(f, name):
      bits |= bit
  for shape, bit in toggles.SHAPE_BITS.items():
    if shape in f.shape_types:
      bits |= bit
  return bits


def geometry_bits(f: Features, *, world: bool, shared: bool, shared_visible: bool) -> int:
  """The `toggles.GEO_*` bits of a frame: the planes, poses and visibility of `f` and the
  structures that are traced (`world`, `shared`; `shared_visible`: the shared instances are hidden
  per world)."""
  return (
    (toggles.GEO_PLANES if f.planes else 0)
    | (toggles.GEO_WORLD if world else 0)
    | (toggles.GEO_SHARED if shared else 0)
    | (toggles.GEO_COMPACT if f.compact_poses else 0)
    | (toggles.GEO_VISIBLE if f.visibility else 0)
    | (toggles.GEO_SHARED_VISIBLE if f.visibility and shared_visible else 0)
  )
