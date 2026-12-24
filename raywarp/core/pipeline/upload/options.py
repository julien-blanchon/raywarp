"""`SceneOptions`: the options every adapter's scene shares (`rw.SceneOptions`)."""

from __future__ import annotations

import dataclasses
import typing
from typing import Final, final

import numpy as np

from raywarp.core.pipeline.textures.formats import DEFAULT_STORAGE, TextureStorage
from raywarp.scene.build.builder import MissingFiles


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class SceneOptions:
  """How a source becomes a GpuScene, the same for every adapter (`rw.<adapter>.scene`,
  `rw.upload`); what is specific to one source is that adapter's `Options`.

  Attributes:
    textures: how the material textures are stored (`TextureStorage`; the default stores 8-bit
      color as 8-bit sRGB on CUDA, `EXACT_STORAGE` keeps every texel). Its `max_size` is the one
      texture size cap: adapters that decode images (USD, Newton) decode at most that side, and
      the upload stores at most that side. A sky map's height is held to it (its width: twice that).
    emissive_lights: fit the panel lights of emissive surfaces (`scene.lighting.emissive`; a
      renderer switches them with `lighting.emissive_lights`). None: the source format's convention
      (`fit_emissive`): fitted for host scenes (USD, Newton: an emissive surface's radiance
      lights the scene), not for MuJoCo models, whose emission lights nothing (an explicit True
      raises there). False skips the fit: for scenes only ever rendered with
      `lighting.emissive_lights=False`, the setting then has no panels to switch.
    env_sun: cut the sun out of every lighting environment map that has one and light it as a
      directional light with shadow rays and its disc's size, on in the worlds that show its map
      (`env.id`), turned by their `env.yaw` and scaled by their `env.intensity`; the map keeps
      the rest of the light (energy conserved), the background draws the disc back over it. A
      sun is the connected region of texels above 50 x the map's median radiance around its
      brightest texel, within 5 degrees of its centre, holding at least 30 % of the irradiance
      of a surface facing it (`latlong.extract_sun`): sunny skies have one, overcast skies and
      studios with several softboxes none. Every adapter (USD DomeLight, MuJoCo image lights
      and `Lighting.envmap`, glTF and host `Environment` records). A rendering decision: the
      sun is no light of the light tables. False keeps the sun in the map (lit by the SH /
      prefiltered map and the GI, shadowed only by their occlusion), the upload-time switch (a
      run-time one would keep a second copy of every map, its prefiltered stack and SH).
    missing_files: what a load does about files its source names but that cannot be found (textures,
      skies, references, payloads, sublayers, MDL modules), images that do not decode and Newton
      shapes that are not drawn (Gaussian splats): "raise" (the default) lists them all in one
      error (`FileNotFoundError` for files not found, else `ValueError`); "report" loads the scene
      without them, an image that does not decode mid-grey, and lists them in its report
      (`LoadReport.missing`, `unreadable`, `dropped`).
    env_lobes: number of dominant HDRI sun/light lobes extracted per environment map in `[1, 4]`.

  Raises:
    TypeError: for invalid option types.
    ValueError: for `env_lobes` outside [1, 4] or an unknown `missing_files`.
  """

  textures: TextureStorage = DEFAULT_STORAGE
  emissive_lights: bool | None = None
  env_sun: bool = True
  env_lobes: int = 1
  fold_constant_textures: bool = True
  missing_files: MissingFiles = "raise"

  def __post_init__(self) -> None:
    """Checks the field types; stores a NumPy bool as the Python bool (`fit_emissive` compares
    with `is`)."""
    if not isinstance(self.textures, TextureStorage):
      raise TypeError(f"SceneOptions.textures must be a TextureStorage, got {type(self.textures).__name__}")
    for name in ("emissive_lights", "env_sun", "fold_constant_textures"):
      value = getattr(self, name)
      if isinstance(value, np.bool_):
        object.__setattr__(self, name, bool(value))
      elif not (isinstance(value, bool) or (value is None and name == "emissive_lights")):
        raise TypeError(
          f"SceneOptions.{name} must be True or False{' or None' if name == 'emissive_lights' else ''}, got {value!r}"
        )
    if self.missing_files not in typing.get_args(MissingFiles.__value__):
      raise ValueError(f'SceneOptions.missing_files must be "raise" or "report", got {self.missing_files!r}')
    if isinstance(self.env_lobes, bool) or not isinstance(self.env_lobes, (int, np.integer)):
      raise TypeError(f"SceneOptions.env_lobes must be an int in [1, 4], got {self.env_lobes!r}")
    lobes = int(self.env_lobes) if isinstance(self.env_lobes, np.integer) else self.env_lobes
    if not 1 <= lobes <= 4:
      raise ValueError(f"SceneOptions.env_lobes must be in [1, 4], got {lobes}")
    object.__setattr__(self, "env_lobes", lobes)

  @property
  def fit_emissive(self) -> bool:
    """Whether a host scene's upload fits emissive panel lights (`emissive_lights`, None: yes)."""
    return self.emissive_lights is not False

  @property
  def max_texture_size(self) -> int | None:
    """The texture size cap of image decoding (None: no cap)."""
    return self.textures.max_size or None


# The default options (a shared immutable value: argument defaults).
DEFAULT_SCENE_OPTIONS: Final = SceneOptions()
