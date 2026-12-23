# /// script
# requires-python = ">=3.12"
# dependencies = ["flip-evaluator", "numpy", "pillow"]
# ///
"""Turns the rows of `python -m benchmarks run` into `<results>/report/README.md`: one table, chart
and image sheet per scene and resolution, and the average speed and memory against raywarp.

A person looks at every image first and writes the verdict in `<results>/review.toml`:

  [atelier]
  "raywarp balanced" = "ok"
  "newton optix" = "the lamps are missing"

Only rows whose image is "ok" enter the averages."""

from __future__ import annotations

import dataclasses
import functools
import html
import json
import math
import statistics
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from flip_evaluator import evaluate
from PIL import Image, ImageDraw, ImageOps

BASELINE = "raywarp balanced"
NOT_REVIEWED = "image not reviewed"


@dataclasses.dataclass(frozen=True)
class Row:
  """One line of rows.jsonl. `verdict` is "ok", what is wrong with the image, or the error of the
  run."""

  name: str  # renderer and mode
  scene: str
  size: tuple[int, int]
  worlds: int
  verdict: str
  data: dict
  results: Path

  @property
  def ran(self) -> bool:
    return "error" not in self.data

  @property
  def reference(self) -> Path:
    """The path-traced image of the same scene and size; it may not exist."""
    return self.results / "images" / f"reference-{self.scene}-{self.size[0]}x{self.size[1]}.png"

  @functools.cached_property
  def gap(self) -> tuple[float, float] | None:
    """(FLIP, PSNR in dB) against the path-traced image."""
    if not self.ran or not self.reference.exists():
      return None
    image = self.results / self.data["image"]
    flip = evaluate(str(self.reference), str(image), "LDR")[1]
    a, b = (np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.0 for p in (image, self.reference))
    return flip, -10.0 * math.log10(np.mean((a - b) ** 2))


def read(results: Path) -> list[Row]:
  """The newest row of every cell, with the verdict of the review."""
  review_file = results / "review.toml"
  review = tomllib.loads(review_file.read_text()) if review_file.exists() else {}
  newest = {}
  for line in (results / "rows.jsonl").read_text().splitlines():
    data = json.loads(line)
    name, size = f"{data['renderer']} {data['mode']}", (data["width"], data["height"])
    verdict = data.get("error") or review.get(data["scene"], {}).get(name, NOT_REVIEWED)
    newest[name, data["scene"], size, data["worlds"]] = Row(name, data["scene"], size, data["worlds"], verdict, data, results)
  return sorted(newest.values(), key=lambda r: (r.scene, r.size, not r.name.startswith("raywarp"), r.name, r.worlds))


def table(header: Iterable[str], lines: Iterable[Iterable[object]]) -> str:
  """A Markdown table."""
  header = list(header)
  rows = [header, ["---"] * len(header), *lines]
  return "\n".join("| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in rows)


def averages(rows: list[Row]) -> str:
  """Each renderer against the baseline, over the cells where both images are right."""
  good: dict[str, dict[tuple[object, ...], Row]] = {}
  for r in rows:
    if r.verdict == "ok":
      good.setdefault(r.name, {})[r.scene, r.size, r.worlds] = r
  ours = good.pop(BASELINE, {})
  lines = []
  for name, cells in good.items():
    pairs = [(r, ours[cell]) for cell, r in cells.items() if cell in ours]
    if not pairs:
      continue
    time = statistics.geometric_mean(r.data["ms"] / base.data["ms"] for r, base in pairs)
    memory = statistics.geometric_mean(r.data["memory_mb"] / base.data["memory_mb"] for r, base in pairs)
    gaps = [(r.gap[0], base.gap[0]) for r, base in pairs if r.gap and base.gap]
    flip = "{:.3f} ({:.3f})".format(*np.mean(np.array(gaps), axis=0)) if gaps else "-"
    lines.append((name, len(pairs), f"{time:.2f}x", f"{memory:.2f}x", flip, pairs[0][0].data["work"]))
  header = ("Renderer", "Cells", "Frame time", "GPU memory", f"FLIP ({BASELINE}'s)", "What it draws")
  return table(header, lines)


def scene_table(rows: list[Row]) -> str:
  """Every measurement of one scene and resolution."""
  lines = []
  for r in rows:
    if not r.ran:
      lines.append((r.name, r.worlds, "-", "-", "-", "-", "-", f"failed: {r.verdict}"))
      continue
    d = r.data
    numbers = (f"{d['ms']:.2f}", f"{d['images_per_s']:,.0f}", f"{d['memory_mb'] / 1024:.1f} GB", f"{d['first_frame_s']:.0f} s")
    gap = "{:.3f} / {:.1f} dB".format(*r.gap) if r.gap else "-"
    lines.append((r.name, r.worlds, *numbers, gap, r.verdict))
  header = ("Renderer", "Worlds", "ms per frame", "Images/s", "GPU memory", "First frame", "FLIP / PSNR", "Image")
  return table(header, lines)


def chart(rows: list[Row], title: str) -> str:
  """An SVG with one dot per renderer: speed on the left, memory on the right, both on log axes."""
  panels = (("Images per second", "images_per_s", "{:,.0f}", 1.0), ("GPU memory [GB]", "memory_mb", "{:.1f}", 1 / 1024))
  left, width, gap, top, step = 170, 300, 90, 70, 26
  bottom = top + step * len(rows)
  ink, muted, grid, ours, others = "#1a1a1a", "#6b6b6b", "#e4e4e4", "#257de0", "#8a8a8a"
  total = left + 2 * width + gap + 60
  out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {bottom + 34}" font-family="sans-serif" font-size="12">',
    '<rect width="100%" height="100%" fill="#fff"/>',
    f'<text x="12" y="24" font-size="15" font-weight="600" fill="{ink}">{html.escape(title)}</text>',
  ]
  for i, r in enumerate(rows):
    out.append(f'<text x="{left - 14}" y="{top + step * i + 17}" text-anchor="end" fill="{ink}">{r.name}</text>')
  for panel, (label, key, form, scale) in enumerate(panels):
    x0 = left + panel * (width + gap)
    values = [r.data[key] * scale for r in rows]
    low = math.floor(math.log10(min(values)))
    high = max(low + 1, math.ceil(math.log10(max(values))))
    out.append(f'<text x="{x0}" y="{top - 18}" fill="{muted}">{label} (log scale)</text>')
    for power in range(low, high + 1):
      x = x0 + width * (power - low) / (high - low)
      out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{bottom}" stroke="{grid}"/>')
      out.append(f'<text x="{x:.1f}" y="{bottom + 18}" text-anchor="middle" fill="{muted}">{10.0**power:,g}</text>')
    for i, (r, value) in enumerate(zip(rows, values, strict=True)):
      x, y = x0 + width * (math.log10(value) - low) / (high - low), top + step * i + 13
      out.append(f'<circle cx="{x:.1f}" cy="{y}" r="5" fill="{ours if r.name.startswith("raywarp") else others}"/>')
      out.append(f'<text x="{x + 10:.1f}" y="{y + 4}" fill="{ink}">{form.format(value)}</text>')
  return "\n".join([*out, "</svg>"])


def sheet(images: dict[str, Image.Image], columns: int = 4, side: int = 480) -> Image.Image:
  """The images next to each other under their names."""
  title = 20
  thumbs = {name: ImageOps.contain(image, (side, side)) for name, image in images.items()}
  height = max(thumb.height for thumb in thumbs.values()) + title
  page = Image.new("RGB", (side * min(columns, len(thumbs)), height * math.ceil(len(thumbs) / columns)), "white")
  draw = ImageDraw.Draw(page)
  for i, (name, thumb) in enumerate(thumbs.items()):
    x, y = side * (i % columns), height * (i // columns)
    draw.text((x + 4, y + 4), name, fill="black")
    page.paste(thumb, (x, y + title))
  return page


def costs(results: Path, folder: Path) -> list[str]:
  """What `python -m benchmarks costs` measured: a table per scene and number of worlds, and an
  image sheet per scene."""
  merged: dict[tuple[str, str, int], dict[str, dict]] = {}
  for line in (results / "costs.jsonl").read_text().splitlines():
    row = json.loads(line)
    cell = merged.setdefault((row["scene"], f"{row['width']}x{row['height']}", row["worlds"]), {})
    cell[row["variant"]] = cell.get(row["variant"], {}) | row  # its image and its time are two rows
  text = [
    "## What each feature costs",
    "raywarp balanced with one setting changed at a time. The savings overlap: they do not add up. A pixel counts as"
    " changed when a channel differs by more than 8 of 255 from balanced; the worst view is the one of up to 8 worlds"
    " with the most changed pixels. The sheets show world 0, and right of it 4 times its difference from balanced.",
  ]
  for (scene, size, worlds), variants in sorted(merged.items()):
    base, lines, skipped = variants["balanced"], [], {}
    for name, row in variants.items():
      if "skipped" in row:
        skipped.setdefault(row["skipped"], []).append(name)
        continue
      saved = base["ms"] - row["ms"]
      change = (f"{row['mean_difference']:.2f}", f"{row['changed']:.1%}", f"{row['worst_view']:.1%}")
      lines.append((name, f"{row['ms']:.2f}", f"{saved:.2f} ({saved / base['ms']:.0%})", *change))
    text += [
      f"### {scene}, {size}, worlds: {worlds}",
      table(("Variant", "ms per frame", "Saved [ms]", "Mean difference [of 255]", "Pixels changed", "Worst view"), lines),
    ]
    if skipped:
      text.append("Skipped: " + "; ".join(f"{', '.join(names)} ({why})" for why, names in skipped.items()) + ".")
    if worlds == max(w for s, z, w in merged if (s, z) == (scene, size)):
      reference = np.asarray(Image.open(results / base["image"]).convert("RGB"), np.int16)
      images = {}
      for name, row in variants.items():
        if "image" in row:
          image = np.asarray(Image.open(results / row["image"]).convert("RGB"))
          difference = np.minimum(np.abs(image - reference) * 4, 255).astype(np.uint8)
          images[name] = Image.fromarray(np.hstack([image, difference]))
      sheet(images, columns=3, side=640).save(folder / f"costs-{scene}-{size}.png")
      text.append(f"![Every variant](costs-{scene}-{size}.png)")
  return text


def main(results: Path) -> None:
  rows, folder = read(results), results / "report"
  folder.mkdir(exist_ok=True)
  gpus = ", ".join(sorted({r.data["gpu"] for r in rows}))
  text = [
    "# Benchmark",
    f"GPU: {gpus}. Every row is one process: 40 warm-up frames, then the median of three intervals of about one"
    " second, images left on the GPU, GPU synchronised. Memory is the peak of the whole device minus what was in use"
    " before. The image is world 0; FLIP (0 is identical) and PSNR compare it with"
    " a path-traced image.",
    f"## Average against {BASELINE}",
    "Geometric mean over the cells where both images are right. Above 1x: slower, or more memory. FLIP is the mean"
    " difference from the path-traced images: lower is closer. The renderers do"
    " not all draw the same thing: read the last column before the numbers.",
    averages(rows),
  ]
  for scene, size in dict.fromkeys((r.scene, r.size) for r in rows):
    name = f"{scene}-{size[0]}x{size[1]}"
    cell = [r for r in rows if (r.scene, r.size) == (scene, size)]
    text += [f"## {scene}, {size[0]}x{size[1]}", scene_table(cell)]
    right = [r for r in cell if r.verdict == "ok"]
    if right:
      worlds = max(r.worlds for r in right)
      svg = chart([r for r in right if r.worlds == worlds], f"{scene}, {size[0]}x{size[1]}, worlds: {worlds}")
      (folder / f"{name}.svg").write_text(svg)
      text.append(f"![Speed and memory]({name}.svg)")
    reference = cell[0].reference
    images = {"path-traced reference": reference} if reference.exists() else {}
    images |= {r.name: results / r.data["image"] for r in reversed(cell) if r.ran}
    if images:
      sheet({name: Image.open(path).convert("RGB") for name, path in images.items()}).save(folder / f"{name}.png")
      text.append(f"![World 0 of every renderer]({name}.png)")
  if (results / "costs.jsonl").exists():
    text += costs(results, folder)
  (folder / "README.md").write_text("\n\n".join(text) + "\n")
  print(folder / "README.md")


if __name__ == "__main__":
  main(Path(sys.argv[1]))
