// The host loops of a scene load that NumPy runs slowly: the mips of normal maps, the reduction of
// 8-bit images, Radiance .hdr scanlines, and the XXH3 hash of large arrays. `__init__.py` declares
// and checks the calls; tools/native/hook.py builds the library.
//
// Images are contiguous rows of c interleaved channels; each call runs on the calling thread. Results
// are the same on every machine: single-precision operations in the written order, no fused
// multiply-add (-ffp-contract=off). One exception: std::pow of a gamma (`rw_reduce_u8`) is rounded by
// the C library, as NumPy's power is by the CPU, so an 8-bit code there may differ by one.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "source.h"  // RW_SOURCE: the sha256 of this file (tools/native/hook.py)

#define XXH_INLINE_ALL
#define XXH_NO_STDLIB
#define XXH_NO_STREAM
#include "xxhash.h"
static_assert(XXH_VERSION_NUMBER == 804, "tools/native/hook.py pins xxhash.h 0.8.4");

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

using u8 = std::uint8_t;
using i64 = std::int64_t;

namespace {

constexpr float kUnit = static_cast<float>(1.0 / 255.0);
constexpr float kStep = static_cast<float>(2.0 / 255.0);  // one code of a normal in [-1, 1]

std::size_t count(i64 n) { return static_cast<std::size_t>(n); }

float clip01(float x) { return std::min(std::max(x, 0.0f), 1.0f); }

// Texel i of n halved from `size` along an axis whose texels are `stride` apart: the sum of its two
// texels, or of three weighted by area where the size is odd (2n + 1: n - i, n, i + 1).
float gather(const float* p, i64 stride, i64 size, i64 n, i64 i) {
  if (size == n) return p[0];
  if (size % 2 == 0) return p[0] + p[stride];
  return p[0] * static_cast<float>(n - i) + p[stride] * static_cast<float>(n) + p[2 * stride] * static_cast<float>(i + 1);
}

// f with the channel count c (1 to 4) as a constant, which the loops over channels need to be fast.
// Returns 1 when memory runs out.
template <class F>
int with_channels(i64 c, F f) try {
  if (c == 1) f(std::integral_constant<i64, 1>{});
  if (c == 2) f(std::integral_constant<i64, 2>{});
  if (c == 3) f(std::integral_constant<i64, 3>{});
  if (c == 4) f(std::integral_constant<i64, 4>{});
  return 0;
} catch (const std::bad_alloc&) {
  return 1;
}

// Calls emit(level, texels) for each of the `levels` mips of the (h, w, c) vectors v, averaged from
// the first: sums along x, then y, divided once.
template <class C, class Emit>
void vector_mips(std::vector<float> v, i64 h, i64 w, C c, i64 levels, Emit emit) {
  std::vector<float> rows, next;
  for (i64 level = 0; level < levels; level++) {
    if (level > 0) {
      const i64 nh = std::max<i64>(1, h / 2), nw = std::max<i64>(1, w / 2), n = nw * c;
      const i64 sx = w == nw ? 1 : 2, sy = h == nh ? 1 : 2;
      rows.resize(count(h * n));
      next.resize(count(nh * n));
      for (i64 y = 0; y < h; y++) {
        const float* from = &v[count(y * w * c)];
        float* __restrict to = &rows[count(y * n)];
        for (i64 x = 0; x < nw; x++)
          for (i64 k = 0; k < c; k++) to[x * c + k] = gather(from + sx * x * c + k, c, w, nw, x);
      }
      const float area = static_cast<float>((w % 2 ? w : sx) * (h % 2 ? h : sy));
      for (i64 y = 0; y < nh; y++) {
        const float* from = &rows[count(sy * y * n)];
        float* __restrict to = &next[count(y * n)];
        for (i64 x = 0; x < n; x++) to[x] = gather(from + x, n, h, nh, y) / area;
      }
      v.swap(next);
      h = nh, w = nw;
    }
    emit(level, v.data(), h * w);
  }
}

}  // namespace

// The sha256 (hex) of this file when it was compiled: `__init__.py` compares it.
API const char* rw_source() { return RW_SOURCE; }

// Levels 1 to levels - 1, one after the other in d, of an 8-bit normal map (c >= 3) that stores
// (n + 1) / 2: its vectors averaged, not made unit again; a fourth channel is averaged as it is.
API int rw_normal_mips(const u8* s, i64 h, i64 w, i64 channels, i64 levels, u8* d) {
  return with_channels(channels, [&](auto c) {
    std::vector<float> v(count(h * w * c));
    for (i64 i = 0; i < h * w; i++)
      for (i64 k = 0; k < c; k++) v[count(i * c + k)] = k < 3 ? s[i * c + k] * kUnit * 2.0f - 1.0f : s[i * c + k] * kUnit;
    u8* __restrict out = d;
    vector_mips(std::move(v), h, w, c, levels, [&](i64 level, const float* mean, i64 texels) {
      if (level == 0) return;
      for (i64 i = 0; i < texels; i++)
        for (i64 k = 0; k < c; k++) {
          const float m = mean[i * c + k];
          out[i * c + k] = static_cast<u8>(std::lrintf(clip01(k < 3 ? m * 0.5f + 0.5f : m) * 255.0f));
        }
      out += texels * c;
    });
  });
}

// Every level of such a map as unit normals: codes, their X and Y; spread, the slope variance that
// the length lost by averaging stood for.
API int rw_unit_normals(const u8* s, i64 h, i64 w, i64 c, i64 levels, u8* codes, float* spread) {
  return with_channels(3, [&](auto three) {
    std::vector<float> v(count(h * w * 3));
    for (i64 i = 0; i < h * w; i++)
      for (i64 k = 0; k < 3; k++) v[count(i * 3 + k)] = s[i * c + k] * kStep - 1.0f;
    vector_mips(std::move(v), h, w, three, levels, [&](i64, const float* n, i64 texels) {
      for (i64 i = 0; i < texels; i++, n += 3) {
        const float length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        const float scale = 127.5f / std::max(length, 1.0e-6f);
        *codes++ = static_cast<u8>(n[0] * scale + 128.0f);  // 127.5 (n + 1), rounded
        *codes++ = static_cast<u8>(n[1] * scale + 128.0f);
        const float seen = std::min(std::max(length + kStep, 1.0e-3f), 1.0f);  // kStep: the rounding of a code
        *spread++ = std::min((1.0f - seen) / seen, 1.0f);
      }
    });
  });
}

// 8-bit (h, w, c) texels averaged over f x f boxes in linear light, the last row and column
// repeated: channel k decoded with the 256 values at decode + 256 k; the first `color` channels
// encoded with `encode` (65,536 codes) or, without it, as the power 1 / gamma, the others linear.
API int rw_reduce_u8(const u8* s, i64 h, i64 w, i64 channels, i64 f, const float* decode, i64 color,
                     const u8* encode, float power, u8* d) {
  return with_channels(channels, [&](auto c) {
    const i64 nh = (h + f - 1) / f, nw = (w + f - 1) / f;
    const float weight = static_cast<float>(1.0 / static_cast<double>(f * f));
    std::vector<float> line(count(nw * f * c));
    float* __restrict sums = line.data();
    u8* __restrict out = d;
    for (i64 y = 0; y < nh; y++) {
      std::fill(line.begin(), line.end(), 0.0f);
      for (i64 j = 0; j < f; j++) {
        const u8* r = s + std::min(y * f + j, h - 1) * w * c;
        for (i64 x = 0; x < w; x++)
          for (i64 k = 0; k < c; k++) sums[x * c + k] += decode[256 * k + r[x * c + k]];
      }
      for (i64 i = w * c; i < nw * f * c; i++) sums[i] = sums[i - c];
      for (i64 x = 0; x < nw; x++)
        for (i64 k = 0; k < c; k++) {
          float v = 0.0f;
          for (i64 j = 0; j < f; j++) v += sums[(x * f + j) * c + k];
          v = clip01(v * weight);
          if (k < color && encode) {
            *out++ = encode[std::lrintf(v * 65535.0f)];
          } else {
            if (k < color && power != 1.0f) v = power == 0.5f ? std::sqrt(v) : std::pow(v, power);
            *out++ = static_cast<u8>(v * 255.0f + 0.5f);
          }
        }
    }
  });
}

// The scanlines of a Radiance .hdr file (bytes s[pos, n)) as (h, w, 3) float32, `scale` by exponent
// byte. 0, or what is wrong with scanline *line: 1 out of memory, 2 truncated run-length data,
// 3 malformed run-length data, 4 its width is not the header's, 5 truncated pixels.
API int rw_read_rgbe(const u8* s, i64 n, i64 pos, i64 h, i64 w, const float* scale, float* d, i64* line) try {
  std::vector<u8> planes(count(4 * w));
  for (i64 y = 0; y < h; y++, d += 3 * w) {
    *line = y;
    // Radiance's rule: a run-length line starts with 2, 2 and its width. One that starts so with
    // another width is a flat line whose first pixel has these values, if the file has the bytes.
    const bool marked = 8 <= w && w < 32768 && n - pos >= 4 && s[pos] == 2 && s[pos + 1] == 2 && s[pos + 2] < 128;
    if (!marked || s[pos + 2] * 256 + s[pos + 3] != w) {
      if (n - pos < 4 * w) return marked ? 4 : 5;
      for (i64 x = 0; x < w; x++, pos += 4)
        for (int k = 0; k < 3; k++) d[3 * x + k] = s[pos + k] * scale[s[pos + 3]];
      continue;
    }
    pos += 4;
    for (i64 at = 0; at < 4 * w;) {  // the four planes, in runs (a count over 128) and literals
      if (pos >= n) return 2;
      const bool run = s[pos] > 128;
      const i64 size = run ? s[pos] - 128 : s[pos], stored = run ? 1 : size;
      pos++;
      if (size == 0 || size > w - at % w || stored > n - pos) return 3;
      if (run)
        std::memset(&planes[count(at)], s[pos], count(size));
      else
        std::memcpy(&planes[count(at)], s + pos, count(size));
      pos += stored;
      at += size;
    }
    const u8* p = planes.data();
    for (i64 x = 0; x < w; x++)
      for (int k = 0; k < 3; k++) d[3 * x + k] = p[k * w + x] * scale[p[3 * w + x]];
  }
  return 0;
} catch (const std::bad_alloc&) {
  return 1;
}

// The XXH3 128-bit hash of n bytes, in its canonical byte order.
API void rw_xxh3(const u8* s, i64 n, u8* d) {
  XXH128_canonical_t out;
  XXH128_canonicalFromHash(&out, XXH3_128bits(s, count(n)));
  std::memcpy(d, out.digest, sizeof(out.digest));
}
