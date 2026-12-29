// CPU oracle for the three-modality MAGI-2 fixture. Build from the repository
// root: g++-13 -std=c++20 -O3 -ffp-contract=off -Iinclude
// tools/magi2_ref_parity.cpp -o parity
#include "strix/weight/safetensors_index.hpp"
#include <bit>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <span>

namespace {
namespace st = strix::weight::st_index;
using st::require;
using std::string;
using V = std::vector<float>;
using View = std::span<const float>;
using Shape = std::vector<st::U>;
constexpr int C = 6144, W = 4 * C;
static_assert(std::endian::native == std::endian::little);
float bf(float x) {
  auto u = std::bit_cast<uint32_t>(x);
  return std::bit_cast<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float dot(View a, View b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i)
    s += double(a[i]) * b[i];
  return float(s);
}
struct File {
  st::Header hdr;
  std::ifstream in;
  explicit File(const string &path)
      : hdr(st::header(path)), in(path, std::ios::binary) {}
  template <class T>
  std::vector<T> read(const string &key, string dtype, Shape shape,
                      size_t parts = 1, size_t index = 0) {
    require(hdr.tensors.contains(key), "missing " + key);
    auto &t = hdr.tensors.at(key);
    size_t n = std::accumulate(shape.begin(), shape.end(), size_t(1),
                               std::multiplies<>());
    require(t.dtype == dtype && t.shape == shape &&
                t.end - t.begin == n * sizeof(T) && index < parts &&
                n % parts == 0,
            "bad layout " + key);
    n /= parts;
    std::vector<T> v(n);
    in.seekg(std::streamoff(hdr.base + t.begin + index * n * sizeof(T)));
    require(bool(in.read(reinterpret_cast<char *>(v.data()),
                         std::streamsize(n * sizeof(T)))),
            "read " + key);
    return v;
  }
  V fp(string k, Shape s) { return read<float>(k, "F32", s); }
  V tap(string k, size_t d) {
    V v;
    for (auto b : read<uint16_t>(k, "BF16", {3, d}))
      v.push_back(std::bit_cast<float>(uint32_t(b) << 16));
    return v;
  }
};
float scale8(unsigned b) {
  require(b < 127, "invalid block scale");
  int e = int(b >> 3);
  return std::ldexp(float((b & 7) + (e ? 8 : 0)), std::max(e, 1) - 10);
}
// One matrix or one expert slice. Physical scale tiles have axes
// [row/128, block/4, row%32, (row/32)%4, block%4].
V linear(File &f, string k, View x, size_t rows, size_t groups = 1,
         size_t group = 0) {
  size_t d = x.size(), blocks = d / 16;
  bool expert = groups == 4096;
  auto shape = [&](size_t width) -> Shape {
    return expert ? Shape{groups, rows, width} : Shape{groups * rows, width};
  };
  auto q = f.read<uint8_t>(k + ".weight", "U8", shape(d / 2), groups, group);
  auto s = f.read<uint8_t>(k + ".weight_scale", "F8_E4M3", shape(blocks),
                           groups, group);
  float global = f.read<float>(k + ".weight_scale_2", "F32",
                               expert ? Shape{groups} : Shape{},
                               expert ? groups : 1, expert ? group : 0)[0];
  constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  float lut[127][16];
  for (unsigned b = 0; b < 127; b++)
    for (unsigned i = 0; i < 16; i++)
      lut[b][i] =
          bf((i < 8 ? 1.f : -1.f) * levels[i % 8] * (scale8(b) * global));
  V y(rows);
  for (size_t r = 0; r < rows; r++) {
    double sum = 0;
    for (size_t j = 0; j < blocks; j++) {
      auto b = s[(r / 128) * 128 * blocks + (j / 4) * 512 + (r % 32) * 16 +
                 ((r / 32) % 4) * 4 + j % 4];
      if (b >= 127)
        throw std::runtime_error("invalid scale " + k);
      for (size_t l = 0; l < 8; l++) {
        auto byte = q[(r * blocks + j) * 8 + l];
        sum += lut[b][byte >> 4] * x[j * 16 + l * 2];
        sum += lut[b][byte & 15] * x[j * 16 + l * 2 + 1];
      }
    }
    y[r] = bf(float(sum));
  }
  return y;
}
V norm(View x, View weights = {}) {
  V y(x.size());
  float inv = 1.f / std::sqrt(dot(x, x) / float(x.size()) + 1e-6f);
  for (size_t i = 0; i < x.size(); i++)
    y[i] = x[i] * inv * (weights.empty() ? 1.f : weights[i]);
  return y;
}
void round_bf(V &x) {
  for (float &v : x)
    v = bf(v);
}
V activate(V x) {
  size_t n = x.size() / 2;
  for (size_t i = 0; i < n; i++) {
    float g = std::min(x[i], 7.f);
    x[i] =
        bf(g * sigmoid(1.702f * g) * (std::clamp(x[i + n], -7.f, 7.f) + 1.f));
  }
  x.resize(n);
  return x;
}
void append(V &a, View b) { a.insert(a.end(), b.begin(), b.end()); }
View row(View x, size_t t) {
  return x.subspan(t * (x.size() / 3), x.size() / 3);
}
bool exact = true;
void compare(string k, View a, View b) {
  require(a.size() == b.size(), k);
  double aa = 0, bb = 0, ab = 0, m = 0;
  size_t diff = 0;
  for (size_t i = 0; i < a.size(); i++) {
    double x = a[i], y = b[i];
    if (!std::isfinite(x) || !std::isfinite(y))
      throw std::runtime_error("nonfinite " + k);
    aa += x * x;
    bb += y * y;
    ab += x * y;
    m = std::max(m, std::abs(x - y));
    diff += std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]);
  }
  exact &= diff == 0;
  std::cout << k << " max_abs_err=" << m << " cosine="
            << (aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : double(m == 0))
            << " different=" << diff << "/" << a.size() << std::endl;
}
struct HC {
  V input, params;
  HC(File &f, string k, View streams, size_t groups) {
    auto w = f.fp(k + ".proj.weight", {24 * groups, W}),
         bias = f.fp(k + ".bias", {24});
    for (size_t t = 0; t < 3; t++) {
      auto x = row(streams, t);
      auto z = norm(x);
      V h = bias;
      for (size_t i = 0; i < 24; i++)
        h[i] += dot(z, View(w).subspan((t % groups * 24 + i) * W, W));
      V mixed(C);
      for (int i = 0; i < 4; i++) {
        float pre = bf(sigmoid(h[i]));
        h[i + 4] = bf(2 * sigmoid(h[i + 4]));
        for (int j = 0; j < C; j++)
          mixed[j] += pre * x[i * C + j];
      }
      round_bf(mixed);
      append(input, mixed);
      auto a = h.data() + 8;
      for (int i = 0; i < 16; i += 4) {
        float mx = *std::max_element(a + i, a + i + 4), sum = 0;
        for (int j = i; j < i + 4; j++)
          sum += (a[j] = std::exp(a[j] - mx));
        for (int j = i; j < i + 4; j++)
          a[j] = a[j] / sum + 1e-12f;
      }
      for (int it = 0; it < 20; it++)
        for (int stride : {4, 1})
          for (int i = 0; i < 4; i++) {
            auto p = a + (stride == 4 ? i : i * 4);
            float sum = 0;
            for (int j = 0; j < 4; j++)
              sum += p[j * stride];
            for (int j = 0; j < 4; j++)
              p[j * stride] /= sum + 1e-12f;
          }
      round_bf(h);
      append(params, h);
    }
  }
  V post(View streams, View branch) {
    V out(3 * W);
    for (int t = 0; t < 3; t++)
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < C; j++) {
          auto h = row(params, t);
          float v = 0;
          for (int l = 0; l < 4; l++)
            v += h[8 + i * 4 + l] * streams[t * W + l * C + j];
          out[t * W + i * C + j] = bf(v + h[4 + i] * branch[t * C + j]);
        }
    return out;
  }
};
V experts(File &f, File &ref, string k, View input) {
  auto router = f.fp(k + "router.weight", {4096, 512}),
       bias = f.fp(k + "router.expert_bias", {4096});
  auto ids = ref.read<int64_t>("route_ids", "I64", {16, 3, 8});
  V probs, out(3 * 8192);
  int matches = 0;
  for (int h = 0; h < 16; h++)
    for (int t = 0; t < 3; t++) {
      int base = h * 256, offset = t * 8192 + h * 512;
      auto x = input.subspan(offset, 512);
      V scores(256);
      std::vector<int> order(256);
      std::iota(order.begin(), order.end(), 0);
      for (int e : order)
        scores[e] =
            sigmoid(dot(x, View(router).subspan((base + e) * 512, 512)));
      std::partial_sort(
          order.begin(), order.begin() + 8, order.end(), [&](int a, int b) {
            return scores[a] + bias[base + a] > scores[b] + bias[base + b];
          });
      order.resize(8);
      float total = 0;
      for (int e : order)
        total += scores[e];
      for (int e : order) {
        matches += ids[probs.size()] == e;
        scores[e] = scores[e] / std::max(total, 1e-12f) * 5.16f;
        probs.push_back(scores[e]);
      }
      std::sort(order.begin(), order.end());
      for (int e : order) {
        auto mid =
            activate(linear(f, k + "W_gate_up", x, 4096, 4096, base + e));
        auto y = linear(f, k + "W_down", mid, 512, 4096, base + e);
        for (int j = 0; j < 512; j++)
          out[offset + j] += scores[e] * y[j];
      }
    }
  std::cout << "route_ids ordered=" << matches
            << "/384 match=" << 100. * matches / 384 << "%\n";
  exact &= matches == 384;
  compare("route_probs", probs, ref.fp("route_probs", {16, 3, 8}));
  round_bf(out);
  return out;
}
V attention(File &f, string k, size_t groups, View normalized, View packed,
            View rope) {
  auto qw = f.fp(k + "q_norm.weight", {128 * groups}),
       kw = f.fp(k + "k_norm.weight", {128 * groups});
  auto gw = f.fp(k + "linear_g.weight", {64 * groups, C}),
       sink = f.fp(k + "sinks", {64});
  V q, key, out;
  for (size_t t = 0; t < 3; t++)
    for (size_t h = 0; h < 72; h++) {
      auto z = norm(row(packed, t).subspan(h * 128, 128),
                    View(h < 64 ? qw : kw).subspan(t % groups * 128, 128));
      auto r = row(rope, t);
      for (int i = 0; i < 64; i++) {
        float a = z[i], b = z[i + 64];
        z[i] = bf(a * r[i + 64] - b * r[i]);
        z[i + 64] = bf(b * r[i + 64] + a * r[i]);
      }
      append(h < 64 ? q : key, z);
    }
  for (size_t t = 0; t < 3; t++) {
    V y(8192);
    for (size_t h = 0; h < 64; h++) {
      float gate = sigmoid(dot(row(normalized, t),
                               View(gw).subspan((t % groups * 64 + h) * C, C)));
      float logits[3];
      for (int s = 0; s < 3; s++)
        logits[s] = dot(row(q, t).subspan(h * 128, 128),
                        row(key, s).subspan(h / 8 * 128, 128)) /
                    std::sqrt(128.f);
      float mx = *std::max_element(logits, logits + 3), sum = 0;
      for (auto &v : logits)
        sum += (v = std::exp(v - mx));
      float mass = sigmoid(mx + std::log(sum) - sink[h]);
      for (int i = 0; i < 128; i++) {
        float v = 0;
        for (int s = 0; s < 3; s++)
          v += logits[s] * row(packed, s)[9216 + h / 8 * 128 + i];
        y[h * 128 + i] = bf(bf(bf(v / sum) * mass) * gate);
      }
    }
    append(out, linear(f, k + "linear_proj", y, C, groups, t % groups));
  }
  return out;
}
void run(File &ref, File &f, bool moe, bool replay) {
  string p = moe ? "block.layers.2." : "block.layers.0.", a = p + "attention.",
         m = p + "mlp.";
  size_t g = moe ? 1 : 3;
  std::cout << (replay ? "tap replay" : "from x") << std::endl;
  auto check = [&](string name, V actual) {
    auto expected = ref.tap(name, actual.size() / 3);
    compare(name, actual, expected);
    return replay ? expected : actual;
  };
  auto normalize = [&](string k, View x, size_t groups) {
    auto weights = f.fp(k + "pre_norm.weight", {groups * C});
    V y;
    for (size_t t = 0; t < 3; t++)
      append(y, norm(row(x, t), View(weights).subspan(t % groups * C, C)));
    round_bf(y);
    return y;
  };
  auto project = [&](string k, View x, size_t n, size_t groups) {
    V y;
    for (size_t t = 0; t < 3; t++)
      append(y, linear(f, k, row(x, t), n, groups, t % groups));
    return y;
  };
  auto x = ref.tap("x", W);
  HC first(f, p + "mhc_attn", x, g);
  auto ai = check(a + "in", first.input);
  auto an = check(a + "linear_qkv.in", normalize(a, ai, g));
  auto packed =
      check(a + "linear_qkv.out", project(a + "linear_qkv", an, 10240, g));
  auto ao = check(a + "out",
                  attention(f, a, g, an, packed, ref.fp("rope", {3, 128})));
  auto streams = first.post(x, ao);
  HC second(f, p + "mhc_mlp", streams, g);
  auto mi = check(m + "in", second.input);
  auto mn = normalize(m, mi, 3);
  V y;
  if (!moe) {
    mn = check(m + "gate_up_proj.in", mn);
    auto gu = check(m + "gate_up_proj.out",
                    project(m + "gate_up_proj", mn, 32768, 3));
    for (int t = 0; t < 3; t++)
      append(y, linear(f, m + "down_proj",
                       activate(V(row(gu, t).begin(), row(gu, t).end())), C, 3,
                       t));
  } else {
    auto split =
        check(m + "moe_mlp.in", project(m + "split_linear", mn, 8192, 1));
    auto routed =
        check(m + "moe_mlp.out", experts(f, ref, m + "moe_mlp.", split));
    y = project(m + "merge_linear", routed, C, 1);
    for (size_t t = 0; t < 3; t++) {
      auto branch = [&](string name, size_t groups) {
        auto z = activate(linear(f, m + name + "gate_up_proj", row(mn, t), 4096,
                                 groups, t % groups));
        return linear(f, m + name + "down_proj", z, C, groups, t % groups);
      };
      auto shared = branch("shared_", 1), specific = branch("modality_", 3);
      for (int i = 0; i < C; i++)
        y[t * C + i] = bf(y[t * C + i] + bf(shared[i] + specific[i]));
    }
  }
  auto mo = check(m + "out", y);
  check(p + "out", second.post(streams, mo));
}
} // namespace
int main(int argc, char **argv) try {
  require(argc == 3, "usage: parity REF.safetensors MODEL_DIR");
  File ref(argv[1]);
  require(ref.read<int64_t>("modality", "I64", {3}) ==
              std::vector<int64_t>{0, 1, 2},
          "expected modalities 0,1,2");
  std::cout << std::setprecision(17);
  for (bool moe : {false, true}) {
    File f(string(argv[2]) + "/model-0000" + (moe ? "4" : "2") +
           "-of-00041.safetensors");
    for (bool replay : {false, true})
      run(ref, f, moe, replay);
  }
  std::cout << (exact ? "EXACT" : "MISMATCH") << std::endl;
  return exact ? 0 : 1;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 2;
}
