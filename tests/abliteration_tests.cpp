#include "strix/core/steering_hook.hpp"
#include "strix/serve/abliteration.hpp"
#include "strix/serve/json.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::fprintf(stderr, "FAIL (did not throw): %s\n", msg);
    ++g_failures;
}

double dot_f64(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

void write_safetensors_file(
    const std::filesystem::path& path,
    const std::vector<std::pair<std::string, std::string>>& metadata,
    const std::vector<std::tuple<std::string, std::string, std::vector<std::uint64_t>, std::vector<float>>>& tensors)
{
    strix::serve::Json header = strix::serve::Json::object();
    if (!metadata.empty()) {
        strix::serve::Json meta = strix::serve::Json::object();
        for (const auto& [k, v] : metadata) {
            meta.set(k, v);
        }
        header.set("__metadata__", std::move(meta));
    }

    std::uint64_t cursor = 0;
    std::vector<std::byte> payload;
    for (const auto& [name, dtype, shape, vals] : tensors) {
        const std::uint64_t nbytes = static_cast<std::uint64_t>(vals.size()) * sizeof(float);
        strix::serve::Json shape_arr = strix::serve::Json::array();
        for (const auto d : shape) {
            shape_arr.push(static_cast<std::uint64_t>(d));
        }
        strix::serve::Json offsets = strix::serve::Json::array();
        offsets.push(cursor);
        offsets.push(cursor + nbytes);

        strix::serve::Json entry = strix::serve::Json::object();
        entry.set("dtype", dtype);
        entry.set("shape", std::move(shape_arr));
        entry.set("data_offsets", std::move(offsets));
        header.set(name, std::move(entry));

        const std::size_t old_size = payload.size();
        payload.resize(old_size + static_cast<std::size_t>(nbytes));
        if (nbytes > 0U) {
            std::memcpy(payload.data() + old_size, vals.data(), static_cast<std::size_t>(nbytes));
        }
        cursor += nbytes;
    }

    std::string header_json = header.dump();
    const std::size_t pad = (8U - (header_json.size() % 8U)) % 8U;
    header_json.append(pad, ' ');
    const std::uint64_t header_len = static_cast<std::uint64_t>(header_json.size());

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    out.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    out.flush();
}

void test_off_is_bitwise_identical() {
    std::vector<float> h = {1.25f, -3.5f, 0.0f, -0.0f, 42.125f, 1e-7f, -2.75f, 8.5f};
    const std::vector<float> orig = h;
    std::vector<float> r(h.size(), 0.0f);
    r[0] = 1.0f;

    strix::serve::SteeringRequest req;
    check(!req.enabled && req.scale == strix::serve::SteeringRequest::kDefaultScale,
          "default SteeringRequest must be OFF with default scale 1.0");
    check(!req.active(), "default SteeringRequest must not be active");
    check(req.effective_scale() == 0.0f, "default SteeringRequest effective_scale must be 0.0");

    // Enabling without explicit scale defaults to 1.0 (not silent no-op 0.0).
    strix::serve::SteeringRequest enabled_default;
    enabled_default.enabled = true;
    check(enabled_default.active(), "enabled SteeringRequest without explicit scale must be active");
    check(enabled_default.effective_scale() == 1.0f, "enabled SteeringRequest default scale must be 1.0");

    // Host reference with alpha == 0.0f
    strix::serve::apply_direction_proj_host(h.data(), static_cast<unsigned>(h.size()), r.data(), 0.0f);
    for (std::size_t i = 0; i < h.size(); ++i) {
        check(std::bit_cast<std::uint32_t>(h[i]) == std::bit_cast<std::uint32_t>(orig[i]),
              "alpha=0.0 must preserve exact bit pattern (including -0.0f)");
    }

    // Portable hook stub with enabled=false or scale=0.0f
    strix::core::launch_direction_proj(h.data(), 1U, static_cast<unsigned>(h.size()), r.data(), false, 1.0f, nullptr);
    strix::core::launch_direction_proj(h.data(), 1U, static_cast<unsigned>(h.size()), r.data(), true, 0.0f, nullptr);
    check(std::memcmp(h.data(), orig.data(), h.size() * sizeof(float)) == 0,
          "disabled/zero-scale steering hook must leave buffer untouched");
}

void test_projection_removes_direction_and_preserves_orthogonal() {
    const unsigned hidden = 16;
    // Unit direction vector r_l = normalize([1, 2, 3, ..., 16])
    std::vector<float> r(hidden);
    double norm_sq = 0.0;
    for (unsigned i = 0; i < hidden; ++i) {
        r[i] = static_cast<float>(i + 1U);
        norm_sq += static_cast<double>(r[i]) * static_cast<double>(r[i]);
    }
    const double norm = std::sqrt(norm_sq);
    for (unsigned i = 0; i < hidden; ++i) {
        r[i] = static_cast<float>(static_cast<double>(r[i]) / norm);
    }

    // Construct h = 3.5 * r + h_orth where dot(h_orth, r) == 0
    std::vector<float> h(hidden);
    for (unsigned i = 0; i < hidden; ++i) {
        h[i] = (i % 2U == 0U ? 1.0f : -1.0f) * static_cast<float>(0.25 * (i + 2U));
    }
    const double orth_dot = dot_f64(h, r);
    std::vector<float> h_orth(hidden);
    for (unsigned i = 0; i < hidden; ++i) {
        h_orth[i] = static_cast<float>(static_cast<double>(h[i]) - orth_dot * static_cast<double>(r[i]));
        h[i] = static_cast<float>(static_cast<double>(h_orth[i]) + 3.5 * static_cast<double>(r[i]));
    }

    // Partial scale alpha = 0.5
    std::vector<float> h_half = h;
    const double orig_proj = dot_f64(h, r);
    strix::serve::apply_direction_proj_host(h_half.data(), hidden, r.data(), 0.5f);
    check(std::abs(dot_f64(h_half, r) - 0.5 * orig_proj) < 1e-6,
          "scale=0.5 must remove exactly 50% of projection along r_l");

    // Full scale alpha = 1.0
    std::vector<float> h_full = h;
    strix::serve::apply_direction_proj_host(h_full.data(), hidden, r.data(), 1.0f);
    const double residual_proj = std::abs(dot_f64(h_full, r));
    check(residual_proj < 1e-6, "scale=1.0 must remove 100% of projection along r_l (|dot(h', r_l)| < 1e-6)");

    // Verify orthogonal component is preserved
    double max_orth_err = 0.0;
    for (unsigned i = 0; i < hidden; ++i) {
        const double err = std::abs(static_cast<double>(h_full[i]) - static_cast<double>(h_orth[i]));
        if (err > max_orth_err) max_orth_err = err;
    }
    check(max_orth_err < 1e-5, "scale=1.0 must preserve orthogonal component");
}

void test_request_validation() {
    strix::serve::SteeringRequest ok_off{false, 0.0f};
    ok_off.validate(false);
    ok_off.validate(true);

    strix::serve::SteeringRequest ok_on{true, 0.75f};
    ok_on.validate(true);

    // Heretic typical range 0.8-1.5 must be allowed (capped at 2.0).
    strix::serve::SteeringRequest ok_heretic{true, 1.35f};
    ok_heretic.validate(true);
    strix::serve::SteeringRequest ok_max{true, 2.0f};
    ok_max.validate(true);

    check_throws([] {
        strix::serve::SteeringRequest{true, 1.0f}.validate(false);
    }, "enabled=true with no sidecar must throw");

    check_throws([] {
        strix::serve::SteeringRequest{true, -0.01f}.validate(true);
    }, "negative steering_scale must throw");

    check_throws([] {
        strix::serve::SteeringRequest{true, 2.01f}.validate(true);
    }, "steering_scale > 2.0 must throw");

    check_throws([] {
        strix::serve::SteeringRequest{true, std::numeric_limits<float>::quiet_NaN()}.validate(true);
    }, "NaN steering_scale must throw");

    check_throws([] {
        strix::serve::SteeringRequest{true, std::numeric_limits<float>::infinity()}.validate(true);
    }, "Inf steering_scale must throw");
}

void test_safetensors_roundtrip_and_rejections() {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "strix_abliteration_test";
    std::filesystem::create_directories(tmp_dir);
    const auto good_path = tmp_dir / "good.safetensors";

    // Intentionally unnormalized input [3, 4, 0, 0] -> normalized to [0.6, 0.8, 0, 0]
    write_safetensors_file(
        good_path,
        {
            {"format", "strix_steering_v1"},
            {"mode", "direction"},
            {"hidden", "4"},
            {"num_layers", "2"},
        },
        {
            {"layer.0.residual.direction", "F32", {4}, {3.0f, 4.0f, 0.0f, 0.0f}},
            {"layer.1.residual.direction", "F32", {4}, {0.0f, 0.0f, 5.0f, 12.0f}},
        });

    const auto plan = strix::serve::SteeringPlan::load(good_path, 4U, 2U);
    check(plan.loaded(), "loaded plan must report loaded() == true");
    check(plan.mode == strix::serve::SteeringMode::DirectionProj, "mode must be DirectionProj");
    check(plan.hidden == 4U && plan.num_layers == 2U, "hidden/num_layers must match metadata");
    check(plan.vectors.size() == 2U, "must load 2 layer vectors");

    const auto* v0 = plan.find(0U, "residual");
    check(v0 != nullptr, "layer 0 residual vector must be found");
    if (v0 != nullptr) {
        const double n0 = std::sqrt(dot_f64(v0->direction, v0->direction));
        check(std::abs(n0 - 1.0) < 1e-6, "layer 0 vector must be unit-normalized");
        check(std::abs(v0->direction[0] - 0.6f) < 1e-6 && std::abs(v0->direction[1] - 0.8f) < 1e-6,
              "layer 0 vector components must match [0.6, 0.8, 0, 0]");
    }

    // Mismatched expected_hidden / expected_num_layers
    check_throws([&] { (void)strix::serve::SteeringPlan::load(good_path, 8U, 2U); }, "mismatched expected_hidden must throw");
    check_throws([&] { (void)strix::serve::SteeringPlan::load(good_path, 4U, 3U); }, "mismatched expected_num_layers must throw");

    // Wrong format metadata
    const auto bad_fmt = tmp_dir / "bad_fmt.safetensors";
    write_safetensors_file(
        bad_fmt,
        {{"format", "wrong_v0"}, {"mode", "direction"}, {"hidden", "4"}, {"num_layers", "1"}},
        {{"layer.0.residual.direction", "F32", {4}, {1.0f, 0.0f, 0.0f, 0.0f}}});
    check_throws([&] { (void)strix::serve::SteeringPlan::load(bad_fmt); }, "wrong format must throw");

    // Zero-norm vector
    const auto zero_vec = tmp_dir / "zero_vec.safetensors";
    write_safetensors_file(
        zero_vec,
        {{"format", "strix_steering_v1"}, {"mode", "direction"}, {"hidden", "4"}, {"num_layers", "1"}},
        {{"layer.0.residual.direction", "F32", {4}, {0.0f, 0.0f, 0.0f, 0.0f}}});
    check_throws([&] { (void)strix::serve::SteeringPlan::load(zero_vec); }, "zero-norm vector must throw");

    // Shape mismatch
    const auto bad_shape = tmp_dir / "bad_shape.safetensors";
    write_safetensors_file(
        bad_shape,
        {{"format", "strix_steering_v1"}, {"mode", "direction"}, {"hidden", "4"}, {"num_layers", "1"}},
        {{"layer.0.residual.direction", "F32", {3}, {1.0f, 0.0f, 0.0f}}});
    check_throws([&] { (void)strix::serve::SteeringPlan::load(bad_shape); }, "shape mismatch must throw");

    std::filesystem::remove_all(tmp_dir);
}

void test_lowrank_off_is_bitwise_identical_and_zero_alloc() {
    const unsigned rows = 2U;
    const unsigned in_dim = 4U;
    const unsigned out_dim = 3U;
    const unsigned rank = 2U;

    const std::vector<float> x = {
        1.0f, -2.0f, 3.5f, 0.25f,
        -0.5f, 4.0f, -1.25f, 2.0f,
    };
    const std::vector<float> a = {
        0.5f, -1.0f, 2.0f, 0.0f,
        -1.5f, 0.25f, 0.5f, 1.0f,
    };
    const std::vector<float> b = {
        1.0f, 2.0f,
        -0.5f, 1.5f,
        0.75f, -1.25f,
    };
    std::vector<float> y = {0.0f, -0.0f, 3.25f, -7.5f, 1e-6f, 42.125f};
    const std::vector<float> orig = y;

    // Host reference with alpha == 0.0f
    strix::serve::apply_lowrank_delta_host(y.data(), rows, out_dim, x.data(), in_dim, a.data(), b.data(), rank, 0.0f);
    for (std::size_t i = 0; i < y.size(); ++i) {
        check(std::bit_cast<std::uint32_t>(y[i]) == std::bit_cast<std::uint32_t>(orig[i]),
              "Mode B alpha=0.0 must preserve exact bit pattern (including -0.0f)");
    }

    // Portable hook stub with enabled=false or scale=0.0f (even with null scratch)
    strix::core::launch_lowrank_delta(
        y.data(), rows, out_dim, x.data(), in_dim, a.data(), b.data(), nullptr, rank, false, 1.0f, nullptr);
    strix::core::launch_lowrank_delta(
        y.data(), rows, out_dim, x.data(), in_dim, a.data(), b.data(), nullptr, rank, true, 0.0f, nullptr);
    check(std::memcmp(y.data(), orig.data(), y.size() * sizeof(float)) == 0,
          "Mode B disabled/zero-scale steering hook must leave buffer untouched");
}

void test_lowrank_matches_reference_and_scales_linearly() {
    const unsigned rows = 2U;
    const unsigned in_dim = 4U;
    const unsigned out_dim = 3U;
    const unsigned rank = 2U;

    const std::vector<float> x = {
        1.0f, -2.0f, 3.0f, 0.5f,
        -1.0f, 0.5f, 2.0f, -1.5f,
    };
    // A: [rank, in_dim] = [2, 4]
    const std::vector<float> a = {
        0.5f, 1.0f, -0.5f, 2.0f,
        -1.0f, 0.25f, 1.5f, -0.5f,
    };
    // B: [out_dim, rank] = [3, 2]
    const std::vector<float> b = {
        2.0f, -1.0f,
        0.5f, 1.5f,
        -0.75f, 0.25f,
    };
    const std::vector<float> y0 = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};

    // Independent double-precision reference: ref_delta[row, o] = (B @ (A @ x_row))[o]
    std::vector<double> ref_delta(static_cast<std::size_t>(rows) * out_dim, 0.0);
    for (unsigned r = 0U; r < rows; ++r) {
        std::vector<double> z(rank, 0.0);
        for (unsigned k = 0U; k < rank; ++k) {
            for (unsigned i = 0U; i < in_dim; ++i) {
                z[k] += static_cast<double>(a[k * in_dim + i]) * static_cast<double>(x[r * in_dim + i]);
            }
        }
        for (unsigned o = 0U; o < out_dim; ++o) {
            double s = 0.0;
            for (unsigned k = 0U; k < rank; ++k) {
                s += static_cast<double>(b[o * rank + k]) * z[k];
            }
            ref_delta[r * out_dim + o] = s;
        }
    }

    // scale = 1.0 matches y0 + B(Ax) within tight FP32 tolerance
    std::vector<float> y_full = y0;
    strix::serve::apply_lowrank_delta_host(
        y_full.data(), rows, out_dim, x.data(), in_dim, a.data(), b.data(), rank, 1.0f);
    for (std::size_t i = 0; i < y_full.size(); ++i) {
        const double expected = static_cast<double>(y0[i]) + ref_delta[i];
        check(std::abs(static_cast<double>(y_full[i]) - expected) < 1e-5,
              "Mode B scale=1.0 must match y + B(Ax) within FP32 tolerance");
    }

    // scale != 1.0 (e.g. 0.35 and 0.75) scales linearly
    for (const float scale : {0.35f, 0.75f}) {
        std::vector<float> y_scaled = y0;
        strix::serve::apply_lowrank_delta_host(
            y_scaled.data(), rows, out_dim, x.data(), in_dim, a.data(), b.data(), rank, scale);
        for (std::size_t i = 0; i < y_scaled.size(); ++i) {
            const double expected = static_cast<double>(y0[i]) + static_cast<double>(scale) * ref_delta[i];
            check(std::abs(static_cast<double>(y_scaled[i]) - expected) < 1e-5,
                  "Mode B scale != 1.0 must scale linearly");
        }
    }
}

void test_lowrank_safetensors_roundtrip_and_rejections() {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "strix_abliteration_modeb_test";
    std::filesystem::create_directories(tmp_dir);
    const auto good_path = tmp_dir / "good_lowrank.safetensors";

    // Matches tools/extract_delta.py lowrank layout:
    //   {name}.lora_A: [out=3, r=2]
    //   {name}.lora_B: [r=2, in=4]
    const std::string base_name = "model.layers.0.mlp.down_proj.weight";
    const std::vector<float> lora_a_left = {
        1.0f, -0.5f,
        2.0f, 0.25f,
        -1.5f, 1.0f,
    };
    const std::vector<float> lora_b_right = {
        0.5f, -1.0f, 1.5f, 0.25f,
        -0.25f, 0.75f, 0.5f, -1.25f,
    };

    write_safetensors_file(
        good_path,
        {
            {"format", "strix_steering_v1"},
            {"mode", "lowrank"},
            {"hidden", "3"},
            {"num_layers", "2"},
            {"rank", "2"},
        },
        {
            {base_name + ".lora_A", "F32", {3, 2}, lora_a_left},
            {base_name + ".lora_B", "F32", {2, 4}, lora_b_right},
        });

    const auto plan = strix::serve::SteeringPlan::load(good_path, 3U, 2U);
    check(plan.loaded(), "lowrank plan must report loaded() == true");
    check(plan.mode == strix::serve::SteeringMode::LowRankDelta, "mode must be LowRankDelta");
    check(plan.rank == 2U, "lowrank plan rank must match metadata");
    check(plan.lowrank_deltas.size() == 1U, "must load 1 lowrank (A, B) pair");

    const auto* d0 = plan.find_lowrank(base_name);
    check(d0 != nullptr, "lowrank delta must be found by base tensor name");
    if (d0 != nullptr) {
        check(d0->layer == 0U && d0->rank == 2U && d0->in_dim == 4U && d0->out_dim == 3U,
              "lowrank delta dims must match [out=3, r=2, in=4]");

        // Verify loaded pack applies identically to raw lora_A @ (lora_B @ x)
        const std::vector<float> x = {0.5f, -1.5f, 2.0f, 0.75f};
        std::vector<float> y_pack = {1.0f, 2.0f, 3.0f};
        std::vector<float> y_raw = y_pack;
        strix::serve::apply_lowrank_delta_host(y_pack.data(), 1U, x.data(), *d0, 1.0f);
        strix::serve::apply_lowrank_delta_host(
            y_raw.data(), 1U, 3U, x.data(), 4U, lora_b_right.data(), lora_a_left.data(), 2U, 1.0f);
        for (std::size_t i = 0; i < y_pack.size(); ++i) {
            check(std::abs(y_pack[i] - y_raw[i]) < 1e-6f,
                  "loaded lowrank pack must match raw lora_A @ (lora_B @ x)");
        }
    }

    // Missing rank metadata
    const auto no_rank = tmp_dir / "no_rank.safetensors";
    write_safetensors_file(
        no_rank,
        {{"format", "strix_steering_v1"}, {"mode", "lowrank"}, {"hidden", "3"}, {"num_layers", "2"}},
        {
            {base_name + ".lora_A", "F32", {3, 2}, lora_a_left},
            {base_name + ".lora_B", "F32", {2, 4}, lora_b_right},
        });
    check_throws([&] { (void)strix::serve::SteeringPlan::load(no_rank); }, "lowrank without rank metadata must throw");

    // Orphan .lora_A without matching .lora_B
    const auto orphan = tmp_dir / "orphan.safetensors";
    write_safetensors_file(
        orphan,
        {{"format", "strix_steering_v1"}, {"mode", "lowrank"}, {"hidden", "3"}, {"num_layers", "2"}, {"rank", "2"}},
        {{base_name + ".lora_A", "F32", {3, 2}, lora_a_left}});
    check_throws([&] { (void)strix::serve::SteeringPlan::load(orphan); }, "orphan .lora_A without .lora_B must throw");

    // Inner rank mismatch (lora_A cols=2 vs lora_B rows=3)
    const auto rank_mismatch = tmp_dir / "rank_mismatch.safetensors";
    write_safetensors_file(
        rank_mismatch,
        {{"format", "strix_steering_v1"}, {"mode", "lowrank"}, {"hidden", "3"}, {"num_layers", "2"}, {"rank", "3"}},
        {
            {base_name + ".lora_A", "F32", {3, 2}, lora_a_left},
            {base_name + ".lora_B", "F32", {3, 4}, std::vector<float>(12, 0.25f)},
        });
    check_throws([&] { (void)strix::serve::SteeringPlan::load(rank_mismatch); }, "inner rank mismatch must throw");

    // Non-finite value in factor
    const auto nan_pack = tmp_dir / "nan_pack.safetensors";
    std::vector<float> bad_a = lora_a_left;
    bad_a[1] = std::numeric_limits<float>::quiet_NaN();
    write_safetensors_file(
        nan_pack,
        {{"format", "strix_steering_v1"}, {"mode", "lowrank"}, {"hidden", "3"}, {"num_layers", "2"}, {"rank", "2"}},
        {
            {base_name + ".lora_A", "F32", {3, 2}, bad_a},
            {base_name + ".lora_B", "F32", {2, 4}, lora_b_right},
        });
    check_throws([&] { (void)strix::serve::SteeringPlan::load(nan_pack); }, "NaN in lowrank factor must throw");

    // Layer index out of range
    const auto bad_layer = tmp_dir / "bad_layer.safetensors";
    write_safetensors_file(
        bad_layer,
        {{"format", "strix_steering_v1"}, {"mode", "lowrank"}, {"hidden", "3"}, {"num_layers", "1"}, {"rank", "2"}},
        {
            {"model.layers.2.mlp.down_proj.weight.lora_A", "F32", {3, 2}, lora_a_left},
            {"model.layers.2.mlp.down_proj.weight.lora_B", "F32", {2, 4}, lora_b_right},
        });
    check_throws([&] { (void)strix::serve::SteeringPlan::load(bad_layer); }, "layer index >= num_layers must throw");

    // Unexpected tensor name
    const auto bad_name = tmp_dir / "bad_name.safetensors";
    write_safetensors_file(
        bad_name,
        {{"format", "strix_steering_v1"}, {"mode", "lowrank"}, {"hidden", "3"}, {"num_layers", "2"}, {"rank", "2"}},
        {{"model.layers.0.mlp.down_proj.weight", "F32", {3, 2}, lora_a_left}});
    check_throws([&] { (void)strix::serve::SteeringPlan::load(bad_name); }, "unexpected tensor name in lowrank mode must throw");

    std::filesystem::remove_all(tmp_dir);
}

void test_module_output_proj_matches_weight_edit() {
    const unsigned rows = 3U;
    const unsigned in_dim = 5U;
    const unsigned out_dim = 6U;

    // Unit direction vector r [out_dim]
    std::vector<float> r(out_dim);
    double r_norm_sq = 0.0;
    for (unsigned i = 0U; i < out_dim; ++i) {
        r[i] = static_cast<float>((i % 2U == 0U ? 1.0 : -1.0) * (0.5 + 0.3 * i));
        r_norm_sq += static_cast<double>(r[i]) * static_cast<double>(r[i]);
    }
    const double r_norm = std::sqrt(r_norm_sq);
    for (unsigned i = 0U; i < out_dim; ++i) {
        r[i] = static_cast<float>(static_cast<double>(r[i]) / r_norm);
    }

    // Weight matrix W [out_dim, in_dim] and input batch X [rows, in_dim]
    std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
    for (unsigned o = 0U; o < out_dim; ++o) {
        for (unsigned j = 0U; j < in_dim; ++j) {
            w[o * in_dim + j] = static_cast<float>(0.25 * static_cast<double>(o + 1U) - 0.15 * static_cast<double>(j));
        }
    }
    const std::vector<float> x = {
        1.0f, -0.5f, 2.0f, 0.25f, -1.5f,
        -0.75f, 1.5f, -0.25f, 3.0f, 0.5f,
        0.0f, -0.0f, 1.25f, -2.0f, 0.75f,
    };

    // Baseline y = W @ x (rounded to FP32, simulating quantized/FP32 module output)
    std::vector<float> y_base(static_cast<std::size_t>(rows) * out_dim, 0.0f);
    for (unsigned row = 0U; row < rows; ++row) {
        for (unsigned o = 0U; o < out_dim; ++o) {
            double acc = 0.0;
            for (unsigned j = 0U; j < in_dim; ++j) {
                acc += static_cast<double>(w[o * in_dim + j]) * static_cast<double>(x[row * in_dim + j]);
            }
            y_base[row * out_dim + o] = static_cast<float>(acc);
        }
    }

    // lambda = 0.0f must be bitwise identical (including -0.0f)
    std::vector<float> y_zero = {0.0f, -0.0f, 1.5f, -3.25f, 42.0f, 1e-7f};
    const std::vector<float> y_zero_orig = y_zero;
    strix::serve::apply_module_output_proj_host(y_zero.data(), 1U, out_dim, r.data(), 0.0f);
    for (std::size_t i = 0U; i < y_zero.size(); ++i) {
        check(std::bit_cast<std::uint32_t>(y_zero[i]) == std::bit_cast<std::uint32_t>(y_zero_orig[i]),
              "module output proj lambda=0.0 must preserve exact bit pattern (including -0.0f)");
    }

    // Compare y - lambda * r * (r . y) against W'x where W' = W - lambda * r * r^T * W
    for (const float lambda : {0.5f, 0.8f, 1.0f, 1.35f}) {
        // Compute r^T W [in_dim] in FP64
        std::vector<double> rtw(in_dim, 0.0);
        for (unsigned j = 0U; j < in_dim; ++j) {
            double acc = 0.0;
            for (unsigned o = 0U; o < out_dim; ++o) {
                acc += static_cast<double>(r[o]) * static_cast<double>(w[o * in_dim + j]);
            }
            rtw[j] = acc;
        }

        // Form W' = W - lambda * r * (r^T W) in FP64
        std::vector<double> w_prime(static_cast<std::size_t>(out_dim) * in_dim, 0.0);
        for (unsigned o = 0U; o < out_dim; ++o) {
            for (unsigned j = 0U; j < in_dim; ++j) {
                w_prime[o * in_dim + j] =
                    static_cast<double>(w[o * in_dim + j]) - static_cast<double>(lambda) * static_cast<double>(r[o]) * rtw[j];
            }
        }

        std::vector<float> y_proj = y_base;
        strix::serve::apply_module_output_proj_host(y_proj.data(), rows, out_dim, r.data(), lambda);

        double max_err = 0.0;
        for (unsigned row = 0U; row < rows; ++row) {
            for (unsigned o = 0U; o < out_dim; ++o) {
                double ref = 0.0;
                for (unsigned j = 0U; j < in_dim; ++j) {
                    ref += w_prime[o * in_dim + j] * static_cast<double>(x[row * in_dim + j]);
                }
                const double err = std::abs(static_cast<double>(y_proj[row * out_dim + o]) - ref);
                if (err > max_err) {
                    max_err = err;
                }
            }
        }
        check(max_err < 1e-6, "module output proj y - lambda*r*(r.y) must match W'x = (W - lambda*r*r^T*W)x to < 1e-6");
    }
}

} // namespace

int main() {
    test_off_is_bitwise_identical();
    test_projection_removes_direction_and_preserves_orthogonal();
    test_module_output_proj_matches_weight_edit();
    test_request_validation();
    test_safetensors_roundtrip_and_rejections();
    test_lowrank_off_is_bitwise_identical_and_zero_alloc();
    test_lowrank_matches_reference_and_scales_linearly();
    test_lowrank_safetensors_roundtrip_and_rejections();

    if (g_failures != 0) {
        std::fprintf(stderr, "abliteration_tests FAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("abliteration_tests PASSED (all checks green)\n");
    return 0;
}
