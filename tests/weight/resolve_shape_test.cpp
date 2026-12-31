#include <strix/weight/resolve.hpp>
#include <cstdio>
#include <limits>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (false)

int main() {
    using namespace strix::weight;
    Candidate c{};
    c.storage = {"packed", 1};
    c.image = {"planar", 2};
    c.arithmetic = {"dot", 3};
    const auto base = weight_identity(c);
    CHECK(base.wire_format == c.storage && base.resident_layout == c.image && base.arithmetic == c.arithmetic);
    for (auto* id : {&c.storage, &c.image, &c.arithmetic}) {
        ++id->revision;
        CHECK(weight_identity(c) != base);
        --id->revision;
    }

    const Geometry wire{32, 17, 0, 0, 0, 64, 1, true};
    const Shape dense{{64, 5}, 2}, single{{64, 5, 1}, 3}, expert{{64, 5, 4}, 3};
    CheckedMatrixShape result{};
    const std::vector<std::uint64_t> padded{64, 5, 1, 1};
    CHECK(check_matrix_shape({64, 5}, dense, wire, result));
    CHECK(result.logical.rank == 2 && result.logical.dims == dense.dims);
    CHECK(result.row_bytes == 34 && result.matrix_bytes == 170 && result.payload_bytes == 170);
    CHECK(check_matrix_shape(padded, dense, wire, result));
    CHECK(result.logical.rank == 2 && result.logical.dims == dense.dims && result.payload_bytes == 170);
    CHECK(check_matrix_shape(padded, single, wire, result));
    CHECK(result.logical.rank == 3 && result.logical.dims == single.dims);
    CHECK(check_matrix_shape({64, 5, 4}, expert, wire, result));
    CHECK(result.logical.dims == expert.dims && result.matrix_bytes == 170 && result.payload_bytes == 680);
    const auto refuses = [&](const std::vector<std::uint64_t>& raw, Shape expected, std::string_view reason,
                             Geometry geometry, Error code = Error::unsupported_shape) {
        const auto status = check_matrix_shape(raw, expected, geometry, result);
        return status.code == code && status.detail == reason && result.payload_bytes == 680;
    };
    CHECK(refuses({64}, dense, "missing N", wire));
    CHECK(refuses({64}, expert, "missing N", wire));
    CHECK(refuses({64, 5}, single, "missing E", wire));
    CHECK(refuses({64, 5, 4}, dense, "non-singleton trailing axis", wire));
    CHECK(refuses(padded, expert, "E mismatch", wire));
    CHECK(refuses({64, 0}, dense, "zero matrix extent", wire));
    CHECK(refuses({64, 6}, dense, "N mismatch", wire));
    CHECK(refuses({32, 5}, {{32, 5}, 2}, "K violates wire block or row alignment", wire));
    CHECK(refuses({64, 5}, dense, "invalid wire row geometry", {}, Error::malformed));
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    const Geometry half{1, 2, 0, 0, 0, 1, 1, true};
    CHECK(refuses({max, 1}, {{max, 1}, 2}, "row bytes overflow", half));
    CHECK(refuses({64, max}, {{64, max}, 2}, "matrix bytes overflow", wire));
    CHECK(refuses({64, 5, max}, {{64, 5, max}, 3}, "payload bytes overflow", wire));
}
