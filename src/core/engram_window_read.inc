// Shared Engram host scheduling for forward implementations that include their
// row bindings in class scope. Append the queries of each sequence in output
// order, then let one RowReader call fetch the packed destination.
template <class Reader, class Requests, class Append>
static void read_engram_window(Reader& reader, Requests& requests, std::size_t row_count,
                               std::span<std::uint8_t> destination, Append&& append) {
    requests.clear();
    requests.reserve(row_count);
    append(requests);
    if (requests.size() != row_count) throw std::logic_error("Engram window: unexpected request count");
    reader.read(requests, destination);
}

template <class Reader, class Requests, class Append>
static void read_engram_window_speculative(Reader& reader, Requests& requests, std::size_t row_count,
                                           std::span<std::uint8_t> destination, std::size_t token_stride,
                                           Append&& append) {
    requests.clear();
    requests.reserve(row_count);
    append(requests);
    if (requests.size() != row_count) throw std::logic_error("Engram window: unexpected request count");
    reader.read_speculative(requests, destination, token_stride, 0U);
}
