#include "strix/serve/skeleton_plan.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <numeric>

namespace strix::serve {
namespace {

std::string_view trim_hws(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) {
        sv.remove_suffix(1);
    }
    return sv;
}

std::string_view trim_trailing_hws(std::string_view sv) {
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) {
        sv.remove_suffix(1);
    }
    return sv;
}

std::string_view trim_ws(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    return sv;
}

bool is_prefix_of(std::string_view prefix, std::string_view target) {
    return prefix.size() <= target.size() && target.substr(0, prefix.size()) == prefix;
}

bool parse_positive_u32(std::string_view sv, std::uint32_t& out) {
    sv = trim_hws(sv);
    if (sv.empty()) {
        return false;
    }
    std::uint64_t val = 0;
    for (const char ch : sv) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        val = val * 10U + static_cast<std::uint64_t>(ch - '0');
        if (val > std::numeric_limits<std::uint32_t>::max()) {
            return false;
        }
    }
    if (val == 0) {
        return false;
    }
    out = static_cast<std::uint32_t>(val);
    return true;
}

bool has_control_chars(std::string_view sv) {
    for (const char ch : sv) {
        const auto uc = static_cast<unsigned char>(ch);
        if (uc < 0x20U || uc == 0x7FU) {
            return true;
        }
    }
    return false;
}

std::string normalize_newlines(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\r') {
            if (i + 1 < raw.size() && raw[i + 1] == '\n') {
                continue;
            }
            if (i + 1 == raw.size()) {
                // Hold off on a trailing bare '\r' in case '\n' arrives next chunk.
                break;
            }
            out.push_back('\n');
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

// Strips optional leading reasoning block ending in </think> or </thinking>.
// Sets waiting_for_close=true if an opening <think>/<thinking> tag is seen without closing yet,
// or if thinking_open=true and no closing tag has arrived yet.
std::string_view strip_reasoning_prefix(std::string_view text, bool thinking_open, bool& waiting_for_close) {
    waiting_for_close = false;
    constexpr std::string_view kCloseThink = "</think>";
    constexpr std::string_view kCloseThinking = "</thinking>";
    constexpr std::string_view kOpenThink = "<think>";
    constexpr std::string_view kOpenThinking = "<thinking>";

    const std::size_t pos_close_short = text.find(kCloseThink);
    const std::size_t pos_close_long = text.find(kCloseThinking);

    std::size_t best_end = std::string_view::npos;
    if (pos_close_short != std::string_view::npos) {
        best_end = pos_close_short + kCloseThink.size();
    }
    if (pos_close_long != std::string_view::npos) {
        const std::size_t end_long = pos_close_long + kCloseThinking.size();
        if (best_end == std::string_view::npos || end_long < best_end) {
            best_end = end_long;
        }
    }
    if (best_end != std::string_view::npos) {
        return text.substr(best_end);
    }

    if (thinking_open) {
        waiting_for_close = true;
        return {};
    }

    // No closing tag yet; check if an opening tag is present or being streamed.
    std::string_view trimmed = text;
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) {
        trimmed.remove_prefix(1);
    }
    if (trimmed.empty()) {
        return trimmed;
    }
    if (trimmed.find(kOpenThink) == 0 || trimmed.find(kOpenThinking) == 0 ||
        is_prefix_of(trimmed, kOpenThink) || is_prefix_of(trimmed, kOpenThinking) ||
        is_prefix_of(trimmed, kCloseThink) || is_prefix_of(trimmed, kCloseThinking)) {
        waiting_for_close = true;
        return {};
    }
    return text;
}

std::string_view file_extension_lower(std::string_view path) {
    const std::size_t slash = path.find_last_of("/\\");
    const std::string_view base = (slash == std::string_view::npos) ? path : path.substr(slash + 1);
    const std::size_t dot = base.find_last_of('.');
    if (dot == std::string_view::npos || dot + 1 >= base.size()) {
        return {};
    }
    return base.substr(dot + 1);
}

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool is_html_file(std::string_view path) {
    const std::string_view ext = file_extension_lower(path);
    return iequals(ext, "html") || iequals(ext, "htm");
}

std::size_t find_ascii_ci(std::string_view haystack, std::string_view lower_needle) {
    if (lower_needle.empty() || lower_needle.size() > haystack.size()) {
        return std::string_view::npos;
    }
    for (std::size_t i = 0; i + lower_needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (std::size_t j = 0; j < lower_needle.size(); ++j) {
            if (static_cast<char>(std::tolower(static_cast<unsigned char>(haystack[i + j]))) != lower_needle[j]) {
                match = false;
                break;
            }
        }
        if (match) {
            return i;
        }
    }
    return std::string_view::npos;
}

bool contains_ascii_ci(std::string_view haystack, std::string_view lower_needle) {
    return find_ascii_ci(haystack, lower_needle) != std::string_view::npos;
}

bool ends_with_ascii_ci(std::string_view sv, std::string_view lower_suffix) {
    if (lower_suffix.size() > sv.size()) {
        return false;
    }
    const std::size_t off = sv.size() - lower_suffix.size();
    for (std::size_t j = 0; j < lower_suffix.size(); ++j) {
        if (static_cast<char>(std::tolower(static_cast<unsigned char>(sv[off + j]))) != lower_suffix[j]) {
            return false;
        }
    }
    return true;
}

std::string strip_premature_html_close(
    std::string_view body,
    bool later_closes_script,
    bool later_closes_body,
    bool later_closes_html,
    bool& stripped_body,
    bool& stripped_html) {
    stripped_body = false;
    stripped_html = false;
    std::string_view sv = body;
    const auto rtrim = [](std::string_view& s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
            s.remove_suffix(1);
        }
    };
    rtrim(sv);
    bool changed = false;
    if (ends_with_ascii_ci(sv, "</html>")) {
        sv.remove_suffix(7);
        stripped_html = true;
        changed = true;
        rtrim(sv);
    }
    if (ends_with_ascii_ci(sv, "</body>") && (stripped_html || later_closes_body || later_closes_html)) {
        sv.remove_suffix(7);
        stripped_body = true;
        changed = true;
        rtrim(sv);
    }
    if (ends_with_ascii_ci(sv, "</script>") && later_closes_script) {
        sv.remove_suffix(9);
        changed = true;
        rtrim(sv);
    }
    return changed ? std::string(sv) : std::string(body);
}

std::string make_comment(std::string_view file, std::string_view text) {
    const std::string_view ext = file_extension_lower(file);
    if (iequals(ext, "html") || iequals(ext, "htm") || iequals(ext, "xml") || iequals(ext, "svg")) {
        return std::string("<!-- ").append(text).append(" -->");
    }
    if (iequals(ext, "py") || iequals(ext, "sh") || iequals(ext, "yaml") || iequals(ext, "yml") ||
        iequals(ext, "toml") || iequals(ext, "rb") || iequals(ext, "r")) {
        return std::string("# ").append(text);
    }
    if (iequals(ext, "sql") || iequals(ext, "lua")) {
        return std::string("-- ").append(text);
    }
    return std::string("// ").append(text);
}

void flush_shell_text(SkeletonPlan& plan, std::string_view file, std::string& pending) {
    if (!pending.empty()) {
        plan.shell.push_back(ShellPiece{std::string(file), std::move(pending), std::nullopt});
        pending.clear();
    }
}

std::vector<std::pair<std::string_view, bool>> split_lines_with_eol(std::string_view sv) {
    std::vector<std::pair<std::string_view, bool>> lines;
    std::size_t start = 0;
    while (start < sv.size()) {
        const std::size_t nl = sv.find('\n', start);
        if (nl == std::string_view::npos) {
            lines.emplace_back(sv.substr(start), false);
            break;
        }
        lines.emplace_back(sv.substr(start, nl - start), true);
        start = nl + 1;
    }
    return lines;
}

bool valid_unit_id(std::string_view id) {
    if (id.empty()) {
        return false;
    }
    for (const char ch : id) {
        const auto uc = static_cast<unsigned char>(ch);
        if (uc <= 0x20U || uc == 0x7FU) {
            return false;
        }
    }
    return true;
}

bool is_windows_reserved_name(std::string_view seg) {
    const std::size_t dot = seg.find('.');
    const std::string_view stem = (dot == std::string_view::npos) ? seg : seg.substr(0, dot);
    static constexpr std::string_view kFixed[] = {"CON", "PRN", "AUX", "NUL"};
    for (const auto name : kFixed) {
        if (iequals(stem, name)) {
            return true;
        }
    }
    if (stem.size() == 4 &&
        (iequals(stem.substr(0, 3), "COM") || iequals(stem.substr(0, 3), "LPT")) &&
        stem[3] >= '1' && stem[3] <= '9') {
        return true;
    }
    return false;
}

std::string_view strip_leading_blank_lines(std::string_view sv) {
    while (!sv.empty()) {
        const std::size_t nl = sv.find('\n');
        const std::string_view line = (nl == std::string_view::npos) ? sv : sv.substr(0, nl);
        if (!trim_hws(line).empty()) {
            break;
        }
        if (nl == std::string_view::npos) {
            return {};
        }
        sv.remove_prefix(nl + 1);
    }
    return sv;
}

bool contains_fence_line(std::string_view sv) {
    std::size_t start = 0;
    while (start <= sv.size()) {
        const std::size_t nl = sv.find('\n', start);
        const std::string_view line = (nl == std::string_view::npos)
            ? sv.substr(start)
            : sv.substr(start, nl - start);
        if (trim_hws(line).starts_with("```")) {
            return true;
        }
        if (nl == std::string_view::npos) {
            break;
        }
        start = nl + 1;
    }
    return false;
}

bool is_unindented_end(std::string_view raw_line) {
    if (!raw_line.starts_with("END")) {
        return false;
    }
    return trim_hws(raw_line.substr(3)).empty();
}

bool has_unclosed_opening_fence(std::string_view text) {
    const std::string normalized = normalize_newlines(text);
    std::string_view sv = strip_leading_blank_lines(normalized);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    if (!trim_hws(sv).starts_with("```")) {
        return false;
    }
    const std::size_t first_nl = sv.find('\n');
    if (first_nl == std::string_view::npos) {
        return true;
    }
    const std::string_view rest = sv.substr(first_nl + 1);
    std::string_view tail = rest;
    while (!tail.empty() && std::isspace(static_cast<unsigned char>(tail.back()))) {
        tail.remove_suffix(1);
    }
    if (!tail.ends_with("```")) {
        return true;
    }
    const std::size_t fence_pos = tail.size() - 3;
    if (fence_pos == 0 || tail[fence_pos - 1] == '\n') {
        return false;
    }
    const std::size_t line_start = tail.rfind('\n', fence_pos - 1);
    const std::string_view before = (line_start == std::string_view::npos)
        ? tail.substr(0, fence_pos)
        : tail.substr(line_start + 1, fence_pos - (line_start + 1));
    return !trim_hws(before).empty();
}

} // namespace

PlanParser::PlanParser(bool thinking_open)
    : thinking_open_(thinking_open) {}

void PlanParser::reset(bool thinking_open) {
    buffer_.clear();
    plan_ = SkeletonPlan{};
    error_.clear();
    status_ = Status::more;
    thinking_open_ = thinking_open;
}

PlanParser::Status PlanParser::set_invalid(std::string_view message) {
    error_.assign(message.data(), message.size());
    status_ = Status::invalid;
    return status_;
}

PlanParser::Status PlanParser::feed(std::string_view text) {
    if (status_ != Status::more) {
        return status_;
    }
    buffer_.append(text.data(), text.size());
    return parse_buffer(false);
}

PlanParser::Status PlanParser::finish() {
    if (status_ != Status::more) {
        return status_;
    }
    const Status st = parse_buffer(true);
    if (st == Status::more) {
        return set_invalid("incomplete plan: missing END");
    }
    return st;
}

PlanParser::Status PlanParser::parse_buffer(bool eof) {
    plan_ = SkeletonPlan{};
    error_.clear();

    const std::string normalized = normalize_newlines(buffer_);
    bool waiting_for_close = false;
    std::string_view body = strip_reasoning_prefix(normalized, thinking_open_, waiting_for_close);
    if (waiting_for_close) {
        return Status::more;
    }

    // Skip leading blank lines and whitespace.
    while (!body.empty() && std::isspace(static_cast<unsigned char>(body.front()))) {
        body.remove_prefix(1);
    }
    if (body.empty()) {
        return Status::more;
    }

    const auto lines = split_lines_with_eol(body);
    if (lines.empty()) {
        return Status::more;
    }

    std::size_t first_idx = 0;
    while (first_idx < lines.size()) {
        const auto [rl, has_eol] = lines[first_idx];
        const std::string_view t = trim_hws(rl);
        if (t.empty()) {
            if (!has_eol) return Status::more;
            ++first_idx;
            continue;
        }
        // Tolerate an optional leading markdown code fence (``` / ```text / ```plan).
        if (t.starts_with("```")) {
            if (!has_eol) return Status::more;
            ++first_idx;
            continue;
        }
        if (!has_eol && is_prefix_of(t, "```")) {
            return Status::more;
        }
        break;
    }
    if (first_idx >= lines.size()) {
        return Status::more;
    }

    const auto [raw_first, first_has_eol] = lines[first_idx];
    std::string_view first = trim_hws(raw_first);
    if (first.ends_with(':') && first.size() > 1) {
        first.remove_suffix(1);
        first = trim_hws(first);
    }

    // Check early SEQ verdict immediately on the first word.
    if (first == "SEQ" ||
        (first.size() > 3 && first.substr(0, 3) == "SEQ" &&
         (first[3] == ' ' || first[3] == '\t' || first[3] == ':'))) {
        plan_.kind = PlanClass::sequential;
        status_ = Status::sequential;
        return status_;
    }

    if (!first_has_eol) {
        if (is_prefix_of(first, "SEQ") ||
            is_prefix_of(first, "LIST") ||
            is_prefix_of(first, "CODE") ||
            is_prefix_of(first, "@@FILE") ||
            first.starts_with("@@FILE ")) {
            return Status::more;
        }
        return set_invalid("expected SEQ, LIST, or CODE as first word");
    }

    const bool implicit_code_file = first.starts_with("@@FILE ");
    const std::size_t body_start = implicit_code_file ? first_idx : first_idx + 1;

    if (first == "LIST") {
        plan_.kind = PlanClass::sections;
        for (std::size_t i = first_idx + 1; i < lines.size(); ++i) {
            const auto [raw_line, has_eol] = lines[i];
            const std::string_view trimmed = trim_hws(raw_line);
            if (!has_eol) {
                if (eof && trimmed == "END") {
                    if (plan_.units.size() < 2) {
                        return set_invalid("LIST plan requires at least 2 units");
                    }
                    status_ = Status::complete;
                    return status_;
                }
                return Status::more;
            }
            if (trimmed.empty()) {
                continue;
            }
            if (trimmed == "END") {
                if (plan_.units.size() < 2) {
                    return set_invalid("LIST plan requires at least 2 units");
                }
                status_ = Status::complete;
                return status_;
            }
            if (trimmed.front() == '=') {
                std::string_view dec = trim_hws(trimmed.substr(1));
                if (!dec.empty()) {
                    plan_.decisions.emplace_back(dec);
                }
                continue;
            }
            if (trimmed.starts_with("@@UNIT") || trimmed.starts_with("@@FILE")) {
                return set_invalid("invalid LIST line: CODE directive in LIST outline");
            }
            const std::size_t bar = raw_line.find('|');
            if (bar == std::string_view::npos) {
                return set_invalid("invalid LIST line: missing '|' separator");
            }
            std::uint32_t size = 0;
            if (!parse_positive_u32(raw_line.substr(0, bar), size)) {
                return set_invalid("invalid LIST line: size must be a positive integer");
            }
            std::string_view opening = raw_line.substr(bar + 1);
            const std::string_view trimmed_opening = trim_hws(opening);
            if (trimmed_opening.empty()) {
                return set_invalid("invalid LIST line: empty opening");
            }
            if (trimmed_opening.starts_with("@@UNIT") || trimmed_opening.starts_with("@@FILE")) {
                return set_invalid("invalid LIST line: CODE directive in LIST outline");
            }
            PlanUnit unit;
            unit.id = std::to_string(plan_.units.size());
            unit.opening.assign(opening.data(), opening.size());
            unit.size = size;
            plan_.units.push_back(std::move(unit));
        }
        return Status::more;
    }

    if (first == "CODE" || implicit_code_file) {
        plan_.kind = PlanClass::contract;
        bool seen_file = false;
        std::string current_file;
        std::string pending_shell;

        for (std::size_t i = body_start; i < lines.size(); ++i) {
            const auto [raw_line, has_eol] = lines[i];
            const std::string_view trimmed = trim_hws(raw_line);
            if (!has_eol) {
                if (eof && is_unindented_end(raw_line)) {
                    flush_shell_text(plan_, current_file, pending_shell);
                    if (!seen_file) {
                        return set_invalid("CODE plan requires at least one @@FILE");
                    }
                    if (plan_.units.size() < 2) {
                        return set_invalid("CODE plan requires at least 2 units");
                    }
                    status_ = Status::complete;
                    return status_;
                }
                return Status::more;
            }

            if (is_unindented_end(raw_line)) {
                flush_shell_text(plan_, current_file, pending_shell);
                if (!seen_file) {
                    return set_invalid("CODE plan requires at least one @@FILE");
                }
                if (plan_.units.size() < 2) {
                    return set_invalid("CODE plan requires at least 2 units");
                }
                status_ = Status::complete;
                return status_;
            }

            std::string_view file_directive = trimmed;
            if (!seen_file && (file_directive.starts_with("CODE:") || file_directive.starts_with("code:"))) {
                std::string_view inner = trim_hws(file_directive.substr(5));
                if (inner.size() >= 2 && inner.front() == '"' && inner.back() == '"') {
                    inner = trim_hws(inner.substr(1, inner.size() - 2));
                }
                if (inner.starts_with("@@FILE ")) {
                    file_directive = inner;
                }
            }
            if (file_directive.starts_with("@@FILE")) {
                if (file_directive.size() < 7 || file_directive[6] != ' ') {
                    return set_invalid("invalid @@FILE directive");
                }
                const std::string_view path = trim_hws(file_directive.substr(7));
                if (!is_safe_relative_path(path)) {
                    return set_invalid("unsafe relative path in @@FILE");
                }
                flush_shell_text(plan_, current_file, pending_shell);
                current_file.assign(path.data(), path.size());
                seen_file = true;
                continue;
            }

            if (!seen_file) {
                if (trimmed.empty()) {
                    continue;
                }
                if (trimmed.front() == '=') {
                    const std::string_view dec = trim_hws(trimmed.substr(1));
                    if (!dec.empty()) {
                        plan_.decisions.emplace_back(dec);
                    }
                    continue;
                }
                if (trimmed.starts_with("@@UNIT")) {
                    return set_invalid("@@UNIT appeared before @@FILE");
                }
                return set_invalid("unexpected line before @@FILE in CODE plan");
            }

            if (trimmed.starts_with("@@UNIT")) {
                if (trimmed.size() < 7 || trimmed[6] != ' ') {
                    return set_invalid("invalid @@UNIT directive");
                }
                const std::string_view spec = trimmed.substr(7);
                const std::size_t bar1 = spec.find('|');
                if (bar1 == std::string_view::npos) {
                    return set_invalid("invalid @@UNIT: missing first '|'");
                }
                const std::size_t bar2 = spec.find('|', bar1 + 1);
                if (bar2 == std::string_view::npos) {
                    return set_invalid("invalid @@UNIT: missing second '|'");
                }
                const std::string_view id = trim_hws(spec.substr(0, bar1));
                if (!valid_unit_id(id)) {
                    return set_invalid("invalid @@UNIT: bad unit id");
                }
                for (const auto& existing : plan_.units) {
                    if (existing.id == id) {
                        return set_invalid("duplicate @@UNIT id");
                    }
                }
                std::uint32_t size = 0;
                if (!parse_positive_u32(spec.substr(bar1 + 1, bar2 - bar1 - 1), size)) {
                    return set_invalid("invalid @@UNIT: size must be a positive integer");
                }
                const std::string_view duty = trim_hws(spec.substr(bar2 + 1));
                if (duty.empty()) {
                    return set_invalid("invalid @@UNIT: empty duty");
                }
                const std::size_t indent_len = raw_line.find_first_not_of(" \t");
                std::string unit_indent = (indent_len == std::string_view::npos)
                    ? std::string{}
                    : std::string(raw_line.substr(0, indent_len));
                flush_shell_text(plan_, current_file, pending_shell);
                const std::size_t unit_index = plan_.units.size();
                PlanUnit unit;
                unit.id.assign(id.data(), id.size());
                unit.duty.assign(duty.data(), duty.size());
                unit.size = size;
                plan_.units.push_back(std::move(unit));
                plan_.shell.push_back(ShellPiece{current_file, std::move(unit_indent), unit_index});
                continue;
            }

            pending_shell.append(raw_line.data(), raw_line.size());
            pending_shell.push_back('\n');
        }
        return Status::more;
    }

    return set_invalid("expected SEQ, LIST, or CODE as first word");
}

std::string build_v2_planner_prompt(std::size_t max_units, bool allow_seq, PlanClassHint hint) {
    const std::size_t k = std::max<std::size_t>(2, max_units);
    std::string out;
    out.append("---\n");
    if (hint == PlanClassHint::code) {
        out.append("Do not answer yet. Plan how to split the answer. First line: CODE\n");
        out.append("Then write @@FILE path, followed by the real file text with each large piece replaced by\n");
        out.append("@@UNIT id|size|exact signatures and what it does. Keep the frame minimal.\n");
        out.append("The frame must be the complete valid file once units are filled in: units sit inside\n");
        out.append("their wrappers (e.g. script tags), closers come after the last unit, never abbreviate with \"...\".\n");
        out.append("Never write function bodies or implementation code in the frame — only wrapper tags and @@UNIT lines.\n");
        out.append("size = expected length in hundreds of tokens. Finish with END.");
        return out;
    }
    if (hint == PlanClassHint::list) {
        out.append("Do not answer yet. Plan how to split the answer. First line: LIST\n");
        out.append("LIST: optional \"=decision\" lines all parts must respect, then 2 to ");
        out.append(std::to_string(k));
        out.append(" lines\n");
        out.append("\"size|first line of the part exactly as it should appear\", in the user's language.\n");
        out.append("size = expected length in hundreds of tokens. Finish with END.");
        return out;
    }
    out.append("Do not answer yet. Plan how to split the answer. First line, one word:\n");
    if (allow_seq) {
        out.append("SEQ  if parts depend on each other's content, or the answer is short. Then stop.\n");
    }
    out.append("CODE if the deliverable is one or more files or a program, even if its parts look independent.\n");
    out.append("LIST only if the deliverable is prose whose parts can be written separately.\n");
    out.append("CODE: \"@@FILE path\", then the real file text, with each large piece replaced by\n");
    out.append("\"@@UNIT id|size|exact signatures and what it does\". Keep the frame minimal.\n");
    out.append("The frame must be the complete valid file once units are filled in: units sit inside\n");
    out.append("their wrappers (e.g. script tags), closers come after the last unit, never abbreviate with \"...\".\n");
    out.append("Never write function bodies or implementation code in the frame — only wrapper tags and @@UNIT lines.\n");
    out.append("LIST: optional \"=decision\" lines all parts must respect, then 2 to ");
    out.append(std::to_string(k));
    out.append(" lines\n");
    out.append("\"size|first line of the part exactly as it should appear\", in the user's language.\n");
    out.append("size = expected length in hundreds of tokens. Finish with END.");
    return out;
}

std::string build_compact_code_contract(
    const SkeletonPlan& plan,
    std::size_t max_shell_bytes) {
    std::string out;
    out.append("Shared contract:\n");
    if (!plan.decisions.empty()) {
        out.append("Decisions:\n");
        for (const auto& dec : plan.decisions) {
            out.append("- ");
            out.append(dec);
            out.push_back('\n');
        }
    }

    std::vector<std::string> unit_file(plan.units.size());
    std::vector<std::string> files;
    for (const auto& piece : plan.shell) {
        if (piece.unit.has_value() && *piece.unit < unit_file.size() && unit_file[*piece.unit].empty()) {
            unit_file[*piece.unit] = piece.file;
        }
        if (!piece.file.empty() &&
            std::find(files.begin(), files.end(), piece.file) == files.end()) {
            files.push_back(piece.file);
        }
    }
    const bool multi_file = files.size() > 1;

    std::string shell_summary;
    std::size_t shell_bytes = 0;
    bool shell_truncated = false;
    std::string last_file;
    const auto ensure_file_header = [&](const std::string& file) -> bool {
        if (file.empty() || file == last_file) {
            return true;
        }
        const std::string hdr = "File: " + file + "\n";
        if (shell_bytes + hdr.size() > max_shell_bytes) {
            shell_truncated = true;
            return false;
        }
        shell_summary.append(hdr);
        shell_bytes += hdr.size();
        last_file = file;
        return true;
    };
    for (const auto& piece : plan.shell) {
        if (piece.unit.has_value()) {
            if (!ensure_file_header(piece.file)) {
                break;
            }
            const std::size_t idx = *piece.unit;
            const std::string unit_id = (idx < plan.units.size())
                ? plan.units[idx].id
                : std::to_string(idx);
            const std::string placeholder = piece.text + "[unit " + unit_id + " here]\n";
            if (shell_bytes + placeholder.size() > max_shell_bytes) {
                shell_truncated = true;
                break;
            }
            shell_summary.append(placeholder);
            shell_bytes += placeholder.size();
            continue;
        }
        const auto lines = split_lines_with_eol(piece.text);
        for (const auto& [raw_line, _] : lines) {
            const std::string_view line = trim_trailing_hws(raw_line);
            if (trim_hws(line).empty()) {
                continue;
            }
            if (!ensure_file_header(piece.file)) {
                break;
            }
            const std::size_t need = line.size() + 1;
            if (shell_bytes + need > max_shell_bytes) {
                shell_truncated = true;
                break;
            }
            shell_summary.append(line.data(), line.size());
            shell_summary.push_back('\n');
            shell_bytes += need;
        }
        if (shell_truncated) {
            break;
        }
    }
    if (!shell_summary.empty()) {
        out.append("Shell:\n");
        out.append(shell_summary);
        if (shell_truncated) {
            out.append("...\n");
        }
    } else if (!files.empty()) {
        out.append("Files:");
        for (const auto& f : files) {
            out.push_back(' ');
            out.append(f);
        }
        out.push_back('\n');
    }

    if (!plan.units.empty()) {
        out.append("Units:\n");
        for (std::size_t i = 0; i < plan.units.size(); ++i) {
            const auto& u = plan.units[i];
            out.append("- ");
            out.append(u.id);
            if (multi_file && !unit_file[i].empty()) {
                out.append(" (");
                out.append(unit_file[i]);
                out.push_back(')');
            }
            out.append(": ");
            out.append(u.duty);
            out.push_back('\n');
        }
    }
    return out;
}

std::vector<std::uint32_t> split_weighted_budgets(
    const SkeletonPlan& plan,
    std::uint32_t total_budget,
    std::uint32_t min_unit_tokens) {
    const std::size_t n = plan.units.size();
    if (n == 0) {
        return {};
    }
    if (total_budget == 0) {
        return std::vector<std::uint32_t>(n, 0);
    }

    const std::uint64_t min_total = static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(min_unit_tokens);
    const std::uint32_t reserve = total_budget / 8U;
    std::uint32_t pool = total_budget - reserve;
    std::uint32_t floor_tokens = min_unit_tokens;

    if (min_total <= pool) {
        // Reserve 1/8 and satisfy floor inside pool.
    } else if (min_total <= total_budget) {
        // Drop reserve so every unit can satisfy the floor.
        pool = total_budget;
    } else {
        // Even total_budget cannot give every unit min_unit_tokens.
        pool = total_budget;
        floor_tokens = 0;
    }

    std::uint64_t weight_sum = 0;
    for (const auto& u : plan.units) {
        weight_sum += std::max<std::uint32_t>(1U, u.size);
    }

    std::vector<std::uint32_t> budgets(n, floor_tokens);
    const std::uint32_t extra = pool - static_cast<std::uint32_t>(static_cast<std::uint64_t>(n) * floor_tokens);
    if (extra == 0 || weight_sum == 0) {
        return budgets;
    }

    std::vector<std::pair<std::uint64_t, std::size_t>> remainders;
    remainders.reserve(n);
    std::uint64_t distributed = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t w = std::max<std::uint32_t>(1U, plan.units[i].size);
        const std::uint64_t num = static_cast<std::uint64_t>(extra) * w;
        const std::uint64_t add = num / weight_sum;
        const std::uint64_t rem = num % weight_sum;
        budgets[i] += static_cast<std::uint32_t>(add);
        distributed += add;
        remainders.emplace_back(rem, i);
    }

    std::uint64_t leftover = static_cast<std::uint64_t>(extra) - distributed;
    std::stable_sort(remainders.begin(), remainders.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });
    for (std::size_t i = 0; i < remainders.size() && leftover > 0; ++i, --leftover) {
        budgets[remainders[i].second] += 1U;
    }

    return budgets;
}

std::size_t merge_excess_units(
    SkeletonPlan& plan,
    std::uint32_t total_budget,
    std::uint32_t min_unit_tokens) {
    if (min_unit_tokens == 0) {
        return 0;
    }

    auto find_unit_shell = [&plan](std::size_t unit_idx) -> std::optional<std::size_t> {
        for (std::size_t s = 0; s < plan.shell.size(); ++s) {
            if (plan.shell[s].unit.has_value() && *plan.shell[s].unit == unit_idx) {
                return s;
            }
        }
        return std::nullopt;
    };

    std::size_t merged = 0;
    while (plan.units.size() > 1 &&
           static_cast<std::uint64_t>(plan.units.size()) * min_unit_tokens > total_budget) {
        bool found = false;
        std::size_t best_i = 0;
        std::uint64_t best_sum = 0;
        for (std::size_t i = 0; i + 1 < plan.units.size(); ++i) {
            if (plan.kind == PlanClass::contract) {
                const auto pos0 = find_unit_shell(i);
                const auto pos1 = find_unit_shell(i + 1);
                if (!pos0.has_value() || !pos1.has_value() || *pos0 >= *pos1) {
                    continue;
                }
                if (plan.shell[*pos0].file != plan.shell[*pos1].file) {
                    continue;
                }
                bool gap_only_ws = true;
                for (std::size_t s = *pos0 + 1; s < *pos1; ++s) {
                    if (plan.shell[s].unit.has_value() || !trim_ws(plan.shell[s].text).empty()) {
                        gap_only_ws = false;
                        break;
                    }
                }
                if (!gap_only_ws) {
                    continue;
                }
            }
            const std::uint64_t sum = static_cast<std::uint64_t>(plan.units[i].size) + plan.units[i + 1].size;
            if (!found || sum < best_sum) {
                found = true;
                best_sum = sum;
                best_i = i;
            }
        }
        if (!found) {
            break;
        }

        PlanUnit& dst = plan.units[best_i];
        const PlanUnit& src = plan.units[best_i + 1];
        const std::uint64_t new_size = static_cast<std::uint64_t>(dst.size) + src.size;
        dst.size = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(new_size, std::numeric_limits<std::uint32_t>::max()));
        if (plan.kind == PlanClass::sections && !src.opening.empty()) {
            if (!dst.opening.empty()) {
                dst.opening.push_back('\n');
            }
            dst.opening.append(src.opening);
        }
        if (!src.duty.empty()) {
            if (!dst.duty.empty()) {
                dst.duty.append("; ");
            }
            dst.duty.append(src.duty);
        }

        if (plan.kind == PlanClass::contract) {
            for (std::size_t s = 0; s < plan.shell.size();) {
                auto& piece = plan.shell[s];
                if (piece.unit.has_value() && *piece.unit == best_i + 1) {
                    plan.shell.erase(plan.shell.begin() + static_cast<std::ptrdiff_t>(s));
                    continue;
                }
                if (piece.unit.has_value() && *piece.unit > best_i + 1) {
                    *piece.unit -= 1;
                }
                ++s;
            }
        }

        plan.units.erase(plan.units.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
        ++merged;
    }
    return merged;
}

std::string_view strip_code_reasoning_prefix(std::string_view sv) {
    // Strip any reasoning prefix ending in </think> or </thinking> (explicit or implicit-open).
    std::size_t best_end = std::string_view::npos;
    for (const std::string_view close_tag : {"</think>", "</thinking>"}) {
        if (const auto pos = sv.rfind(close_tag); pos != std::string_view::npos) {
            const std::size_t end = pos + close_tag.size();
            if (best_end == std::string_view::npos || end > best_end) {
                best_end = end;
            }
        }
    }
    if (best_end != std::string_view::npos) {
        sv.remove_prefix(best_end);
    }
    return sv;
}

bool has_unclosed_think_tag(std::string_view sv) {
    return sv.find("<think>") != std::string_view::npos ||
           sv.find("<thinking>") != std::string_view::npos;
}

std::string strip_code_fence(std::string_view text) {
    const std::string normalized = normalize_newlines(text);
    std::string_view sv = strip_leading_blank_lines(strip_code_reasoning_prefix(normalized));
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    if (!trim_hws(sv).starts_with("```")) {
        return std::string(sv);
    }

    const std::size_t first_nl = sv.find('\n');
    if (first_nl == std::string_view::npos) {
        return {};
    }
    sv.remove_prefix(first_nl + 1);

    // Strip trailing closing fence line if present.
    std::string_view tail = sv;
    while (!tail.empty() && std::isspace(static_cast<unsigned char>(tail.back()))) {
        tail.remove_suffix(1);
    }
    if (tail.ends_with("```")) {
        const std::size_t fence_pos = tail.size() - 3;
        if (fence_pos == 0) {
            return {};
        }
        if (tail[fence_pos - 1] == '\n') {
            sv = tail.substr(0, fence_pos - 1);
        } else {
            const std::size_t line_start = tail.rfind('\n', fence_pos - 1);
            const std::string_view before = (line_start == std::string_view::npos)
                ? tail.substr(0, fence_pos)
                : tail.substr(line_start + 1, fence_pos - (line_start + 1));
            if (trim_hws(before).empty()) {
                sv = (line_start == std::string_view::npos) ? std::string_view{} : tail.substr(0, line_start);
            }
        }
    }
    return std::string(sv);
}

bool validate_code_unit(std::string_view text, std::string& reason) {
    const std::string normalized = normalize_newlines(text);
    const std::string_view after_think = strip_code_reasoning_prefix(normalized);
    if (has_unclosed_think_tag(after_think)) {
        reason = "code unit contains unclosed thinking block";
        return false;
    }
    if (has_unclosed_opening_fence(after_think)) {
        reason = "code unit has unclosed code fence";
        return false;
    }
    const std::string stripped = strip_code_fence(after_think);
    if (trim_ws(stripped).empty()) {
        reason = "code unit is empty after stripping fences";
        return false;
    }
    if (contains_fence_line(stripped)) {
        reason = "code unit contains stray code fence marker";
        return false;
    }
    if (stripped.find("@@FILE") != std::string::npos || stripped.find("@@UNIT") != std::string::npos) {
        reason = "code unit contains leftover @@FILE or @@UNIT marker";
        return false;
    }
    reason.clear();
    return true;
}

std::string stitch_contract_plan(
    const SkeletonPlan& plan,
    std::span<const std::string> unit_bodies) {
    std::size_t distinct_files = 0;
    std::string last_counted_file;
    for (const auto& piece : plan.shell) {
        if (distinct_files == 0 || piece.file != last_counted_file) {
            ++distinct_files;
            last_counted_file = piece.file;
        }
    }
    const bool multi_file = distinct_files > 1;

    std::string out;
    std::string current_file;
    bool started = false;
    bool deferred_body = false;
    bool deferred_html = false;
    const auto flush_deferred_html = [&]() {
        if (!deferred_body && !deferred_html) {
            return;
        }
        if (!out.empty() && out.back() != '\n') {
            out.push_back('\n');
        }
        if (deferred_body) {
            out.append("</body>\n");
        }
        if (deferred_html) {
            out.append("</html>\n");
        }
        deferred_body = false;
        deferred_html = false;
    };
    for (std::size_t s = 0; s < plan.shell.size(); ++s) {
        const auto& piece = plan.shell[s];
        if (started && piece.file != current_file) {
            flush_deferred_html();
        }
        if (multi_file && (!started || piece.file != current_file)) {
            if (!out.empty()) {
                if (out.back() != '\n') {
                    out.push_back('\n');
                }
                out.push_back('\n');
            }
            out.append(make_comment(piece.file, std::string("FILE: ") + piece.file));
            out.push_back('\n');
            current_file = piece.file;
        } else if (!started) {
            current_file = piece.file;
        }
        started = true;

        if (!piece.unit.has_value()) {
            if (is_html_file(piece.file)) {
                const bool text_has_body = contains_ascii_ci(piece.text, "</body>");
                const std::size_t html_pos = find_ascii_ci(piece.text, "</html>");
                if (text_has_body) {
                    deferred_body = false;
                }
                if (html_pos != std::string_view::npos) {
                    if (deferred_body) {
                        out.append(piece.text, 0, html_pos);
                        if (!out.empty() && out.back() != '\n') {
                            out.push_back('\n');
                        }
                        out.append("</body>\n");
                        out.append(piece.text, html_pos);
                        deferred_body = false;
                    } else {
                        out.append(piece.text);
                    }
                    deferred_html = false;
                    continue;
                }
            }
            out.append(piece.text);
            continue;
        }

        const std::size_t idx = *piece.unit;
        const std::string unit_id = (idx < plan.units.size())
            ? plan.units[idx].id
            : std::to_string(idx);
        std::string body;
        if (idx < unit_bodies.size()) {
            body = strip_code_fence(unit_bodies[idx]);
        }
        if (is_html_file(piece.file) && !trim_ws(body).empty()) {
            bool has_later_in_file = false;
            bool later_shell_has_script = false;
            bool later_shell_has_html = false;
            bool later_shell_has_body = false;
            for (std::size_t t = s + 1; t < plan.shell.size() && plan.shell[t].file == piece.file; ++t) {
                if (plan.shell[t].unit.has_value()) {
                    has_later_in_file = true;
                } else if (!trim_ws(plan.shell[t].text).empty()) {
                    has_later_in_file = true;
                    if (contains_ascii_ci(plan.shell[t].text, "</script>")) {
                        later_shell_has_script = true;
                    }
                    if (contains_ascii_ci(plan.shell[t].text, "</html>")) {
                        later_shell_has_html = true;
                    }
                    if (contains_ascii_ci(plan.shell[t].text, "</body>")) {
                        later_shell_has_body = true;
                    }
                }
            }
            if (has_later_in_file) {
                bool sb = false;
                bool sh = false;
                body = strip_premature_html_close(
                    body, later_shell_has_script, later_shell_has_body, later_shell_has_html, sb, sh);
                if (sh && !later_shell_has_html) {
                    deferred_html = true;
                }
                if (sb && !later_shell_has_body) {
                    deferred_body = true;
                }
            } else {
                if (contains_ascii_ci(body, "</body>")) {
                    deferred_body = false;
                }
                const std::size_t html_pos = find_ascii_ci(body, "</html>");
                if (html_pos != std::string_view::npos) {
                    if (deferred_body) {
                        std::string fixed;
                        fixed.reserve(body.size() + 9);
                        fixed.append(body, 0, html_pos);
                        if (!fixed.empty() && fixed.back() != '\n') {
                            fixed.push_back('\n');
                        }
                        fixed.append("</body>\n");
                        fixed.append(body, html_pos);
                        body = std::move(fixed);
                        deferred_body = false;
                    }
                    deferred_html = false;
                }
            }
        }
        if (trim_ws(body).empty()) {
            out.append(make_comment(piece.file, "STRIX_MISSING_UNIT: " + unit_id));
            out.push_back('\n');
        } else {
            out.append(body);
            if (body.back() != '\n') {
                out.push_back('\n');
            }
        }
    }
    flush_deferred_html();
    return out;
}

bool is_safe_relative_path(std::string_view path) {
    if (path.empty()) {
        return false;
    }
    if (has_control_chars(path)) {
        return false;
    }
    if (path.front() == '/' || path.front() == '\\') {
        return false;
    }
    if (path.size() >= 2 && std::isalpha(static_cast<unsigned char>(path[0])) && path[1] == ':') {
        return false;
    }
    if (path.find(':') != std::string_view::npos) {
        return false;
    }

    std::size_t start = 0;
    while (start <= path.size()) {
        std::size_t sep = path.find_first_of("/\\", start);
        const std::string_view seg = (sep == std::string_view::npos)
            ? path.substr(start)
            : path.substr(start, sep - start);
        if (seg.empty() || seg == "." || seg == "..") {
            return false;
        }
        if (seg.back() == '.' || seg.back() == ' ') {
            return false;
        }
        if (is_windows_reserved_name(seg)) {
            return false;
        }
        if (sep == std::string_view::npos) {
            break;
        }
        start = sep + 1;
    }
    return true;
}

} // namespace strix::serve
