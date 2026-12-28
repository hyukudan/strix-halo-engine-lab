#include "strix/env_flags.hpp"
#include "strix/serve/skeleton_orchestrator.hpp"
#include "strix/serve/skeleton_plan.hpp"
#include "strix/session/parallel_job.hpp"
#include "strix/token_sampling.hpp"
#include "thinking_loop_guard.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdio>
#include <limits>
#include <thread>

namespace strix::serve {

OrderedBranchStreamer::OrderedBranchStreamer(std::size_t branches, Sink sink)
    : branches_(branches), sink_(std::move(sink)) {}

bool OrderedBranchStreamer::push(std::size_t i, std::span<const std::uint32_t> ids, bool finished) {
    if (cancelled_) return false;
    auto& branch = branches_.at(i);
    if (branch.done) throw std::logic_error("branch already closed");
    branch.done = finished;
    if (i != current_) {
        branch.pending.insert(branch.pending.end(), ids.begin(), ids.end());
        return true;
    }
    while (true) {
        if (!ids.empty() && !sink_(ids)) {
            cancelled_ = true;
            return false;
        }
        auto& head = branches_[current_];
        head.pending.clear();
        if (!head.done || ++current_ == branches_.size()) return true;
        ids = branches_[current_].pending;
    }
}

std::uint32_t SkeletonOrchestrator::configured_default_max_sections() {
    const auto configured = envcfg::number<std::uint32_t>(
        "STRIX_SOT_MAX_SECTIONS", 0U, 0U, kMaxAutoSections);
    if (configured == 0U) return kDefaultMaxSections;
    if (configured < 2U) {
        throw std::invalid_argument("STRIX_SOT_MAX_SECTIONS must be 0 (auto) or in [2, " +
                                    std::to_string(kMaxAutoSections) + "]");
    }
    return configured;
}

std::uint32_t SkeletonOrchestrator::configured_contract_headroom_pct() {
    return envcfg::number<std::uint32_t>(
        "STRIX_SOT_CONTRACT_HEADROOM_PCT",
        kDefaultContractHeadroomPct,
        kMinContractHeadroomPct,
        kMaxContractHeadroomPct);
}

std::size_t SkeletonOrchestrator::resolve_max_shell_bytes(std::size_t configured, std::size_t unit_count) {
    if (configured > 0U) {
        return std::clamp<std::size_t>(configured, kMinMaxShellBytes, kMaxShellBytesCap);
    }
    const auto env_bytes = envcfg::number<std::size_t>(
        "STRIX_SOT_MAX_SHELL_BYTES", 0U, 0U, kMaxShellBytesCap);
    if (env_bytes > 0U) {
        if (env_bytes < kMinMaxShellBytes) {
            throw std::invalid_argument("STRIX_SOT_MAX_SHELL_BYTES must be 0 (auto) or in [" +
                                        std::to_string(kMinMaxShellBytes) + ", " +
                                        std::to_string(kMaxShellBytesCap) + "]");
        }
        return env_bytes;
    }
    if (unit_count > kDefaultMaxSections) {
        return std::min<std::size_t>(kMaxShellBytesCap, unit_count * 256U);
    }
    return kDefaultMaxShellBytes;
}

bool SkeletonOrchestrator::should_parallelize(SkeletonMode mode, std::string_view prompt, std::uint32_t budget) {
    if (mode == SkeletonMode::off || budget < 4) return false;
    if (mode == SkeletonMode::on) return true;
    if (budget < 128) return false;
    std::string text(prompt);
    for (auto& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (auto word : {"step by step", "paso a paso", "one sentence", "una frase", "translate", "traduce"})
        if (text.find(word) != text.npos) return false;
    for (auto word : {"compare", "compara", "sections", "secciones", "pros and cons", "ventajas", "enumer",
                      "list ", "lista ", "overview", "code review", "\n2."})
        if (text.find(word) != text.npos) return true;
    return false;
}

namespace {

struct OutlineParseResult {
    std::vector<std::string> titles;
    bool declined = false;
};

OutlineParseResult parse_outline_detail(std::string_view text, std::size_t max_sections) {
    if (max_sections < 2) return {};
    OutlineParseResult result;
    auto& titles = result.titles;
    const auto trim = [](std::string_view s) {
        const auto start = s.find_first_not_of(" \t\r\n");
        if (start == s.npos) return std::string_view{};
        return s.substr(start, s.find_last_not_of(" \t\r\n") - start + 1);
    };
    const auto add = [&](std::string_view title) {
        title = trim(title);
        if (title.empty()) return;
        if (title.size() <= 512 && std::find(titles.begin(), titles.end(), title) == titles.end())
            titles.emplace_back(title);
    };
    const auto try_json = [&](std::string_view candidate, bool allow_empty) {
        try {
            const auto root = parse_json_unique(candidate);
            if (const auto* mode = root.find("mode"); mode && (!mode->is_string() || mode->as_string() != "parallel")) {
                result.declined = true;
                return true; // explicit non-parallel mode: stop parsing
            }
            const auto* points = root.is_array() ? &root : root.find("points");
            if (!points || !points->is_array()) return false;
            const auto before = titles.size();
            for (const auto& point : points->as_array()) {
                const auto* title = point.is_string() ? &point : point.find("title");
                if (title && title->is_string()) add(title->as_string());
            }
            if (points->as_array().empty()) {
                if (!allow_empty) return false;
                result.declined = true;
                return true;
            }
            if (!allow_empty && titles.size() == before) return false;
            return true;
        } catch (const JsonError&) { return false; }
    };
    text = trim(text);
    // Strip thinking blocks (</think> or </thinking> closes an implicit or explicit opening tag).
    for (const std::string_view close_tag : {"</think>", "</thinking>"}) {
        if (const auto close = text.rfind(close_tag); close != text.npos) {
            text.remove_prefix(close + close_tag.size());
            text = trim(text);
        }
    }
    if (text.find("<think>") != text.npos || text.find("<thinking>") != text.npos)
        return {}; // truncated/unclosed thinking block
    // Strip optional outer markdown code fence (```json ... ``` or ``` ... ```).
    if (text.starts_with("```")) {
        const auto nl = text.find('\n');
        if (nl != text.npos) {
            text.remove_prefix(nl + 1);
            if (const auto close = text.rfind("```"); close != text.npos) text = text.substr(0, close);
            text = trim(text);
        }
    }
    bool parsed_json = false;
    if (text.starts_with('{') || text.starts_with('[')) {
        parsed_json = try_json(text, true);
    }
    if (!parsed_json) {
        // Tolerate leading/trailing prose around a JSON array or object (ignore inline citations like [1]).
        const auto arr_start = text.find('[');
        const auto arr_end = text.rfind(']');
        if (arr_start != text.npos && arr_end != text.npos && arr_end > arr_start)
            parsed_json = try_json(text.substr(arr_start, arr_end - arr_start + 1), false);
        if (!parsed_json) {
            const auto obj_start = text.find('{');
            const auto obj_end = text.rfind('}');
            if (obj_start != text.npos && obj_end != text.npos && obj_end > obj_start)
                parsed_json = try_json(text.substr(obj_start, obj_end - obj_start + 1), false);
        }
    }
    if (!parsed_json) {
        while (!text.empty()) {
            auto line = text.substr(0, text.find('\n'));
            text.remove_prefix(std::min(text.size(), line.size() + 1));
            line = trim(line);
            if (line.empty()) continue;
            // Bullet list items: "- ", "* ", "• "
            if (line.starts_with("- ") || line.starts_with("* ")) {
                add(line.substr(2));
                continue;
            }
            if (line.starts_with("\xE2\x80\xA2 ")) {
                add(line.substr(4));
                continue;
            }
            // Bold numbered lines: "**1.** title", "**1)** title", "**1**. title", "**1. Title**"
            bool bold = false;
            if (line.starts_with("**")) {
                bold = true;
                line.remove_prefix(2);
            }
            unsigned number = 0;
            const auto end = line.data() + line.size();
            const auto [ptr, error] = std::from_chars(line.data(), end, number);
            if (error == std::errc{} && number && ptr != end && (*ptr == '.' || *ptr == ')')) {
                auto rest = std::string_view(ptr + 1, end);
                if (bold) {
                    if (rest.starts_with("**")) rest.remove_prefix(2);
                    rest = trim(rest);
                    if (rest.ends_with("**")) rest.remove_suffix(2);
                }
                add(rest);
            } else if (bold && error == std::errc{} && number) {
                auto rest = std::string_view(ptr, end);
                if (rest.starts_with("**")) {
                    rest.remove_prefix(2);
                    if (!rest.empty() && (rest.front() == '.' || rest.front() == ')'))
                        add(rest.substr(1));
                }
            }
        }
    }
    if (titles.size() < 2) {
        titles.clear();
        return result;
    }
    if (titles.size() > max_sections) titles.resize(max_sections);
    return result;
}

} // namespace

std::vector<std::string> SkeletonOrchestrator::parse_outline(std::string_view text, std::size_t max_sections) {
    return parse_outline_detail(text, max_sections).titles;
}

namespace {
using Ids = std::vector<std::uint32_t>;
using Ticket = std::shared_ptr<GenerationTicket>;
using namespace std::chrono_literals;

struct QueueUnavailableError : std::runtime_error {
    int status;
    std::string code;
    explicit QueueUnavailableError(bool draining)
        : std::runtime_error(draining ? "the server is draining" : "the request queue is full"),
          status(draining ? 503 : 429),
          code(draining ? "draining" : "queue_full") {}
};

struct Children {
    std::vector<Ticket> tickets;
    void cancel_all() noexcept {
        for (auto& ticket : tickets) if (ticket) ticket->cancel();
    }
    ~Children() { cancel_all(); }
    void submit(GenerationQueue& queue, GenerationJob job) {
        auto ticket = queue.submit(std::move(job));
        if (!ticket) throw QueueUnavailableError(queue.draining());
        tickets.push_back(std::move(ticket));
    }
};

session::TokenReference reference(const Ids& ids) {
    return {session::TokenBuffer(ids), 0, ids.size()};
}

std::string sanitize_preview(std::string_view text, std::size_t edge = 120) {
    auto escape = [](std::string_view s) {
        std::string out;
        out.reserve(s.size());
        for (char ch : s) {
            const auto c = static_cast<unsigned char>(ch);
            if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c < 0x20U || c == 0x7fU) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\x%02x", c);
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return out;
    };
    if (text.size() <= 2 * edge) return escape(text);
    return escape(text.substr(0, edge)) + " ... " + escape(text.substr(text.size() - edge));
}

bool is_markdown_file(std::string_view path) {
    const auto slash = path.find_last_of("/\\");
    const auto base = (slash == std::string_view::npos) ? path : path.substr(slash + 1);
    const auto dot = base.find_last_of('.');
    if (dot == std::string_view::npos || dot + 1 >= base.size()) return false;
    const auto ext = base.substr(dot + 1);
    return ext.size() == 2 &&
           std::tolower(static_cast<unsigned char>(ext[0])) == 'm' &&
           std::tolower(static_cast<unsigned char>(ext[1])) == 'd';
}

bool is_html_file(std::string_view path) {
    const auto slash = path.find_last_of("/\\");
    const auto base = (slash == std::string_view::npos) ? path : path.substr(slash + 1);
    const auto dot = base.find_last_of('.');
    if (dot == std::string_view::npos || dot + 1 >= base.size()) return false;
    const auto ext = base.substr(dot + 1);
    if (ext.size() != 3 && ext.size() != 4) return false;
    auto lc = [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); };
    return lc(ext[0]) == 'h' && lc(ext[1]) == 't' && lc(ext[2]) == 'm' &&
           (ext.size() == 3 || lc(ext[3]) == 'l');
}

bool contains_ascii_ci(std::string_view haystack, std::string_view lower_needle) {
    if (lower_needle.empty() || lower_needle.size() > haystack.size()) return false;
    for (std::size_t i = 0; i + lower_needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (std::size_t j = 0; j < lower_needle.size(); ++j) {
            if (static_cast<char>(std::tolower(static_cast<unsigned char>(haystack[i + j]))) != lower_needle[j]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

bool is_plan_marker_line(std::string_view trimmed_line, bool is_last_line, bool allow_partial_prefix) {
    if (trimmed_line.starts_with("@@UNIT ") || trimmed_line.starts_with("@@FILE ") ||
        trimmed_line == "@@UNIT" || trimmed_line == "@@FILE") {
        return true;
    }
    if (allow_partial_prefix && is_last_line && trimmed_line.starts_with("@@")) {
        constexpr std::string_view kUnit = "@@UNIT";
        constexpr std::string_view kFile = "@@FILE";
        const bool p_unit = trimmed_line.size() <= kUnit.size() &&
                            kUnit.substr(0, trimmed_line.size()) == trimmed_line;
        const bool p_file = trimmed_line.size() <= kFile.size() &&
                            kFile.substr(0, trimmed_line.size()) == trimmed_line;
        return p_unit || p_file;
    }
    return false;
}

std::string_view trim_hws_local(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r')) sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r')) sv.remove_suffix(1);
    return sv;
}

bool is_same_unit_or_file_marker(std::string_view trimmed_line,
                                 std::string_view unit_id,
                                 std::string_view unit_file) {
    if (trimmed_line == "@@UNIT" || trimmed_line == "@@FILE") return true;
    if (trimmed_line.starts_with("@@UNIT ")) {
        const auto spec = trim_hws_local(trimmed_line.substr(7));
        if (spec.empty()) return true;
        const auto delim = spec.find_first_of("| \t:");
        const auto marker_id = trim_hws_local(delim == std::string_view::npos ? spec : spec.substr(0, delim));
        return marker_id.empty() || (!unit_id.empty() && marker_id == unit_id);
    }
    if (trimmed_line.starts_with("@@FILE ")) {
        const auto marker_file = trim_hws_local(trimmed_line.substr(7));
        return marker_file.empty() || (!unit_file.empty() && marker_file == unit_file);
    }
    return false;
}

bool looks_like_code_prefix(std::string_view sv) {
    std::size_t non_empty_lines = 0;
    std::string_view first_line;
    std::string_view last_line;
    std::size_t pos = 0;
    while (pos < sv.size()) {
        const auto nl = sv.find('\n', pos);
        const auto raw = (nl == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, nl - pos);
        const auto line = trim_hws_local(raw);
        if (!line.empty()) {
            if (!non_empty_lines) first_line = line;
            last_line = line;
            ++non_empty_lines;
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
    if (non_empty_lines == 0) return false;
    if (sv.find_first_of("{};=") != std::string_view::npos) return true;
    if (non_empty_lines == 1 && last_line.ends_with(':')) return false;
    for (std::size_t i = 0; i + 1 < sv.size(); ++i) {
        if (sv[i] == '<' && (std::isalpha(static_cast<unsigned char>(sv[i + 1])) ||
                             sv[i + 1] == '/' || sv[i + 1] == '!')) {
            if (sv.find('>', i + 1) != std::string_view::npos) return true;
        }
    }
    if (non_empty_lines >= 2) {
        for (const std::string_view kw : {"def ", "async def ", "class ", "import ", "from ",
                                          "return ", "if ", "for ", "while ", "@"}) {
            if (first_line.starts_with(kw)) return true;
        }
    }
    return false;
}

struct SpilloverTrim {
    std::string text;
    bool trimmed = false;
    bool same_target_marker = false;
};

// If a CODE unit produced real code and then spilled into a trailing @@UNIT / @@FILE directive
// (or a truncated final-line @@ prefix when allow_partial_prefix is true), cut before that line.
SpilloverTrim trim_length_plan_spillover(std::string_view sv,
                                         bool allow_partial_prefix,
                                         std::string_view unit_id,
                                         std::string_view unit_file) {
    std::size_t pos = 0;
    while (pos < sv.size()) {
        const auto nl = sv.find('\n', pos);
        const bool is_last_line = (nl == std::string_view::npos);
        const auto line = is_last_line ? sv.substr(pos) : sv.substr(pos, nl - pos);
        const auto nh = line.find_first_not_of(" \t");
        if (nh != std::string_view::npos) {
            auto t = line.substr(nh);
            while (!t.empty() && (t.back() == ' ' || t.back() == '\t')) t.remove_suffix(1);
            if (is_plan_marker_line(t, is_last_line, allow_partial_prefix)) {
                const auto before = sv.substr(0, pos);
                if (before.find_first_not_of(" \t\r\n") != std::string_view::npos) {
                    return {std::string(before), true, is_same_unit_or_file_marker(t, unit_id, unit_file)};
                }
                break;
            }
        }
        if (is_last_line) break;
        pos = nl + 1;
    }
    return {std::string(sv), false, false};
}

// Prepares a CODE branch body emitted after a seeded opening fence ("```\n"):
// - strips any reasoning prefix ending in reasoning_end, </think>, or </thinking>
// - drops any redundant opening fence (```lang, leading ``` with a matching close, or leading ```
//   on length truncation) and any prose preamble that precedes an opening ```lang fence
// - for non-markdown files, cuts at the closing ``` fence line (dropping closing fence + trailing prose)
// Never prepends "```\n" so valid bodies without a closing fence or truncated partial code are preserved.
std::string prepare_seeded_code_body(std::string_view raw,
                                     bool is_markdown,
                                     std::string_view reasoning_end = {},
                                     bool allow_unclosed_leading_fence = false) {
    std::string norm;
    norm.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\r') {
            if (i + 1 < raw.size() && raw[i + 1] == '\n') continue;
            norm.push_back('\n');
        } else {
            norm.push_back(raw[i]);
        }
    }
    std::string_view sv = norm;
    std::size_t best_end = std::string_view::npos;
    const auto check_close = [&](std::string_view close_tag) {
        if (close_tag.empty()) return;
        if (const auto pos = sv.rfind(close_tag); pos != std::string_view::npos) {
            const std::size_t end = pos + close_tag.size();
            if (best_end == std::string_view::npos || end > best_end) best_end = end;
        }
    };
    check_close("</think>");
    check_close("</thinking>");
    check_close(reasoning_end);
    if (best_end != std::string_view::npos) {
        sv.remove_prefix(best_end);
        while (!sv.empty()) {
            const auto nl = sv.find('\n');
            const auto line = (nl == std::string_view::npos) ? sv : sv.substr(0, nl);
            if (line.find_first_not_of(" \t") != std::string_view::npos) break;
            if (nl == std::string_view::npos) { sv = {}; break; }
            sv.remove_prefix(nl + 1);
        }
        if (sv.starts_with("```")) {
            const auto nl = sv.find('\n');
            sv = (nl == std::string_view::npos) ? std::string_view{} : sv.substr(nl + 1);
        }
    }
    if (!is_markdown) {
        const auto has_later_fence = [](std::string_view rest) {
            std::size_t p = 0;
            while (p < rest.size()) {
                const auto nl = rest.find('\n', p);
                const auto line = (nl == std::string_view::npos) ? rest.substr(p) : rest.substr(p, nl - p);
                const auto nh = line.find_first_not_of(" \t");
                if (nh != std::string_view::npos && line.substr(nh).starts_with("```")) return true;
                if (nl == std::string_view::npos) break;
                p = nl + 1;
            }
            return false;
        };
        std::size_t start = 0;
        bool saw_non_blank = false;
        bool stripped_inner_open = false;
        while (start < sv.size()) {
            const auto nl = sv.find('\n', start);
            const auto line = (nl == std::string_view::npos) ? sv.substr(start) : sv.substr(start, nl - start);
            const auto first_non_hws = line.find_first_not_of(" \t");
            if (first_non_hws != std::string_view::npos && line.substr(first_non_hws).starts_with("```")) {
                auto after = line.substr(first_non_hws);
                while (!after.empty() && after.front() == '`') after.remove_prefix(1);
                const bool has_lang = after.find_first_not_of(" \t") != std::string_view::npos;
                const std::string_view rest = (nl == std::string_view::npos) ? std::string_view{} : sv.substr(nl + 1);
                const bool rest_non_blank = allow_unclosed_leading_fence &&
                    rest.find_first_not_of(" \t\r\n") != std::string_view::npos;
                if (!stripped_inner_open && (has_lang || (!saw_non_blank && (has_later_fence(rest) || rest_non_blank)))) {
                    // Opening fence (with language tag or leading redundant fence): drop preamble/fence line.
                    sv = rest;
                    start = 0;
                    saw_non_blank = false;
                    stripped_inner_open = true;
                    continue;
                }
                sv = (start > 0 && sv[start - 1] == '\n') ? sv.substr(0, start - 1) : sv.substr(0, start);
                break;
            }
            if (first_non_hws != std::string_view::npos) saw_non_blank = true;
            if (nl == std::string_view::npos) break;
            start = nl + 1;
        }
    }
    return std::string(sv);
}

// Decodes a CODE branch buffer while keeping control/special reasoning tokens visible so
// skip_control=true cannot silently erase </think> or <think> and leak thinking prose.
std::string decode_seeded_code_body(const ApiTokenizer& tokenizer,
                                    std::span<const std::uint32_t> tokens,
                                    std::string_view reasoning_end,
                                    bool is_markdown,
                                    bool& has_unclosed_think,
                                    bool allow_unclosed_leading_fence = false) {
    has_unclosed_think = false;
    std::size_t after_close_tok = 0;
    const auto check_close_tok = [&](std::string_view tag) {
        if (tag.empty()) return;
        const auto id = tokenizer.find(tag);
        if (id >= tokenizer.vocab_size() || tokenizer.token_bytes(id) != tag) return;
        for (std::size_t i = tokens.size(); i > after_close_tok; --i) {
            if (tokens[i - 1] == id) {
                after_close_tok = i;
                break;
            }
        }
    };
    check_close_tok("</think>");
    check_close_tok("</thinking>");
    check_close_tok(reasoning_end);
    if (after_close_tok > 0) tokens = tokens.subspan(after_close_tok);

    const std::string raw_ctrl = tokenizer.decode(tokens, false);
    std::string_view ctrl_tail = raw_ctrl;
    std::size_t text_close_end = std::string_view::npos;
    const auto check_text_close = [&](std::string_view tag) {
        if (tag.empty()) return;
        if (const auto pos = ctrl_tail.rfind(tag); pos != std::string_view::npos) {
            const std::size_t end = pos + tag.size();
            if (text_close_end == std::string_view::npos || end > text_close_end) text_close_end = end;
        }
    };
    check_text_close("</think>");
    check_text_close("</thinking>");
    check_text_close(reasoning_end);
    if (text_close_end != std::string_view::npos) ctrl_tail.remove_prefix(text_close_end);
    has_unclosed_think =
        ctrl_tail.find("<think>") != std::string_view::npos ||
        ctrl_tail.find("<thinking>") != std::string_view::npos;

    const std::string clean_raw = tokenizer.decode(tokens, true);
    return prepare_seeded_code_body(clean_raw, is_markdown, reasoning_end, allow_unclosed_leading_fence);
}

struct VerdictTrie {
    struct Edge {
        std::uint32_t token = 0;
        std::size_t next = 0;
    };
    struct Node {
        std::vector<Edge> children;
    };
    std::vector<Node> nodes{1};
};

std::shared_ptr<const VerdictTrie> build_verdict_trie(
    const ApiTokenizer& tokenizer,
    bool allow_seq,
    PlanClassHint plan_class) {
    auto trie = std::make_shared<VerdictTrie>();
    const std::size_t vocab = tokenizer.vocab_size();
    const auto insert = [&](std::string_view word) {
        const auto seq = tokenizer.encode(word, false);
        if (seq.empty()) return;
        for (const auto tok : seq) {
            if (tok >= vocab) return;
        }
        std::size_t cur = 0;
        for (const auto tok : seq) {
            auto& children = trie->nodes[cur].children;
            auto it = std::find_if(children.begin(), children.end(),
                                   [tok](const VerdictTrie::Edge& e) { return e.token == tok; });
            if (it != children.end()) {
                cur = it->next;
            } else {
                const std::size_t next = trie->nodes.size();
                children.push_back({tok, next});
                trie->nodes.emplace_back();
                cur = next;
            }
        }
    };
    if (plan_class == PlanClassHint::list) {
        insert("\nLIST\n");
    } else if (plan_class == PlanClassHint::code) {
        insert("\nCODE\n");
    } else {
        if (allow_seq) insert("\nSEQ\n");
        insert("\nLIST\n");
        insert("\nCODE\n");
    }
    if (trie->nodes.empty() || trie->nodes[0].children.empty()) return {};
    return trie;
}

class VerdictTrieHistory final : public SamplingHistory {
public:
    VerdictTrieHistory(std::shared_ptr<SamplingHistory> inner,
                       std::shared_ptr<const VerdictTrie> trie,
                       std::uint32_t close_id,
                       std::uint32_t think_cap = 0U)
        : inner_(std::move(inner)),
          trie_(std::move(trie)),
          close_id_(close_id),
          think_cap_(think_cap),
          awaiting_close_(close_id != std::numeric_limits<std::uint32_t>::max()),
          done_(!trie_ || trie_->nodes.empty() || trie_->nodes[0].children.empty()) {}

    std::shared_ptr<SamplingHistory> fresh(unsigned limit) const override {
        return std::make_shared<VerdictTrieHistory>(
            inner_ ? inner_->fresh(limit) : std::shared_ptr<SamplingHistory>{},
            trie_,
            close_id_,
            think_cap_);
    }

    void commit(std::uint32_t token) noexcept override {
        if (inner_) inner_->commit(token);
        if (awaiting_close_) {
            if (token == close_id_) awaiting_close_ = false;
            else ++think_tokens_;
            return;
        }
        if (done_) return;
        const auto& children = trie_->nodes[node_].children;
        for (const auto& edge : children) {
            if (edge.token == token) {
                node_ = edge.next;
                if (trie_->nodes[node_].children.empty()) done_ = true;
                return;
            }
        }
        done_ = true;
    }

    LogitPatch patch() const noexcept override {
        if (awaiting_close_) {
            if (think_cap_ > 0U && think_tokens_ >= think_cap_) {
                LogitPatch out;
                out.force = close_id_;
                return out;
            }
            return inner_ ? inner_->patch() : LogitPatch{};
        }
        if (done_) {
            return inner_ ? inner_->patch() : LogitPatch{};
        }
        const auto& children = trie_->nodes[node_].children;
        if (children.empty()) {
            return inner_ ? inner_->patch() : LogitPatch{};
        }
        LogitPatch out;
        if (children.size() == 1) {
            out.force = children[0].token;
            return out;
        }
        if (children.size() <= 16) {
            for (const auto& edge : children) {
                out.entries[out.size++] = {edge.token, 100.0F};
            }
            return out;
        }
        return inner_ ? inner_->patch() : LogitPatch{};
    }

    std::unique_ptr<SamplingHistory> preview() const override {
        std::unique_ptr<SamplingHistory> inner_preview = inner_ ? inner_->preview() : nullptr;
        if (!awaiting_close_ && done_) {
            return inner_preview;
        }
        auto copy = std::make_unique<VerdictTrieHistory>(
            std::shared_ptr<SamplingHistory>(std::move(inner_preview)),
            trie_,
            close_id_,
            think_cap_);
        copy->awaiting_close_ = awaiting_close_;
        copy->think_tokens_ = think_tokens_;
        copy->node_ = node_;
        copy->done_ = done_;
        return copy;
    }

private:
    std::shared_ptr<SamplingHistory> inner_;
    std::shared_ptr<const VerdictTrie> trie_;
    std::uint32_t close_id_ = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t think_cap_ = 0U;
    std::uint32_t think_tokens_ = 0U;
    bool awaiting_close_ = false;
    std::size_t node_ = 0;
    bool done_ = false;
};

void log_planner_summary(std::string_view reason, std::string_view request_id,
                         std::size_t tokens, std::uint32_t cap,
                         bool has_reasoning_end,
                         std::size_t thought_tokens, std::size_t outline_tokens,
                         std::string_view closure_reason,
                         std::string_view text) {
    std::fprintf(stderr,
        "strix-sot-planner/v1 reason=%.*s req=%.*s tokens=%zu cap=%u reasoning_end=%d "
        "thought_tokens=%zu outline_tokens=%zu closure_reason=%.*s bytes=%zu text=\"%s\"\n",
        static_cast<int>(reason.size()), reason.data(),
        static_cast<int>(request_id.size()), request_id.data(),
        tokens, cap, has_reasoning_end ? 1 : 0,
        thought_tokens, outline_tokens,
        static_cast<int>(closure_reason.size()), closure_reason.data(),
        text.size(),
        sanitize_preview(text).c_str());
}

void log_branch_retry(std::string_view request_id, std::size_t branch,
                      std::string_view reason, double ms, std::string_view finish) {
    std::fprintf(stderr,
        "strix-sot-branch-retry/v1 req=%.*s branch=%zu reason=%.*s ms=%.1f finish=%.*s\n",
        static_cast<int>(request_id.size()), request_id.data(),
        branch,
        static_cast<int>(reason.size()), reason.data(),
        ms,
        static_cast<int>(finish.size()), finish.data());
}

void log_branches(std::string_view request_id, std::uint32_t slots,
                  std::size_t planned, double wall_ms, double tail_ms,
                  const std::vector<std::size_t>& tokens,
                  const std::vector<double>& ms,
                  const std::vector<bool>& retried,
                  const std::vector<bool>& retry_err) {
    std::string branches;
    std::string retry_list;
    std::string err_list;
    std::string zero_list;
    const auto append_idx = [](std::string& dst, std::size_t i) {
        if (!dst.empty()) dst.push_back(',');
        dst += std::to_string(i);
    };
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (i) branches.push_back(',');
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%zu:%zu:%.1f", i, tokens[i], ms[i]);
        branches += buf;
        if (retried[i]) append_idx(retry_list, i);
        if (retry_err[i]) append_idx(err_list, i);
        if (tokens[i] == 0) append_idx(zero_list, i);
    }
    std::string extra;
    if (tail_ms > 0.0) {
        char buf[48];
        std::snprintf(buf, sizeof(buf), " tail_ms=%.1f", tail_ms);
        extra += buf;
    }
    if (!retry_list.empty()) extra += " retry=" + retry_list;
    if (!err_list.empty()) extra += " err=" + err_list;
    if (!zero_list.empty()) extra += " zero=" + zero_list;
    std::fprintf(stderr,
        "strix-sot-branches/v1 req=%.*s slots=%u planned=%zu wall_ms=%.1f branches=%s%s\n",
        static_cast<int>(request_id.size()), request_id.data(),
        slots, planned, wall_ms, branches.c_str(), extra.c_str());
}
} // namespace

void SkeletonOrchestrator::run(const GenerationJob& request, GenerationTicket& parent, std::string request_id) const {
    const auto start = std::chrono::steady_clock::now();
    Children children;
    GenerationStats stats;
    auto first_emit = start;
    bool planner_ran = false;
    bool local_planner_ran = false;
    double planner_ms = 0.0;
    std::uint64_t planner_cached_tokens = 0;
    std::uint64_t branch_cached_tokens = 0;
    std::uint64_t branch_max_cached_tokens = 0;
    const auto accumulate = [&](const GenerationStats& part) {
        stats.prefill_ms += part.prefill_ms;
        stats.cycles += part.cycles;
        stats.proposed += part.proposed;
        stats.accepted += part.accepted;
    };
    const auto accumulate_branch = [&](const GenerationStats& part) {
        accumulate(part);
        branch_cached_tokens += part.cached_tokens;
        branch_max_cached_tokens = std::max(branch_max_cached_tokens, part.cached_tokens);
    };
    const auto emit = [&](std::span<const std::uint32_t> ids) {
        if (!stats.generated_tokens) first_emit = std::chrono::steady_clock::now();
        const bool keep = !request.output || !request.output->consume_tokens || request.output->consume_tokens(ids);
        if (!parent.publish_decode(request.prompt.size(), ids) || !keep) return false;
        stats.generated_tokens += ids.size();
        return true;
    };
    std::shared_ptr<SamplingHistory> last_planner_inner_history;
    const auto single = [&](GenerationJob job, Ids* outline, std::string_view fallback_reason = {}) {
        job.output.reset();
        if (job.sampling.history) job.sampling.history = job.sampling.history->fresh(job.max_tokens);
        if (outline) last_planner_inner_history = job.sampling.history;
        // The planner owns the published thought unless a single-job fallback replaces it.
        if (published_history) *published_history = job.sampling.history;
        children.submit(queue, std::move(job));
        auto& ticket = children.tickets.back();
        bool done = false;
        while (!done && !parent.cancelled()) {
            auto ids = ticket->wait(20ms, done);
            if (outline) outline->insert(outline->end(), ids.begin(), ids.end());
            else if (!ids.empty() && !emit(ids)) return;
        }
        if (parent.cancelled()) return;
        if (!ticket->error().empty()) throw std::runtime_error(ticket->error());
        if (outline) {
            local_planner_ran = true;
            planner_cached_tokens = ticket->stats().cached_tokens;
            accumulate(ticket->stats());
        } else {
            stats = ticket->stats();
            if (!stats.prompt_tokens) stats.prompt_tokens = request.prompt.size();
            stats.cached_tokens = std::min(stats.cached_tokens, stats.prompt_tokens);
            if (!fallback_reason.empty())
                stats.engine_extra.emplace_back("skeleton_fallback_reason", std::string(fallback_reason));
            if (planner_ran)
                stats.engine_extra.emplace_back("skeleton_planner_ms", std::to_string(planner_ms));
        }
        children.tickets.clear();
    };
    const auto execute = [&] {
        const auto dispatch_branch = [&](std::size_t branch_idx, GenerationJob branch_job) -> Ticket {
            if (branch_dispatch) return branch_dispatch(branch_idx, std::move(branch_job));
            return queue.submit(std::move(branch_job));
        };
        const auto default_cap = configured_default_max_sections();
        const auto k = (max_sections == 0)
            ? std::min<std::size_t>(slots, default_cap)
            : std::min<std::size_t>(max_sections, kMaxBudgetSections);
        if (slots < 2 || k < 2) return single(request, nullptr, "slots");
        children.tickets.reserve(k);
        if (request.max_tokens < 2U * kMinSectionTokens + 1U) return single(request, nullptr, "budget");
        const auto shared_prefix = static_cast<std::uint32_t>(
            std::min<std::size_t>(request.prompt.size(), std::numeric_limits<std::uint32_t>::max()));
        auto planner = request;
        planner.output.reset();
        // Preserve caller's cross-request stable_prefix (system+tools) for disk-root reuse;
        // checkpoint the full user prompt only as an intra-request RAM-only ephemeral prefix.
        planner.ephemeral_prefix = shared_prefix;
        const std::string v2_prompt = plan_v2
            ? build_v2_planner_prompt(k, mode != SkeletonMode::on, plan_class)
            : std::string{};
        const std::string hint_text = plan_v2
            ? ("\n" + v2_prompt + "\n")
            : ("\nPlan the answer in the user's language" +
               std::string(reasoning_end.empty() ? " without reasoning" : "") +
               ". Return only a JSON array of 2 to " +
               std::to_string(k) + " independent section titles" +
               (mode == SkeletonMode::on ? "" : ", or [] for a sequential task") + ".\n");
        const auto hint = tokenizer.encode(hint_text, false);
        planner.prompt.insert(planner.prompt.end(), hint.begin(), hint.end());
        // Force greedy sampling for the planner so outline structure is deterministic.
        planner.sampling.temperature = 0.0;
        planner.sampling.top_p = 1.0;
        // Default planner budget (512): v1 clamps [48, 256]; v2 clamps [96, 1024] for CODE shells.
        const auto effective_cap = (planner_max_tokens == 512U)
            ? std::clamp<std::uint32_t>(request.max_tokens / 4U, plan_v2 ? 96U : 48U, plan_v2 ? 4096U : 256U)
            : planner_max_tokens;
        planner.max_tokens = std::min(effective_cap, request.max_tokens / 2U);
        if (!planner.max_tokens || planner.prompt.size() + planner.max_tokens > context)
            return single(request, nullptr, "planner_context");
        const auto stop = [&](auto id) {
            return std::find(request.stop_tokens.begin(), request.stop_tokens.end(), id) != request.stop_tokens.end();
        };

        Ids outline;
        Ids thought;
        std::size_t spent = 0;
        std::size_t planned_count = 0;
        SkeletonPlan v2_plan;
        std::vector<std::string> titles;
        std::vector<std::uint32_t> unit_budgets;
        std::vector<std::string> suffix_texts;
        std::vector<std::string> retry_seeds;
        std::vector<std::string> unit_files;
        std::string_view plan_class_name;
        bool is_contract = false;

        const auto planner_start = std::chrono::steady_clock::now();
        auto planner_first_token = planner_start;
        bool planner_saw_token = false;
        planner_ran = true;

        const auto planner_closure_reason = [&]() -> std::string_view {
            if (const auto* guard = dynamic_cast<const ThinkingLoopGuard*>(last_planner_inner_history.get())) {
                return guard->closure_reason();
            }
            return "none";
        };
        const auto log_planner = [&](std::string_view reason, std::string_view text) {
            log_planner_summary(reason, request_id, spent, planner.max_tokens,
                                !reasoning_end.empty(), thought.size(), outline.size(),
                                planner_closure_reason(), text);
        };

        struct EarlyBranch {
            std::shared_ptr<GenerationTicket> ticket;
            std::chrono::steady_clock::time_point start;
            std::uint32_t max_tokens = 0;
            std::size_t decisions_count = 0;
        };
        struct EarlyBranchesGuard {
            std::vector<EarlyBranch> items;
            std::uint64_t reserved_budget = 0;
            void cancel_all() noexcept {
                for (auto& item : items) {
                    if (item.ticket) item.ticket->cancel();
                }
                items.clear();
                reserved_budget = 0;
            }
            ~EarlyBranchesGuard() { cancel_all(); }
        } early_branches;

        if (plan_v2) {
            bool remote_ok = false;
            if (remote_planner && !planner_url.empty()) {
                const std::string user_text = tokenizer.decode(request.prompt, true);
                const auto remote_start = std::chrono::steady_clock::now();
                RemotePlanReply reply;
                try {
                    reply = remote_planner(planner_url, planner_model, user_text, v2_prompt, planner.max_tokens);
                } catch (const std::exception& e) {
                    reply.ok = false;
                    reply.error = e.what();
                }
                if (parent.cancelled()) return;
                const double measured_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - remote_start).count();
                const double remote_ms = (reply.elapsed_ms > 0.0) ? reply.elapsed_ms : measured_ms;
                const auto log_remote = [&](std::string_view reason) {
                    std::fprintf(stderr,
                        "strix-sot-planner/v1 source=remote model=%.*s ms=%.1f tokens=%u reason=%.*s\n",
                        static_cast<int>(planner_model.size()), planner_model.data(),
                        remote_ms, reply.tokens,
                        static_cast<int>(reason.size()), reason.data());
                };
                if (!reply.ok) {
                    log_remote(reply.error.empty() ? "remote_error" : reply.error);
                } else if (reply.content.empty()) {
                    log_remote("planner_empty");
                } else {
                    PlanParser remote_parser(false);
                    auto remote_status = remote_parser.feed(reply.content);
                    if (remote_status == PlanParser::Status::more) remote_status = remote_parser.finish();
                    if (remote_status == PlanParser::Status::complete) {
                        const auto& candidate = remote_parser.plan();
                        if ((plan_class == PlanClassHint::list && candidate.kind != PlanClass::sections) ||
                            (plan_class == PlanClassHint::code && candidate.kind != PlanClass::contract)) {
                            log_remote("plan_class_mismatch");
                        } else {
                            v2_plan = candidate;
                            outline = tokenizer.encode(reply.content, false);
                            spent = 0;
                            planner_ms = remote_ms;
                            remote_ok = true;
                            log_remote("ok");
                        }
                    } else if (remote_status == PlanParser::Status::sequential) {
                        log_remote("planner_declined");
                    } else {
                        log_remote("planner_parse_failed");
                    }
                }
            }
            if (!remote_ok) {
                // Opt-in local v2 planner latency cuts (unset = default parity-exact behavior):
                // - STRIX_SOT_PLANNER_THINK_MAX_TOKENS: 0 = pre-close thinking in planner prompt;
                //   > 0 = force reasoning_end after N thinking tokens in VerdictTrieHistory.
                // - STRIX_SOT_STREAM_DISPATCH: 1 = dispatch independent LIST units as soon as each
                //   complete unit line streams from the local planner (before END), reserving 1 slot
                //   for the planner and cancelling cleanly on any fallback/merge.
                const std::int32_t planner_think_max = envcfg::number<std::int32_t>(
                    "STRIX_SOT_PLANNER_THINK_MAX_TOKENS", -1, 0, 4096);
                const bool stream_dispatch = envcfg::strict_flag("STRIX_SOT_STREAM_DISPATCH", false);

                PlanParser parser(false);
                auto status = PlanParser::Status::more;
                bool seen_reasoning_end = reasoning_end.empty();
                const auto marker = reasoning_end.empty() ? std::numeric_limits<std::uint32_t>::max()
                                                          : tokenizer.find(reasoning_end);
                const bool exact_marker = !reasoning_end.empty() &&
                    marker < tokenizer.vocab_size() &&
                    tokenizer.token_bytes(marker) == reasoning_end;
                bool early_stopped = false;
                Ids early_prefix;
                std::shared_ptr<const std::size_t> early_frontier;
                bool early_queue_full = false;
                try {
                    auto planner_job = planner;
                    const bool preclose_think = (planner_think_max == 0) && exact_marker &&
                        (planner_job.prompt.size() + 1U < context);
                    if (preclose_think) {
                        planner_job.prompt.push_back(marker);
                        if (planner_job.prompt.size() + planner_job.max_tokens > context) {
                            planner_job.max_tokens = static_cast<std::uint32_t>(context - planner_job.prompt.size());
                        }
                        thought.push_back(marker);
                        seen_reasoning_end = true;
                    }
                    std::shared_ptr<SamplingHistory> inner_history;
                    if (planner_job.sampling.history) {
                        inner_history = planner_job.sampling.history->fresh(
                            std::min<std::uint32_t>(planner_job.max_tokens, 2048U));
                        if (preclose_think) inner_history->commit(marker);
                    }
                    last_planner_inner_history = inner_history;
                    // Publish ONLY the inner ThinkingLoopGuard (never VerdictTrieHistory) because
                    // api.cpp static_casts *published_history to ThinkingLoopGuard.
                    if (published_history) *published_history = inner_history;
                    const std::uint32_t think_cap = (!preclose_think && planner_think_max > 0 && exact_marker)
                        ? static_cast<std::uint32_t>(planner_think_max)
                        : 0U;
                    if (engine_samples && (seen_reasoning_end || marker < tokenizer.vocab_size())) {
                        auto trie = build_verdict_trie(tokenizer, mode != SkeletonMode::on, plan_class);
                        if (trie || think_cap > 0U) {
                            const std::uint32_t close_id = seen_reasoning_end
                                ? std::numeric_limits<std::uint32_t>::max()
                                : marker;
                            planner_job.sampling.history = std::make_shared<VerdictTrieHistory>(
                                inner_history, std::move(trie), close_id, think_cap);
                        } else {
                            planner_job.sampling.history = inner_history;
                        }
                    } else {
                        planner_job.sampling.history = inner_history;
                    }
                    children.submit(queue, std::move(planner_job));
                    auto& ticket = children.tickets.back();
                    bool done = false;
                    while (!done && !parent.cancelled()) {
                        auto ids = ticket->wait(20ms, done);
                        if (ids.empty()) continue;
                        if (!planner_saw_token) {
                            planner_first_token = std::chrono::steady_clock::now();
                            planner_saw_token = true;
                        }
                        spent += ids.size();
                        const auto stop_it = std::find_if(ids.begin(), ids.end(), stop);
                        const bool hit_stop = (stop_it != ids.end());
                        if (hit_stop) ids.erase(stop_it, ids.end());
                        std::span<const std::uint32_t> feed_span;
                        if (!seen_reasoning_end) {
                            const auto it = (marker < tokenizer.vocab_size())
                                ? std::find(ids.begin(), ids.end(), marker)
                                : ids.end();
                            if (it == ids.end()) {
                                thought.insert(thought.end(), ids.begin(), ids.end());
                            } else {
                                thought.insert(thought.end(), ids.begin(), it + 1);
                                seen_reasoning_end = true;
                                const auto after = static_cast<std::size_t>(it - ids.begin()) + 1;
                                feed_span = std::span<const std::uint32_t>(ids).subspan(after);
                            }
                        } else {
                            feed_span = ids;
                        }
                        if (!feed_span.empty()) {
                            outline.insert(outline.end(), feed_span.begin(), feed_span.end());
                            // Decode the full accumulated outline so multi-byte UTF-8 sequences
                            // split across streamed token chunks are never replaced with U+FFFD.
                            const auto full_text = tokenizer.decode(outline, false);
                            parser.reset(false);
                            status = parser.feed(full_text);
                            if (status == PlanParser::Status::sequential ||
                                status == PlanParser::Status::complete ||
                                status == PlanParser::Status::invalid) {
                                early_stopped = true;
                                ticket->cancel();
                                break;
                            }
                            if (status == PlanParser::Status::more &&
                                stream_dispatch && !early_queue_full &&
                                plan_class != PlanClassHint::code &&
                                parser.plan().kind == PlanClass::sections) {
                                const auto& partial = parser.plan();
                                const std::uint32_t remaining_min = (request.max_tokens > planner.max_tokens)
                                    ? (request.max_tokens - planner.max_tokens)
                                    : 0U;
                                const std::size_t max_early = std::min<std::size_t>(
                                    {k, static_cast<std::size_t>(slots - 1U), remaining_min / kMinSectionTokens});
                                if (early_branches.items.size() < max_early &&
                                    partial.units.size() > early_branches.items.size()) {
                                    if (early_prefix.empty()) {
                                        early_prefix = planner.prompt;
                                        early_prefix.insert(early_prefix.end(), thought.begin(), thought.end());
                                        early_frontier = std::make_shared<const std::size_t>(early_prefix.size());
                                    }
                                    while (early_branches.items.size() < max_early &&
                                           early_branches.items.size() < partial.units.size()) {
                                        const std::size_t idx = early_branches.items.size();
                                        const auto& u = partial.units[idx];
                                        const std::uint32_t reserve_tail = (idx == 0U) ? kMinSectionTokens : 0U;
                                        if (remaining_min <= early_branches.reserved_budget + reserve_tail) break;
                                        const std::uint32_t avail_budget = static_cast<std::uint32_t>(
                                            remaining_min - early_branches.reserved_budget - reserve_tail);
                                        if (avail_budget < kMinSectionTokens) break;
                                        const std::uint32_t weighted_est = std::max<std::uint32_t>(
                                            kMinSectionTokens,
                                            static_cast<std::uint32_t>(std::min<std::uint64_t>(u.size, 32U) * 128U));
                                        const std::uint32_t cap_share = std::max<std::uint32_t>(
                                            kMinSectionTokens, remaining_min / 2U);
                                        const std::uint32_t est_limit = std::min({weighted_est, cap_share, avail_budget});
                                        if (est_limit < kMinSectionTokens) break;
                                        std::string s = "\nWrite only part " + std::to_string(idx + 1) +
                                            ", starting with a newline and this exact line:\n" + u.opening + "\n";
                                        if (!partial.decisions.empty()) {
                                            s += "Respect these decisions:\n";
                                            for (const auto& dec : partial.decisions) s += "- " + dec + "\n";
                                        }
                                        s += "Answer directly without further reasoning.\n";
                                        const auto suffix = tokenizer.encode(s, false);
                                        if (suffix.empty() || early_prefix.size() + suffix.size() + est_limit > context) {
                                            break;
                                        }
                                        auto child = request;
                                        child.output.reset();
                                        child.ephemeral_prefix = shared_prefix;
                                        child.prompt = early_prefix;
                                        child.prompt.insert(child.prompt.end(), suffix.begin(), suffix.end());
                                        child.max_tokens = est_limit;
                                        if (child.sampling.history) {
                                            child.sampling.history = child.sampling.history->fresh(child.max_tokens);
                                            if (!thought.empty()) child.sampling.history->commit(thought.back());
                                        }
                                        child.fork_frontier = early_frontier;
                                        auto early_ticket = dispatch_branch(idx, std::move(child));
                                        if (!early_ticket) {
                                            early_queue_full = true;
                                            break;
                                        }
                                        early_branches.reserved_budget += est_limit;
                                        early_branches.items.push_back(EarlyBranch{
                                            std::move(early_ticket),
                                            std::chrono::steady_clock::now(),
                                            est_limit,
                                            partial.decisions.size()
                                        });
                                    }
                                }
                            }
                        }
                        if (hit_stop) break;
                    }
                    if (parent.cancelled()) return;
                    if (!early_stopped && !ticket->error().empty()) throw std::runtime_error(ticket->error());
                    local_planner_ran = true;
                    planner_cached_tokens = ticket->stats().cached_tokens;
                    accumulate(ticket->stats());
                    children.tickets.clear();
                } catch (const QueueUnavailableError&) {
                    early_branches.cancel_all();
                    throw;
                } catch (const std::exception& e) {
                    planner_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - planner_start).count();
                    early_branches.cancel_all();
                    children.tickets.clear();
                    if (parent.cancelled()) return;
                    log_planner("planner_error", e.what());
                    return single(request, nullptr, "planner_error");
                }
                planner_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - planner_start).count();
                if (parent.cancelled()) return;
                if (spent == 0) {
                    early_branches.cancel_all();
                    log_planner("planner_empty", {});
                    return single(request, nullptr, "planner_empty");
                }
                if (!seen_reasoning_end) {
                    early_branches.cancel_all();
                    log_planner("planner_no_reasoning_end", tokenizer.decode(thought, false));
                    return single(request, nullptr, "planner_no_reasoning_end");
                }
                if (outline.empty()) {
                    early_branches.cancel_all();
                    log_planner("planner_empty", {});
                    return single(request, nullptr, "planner_empty");
                }
                if (status == PlanParser::Status::more) status = parser.finish();
                if (status == PlanParser::Status::sequential) {
                    early_branches.cancel_all();
                    log_planner("planner_declined", tokenizer.decode(outline, false));
                    return single(request, nullptr, "planner_declined");
                }
                if (status != PlanParser::Status::complete) {
                    early_branches.cancel_all();
                    log_planner("planner_parse_failed",
                                std::string(parser.error()) + " | " + tokenizer.decode(outline, false));
                    return single(request, nullptr, "planner_parse_failed");
                }
                v2_plan = parser.plan();
                if ((plan_class == PlanClassHint::list && v2_plan.kind != PlanClass::sections) ||
                    (plan_class == PlanClassHint::code && v2_plan.kind != PlanClass::contract)) {
                    early_branches.cancel_all();
                    log_planner("plan_class_mismatch", tokenizer.decode(outline, false));
                    return single(request, nullptr, "plan_class_mismatch");
                }
            }
            if (spent + v2_plan.units.size() > request.max_tokens) {
                early_branches.cancel_all();
                log_planner("budget", tokenizer.decode(outline, false));
                return single(request, nullptr, "budget");
            }
            const auto budget = request.max_tokens - static_cast<std::uint32_t>(spent);
            if (budget / kMinSectionTokens < 2) {
                early_branches.cancel_all();
                log_planner("budget", tokenizer.decode(outline, false));
                return single(request, nullptr, "budget");
            }
            planned_count = v2_plan.units.size();
            merge_excess_units(v2_plan, budget, kMinSectionTokens);
            if (v2_plan.units.size() < 2 ||
                static_cast<std::uint64_t>(v2_plan.units.size()) * kMinSectionTokens > budget) {
                early_branches.cancel_all();
                log_planner("budget", tokenizer.decode(outline, false));
                return single(request, nullptr, "budget");
            }
            unit_budgets = split_weighted_budgets(v2_plan, budget, kMinSectionTokens);
            if (unit_budgets.size() != v2_plan.units.size() ||
                std::any_of(unit_budgets.begin(), unit_budgets.end(), [](std::uint32_t b) { return b == 0; })) {
                early_branches.cancel_all();
                log_planner("budget", tokenizer.decode(outline, false));
                return single(request, nullptr, "budget");
            }
            if (!early_branches.items.empty()) {
                const bool merged = (v2_plan.units.size() != planned_count);
                const bool decisions_changed = std::any_of(
                    early_branches.items.begin(), early_branches.items.end(),
                    [&](const EarlyBranch& eb) { return eb.decisions_count != v2_plan.decisions.size(); });
                const std::size_t ec = early_branches.items.size();
                const std::size_t rem_units = (ec <= v2_plan.units.size()) ? (v2_plan.units.size() - ec) : 0U;
                const bool budget_ok = !merged && !decisions_changed &&
                    v2_plan.kind == PlanClass::sections &&
                    ec <= v2_plan.units.size() &&
                    early_branches.reserved_budget <= budget &&
                    (rem_units == 0U ||
                     (budget - early_branches.reserved_budget) >= static_cast<std::uint64_t>(rem_units) * kMinSectionTokens);
                if (budget_ok) {
                    bool adopted = true;
                    std::vector<std::uint32_t> rem_budgets;
                    if (rem_units > 0U) {
                        SkeletonPlan rem_plan;
                        rem_plan.kind = PlanClass::sections;
                        rem_plan.units.assign(v2_plan.units.begin() + static_cast<std::ptrdiff_t>(ec),
                                              v2_plan.units.end());
                        rem_budgets = split_weighted_budgets(
                            rem_plan,
                            static_cast<std::uint32_t>(budget - early_branches.reserved_budget),
                            kMinSectionTokens);
                        adopted = (rem_budgets.size() == rem_units) &&
                            std::none_of(rem_budgets.begin(), rem_budgets.end(), [](std::uint32_t b) { return b == 0U; });
                    }
                    if (adopted) {
                        for (std::size_t i = 0; i < ec; ++i) {
                            unit_budgets[i] = early_branches.items[i].max_tokens;
                        }
                        for (std::size_t i = 0; i < rem_units; ++i) {
                            unit_budgets[ec + i] = rem_budgets[i];
                        }
                    } else {
                        early_branches.cancel_all();
                    }
                } else {
                    early_branches.cancel_all();
                }
            }
            is_contract = (v2_plan.kind == PlanClass::contract);
            plan_class_name = is_contract ? "contract" : "sections";
            if (!remote_ok) log_planner("ok", tokenizer.decode(outline, false));
            titles.reserve(v2_plan.units.size());
            suffix_texts.reserve(v2_plan.units.size());
            if (!is_contract) retry_seeds.reserve(v2_plan.units.size());
            for (std::size_t i = 0; i < v2_plan.units.size(); ++i) {
                const auto& u = v2_plan.units[i];
                if (is_contract) {
                    titles.push_back(u.id);
                    std::string unit_file;
                    bool has_later_html = false;
                    bool later_shell_closes_script = false;
                    for (std::size_t s = 0; s < v2_plan.shell.size(); ++s) {
                        const auto& piece = v2_plan.shell[s];
                        if (piece.unit.has_value() && *piece.unit == i) {
                            unit_file = piece.file;
                            if (is_html_file(unit_file)) {
                                for (std::size_t t = s + 1; t < v2_plan.shell.size() && v2_plan.shell[t].file == unit_file; ++t) {
                                    if (v2_plan.shell[t].unit.has_value()) {
                                        has_later_html = true;
                                    } else if (v2_plan.shell[t].text.find_first_not_of(" \t\r\n") != std::string::npos) {
                                        has_later_html = true;
                                        if (contains_ascii_ci(v2_plan.shell[t].text, "</script>")) {
                                            later_shell_closes_script = true;
                                        }
                                    }
                                }
                            }
                            break;
                        }
                    }
                    unit_files.push_back(unit_file);
                    std::string s = "\nImplement ONLY unit " + u.id;
                    if (!unit_file.empty()) s += " in " + unit_file;
                    s += ": " + u.duty + ".\n";
                    if (has_later_html) {
                        if (later_shell_closes_script) {
                            s += "Do not emit closing wrapper tags (such as </script>, </body>, or </html>) that belong after later units.\n";
                        } else {
                            s += "Do not emit closing wrapper tags (such as </body> or </html>) that belong after later units.\n";
                        }
                    }
                    s += "The plan is already final. Do not deliberate, re-plan, or explain. "
                         "Output only the complete code for this unit, starting immediately with no preamble and no reasoning.\n";
                    suffix_texts.push_back(std::move(s));
                } else {
                    titles.push_back(u.opening);
                    const std::string opening_seed = u.opening.starts_with('\n') ? u.opening : ("\n" + u.opening);
                    retry_seeds.push_back(opening_seed + "\n");
                    std::string s = "\nWrite only part " + std::to_string(i + 1) +
                        ", starting with a newline and this exact line:\n" + u.opening + "\n";
                    if (!v2_plan.decisions.empty()) {
                        s += "Respect these decisions:\n";
                        for (const auto& dec : v2_plan.decisions) s += "- " + dec + "\n";
                    }
                    s += "Answer directly without further reasoning.\n";
                    suffix_texts.push_back(std::move(s));
                }
            }
        } else {
            try {
                single(planner, &outline);
            } catch (const QueueUnavailableError&) {
                throw;
            } catch (const std::exception& e) {
                planner_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - planner_start).count();
                children.tickets.clear();
                if (parent.cancelled()) return;
                log_planner("planner_error", e.what());
                return single(request, nullptr, "planner_error");
            }
            planner_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - planner_start).count();
            if (parent.cancelled()) return;
            spent = outline.size();
            if (spent == 0) {
                log_planner("planner_empty", {});
                return single(request, nullptr, "planner_empty");
            }
            if (!outline.empty() && stop(outline.back())) outline.pop_back();
            if (!reasoning_end.empty()) {
                const auto marker = tokenizer.find(reasoning_end);
                const auto it = std::find(outline.begin(), outline.end(), marker);
                if (it == outline.end() || marker >= tokenizer.vocab_size()) {
                    thought = outline;
                    outline.clear();
                    log_planner("planner_no_reasoning_end", tokenizer.decode(thought, false));
                    return single(request, nullptr, "planner_no_reasoning_end");
                }
                thought.assign(outline.begin(), it + 1);
                outline.erase(outline.begin(), it + 1);
            }
            if (outline.empty()) {
                log_planner("planner_empty", {});
                return single(request, nullptr, "planner_empty");
            }
            // Keep control tokens visible when checking for thinking tags so skip_control=true
            // cannot silently erase <think>/</think> when reasoning_end is empty.
            const auto raw_outline = tokenizer.decode(outline, false);
            const bool raw_has_think = reasoning_end.empty() &&
                (raw_outline.find("</think>") != std::string::npos ||
                 raw_outline.find("<think>") != std::string::npos ||
                 raw_outline.find("</thinking>") != std::string::npos ||
                 raw_outline.find("<thinking>") != std::string::npos);
            std::string outline_text;
            if (raw_has_think) {
                std::size_t after_close = 0;
                bool found_close_token = false;
                for (const std::string_view close_tag : {"</think>", "</thinking>"}) {
                    const auto id = tokenizer.find(close_tag);
                    if (id >= tokenizer.vocab_size()) continue;
                    for (std::size_t i = outline.size(); i > 0; --i) {
                        if (outline[i - 1] == id) {
                            if (!found_close_token || i > after_close) {
                                after_close = i;
                                found_close_token = true;
                            }
                            break;
                        }
                    }
                }
                if (found_close_token) {
                    const auto tail = std::span<const std::uint32_t>(outline).subspan(after_close);
                    const auto raw_tail = tokenizer.decode(tail, false);
                    const bool tail_unclosed =
                        raw_tail.find("<think>") != std::string::npos ||
                        raw_tail.find("<thinking>") != std::string::npos;
                    outline_text = tail_unclosed ? raw_tail : tokenizer.decode(tail, true);
                } else {
                    outline_text = raw_outline;
                }
            } else {
                outline_text = tokenizer.decode(outline, true);
            }
            const auto parsed = parse_outline_detail(outline_text, k);
            if (parsed.titles.empty()) {
                const std::string_view reason = parsed.declined ? "planner_declined" : "planner_parse_failed";
                log_planner(reason, raw_outline);
                return single(request, nullptr, reason);
            }
            titles = parsed.titles;
            if (spent + titles.size() > request.max_tokens) {
                log_planner("budget", raw_outline);
                return single(request, nullptr, "budget");
            }
            const auto budget = request.max_tokens - static_cast<std::uint32_t>(spent);
            const auto max_fit = budget / kMinSectionTokens;
            if (max_fit < 2) {
                log_planner("budget", raw_outline);
                return single(request, nullptr, "budget");
            }
            log_planner("ok", raw_outline);
            planned_count = titles.size();
            if (titles.size() > max_fit) titles.resize(max_fit);
            if (titles.size() > k) titles.resize(k);
            const auto count = static_cast<std::uint32_t>(titles.size());
            unit_budgets.reserve(count);
            suffix_texts.reserve(count);
            retry_seeds.reserve(count);
            for (std::uint32_t i = 0; i < count; ++i) {
                auto id = std::to_string(i + 1);
                unit_budgets.push_back(budget / count + (i < budget % count ? 1U : 0U));
                suffix_texts.push_back("\nWrite only section " + id + " (" + titles[i] +
                    "), starting with a newline and its heading. Answer directly without further reasoning.\n");
                retry_seeds.push_back(titles[i].empty() ? std::string{} : ("\n## " + titles[i] + "\n"));
            }
        }

        const auto budget = request.max_tokens - static_cast<std::uint32_t>(spent);
        Ids prefix;
        if (is_contract) {
            prefix = request.prompt;
            const std::size_t shell_cap = resolve_max_shell_bytes(max_shell_bytes, v2_plan.units.size());
            const std::string compact = "\n" + build_compact_code_contract(v2_plan, shell_cap);
            const auto compact_ids = tokenizer.encode(compact, false);
            prefix.insert(prefix.end(), compact_ids.begin(), compact_ids.end());
        } else {
            prefix = std::move(planner.prompt);
            prefix.insert(prefix.end(), thought.begin(), thought.end());
            prefix.insert(prefix.end(), outline.begin(), outline.end());
        }
        session::ParallelJob plan;
        plan.request_id = request_id.empty() ? "skeleton" : request_id;
        plan.prefix = reference(prefix);
        const auto count = static_cast<std::uint32_t>(titles.size());
        plan.policy = {budget, count};
        const auto close_reason_id = [&]() -> std::uint32_t {
            if (!is_contract || reasoning_end.empty()) return std::numeric_limits<std::uint32_t>::max();
            const auto id = tokenizer.find(reasoning_end);
            return (id < tokenizer.vocab_size() && tokenizer.token_bytes(id) == reasoning_end)
                ? id
                : std::numeric_limits<std::uint32_t>::max();
        }();
        const Ids fence_after_close = (is_contract && close_reason_id < tokenizer.vocab_size())
            ? tokenizer.encode("\n```\n", false)
            : Ids{};
        const Ids fence_plain = is_contract ? tokenizer.encode("```\n", false) : Ids{};
        const std::uint32_t contract_headroom_pct = is_contract ? configured_contract_headroom_pct() : kDefaultContractHeadroomPct;
        for (std::uint32_t i = 0; i < count; ++i) {
            auto id = std::to_string(i + 1);
            auto suffix = tokenizer.encode(suffix_texts[i], false);
            if (is_contract) {
                if (close_reason_id < tokenizer.vocab_size()) {
                    suffix.push_back(close_reason_id);
                    suffix.insert(suffix.end(), fence_after_close.begin(), fence_after_close.end());
                } else {
                    suffix.insert(suffix.end(), fence_plain.begin(), fence_plain.end());
                }
            }
            std::uint32_t limit = unit_budgets[i];
            if (suffix.empty() || prefix.size() + suffix.size() + limit > context) {
                early_branches.cancel_all();
                return single(request, nullptr, "section_context");
            }
            if (is_contract) {
                const std::uint64_t avail = context - prefix.size() - suffix.size();
                const std::uint64_t boosted =
                    (static_cast<std::uint64_t>(limit) * contract_headroom_pct + 99U) / 100U;
                limit = static_cast<std::uint32_t>(std::min<std::uint64_t>({boosted, budget, avail}));
            }
            plan.points.push_back({id, {titles[i], 1, limit, {}}, reference(suffix)});
            plan.merge.point_order.push_back(id);
        }
        session::validate_job(plan);
        const auto frontier = std::make_shared<const std::size_t>(plan.prefix.length);
        std::vector<GenerationJob> branches;
        branches.reserve(count);
        for (const auto& point : plan.points) {
            auto child = request;
            child.output.reset();
            child.ephemeral_prefix = shared_prefix;
            child.prompt = prefix;
            const auto suffix = point.suffix.tokens();
            child.prompt.insert(child.prompt.end(), suffix.begin(), suffix.end());
            child.max_tokens = point.contract.max_tokens;
            if (is_contract) {
                // CODE workers generate raw code inside a seeded fence with no thinking phase.
                child.sampling.history.reset();
            } else if (child.sampling.history) {
                child.sampling.history = child.sampling.history->fresh(child.max_tokens);
                // The shared prefix already ends reasoning. Sections generate answer text.
                if (!thought.empty()) child.sampling.history->commit(thought.back());
            }
            child.fork_frontier = frontier;
            branches.push_back(std::move(child));
        }
        if (parent.cancelled()) return;
        std::vector<GenerationJob> branch_jobs = branches;
        const std::size_t early_dispatched = early_branches.items.size();
        std::vector<std::size_t> submit_order;
        submit_order.reserve(count - early_dispatched);
        for (std::size_t i = early_dispatched; i < count; ++i) submit_order.push_back(i);
        if (plan_v2 && v2_plan.units.size() == count && submit_order.size() > 1U) {
            const auto sort_begin = (is_contract || early_dispatched > 0U)
                ? submit_order.begin()
                : submit_order.begin() + 1;
            std::stable_sort(sort_begin, submit_order.end(), [&](std::size_t a, std::size_t b) {
                return v2_plan.units[a].size > v2_plan.units[b].size;
            });
        }
        const std::size_t remaining_slots = (slots > early_dispatched) ? (slots - early_dispatched) : 0U;
        const std::size_t initial_wave = std::min<std::size_t>(submit_order.size(), remaining_slots);
        children.tickets.assign(count, {});
        std::vector<std::chrono::steady_clock::time_point> branch_start(count);
        std::vector<std::size_t> branch_tokens(count, 0);
        std::vector<double> branch_ms(count, 0.0);
        for (std::size_t i = 0; i < early_dispatched; ++i) {
            children.tickets[i] = std::move(early_branches.items[i].ticket);
            branch_start[i] = early_branches.items[i].start;
        }
        early_branches.items.clear();
        early_branches.reserved_budget = 0;
        std::size_t next_to_submit = initial_wave;
        std::size_t active = early_dispatched + initial_wave;
        unsigned refill_retries = 0;
        const auto try_refill = [&] {
            static constexpr unsigned kMaxRefillRetries = 200;
            while (next_to_submit < submit_order.size() && active < slots && !parent.cancelled()) {
                const std::size_t j = submit_order[next_to_submit];
                auto next_job = branch_jobs[j];
                auto next_ticket = dispatch_branch(j, std::move(next_job));
                if (!next_ticket) {
                    if (active == 0 && (queue.draining() || ++refill_retries >= kMaxRefillRetries))
                        throw QueueUnavailableError(queue.draining());
                    return; // Keep pending section for retry on subsequent iterations.
                }
                refill_retries = 0;
                children.tickets[j] = std::move(next_ticket);
                branch_start[j] = std::chrono::steady_clock::now();
                ++next_to_submit;
                ++active;
            }
        };
        const auto branches_start = std::chrono::steady_clock::now();
        if (initial_wave > 0U) {
            if (branch_dispatch) {
                std::size_t submitted = 0;
                for (std::size_t w = 0; w < initial_wave; ++w) {
                    if (parent.cancelled()) return;
                    const std::size_t idx = submit_order[w];
                    auto branch_ticket = branch_dispatch(idx, branch_jobs[idx]);
                    if (!branch_ticket) break;
                    children.tickets[idx] = std::move(branch_ticket);
                    branch_start[idx] = branches_start;
                    ++submitted;
                }
                if (submitted == 0U) {
                    if (early_dispatched == 0U) return single(request, nullptr, "group_submit_failed");
                    next_to_submit = 0U;
                    active = early_dispatched;
                } else if (submitted < initial_wave) {
                    next_to_submit = submitted;
                    active = early_dispatched + submitted;
                }
            } else {
                std::vector<GenerationJob> initial_jobs;
                initial_jobs.reserve(initial_wave);
                for (std::size_t w = 0; w < initial_wave; ++w)
                    initial_jobs.push_back(branch_jobs[submit_order[w]]);
                auto wave_tickets = queue.submit_group(std::move(initial_jobs));
                if (wave_tickets.empty()) {
                    if (early_dispatched == 0U) return single(request, nullptr, "group_submit_failed");
                    // Early branches are already active; defer remaining units to try_refill().
                    next_to_submit = 0U;
                    active = early_dispatched;
                } else {
                    for (std::size_t w = 0; w < initial_wave; ++w) {
                        const std::size_t idx = submit_order[w];
                        children.tickets[idx] = std::move(wave_tickets[w]);
                        branch_start[idx] = branches_start;
                    }
                }
            }
        }
        if (!is_contract && !thought.empty() && !emit(thought)) return;
        OrderedBranchStreamer stream(count, emit);
        std::vector<Ids> unit_token_buffers(is_contract ? count : 0);
        std::vector<std::string> unit_prepared(is_contract ? count : 0);
        std::vector<bool> unit_invalid(is_contract ? count : 0, false);
        stats.prompt_tokens = request.prompt.size();
        stats.finish = "stop";
        std::vector<bool> retried(count, false);
        std::vector<bool> empty_retried(count, false);
        std::vector<bool> retry_err(count, false);
        std::vector<bool> emitted(count, false);
        std::vector<Ids> pending_seed(count);
        const auto retry_branch = [&](std::size_t i, bool clear_frontier, std::string_view reason,
                                      bool required, double elapsed_ms, std::string_view finish) -> bool {
            auto retry_job = branch_jobs[i];
            Ids seed;
            if (clear_frontier) {
                retry_job.fork_frontier.reset();
                if (is_contract) {
                    static constexpr std::string_view kRetryReminder =
                        "Previous attempt was invalid. Emit ONLY this unit's code now, "
                        "with no fences, prose, or @@UNIT/@@FILE markers.\n";
                    auto retry_suffix = tokenizer.encode(suffix_texts[i] + std::string(kRetryReminder), false);
                    if (close_reason_id < tokenizer.vocab_size()) {
                        retry_suffix.push_back(close_reason_id);
                        retry_suffix.insert(retry_suffix.end(), fence_after_close.begin(), fence_after_close.end());
                    } else {
                        retry_suffix.insert(retry_suffix.end(), fence_plain.begin(), fence_plain.end());
                    }
                    if (!retry_suffix.empty() && prefix.size() + retry_suffix.size() < context) {
                        const std::uint64_t avail = context - prefix.size() - retry_suffix.size();
                        if (avail >= 16) {
                            retry_job.prompt = prefix;
                            retry_job.prompt.insert(retry_job.prompt.end(), retry_suffix.begin(), retry_suffix.end());
                            retry_job.max_tokens = static_cast<std::uint32_t>(
                                std::min<std::uint64_t>(retry_job.max_tokens, avail));
                        }
                    }
                } else if (i < retry_seeds.size() && !retry_seeds[i].empty()) {
                    auto candidate = tokenizer.encode(retry_seeds[i], false);
                    if (!candidate.empty() &&
                        retry_job.max_tokens > candidate.size() &&
                        retry_job.prompt.size() + candidate.size() + retry_job.max_tokens <= context) {
                        retry_job.prompt.insert(retry_job.prompt.end(), candidate.begin(), candidate.end());
                        retry_job.max_tokens -= static_cast<std::uint32_t>(candidate.size());
                        seed = std::move(candidate);
                    }
                }
            }
            if (retry_job.sampling.history) {
                retry_job.sampling.history = retry_job.sampling.history->fresh(retry_job.max_tokens);
                if (!thought.empty()) retry_job.sampling.history->commit(thought.back());
            }
            // Release the finished branch ticket before dispatching the replacement so any
            // PlacementLease / cluster router slot is returned immediately under slot_cap = true.
            children.tickets[i].reset();
            auto replacement = dispatch_branch(i, std::move(retry_job));
            if (!replacement) {
                if (required) throw QueueUnavailableError(queue.draining());
                return false;
            }
            log_branch_retry(plan.request_id, i, reason, elapsed_ms, finish);
            retried[i] = true;
            if (clear_frontier) {
                empty_retried[i] = true;
                pending_seed[i] = std::move(seed);
            }
            children.tickets[i] = std::move(replacement);
            branch_start[i] = std::chrono::steady_clock::now();
            return true;
        };
        static constexpr std::size_t kTailRegimeThreshold = 4;
        const std::size_t tail_threshold = count > kTailRegimeThreshold ? kTailRegimeThreshold : 1U;
        std::optional<std::chrono::steady_clock::time_point> tail_enter_time;
        const auto check_tail_enter = [&](std::chrono::steady_clock::time_point now) {
            if (!tail_enter_time && count > 1 && next_to_submit == submit_order.size() && active > 0 && active <= tail_threshold)
                tail_enter_time = now;
        };
        for (auto left = count; left && !parent.cancelled();) {
            bool waited = false;
            try_refill();
            check_tail_enter(std::chrono::steady_clock::now());
            for (std::size_t i = 0; i < count; ++i) {
                auto& ticket = children.tickets[i];
                if (!ticket) continue;
                bool done = false;
                auto ids = ticket->wait(waited ? 0ms : 5ms, done);
                waited = true;
                if (parent.cancelled()) return;
                if (done && !ticket->error().empty()) {
                    if (empty_retried[i] && !emitted[i] && branch_tokens[i] == 0) {
                        retry_err[i] = true;
                        const auto finish_time = std::chrono::steady_clock::now();
                        branch_ms[i] = std::chrono::duration<double, std::milli>(finish_time - branch_start[i]).count();
                        accumulate_branch(ticket->stats());
                        if (!is_contract && !stream.push(i, {}, true)) return;
                        ticket.reset();
                        --active;
                        --left;
                        try_refill();
                        check_tail_enter(finish_time);
                        continue;
                    }
                    if (!retried[i] && !emitted[i] && ids.empty()) {
                        const auto elapsed_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - branch_start[i]).count();
                        retry_err[i] = true;
                        retry_branch(i, false, "error", true, elapsed_ms, "error");
                        continue;
                    }
                    throw std::runtime_error(ticket->error());
                }
                ids.erase(std::find_if(ids.begin(), ids.end(), stop), ids.end());
                if (is_contract) {
                    if (!ids.empty()) {
                        emitted[i] = true;
                        branch_tokens[i] += ids.size();
                        unit_token_buffers[i].insert(unit_token_buffers[i].end(), ids.begin(), ids.end());
                    }
                    if (done) {
                        const auto child = ticket->stats();
                        const bool is_md = i < unit_files.size() && is_markdown_file(unit_files[i]);
                        const bool is_length = (child.finish == "length");
                        bool has_unclosed_think = false;
                        std::string prepared = decode_seeded_code_body(
                            tokenizer, unit_token_buffers[i], reasoning_end, is_md, has_unclosed_think, is_length);
                        bool trimmed_spillover = false;
                        if (!has_unclosed_think &&
                            prepared.find("@@") != std::string::npos) {
                            const std::string_view unit_id =
                                (i < v2_plan.units.size()) ? std::string_view(v2_plan.units[i].id) : std::string_view{};
                            const std::string_view unit_file =
                                (i < unit_files.size()) ? std::string_view(unit_files[i]) : std::string_view{};
                            auto trim = trim_length_plan_spillover(prepared, is_length, unit_id, unit_file);
                            if (trim.trimmed) {
                                const bool allow_salvage = is_length ||
                                    (!trim.same_target_marker && looks_like_code_prefix(trim.text)) ||
                                    (retried[i] && looks_like_code_prefix(trim.text));
                                if (allow_salvage) {
                                    prepared = std::move(trim.text);
                                    trimmed_spillover = true;
                                }
                            }
                        }
                        const bool has_non_ws = prepared.find_first_not_of(" \t\r\n") != std::string::npos;
                        const bool has_code_prefix = looks_like_code_prefix(prepared);
                        std::string invalid_reason;
                        const bool trivial_stub =
                            (branch_tokens[i] < 8 && prepared.find_first_of("{}();=<>[]:") == std::string::npos) ||
                            (trimmed_spillover && !has_code_prefix);
                        const bool structurally_valid =
                            !has_unclosed_think && has_non_ws && !trivial_stub &&
                            validate_code_unit(prepared, invalid_reason);
                        const bool keep_partial =
                            is_length && has_non_ws && !has_unclosed_think &&
                            (!trimmed_spillover || has_code_prefix) &&
                            prepared.find("@@FILE") == std::string::npos &&
                            prepared.find("@@UNIT") == std::string::npos;
                        const bool valid = structurally_valid || keep_partial;
                        if (!valid && !retried[i]) {
                            const auto elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - branch_start[i]).count();
                            if (retry_branch(i, true, unit_token_buffers[i].empty() ? "empty" : "invalid_code_unit",
                                             false, elapsed_ms, child.finish)) {
                                unit_token_buffers[i].clear();
                                unit_prepared[i].clear();
                                branch_tokens[i] = 0;
                                emitted[i] = false;
                                continue;
                            }
                        }
                        if (!valid) {
                            unit_invalid[i] = true;
                            unit_prepared[i].clear();
                        } else {
                            unit_prepared[i] = strip_code_fence(prepared);
                        }
                        const auto finish_time = std::chrono::steady_clock::now();
                        branch_ms[i] = std::chrono::duration<double, std::milli>(finish_time - branch_start[i]).count();
                        accumulate_branch(child);
                        if (child.finish != "stop") stats.finish = child.finish;
                        stats.sampling = child.sampling;
                        ticket.reset();
                        --active;
                        --left;
                        try_refill();
                        check_tail_enter(finish_time);
                    }
                } else {
                    if (!ids.empty()) {
                        if (!pending_seed[i].empty()) {
                            if (!stream.push(i, pending_seed[i], false)) return;
                            branch_tokens[i] += pending_seed[i].size();
                            pending_seed[i].clear();
                        }
                        emitted[i] = true;
                        branch_tokens[i] += ids.size();
                    }
                    if (done) {
                        const auto child = ticket->stats();
                        if (!emitted[i] && branch_tokens[i] == 0 && !retried[i]) {
                            const auto elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - branch_start[i]).count();
                            if (retry_branch(i, true, "empty", false, elapsed_ms, child.finish))
                                continue;
                        }
                        if (!stream.push(i, ids, true)) return;
                        const auto finish_time = std::chrono::steady_clock::now();
                        branch_ms[i] = std::chrono::duration<double, std::milli>(finish_time - branch_start[i]).count();
                        accumulate_branch(child);
                        if (child.finish != "stop") stats.finish = child.finish;
                        stats.sampling = child.sampling;
                        ticket.reset();
                        --active;
                        --left;
                        try_refill();
                        check_tail_enter(finish_time);
                    } else if (!stream.push(i, ids, false)) {
                        return;
                    }
                }
            }
            if (!waited && active == 0 && next_to_submit < submit_order.size() && !parent.cancelled())
                std::this_thread::sleep_for(5ms);
        }
        if (is_contract && !parent.cancelled()) {
            const std::string stitched = stitch_contract_plan(v2_plan, unit_prepared);
            if (!thought.empty() && !emit(thought)) return;
            const auto stitched_ids = tokenizer.encode(stitched, false);
            if (!stitched_ids.empty() && !emit(stitched_ids)) return;
        }
        const std::uint64_t request_cached_tokens = local_planner_ran
            ? planner_cached_tokens
            : branch_max_cached_tokens;
        stats.cached_tokens = std::min(request_cached_tokens, stats.prompt_tokens);
        const auto end = std::chrono::steady_clock::now();
        if (stats.generated_tokens) {
            const auto decode_start = plan_v2
                ? (planner_saw_token ? planner_first_token : planner_start)
                : first_emit;
            stats.decode_ms = std::chrono::duration<double, std::milli>(end - decode_start).count();
        }
        const auto wall_ms = std::chrono::duration<double, std::milli>(end - start).count();
        const double tail_ms = tail_enter_time
            ? std::chrono::duration<double, std::milli>(end - *tail_enter_time).count()
            : 0.0;
        const auto seconds = wall_ms / 1000.0;
        log_branches(plan.request_id, slots, planned_count, wall_ms, tail_ms, branch_tokens, branch_ms, retried, retry_err);
        if (!plan_class_name.empty())
            stats.engine_extra.emplace_back("skeleton_plan_class", std::string(plan_class_name));
        stats.engine_extra.emplace_back("skeleton_branches", std::to_string(count));
        if (early_dispatched > 0)
            stats.engine_extra.emplace_back("skeleton_early_dispatched", std::to_string(early_dispatched));
        if (planned_count > count)
            stats.engine_extra.emplace_back("skeleton_planned_branches", std::to_string(planned_count));
        stats.engine_extra.emplace_back("skeleton_planner_ms", std::to_string(planner_ms));
        if (tail_ms > 0.0)
            stats.engine_extra.emplace_back("skeleton_tail_ms", std::to_string(tail_ms));
        if (planner_cached_tokens > 0)
            stats.engine_extra.emplace_back("skeleton_planner_cached_tokens", std::to_string(planner_cached_tokens));
        if (branch_cached_tokens > 0)
            stats.engine_extra.emplace_back("skeleton_branch_cached_tokens", std::to_string(branch_cached_tokens));
        stats.engine_extra.emplace_back("effective_wall_tps",
            std::to_string(seconds > 0 ? static_cast<double>(stats.generated_tokens) / seconds : 0.0));
    };
    try {
        execute();
        children.cancel_all();
        if (parent.cancelled()) stats.finish = "cancelled";
        parent.finish(std::move(stats));
    } catch (const QueueUnavailableError& e) {
        children.cancel_all();
        stats.error_status = e.status;
        stats.error_code = e.code;
        parent.finish(std::move(stats), e.what());
    } catch (const std::exception& e) {
        children.cancel_all();
        parent.finish(std::move(stats), e.what());
    }
}

} // namespace strix::serve
