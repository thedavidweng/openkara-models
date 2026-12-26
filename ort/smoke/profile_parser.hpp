// Minimal JSON parser for the ORT session profile file.
//
// Extracted into a header so it can be unit-tested independently of the
// ORT C API (the test program does not need to link against ORT).
//
// The profile is a JSON array of objects. Each object may have:
//   "cat": "Node"            — a node kernel execution event
//   "args": { "provider": "CPUExecutionProvider", ... }
//
// summarize_profile() counts, in one pass, the top-level node events carrying
// a provider label, node events assigned to CPUExecutionProvider, and node
// events assigned to a requested provider.
//
// We do not use a full JSON parser library (the harness must stay a single
// translation unit with no external deps). Instead we scan the file with a
// small zero-copy state machine over std::string_view. This is sufficient for
// the ORT profile format, which is a flat array of flat objects.

#pragma once

#include <string_view>

namespace ort_smoke {

inline int hex_digit_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline bool valid_escaped_json_string(std::string_view text) {
    size_t pos = 0;
    while (pos < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[pos++]);
        if (c < 0x20) return false;
        if (c != '\\') continue;
        if (pos >= text.size()) return false;
        const char escape = text[pos++];
        switch (escape) {
            case '"':
            case '\\':
            case '/':
            case 'b':
            case 'f':
            case 'n':
            case 'r':
            case 't':
                break;
            case 'u': {
                if (pos + 4 > text.size()) return false;
                for (int i = 0; i < 4; ++i) {
                    if (hex_digit_value(text[pos + static_cast<size_t>(i)]) < 0) return false;
                }
                pos += 4;
                break;
            }
            default:
                return false;
        }
    }
    return true;
}

// A very small, zero-allocation JSON tokenizer sufficient for parsing the
// ORT profile. String and number token text is a view into the input; skipped
// values, keys, numbers, and keywords never allocate on the heap.
struct JsonTok {
    enum class Type { String, Number, LBrace, RBrace, LBracket, RBracket, Comma, Colon, True, False, Null, End, Invalid };
    Type type;
    std::string_view text;
    bool escaped = false;
};

class JsonLexer {
public:
    explicit JsonLexer(std::string_view s) : s_(s), pos_(0) {}

    JsonTok next() {
        skip_ws();
        if (pos_ >= s_.size()) return {JsonTok::Type::End, {}};
        const char c = s_[pos_];
        switch (c) {
            case '{': ++pos_; return {JsonTok::Type::LBrace, {}};
            case '}': ++pos_; return {JsonTok::Type::RBrace, {}};
            case '[': ++pos_; return {JsonTok::Type::LBracket, {}};
            case ']': ++pos_; return {JsonTok::Type::RBracket, {}};
            case ',': ++pos_; return {JsonTok::Type::Comma, {}};
            case ':': ++pos_; return {JsonTok::Type::Colon, {}};
            case '"': return read_string();
            case 't': return read_keyword("true", JsonTok::Type::True);
            case 'f': return read_keyword("false", JsonTok::Type::False);
            case 'n': return read_keyword("null", JsonTok::Type::Null);
            default:
                if (c == '-' || (c >= '0' && c <= '9')) return read_number();
                ++pos_;
                return {JsonTok::Type::Invalid, s_.substr(pos_ - 1, 1)};
        }
    }

    // Skip the remainder of an object or array whose opening token has just
    // been read. This validating scanner is used only for values the profile
    // summary ignores, so it avoids materializing every nested token. The
    // fixed-size nesting stack is storage-local and never touches the heap.
    bool skip_container_body(JsonTok::Type opening_type) {
        enum class SkipState : unsigned char {
            ObjectKeyOrEnd,
            ObjectKey,
            ObjectColon,
            ObjectValue,
            ArrayValueOrEnd,
            ArrayValue,
            AfterValue,
        };
        struct SkipFrame {
            char opening;
            SkipState state;
        };

        SkipFrame frames[1024];
        size_t depth = 1;
        frames[0] = {
            opening_type == JsonTok::Type::LBrace ? '{' : '[',
            opening_type == JsonTok::Type::LBrace ? SkipState::ObjectKeyOrEnd : SkipState::ArrayValueOrEnd,
        };

        auto scan_value = [this, &frames, &depth](SkipFrame& frame) {
            skip_ws();
            if (pos_ >= s_.size()) return false;
            const char c = s_[pos_];
            if (c == '{' || c == '[') {
                ++pos_;
                if (depth == sizeof(frames) / sizeof(frames[0])) return false;
                frames[depth++] = {
                    c,
                    c == '{' ? SkipState::ObjectKeyOrEnd : SkipState::ArrayValueOrEnd,
                };
                return true;
            }
            bool valid = false;
            if (c == '"') {
                valid = scan_string_literal();
            } else if (c == '-' || (c >= '0' && c <= '9')) {
                valid = scan_number_literal();
            } else if (c == 't') {
                valid = consume_keyword("true");
            } else if (c == 'f') {
                valid = consume_keyword("false");
            } else if (c == 'n') {
                valid = consume_keyword("null");
            }
            if (!valid) return false;
            frame.state = SkipState::AfterValue;
            return true;
        };

        auto close_container = [this, &frames, &depth](SkipFrame& frame, char c, bool& done) {
            const char expected = frame.opening == '{' ? '}' : ']';
            if (c != expected) return false;
            ++pos_;
            --depth;
            if (depth == 0) {
                done = true;
            } else {
                frames[depth - 1].state = SkipState::AfterValue;
            }
            return true;
        };

        while (true) {
            skip_ws();
            if (pos_ >= s_.size()) return false;
            SkipFrame& frame = frames[depth - 1];
            const char c = s_[pos_];
            bool done = false;
            switch (frame.state) {
                case SkipState::ObjectKeyOrEnd:
                    if (c == '}') {
                        if (!close_container(frame, c, done)) return false;
                        if (done) return true;
                        continue;
                    }
                    if (c != '"' || !scan_string_literal()) return false;
                    frame.state = SkipState::ObjectColon;
                    break;
                case SkipState::ObjectKey:
                    if (c != '"' || !scan_string_literal()) return false;
                    frame.state = SkipState::ObjectColon;
                    break;
                case SkipState::ObjectColon:
                    if (c != ':') return false;
                    ++pos_;
                    frame.state = SkipState::ObjectValue;
                    break;
                case SkipState::ObjectValue:
                case SkipState::ArrayValue:
                    if (!scan_value(frame)) return false;
                    break;
                case SkipState::ArrayValueOrEnd:
                    if (c == ']') {
                        if (!close_container(frame, c, done)) return false;
                        if (done) return true;
                        continue;
                    }
                    if (!scan_value(frame)) return false;
                    break;
                case SkipState::AfterValue:
                    if (c == ',') {
                        ++pos_;
                        frame.state = frame.opening == '{' ? SkipState::ObjectKey : SkipState::ArrayValue;
                    } else if (c == '}' || c == ']') {
                        if (!close_container(frame, c, done)) return false;
                        if (done) return true;
                    } else {
                        return false;
                    }
                    break;
            }
        }
    }

private:
    bool scan_string_literal(bool* escaped_out = nullptr) {
        // Assumes s_[pos_] == '"' and validates JSON string escapes while
        // leaving the input untouched.
        ++pos_;
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20) return false;
            if (c != '\\') continue;
            if (escaped_out) *escaped_out = true;
            if (pos_ >= s_.size()) return false;
            const char escape = s_[pos_++];
            switch (escape) {
                case '"':
                case '\\':
                case '/':
                case 'b':
                case 'f':
                case 'n':
                case 'r':
                case 't':
                    break;
                case 'u': {
                    if (pos_ + 4 > s_.size()) return false;
                    for (int i = 0; i < 4; ++i) {
                        if (hex_digit_value(s_[pos_ + static_cast<size_t>(i)]) < 0) return false;
                    }
                    pos_ += 4;
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    }

    bool scan_number_literal() {
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) return false;
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            do {
                ++pos_;
            } while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9');
        } else {
            return false;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
            do {
                ++pos_;
            } while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9');
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
            do {
                ++pos_;
            } while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9');
        }
        return true;
    }

    bool consume_keyword(std::string_view keyword) {
        if (pos_ + keyword.size() > s_.size() || s_.substr(pos_, keyword.size()) != keyword) return false;
        pos_ += keyword.size();
        return true;
    }

    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    JsonTok read_string() {
        // Assumes s_[pos_] == '"'. The returned view excludes the quotes and
        // keeps escape sequences in place; json_string_equals decodes them
        // lazily while comparing, so no unescaped copy is ever materialized.
        ++pos_;
        const size_t start = pos_;
        bool escaped = false;
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"' || c < 0x20) {
                if (c != '"') {
                    return {JsonTok::Type::Invalid, s_.substr(start, pos_ - start), escaped};
                }
                const std::string_view text = s_.substr(start, pos_ - start - 1);
                if (escaped && !valid_escaped_json_string(text)) {
                    return {JsonTok::Type::Invalid, text, true};
                }
                return {JsonTok::Type::String, text, escaped};
            }
            if (c == '\\') {
                escaped = true;
                if (pos_ >= s_.size()) break;
                ++pos_;
            }
        }
        return {JsonTok::Type::Invalid, s_.substr(start, pos_ - start), escaped};
    }

    JsonTok read_number() {
        const size_t start = pos_;
        if (!scan_number_literal()) {
            return {JsonTok::Type::Invalid, s_.substr(start, pos_ - start)};
        }
        return {JsonTok::Type::Number, s_.substr(start, pos_ - start)};
    }

    JsonTok read_keyword(const char* kw, JsonTok::Type t) {
        const std::string_view keyword(kw);
        if (pos_ + keyword.size() <= s_.size() && s_.substr(pos_, keyword.size()) == keyword) {
            const size_t start = pos_;
            pos_ += keyword.size();
            return {t, s_.substr(start, keyword.size())};
        }
        ++pos_;
        return {JsonTok::Type::Invalid, s_.substr(pos_ - 1, 1)};
    }

    std::string_view s_;
    size_t pos_;
};

// Compare a JSON string token with an expected ASCII string. Escape sequences
// are decoded one byte at a time only for the comparison; no unescaped string
// is allocated. Unicode escapes above ASCII cannot match the ASCII keys and
// provider names this parser looks for.
inline bool json_string_equals(std::string_view text, bool escaped, std::string_view expected) {
    if (!escaped) return text == expected;
    size_t input_pos = 0;
    size_t expected_pos = 0;
    while (input_pos < text.size() && expected_pos < expected.size()) {
        char decoded = text[input_pos++];
        if (decoded == '\\') {
            if (input_pos >= text.size()) return false;
            const char escape = text[input_pos++];
            switch (escape) {
                case '"': decoded = '"'; break;
                case '\\': decoded = '\\'; break;
                case '/': decoded = '/'; break;
                case 'n': decoded = '\n'; break;
                case 'r': decoded = '\r'; break;
                case 't': decoded = '\t'; break;
                case 'b': decoded = '\b'; break;
                case 'f': decoded = '\f'; break;
                case 'u': {
                    if (input_pos + 4 > text.size()) return false;
                    int codepoint = 0;
                    for (int i = 0; i < 4; ++i) {
                        const int digit = hex_digit_value(text[input_pos + static_cast<size_t>(i)]);
                        if (digit < 0) return false;
                        codepoint = codepoint * 16 + digit;
                    }
                    input_pos += 4;
                    if (codepoint > 0x7f) return false;
                    decoded = static_cast<char>(codepoint);
                    break;
                }
                default: return false;
            }
        }
        if (decoded != expected[expected_pos++]) return false;
    }
    return input_pos == text.size() && expected_pos == expected.size();
}

inline bool json_token_equals(const JsonTok& tok, std::string_view expected) {
    return tok.type == JsonTok::Type::String && json_string_equals(tok.text, tok.escaped, expected);
}

// Skip one JSON value starting from the given token (which has already been
// read). Container contents are scanned structurally without materializing
// their tokens or allocating parser state on the heap.
inline bool skip_value(JsonLexer& lex, const JsonTok& tok) {
    if (tok.type == JsonTok::Type::String || tok.type == JsonTok::Type::Number ||
        tok.type == JsonTok::Type::True || tok.type == JsonTok::Type::False ||
        tok.type == JsonTok::Type::Null) {
        return true;
    }
    if (tok.type == JsonTok::Type::LBrace || tok.type == JsonTok::Type::LBracket) {
        return lex.skip_container_body(tok.type);
    }
    return false;
}

struct ProfileCounts {
    int total_nodes = -1;
    int cpu_nodes = -1;
    int provider_nodes = -1;
    bool valid = false;
};

// Parse the ORT profile JSON once and count provider-labelled node events.
// provider_filter selects the additional provider_nodes count; nullptr makes
// provider_nodes identical to total_nodes. On parse error all counts are -1
// and valid is false.
inline ProfileCounts summarize_profile(std::string_view profile_json, const char* provider_filter) {
    ProfileCounts result;
    auto invalid = [&result]() {
        result.total_nodes = -1;
        result.cpu_nodes = -1;
        result.provider_nodes = -1;
        result.valid = false;
        return result;
    };

    int total_nodes = 0;
    int cpu_nodes = 0;
    int provider_nodes = 0;
    const std::string_view requested_provider = provider_filter == nullptr ? std::string_view() : std::string_view(provider_filter);

    JsonLexer lex(profile_json);
    JsonTok tok = lex.next();
    if (tok.type != JsonTok::Type::LBracket) return invalid();

    while (true) {
        tok = lex.next();
        if (tok.type == JsonTok::Type::End || tok.type == JsonTok::Type::Invalid) return invalid();
        if (tok.type == JsonTok::Type::RBracket) break;
        if (tok.type == JsonTok::Type::Comma) continue;
        if (tok.type != JsonTok::Type::LBrace) return invalid();

        bool is_node = false;
        bool have_provider = false;
        bool provider_escaped = false;
        std::string_view provider_text;
        bool object_closed = false;
        while (!object_closed) {
            tok = lex.next();
            if (tok.type == JsonTok::Type::End || tok.type == JsonTok::Type::Invalid) return invalid();
            if (tok.type == JsonTok::Type::RBrace) {
                object_closed = true;
                continue;
            }
            if (tok.type == JsonTok::Type::Comma) continue;
            if (tok.type != JsonTok::Type::String) return invalid();
            const JsonTok key = tok;
            if (lex.next().type != JsonTok::Type::Colon) return invalid();
            tok = lex.next();
            if (json_token_equals(key, "cat")) {
                is_node = json_token_equals(tok, "Node");
                if (tok.type != JsonTok::Type::String && !skip_value(lex, tok)) return invalid();
            } else if (json_token_equals(key, "args")) {
                if (tok.type != JsonTok::Type::LBrace) {
                    if (!skip_value(lex, tok)) return invalid();
                    continue;
                }
                bool args_closed = false;
                while (!args_closed) {
                    tok = lex.next();
                    if (tok.type == JsonTok::Type::End || tok.type == JsonTok::Type::Invalid) return invalid();
                    if (tok.type == JsonTok::Type::RBrace) {
                        args_closed = true;
                        continue;
                    }
                    if (tok.type == JsonTok::Type::Comma) continue;
                    if (tok.type != JsonTok::Type::String) return invalid();
                    const JsonTok args_key = tok;
                    if (lex.next().type != JsonTok::Type::Colon) return invalid();
                    tok = lex.next();
                    if (json_token_equals(args_key, "provider")) {
                        if (tok.type == JsonTok::Type::String) {
                            provider_text = tok.text;
                            provider_escaped = tok.escaped;
                            have_provider = true;
                        } else {
                            have_provider = false;
                            if (!skip_value(lex, tok)) return invalid();
                        }
                    } else if (!skip_value(lex, tok)) {
                        return invalid();
                    }
                }
            } else if (!skip_value(lex, tok)) {
                return invalid();
            }
        }

        if (is_node && have_provider) {
            ++total_nodes;
            if (json_string_equals(provider_text, provider_escaped, "CPUExecutionProvider")) ++cpu_nodes;
            if (provider_filter == nullptr || json_string_equals(provider_text, provider_escaped, requested_provider)) ++provider_nodes;
        }
    }

    if (lex.next().type != JsonTok::Type::End) return invalid();
    result.total_nodes = total_nodes;
    result.cpu_nodes = cpu_nodes;
    result.provider_nodes = provider_nodes;
    result.valid = true;
    return result;
}

inline int count_nodes(std::string_view profile_json, const char* provider_filter) {
    const ProfileCounts counts = summarize_profile(profile_json, provider_filter);
    return counts.valid ? counts.provider_nodes : -1;
}

inline int count_cpu_nodes(std::string_view profile_json) {
    const ProfileCounts counts = summarize_profile(profile_json, "CPUExecutionProvider");
    return counts.valid ? counts.cpu_nodes : -1;
}

inline int count_total_nodes(std::string_view profile_json) {
    const ProfileCounts counts = summarize_profile(profile_json, nullptr);
    return counts.valid ? counts.total_nodes : -1;
}

}  // namespace ort_smoke
