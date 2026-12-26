// Unit tests for the ORT profile JSON parser (ort/smoke/profile_parser.hpp).
//
// This is a standalone C++ program that does not link against ORT. It is
// compiled and run by tests/test_profile_parser.py.
//
// Each test prints "PASS" or "FAIL: <reason>" to stdout and returns 0 on
// success, non-zero on failure.

#include <cstdio>
#include <string>
#include <string_view>
#include "profile_parser.hpp"

using ort_smoke::count_cpu_nodes;
using ort_smoke::count_nodes;
using ort_smoke::count_total_nodes;
using ort_smoke::summarize_profile;

static int failures = 0;

void check_eq(int actual, int expected, const char* name) {
    if (actual != expected) {
        printf("FAIL: %s: expected %d, got %d\n", name, expected, actual);
        ++failures;
    } else {
        printf("PASS: %s\n", name);
    }
}

void check_true(bool value, const char* name) {
    if (!value) {
        printf("FAIL: %s\n", name);
        ++failures;
    } else {
        printf("PASS: %s\n", name);
    }
}

int main() {
    // Empty array.
    check_eq(count_cpu_nodes("[]"), 0, "empty_array");

    // No node events.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Session","name":"model_loading","args":{}}])"),
        0, "no_node_events");

    // One CPU node.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","name":"n0","args":{"provider":"CPUExecutionProvider","op_name":"Conv"}}])"),
        1, "one_cpu_node");

    // One non-CPU node (CoreML).
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","name":"n0","args":{"provider":"CoreMLExecutionProvider"}}])"),
        0, "one_coreml_node");

    // Mixed: 2 CPU + 1 CoreML.
    check_eq(count_cpu_nodes(
        R"([
            {"cat":"Node","name":"n0","args":{"provider":"CoreMLExecutionProvider"}},
            {"cat":"Node","name":"n1","args":{"provider":"CPUExecutionProvider"}},
            {"cat":"Session","name":"session_initialization","args":{}},
            {"cat":"Node","name":"n2","args":{"provider":"CPUExecutionProvider"}}
        ])"),
        2, "mixed_cpu_and_coreml");


    // Count all provider-labelled node events.
    check_eq(count_total_nodes(
        R"([{"cat":"Node","args":{"provider":"CPUExecutionProvider"}},
             {"cat":"Node","args":{"provider":"CoreMLExecutionProvider"}}])"),
        2, "total_node_count");

    // Count a requested accelerated provider.
    check_eq(count_nodes(
        R"([{"cat":"Node","args":{"provider":"CPUExecutionProvider"}},
             {"cat":"Node","args":{"provider":"CoreMLExecutionProvider"}}])",
        "CoreMLExecutionProvider"),
        1, "requested_provider_count");

    // The single-pass summary agrees with each compatibility wrapper.
    const std::string_view mixed_profile = R"([
        {"cat":"Node","args":{"provider":"CPUExecutionProvider"}},
        {"cat":"Node","args":{"provider":"CoreMLExecutionProvider"}},
        {"cat":"Node","args":{"provider":"CPUExecutionProvider"}},
        {"cat":"Session","args":{}}
    ])";
    const ort_smoke::ProfileCounts mixed_counts = summarize_profile(
        mixed_profile, "CoreMLExecutionProvider");
    check_true(mixed_counts.valid, "summary_valid");
    check_eq(mixed_counts.total_nodes, 3, "summary_total_nodes");
    check_eq(mixed_counts.cpu_nodes, 2, "summary_cpu_nodes");
    check_eq(mixed_counts.provider_nodes, 1, "summary_provider_nodes");
    check_eq(count_total_nodes(mixed_profile), mixed_counts.total_nodes,
             "wrapper_total_matches_summary");
    check_eq(count_cpu_nodes(mixed_profile), mixed_counts.cpu_nodes,
             "wrapper_cpu_matches_summary");
    check_eq(count_nodes(mixed_profile, "CoreMLExecutionProvider"),
             mixed_counts.provider_nodes, "wrapper_provider_matches_summary");

    // Node with no provider field — should not count.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","name":"n0","args":{"op_name":"Conv"}}])"),
        0, "node_no_provider");

    // Node with empty args — should not count.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","name":"n0","args":{}}])"),
        0, "node_empty_args");

    // Nested args values (arrays/objects) should be skipped correctly.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","name":"n0","args":{"provider":"CPUExecutionProvider","input_type_shape":[{"float":[1,3,224,224]}],"thread_scheduling_stats":{"main_thread":{"thread_pool_name":"pool-1"}}}}])"),
        1, "nested_args_values");

    // Scalar values in unknown fields are skipped without copying them.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","args":{"provider":"CPUExecutionProvider"},"flags":[true,false,null,-1.25e+7],"precision":0.5}])"),
        1, "skipped_scalar_values");

    // Unicode escapes in keys and ASCII provider values are compared without
    // materializing an unescaped string.
    check_eq(count_cpu_nodes(
        R"([{"\u0063at":"Node","args":{"provider":"CPUExecutionProvider"}},
             {"cat":"Node","args":{"provider":"\u0043PUExecutionProvider"}}])"),
        2, "unicode_escaped_key_and_provider");

    // Escaped quotes and backslashes do not terminate strings early.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","args":{"provider":"CPUExecutionProvider","note":"a\"b\\c"},"other":"}]}"}])"),
        1, "escaped_string_contents");

    // ORT 1.27 writes node names verbatim; an unknown escape in an ignored
    // event name must not discard otherwise usable provider counts.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","name":"decoder\projection","args":{"provider":"CPUExecutionProvider"}}])"),
        1, "legacy_ort_backslash_in_ignored_name");

    // Realistic ORT profile excerpt.
    check_eq(count_cpu_nodes(
        R"([
            {"cat":"Session","name":"model_loading_array","dur":49,"args":{}},
            {"cat":"Session","name":"session_initialization","dur":183,"args":{}},
            {"cat":"Node","name":"n0_kernel_time","dur":1058,"args":{"provider":"CPUExecutionProvider","op_name":"Conv","node_index":0}},
            {"cat":"Node","name":"n1_kernel_time","dur":1048,"args":{"provider":"CPUExecutionProvider","op_name":"PRelu","node_index":1}},
            {"cat":"Node","name":"n3_kernel_time","dur":428,"args":{"provider":"CPUExecutionProvider","op_name":"ReduceMax","node_index":3}}
        ])"),
        3, "realistic_profile");

    // Token text is a view into the input rather than a heap copy.
    std::string token_source = R"("cat" 123)";
    ort_smoke::JsonLexer lex(token_source);
    const ort_smoke::JsonTok string_token = lex.next();
    check_true(string_token.type == ort_smoke::JsonTok::Type::String,
               "lexer_string_type");
    check_true(string_token.text.data() == token_source.data() + 1,
               "lexer_zero_copy_string_view");
    const ort_smoke::JsonTok number_token = lex.next();
    check_true(number_token.type == ort_smoke::JsonTok::Type::Number,
               "lexer_number_type");
    check_true(number_token.text.data() >= token_source.data() &&
               number_token.text.data() < token_source.data() + token_source.size(),
               "lexer_zero_copy_number_view");

    // Invalid JSON (not an array) — should return -1.
    check_eq(count_cpu_nodes("{}"), -1, "not_array");

    // Empty string — should return -1.
    check_eq(count_cpu_nodes(""), -1, "empty_string");

    // Truncated JSON — should return -1.
    check_eq(count_cpu_nodes("[{\"cat\":\"Node\""), -1, "truncated");

    // Trailing non-whitespace after the top-level array — should return -1.
    check_eq(count_cpu_nodes("[] garbage"), -1, "trailing_garbage");

    // Mismatched nesting inside a skipped object — should return -1.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","args":{"provider":"CPUExecutionProvider"},"x":{"a":[1,2}}])"),
        -1, "mismatched_skipped_nesting");

    // Malformed values inside skipped objects — should return -1.
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","args":{"provider":"CPUExecutionProvider"},"x":{"a":@}}])"),
        -1, "invalid_skipped_value");
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","args":{"provider":"CPUExecutionProvider"},"x":[1,]}])"),
        -1, "trailing_comma_in_skipped_array");
    check_eq(count_cpu_nodes(
        R"([{"cat":"Node","args":{"provider":"CPUExecutionProvider"},"x":{"a":"\q"}}])"),
        -1, "invalid_escape_in_skipped_string");

    if (failures == 0) {
        printf("ALL PASS\n");
        return 0;
    }
    printf("%d FAILURE(S)\n", failures);
    return 1;
}
