// Unit tests for df::Subset, df::RangeSubset, df::IndexSubset, the
// construction helpers, and df::assert_subset.
//
// Build and run: make -C src/lexis/df/tests

#include "../df.hpp"
#include "harness.hpp"

#include <array>
#include <limits>
#include <span>
#include <vector>

// ---------------------------------------------------------------------------
// Compile-time tests
// ---------------------------------------------------------------------------

static_assert(df::Subset<df::RangeSubset>);
static_assert(df::Subset<df::IndexSubset>);
static_assert(!df::Subset<int>);

// A user-defined form satisfies the concept by providing size() and [].
struct EveryOtherRow {
  std::size_t n;
  std::size_t size() const { return (n + 1) / 2; }
  std::size_t operator[](std::size_t i) const { return 2 * i; }
};
static_assert(df::Subset<EveryOtherRow>);

// Construction helpers pick the right form.
static_assert(std::same_as<decltype(df::make_subset(std::span<const int>{})), df::IndexSubset>);
static_assert(std::same_as<decltype(df::make_subset(1, 3)), df::RangeSubset>);
static_assert(std::same_as<decltype(df::full_subset(5)), df::RangeSubset>);

// RangeSubset is usable in constant expressions.
static_assert(df::make_subset(2, 5).size() == 3);
static_assert(df::make_subset(2, 5)[0] == 2);
static_assert(df::make_subset(2, 5)[2] == 4);
static_assert(df::full_subset(4).size() == 4);
static_assert(df::RangeSubset{}.size() == 0);

// ---------------------------------------------------------------------------
// Runtime tests
// ---------------------------------------------------------------------------

static void test_range_subset() {
  const auto s = df::make_subset(2, 5);
  CHECK(s.size() == 3);
  CHECK(s[0] == 2 && s[1] == 3 && s[2] == 4);
  CHECK(s.begin_row() == 2 && s.end_row() == 5);

  const auto empty = df::make_subset(3, 3);
  CHECK(empty.size() == 0);

  CHECK(throws_invalid_argument_with(
    [] { (void)df::make_subset(5, 2); },
    {"begin (5) > end (2)"}
  ));
}

static void test_index_subset() {
  const std::vector<int> idx{4, 0, 2, 2};
  const auto s = df::make_subset(idx);  // from a vector via std::span
  CHECK(s.size() == 4);
  CHECK(s[0] == 4 && s[1] == 0 && s[2] == 2 && s[3] == 2);
  CHECK(s.indices().data() == idx.data());  // non-owning, no copy

  const std::array<int, 2> arr{1, 3};
  const auto s2 = df::make_subset(arr);
  CHECK(s2.size() == 2 && s2[1] == 3);

  CHECK(df::IndexSubset{}.size() == 0);
}

static void test_full_subset() {
  const std::vector<float> column(7);
  const auto s = df::full_subset(column);
  CHECK(s.size() == 7);
  CHECK(s[0] == 0 && s[6] == 6);

  const std::vector<int> empty_column;
  CHECK(df::full_subset(empty_column).size() == 0);
}

static void test_assert_subset() {
  // Range form.
  CHECK(does_not_throw([] { df::assert_subset(df::make_subset(2, 5), 5); }));
  CHECK(does_not_throw([] { df::assert_subset(df::full_subset(5), 5); }));
  CHECK(does_not_throw([] { df::assert_subset(df::make_subset(9, 9), 5); }));
  CHECK(throws_invalid_argument_with(
    [] { df::assert_subset(df::make_subset(2, 6), 5, "last_rows"); },
    {"`last_rows`", "row index 5", "position 3", "[0, 5)"}
  ));

  // Index form.
  const std::vector<int> ok{4, 0, 2, 2};
  CHECK(does_not_throw([&] { df::assert_subset(df::make_subset(ok), 5); }));

  const std::vector<int> too_big{0, 5, 1};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_subset(df::make_subset(too_big), 5); },
    {"row index 5", "position 1"}
  ));

  // Negative indices, including R's NA_integer_ (INT_MIN).
  const std::vector<int> negative{0, 1, -1};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_subset(df::make_subset(negative), 5); },
    {"row index -1", "position 2"}
  ));
  const std::vector<int> na{std::numeric_limits<int>::min()};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_subset(df::make_subset(na), 5); },
    {"row index -2147483648", "position 0"}
  ));

  // User-defined form goes through the generic path.
  CHECK(does_not_throw([] { df::assert_subset(EveryOtherRow{5}, 5); }));
  CHECK(throws_invalid_argument_with(
    [] { df::assert_subset(EveryOtherRow{5}, 4); },
    {"row index 4", "position 2"}
  ));
}

int main() {
  test_range_subset();
  test_index_subset();
  test_full_subset();
  test_assert_subset();
  return report();
}
