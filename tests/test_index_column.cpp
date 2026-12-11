// Unit tests for df::IndexColumn and df::assert_index_column.
//
// Build and run (from the repository root): make -C tests

#include "../df.hpp"
#include "harness.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <list>
#include <span>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Compile-time tests
// ---------------------------------------------------------------------------

static_assert(df::IndexColumn<std::vector<int>>);
static_assert(df::IndexColumn<std::vector<long>>);
static_assert(df::IndexColumn<std::vector<std::size_t>>);
static_assert(df::IndexColumn<std::vector<std::int8_t>>);
static_assert(df::IndexColumn<std::span<const int>>);
static_assert(df::IndexColumn<std::array<int, 3>>);
static_assert(df::IndexColumn<const std::vector<int>>);

static_assert(!df::IndexColumn<std::vector<double>>);  // not integral
static_assert(!df::IndexColumn<std::vector<float>>);
static_assert(!df::IndexColumn<std::vector<bool>>);    // logical, not index
static_assert(!df::IndexColumn<std::list<int>>);       // not random access
static_assert(!df::IndexColumn<int>);                  // not a range

// An integer column satisfies both concepts; a floating-point one only
// ValueColumn.
static_assert(df::IndexColumn<std::vector<int>> && df::ValueColumn<std::vector<int>>);
static_assert(!df::IndexColumn<std::vector<double>> && df::ValueColumn<std::vector<double>>);

// Views of integer columns are IndexColumns too.
static_assert(df::IndexColumn<decltype(df::view(std::declval<std::vector<int>&>(),
                                                df::RangeSubset{}))>);

// ---------------------------------------------------------------------------
// Runtime tests
// ---------------------------------------------------------------------------

static void test_range() {
  const std::vector<int> ok{0, 4, 2, 2, 1};
  CHECK(does_not_throw([&] { df::assert_index_column(ok, 5); }));

  const std::vector<int> empty;
  CHECK(does_not_throw([&] { df::assert_index_column(empty, 0); }));

  // Too large: n itself is outside [0, n).
  const std::vector<int> too_big{0, 1, 5, 7};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(too_big, 5, "stratum"); },
    {"`stratum`", "value 5", "row index 2", "[0, 5)"}
  ));

  // Negative, including R's NA_integer_ (INT_MIN).
  const std::vector<int> negative{0, -1};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(negative, 5); },
    {"value -1", "row index 1"}
  ));
  const std::vector<int> na{std::numeric_limits<int>::min()};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(na, 5, "lex_Cst"); },
    {"`lex_Cst`", "value -2147483648", "row index 0"}
  ));

  // n == 0: no value is valid.
  const std::vector<int> zero{0};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(zero, 0); },
    {"value 0", "[0, 0)"}
  ));

  // Unsigned and small element types compare and print correctly.
  const std::vector<std::size_t> big{0, std::numeric_limits<std::size_t>::max()};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(big, 5); },
    {"row index 1"}
  ));
  const std::vector<std::int8_t> small{1, -3};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(small, 5); },
    {"value -3", "row index 1"}
  ));
  const std::vector<std::uint8_t> bytes{0, 200};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(bytes, 100); },
    {"value 200", "row index 1"}
  ));
}

static void test_sorted() {
  const std::vector<int> sorted{0, 0, 1, 3, 3, 4};
  CHECK(does_not_throw([&] {
    df::assert_index_column(sorted, 5, "", {.sorted = true});
  }));

  const std::vector<int> unsorted{0, 2, 1, 3};
  CHECK(does_not_throw([&] { df::assert_index_column(unsorted, 5); }));
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(unsorted, 5, "merge_stratum", {.sorted = true}); },
    {"`merge_stratum`", "not sorted", "value 1", "row index 2", "previous value 2"}
  ));
}

static void test_unique() {
  const std::vector<int> unique{4, 0, 2, 1};
  CHECK(does_not_throw([&] {
    df::assert_index_column(unique, 5, "", {.unique = true});
  }));

  const std::vector<int> dup{4, 0, 2, 0, 2};
  CHECK(does_not_throw([&] { df::assert_index_column(dup, 5); }));
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(dup, 5, "idx", {.unique = true}); },
    {"`idx`", "duplicate value 0", "row index 3", "first seen at row index 1"}
  ));

  // Sorted and unique: strictly increasing.
  const std::vector<int> strictly{0, 1, 3, 4};
  CHECK(does_not_throw([&] {
    df::assert_index_column(strictly, 5, "", {.sorted = true, .unique = true});
  }));
  const std::vector<int> ties{0, 1, 1, 4};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(ties, 5, "", {.sorted = true, .unique = true}); },
    {"duplicate value 1", "row index 2", "first seen at row index 1"}
  ));

  // The range check comes first for each row.
  const std::vector<int> bad_then_dup{0, 9, 0};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(bad_then_dup, 5, "", {.unique = true}); },
    {"value 9", "row index 1", "outside"}
  ));
}

static void test_views_and_columns() {
  // On a view: indices are relative to the view.
  const std::vector<int> x{9, 0, 1, 9};
  CHECK(does_not_throw([&] {
    df::assert_index_column(df::view(x, df::make_subset(1, 3)), 5);
  }));
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(df::view(x, df::make_subset(1, 4)), 5); },
    {"value 9", "row index 2"}
  ));

  // On a Column: the column's name is used.
  const std::vector<int> s{0, 2, 7};
  CHECK(does_not_throw([&] { df::assert_index_column(df::Column("stratum", s), 8); }));
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(df::Column("stratum", s), 5); },
    {"`stratum`", "value 7", "row index 2"}
  ));
  CHECK(does_not_throw([&] {
    df::assert_index_column(df::Column("stratum", s), 8, {.sorted = true, .unique = true});
  }));
  const std::vector<int> u{1, 0};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(df::Column("u", u), 8, {.sorted = true}); },
    {"`u`", "not sorted"}
  ));

  // A double Column is refused.
  const std::vector<double> d{0.0, 1.0};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_index_column(df::Column("ts_fut", d), 5); },
    {"`ts_fut`", "non-integer"}
  ));
}

int main() {
  test_range();
  test_sorted();
  test_unique();
  test_views_and_columns();
  return report();
}
