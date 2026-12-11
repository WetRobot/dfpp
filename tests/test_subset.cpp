// Unit tests for df::Subset, its forms df::RangeSubset and df::IndexSubset,
// the construction helpers, and df::assert_subset.
//
// Build and run (from the repository root): make -C tests

#include "../df.hpp"
#include "harness.hpp"

#include <array>
#include <limits>
#include <span>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Compile-time tests
// ---------------------------------------------------------------------------

// The concrete forms are a closed set.
static_assert(df::SubsetForm<df::RangeSubset>);
static_assert(df::SubsetForm<df::IndexSubset>);
static_assert(df::SubsetForm<const df::RangeSubset&>);
static_assert(!df::SubsetForm<df::Subset>);
static_assert(!df::SubsetForm<std::vector<int>>);
static_assert(!df::SubsetForm<int>);

// Forms convert implicitly to Subset; index containers do not (they must go
// through make_subset or the explicit constructor, which do not copy).
static_assert(std::convertible_to<df::RangeSubset, df::Subset>);
static_assert(std::convertible_to<df::IndexSubset, df::Subset>);
static_assert(!std::convertible_to<std::vector<int>, df::Subset>);
static_assert(!std::convertible_to<std::span<const int>, df::Subset>);
static_assert(std::constructible_from<df::Subset, std::span<const int>>);
static_assert(std::copyable<df::Subset>);

// Construction helpers return a Subset.
static_assert(std::same_as<decltype(df::make_subset(std::span<const int>{})), df::Subset>);
static_assert(std::same_as<decltype(df::make_subset(1, 3)), df::Subset>);
static_assert(std::same_as<decltype(df::full_subset(5)), df::Subset>);

// Usable in constant expressions.
static_assert(df::make_subset(2, 5).size() == 3);
static_assert(df::make_subset(2, 5)[0] == 2);
static_assert(df::make_subset(2, 5)[2] == 4);
static_assert(df::full_subset(4).size() == 4);
static_assert(df::Subset{}.size() == 0);
static_assert(df::RangeSubset(2, 5)[1] == 3);

// ---------------------------------------------------------------------------
// Runtime tests
// ---------------------------------------------------------------------------

static void test_range_form() {
  const auto s = df::make_subset(2, 5);
  CHECK(s.is_range() && !s.is_index());
  CHECK(s.size() == 3);
  CHECK(s[0] == 2 && s[1] == 3 && s[2] == 4);

  const df::RangeSubset r(2, 5);
  CHECK(r.begin_row() == 2 && r.end_row() == 5);

  CHECK(df::make_subset(3, 3).size() == 0);

  CHECK(throws_invalid_argument_with(
    [] { (void)df::make_subset(5, 2); },
    {"begin (5) > end (2)"}
  ));
  CHECK(throws_invalid_argument_with(
    [] { (void)df::RangeSubset(5, 2); },
    {"begin (5) > end (2)"}
  ));
}

static void test_index_form() {
  const std::vector<int> idx{4, 0, 2, 2};
  const auto s = df::make_subset(idx);  // from a vector via std::span
  CHECK(s.is_index() && !s.is_range());
  CHECK(s.size() == 4);
  CHECK(s[0] == 4 && s[1] == 0 && s[2] == 2 && s[3] == 2);

  // Non-owning: the Subset refers to the caller's indices, no copy.
  const bool same_data = s.visit([&](const auto& form) {
    if constexpr (std::same_as<std::remove_cvref_t<decltype(form)>, df::IndexSubset>) {
      return form.indices().data() == idx.data();
    } else {
      return false;
    }
  });
  CHECK(same_data);

  const std::array<int, 2> arr{1, 3};
  const auto s2 = df::make_subset(arr);
  CHECK(s2.size() == 2 && s2[1] == 3);

  CHECK(df::IndexSubset{}.size() == 0);
}

static void test_default_and_full() {
  // Default-constructed: the empty subset, in range form.
  const df::Subset empty;
  CHECK(empty.size() == 0 && empty.is_range());

  const std::vector<float> column(7);
  const auto s = df::full_subset(column);
  CHECK(s.is_range());
  CHECK(s.size() == 7);
  CHECK(s[0] == 0 && s[6] == 6);

  const std::vector<int> empty_column;
  CHECK(df::full_subset(empty_column).size() == 0);
  CHECK(df::Subset::full(3).size() == 3);
}

static void test_conversion_from_forms() {
  const df::Subset from_range = df::RangeSubset(1, 3);
  CHECK(from_range.is_range() && from_range.size() == 2 && from_range[0] == 1);

  const std::vector<int> idx{3, 1};
  const df::Subset from_index = df::IndexSubset(idx);
  CHECK(from_index.is_index() && from_index[0] == 3);

  // Copies share the (non-owned) indices and select the same rows.
  const df::Subset copy = from_index;
  CHECK(copy.is_index() && copy.size() == 2 && copy[1] == 1);
}

static void test_visit() {
  const std::vector<int> idx{5, 6};
  const df::Subset subsets[] = {df::make_subset(0, 4), df::make_subset(idx)};
  const std::string expected_names[] = {"range", "index"};

  for (int k = 0; k < 2; ++k) {
    const std::string name = subsets[k].visit([](const auto& form) -> std::string {
      using F = std::remove_cvref_t<decltype(form)>;
      return std::same_as<F, df::RangeSubset> ? "range" : "index";
    });
    CHECK(name == expected_names[k]);
  }

  // A loop body compiled per form: sum of selected row indices.
  auto sum_rows = [](const df::Subset& s) {
    return s.visit([](const auto& form) {
      std::size_t total = 0;
      for (std::size_t i = 0; i < form.size(); ++i) {
        total += form[i];
      }
      return total;
    });
  };
  CHECK(sum_rows(df::make_subset(0, 4)) == 0 + 1 + 2 + 3);
  CHECK(sum_rows(df::make_subset(idx)) == 5 + 6);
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

  // A concrete form is accepted too (converted to Subset).
  CHECK(does_not_throw([] { df::assert_subset(df::RangeSubset(0, 5), 5); }));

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
}

int main() {
  test_range_form();
  test_index_form();
  test_default_and_full();
  test_conversion_from_forms();
  test_visit();
  test_assert_subset();
  return report();
}
