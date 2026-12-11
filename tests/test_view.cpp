// Unit tests for df::view over ValueColumns and WritableValueColumns.
//
// Build and run (from the repository root): make -C tests

#include "../df.hpp"
#include "harness.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// Compile-time tests
// ---------------------------------------------------------------------------

template <class C>
concept CanView = requires(C&& c) { df::view(std::forward<C>(c)); };

template <class C>
using ViewOf = decltype(df::view(std::declval<C>(), df::RangeSubset{}));

template <class C>
using ViewOfSubset = decltype(df::view(std::declval<C>(), df::Subset{}));

// A view through the Subset class is also a (writable) ValueColumn.
static_assert(df::ValueColumn<ViewOfSubset<std::vector<float>&>>);
static_assert(df::WritableValueColumn<ViewOfSubset<std::vector<float>&>>);
static_assert(!df::WritableValueColumn<ViewOfSubset<const std::vector<float>&>>);

// Views accept only Subset and its forms, not arbitrary index containers.
template <class C, class S>
concept CanViewWith = requires(C&& c, S s) { df::view(std::forward<C>(c), s); };
static_assert(CanViewWith<std::vector<float>&, df::Subset>);
static_assert(CanViewWith<std::vector<float>&, df::RangeSubset>);
static_assert(CanViewWith<std::vector<float>&, df::IndexSubset>);
static_assert(!CanViewWith<std::vector<float>&, std::vector<int>>);
static_assert(!CanViewWith<std::vector<float>&, std::span<const int>>);

// A view is a ValueColumn with the same element type as its column.
static_assert(df::ValueColumn<ViewOf<std::vector<float>&>>);
static_assert(df::ValueColumn<ViewOf<std::vector<int>&>>);
static_assert(df::ValueColumn<ViewOf<std::span<const double>>>);
static_assert(std::same_as<std::ranges::range_value_t<ViewOf<std::vector<float>&>>, float>);
static_assert(std::same_as<std::ranges::range_value_t<ViewOf<std::vector<int>&>>, int>);

// It is writable exactly when the column is.
static_assert(df::WritableValueColumn<ViewOf<std::vector<float>&>>);
static_assert(df::WritableValueColumn<ViewOf<std::vector<int>&>>);
static_assert(df::WritableValueColumn<ViewOf<std::span<double>>>);
static_assert(!df::WritableValueColumn<ViewOf<const std::vector<float>&>>);
static_assert(!df::WritableValueColumn<ViewOf<std::span<const double>>>);

// Lvalue containers and spans can be viewed; owning temporaries cannot
// (they would dangle); non-ValueColumns cannot.
static_assert(CanView<std::vector<float>&>);
static_assert(CanView<const std::vector<float>&>);
static_assert(CanView<std::span<const double>>);
static_assert(!CanView<std::vector<float>>);
static_assert(!CanView<std::vector<std::string>&>);
static_assert(!CanView<std::vector<bool>&>);

// ---------------------------------------------------------------------------
// Runtime tests
// ---------------------------------------------------------------------------

// Multiply and sum two columns over the same Subset: their last three rows.
template <class T>
static void test_multiply_and_sum_last_three() {
  const std::vector<T> a{1, 2, 3, 4, 5};
  const std::vector<T> b{10, 20, 30, 40, 50};
  const auto last_three = df::make_subset(a.size() - 3, a.size());

  const auto va = df::view(a, last_three);
  const auto vb = df::view(b, last_three);
  CHECK(va.size() == 3 && vb.size() == 3);
  CHECK(va[0] == T(3) && va[2] == T(5));
  CHECK(vb[0] == T(30) && vb[2] == T(50));

  // Element-wise product and sum, by index.
  std::vector<T> prod, sum;
  for (std::size_t i = 0; i < va.size(); ++i) {
    prod.push_back(va[i] * vb[i]);
    sum.push_back(va[i] + vb[i]);
  }
  CHECK((prod == std::vector<T>{90, 160, 250}));
  CHECK((sum == std::vector<T>{33, 44, 55}));

  // Sum of products (dot product), with a standard algorithm.
  const T dot = std::inner_product(va.begin(), va.end(), vb.begin(), T(0));
  CHECK(dot == T(500));

  // Same result with the index-span form selecting the same rows.
  const std::vector<int> idx{2, 3, 4};
  const auto ia = df::view(a, df::make_subset(idx));
  const auto ib = df::view(b, df::make_subset(idx));
  CHECK(std::inner_product(ia.begin(), ia.end(), ib.begin(), T(0)) == T(500));

  // Same result through the concrete forms (no branch per access).
  const df::RangeSubset last_three_range(a.size() - 3, a.size());
  const auto fa = df::view(a, last_three_range);
  const auto fb = df::view(b, last_three_range);
  CHECK(std::inner_product(fa.begin(), fa.end(), fb.begin(), T(0)) == T(500));

  // Same result via Subset::visit, for both forms.
  auto dot_via_visit = [&](const df::Subset& s) {
    return s.visit([&](const auto& form) {
      const auto xa = df::view(a, form);
      const auto xb = df::view(b, form);
      return std::inner_product(xa.begin(), xa.end(), xb.begin(), T(0));
    });
  };
  CHECK(dot_via_visit(last_three) == T(500));
  CHECK(dot_via_visit(df::make_subset(idx)) == T(500));

  // Order of the index span is respected.
  const std::vector<int> reversed{4, 3, 2};
  const auto ra = df::view(a, df::make_subset(reversed));
  CHECK(ra[0] == T(5) && ra[1] == T(4) && ra[2] == T(3));
}

// Write the product of two views into a third, writable view.
template <class T>
static void test_write_through_view() {
  const std::vector<T> a{1, 2, 3, 4, 5};
  const std::vector<T> b{10, 20, 30, 40, 50};
  std::vector<T> out(5, T(0));
  const auto last_three = df::make_subset(2, 5);

  const auto va = df::view(a, last_three);
  const auto vb = df::view(b, last_three);
  auto vo = df::view(out, last_three);

  std::ranges::transform(va, vb, vo.begin(), std::multiplies<>{});
  CHECK((out == std::vector<T>{0, 0, 90, 160, 250}));

  // Accumulate in place through the view.
  for (std::size_t i = 0; i < vo.size(); ++i) {
    vo[i] += va[i];
  }
  CHECK((out == std::vector<T>{0, 0, 93, 164, 255}));
}

static void test_default_subset_and_composition() {
  std::vector<double> x{0.5, 1.5, 2.5, 3.5, 4.5};

  // No subset: all rows.
  const auto all = df::view(x);
  CHECK(all.size() == 5);
  CHECK(std::equal(all.begin(), all.end(), x.begin(), x.end()));

  // A view of a view: rows {2, 3, 4}, then its first two -> rows {2, 3}.
  const auto last_three = df::view(x, df::make_subset(2, 5));
  const auto first_two_of_those = df::view(last_three, df::make_subset(0, 2));
  CHECK(first_two_of_those.size() == 2);
  CHECK(first_two_of_those[0] == 2.5 && first_two_of_those[1] == 3.5);

  // Writes through a view of a view reach the original column.
  auto w = df::view(x, df::make_subset(1, 4));
  auto ww = df::view(w, df::make_subset(1, 2));
  ww[0] = -1.0;
  CHECK(x[2] == -1.0);
}

static void test_span_columns() {
  // Columns as non-owning spans, as they would come from R or numpy.
  std::vector<double> storage{1.0, 2.0, 3.0, 4.0};
  const std::span<double> col(storage);
  auto v = df::view(col, df::make_subset(2, 4));
  v[1] = 40.0;
  CHECK(storage[3] == 40.0);

  const std::span<const double> ccol(storage);
  const auto cv = df::view(ccol, df::make_subset(0, 2));
  CHECK(cv[0] + cv[1] == 3.0);
}

static void test_assert_value_column_on_views() {
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> x{nan, 1.0f, 2.0f, 3.0f, nan};

  // NaN outside the subset is not seen.
  CHECK(does_not_throw([&] {
    df::assert_value_column(df::view(x, df::make_subset(1, 4)), "x");
  }));
  // NaN inside it is reported at its index within the view.
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_value_column(df::view(x, df::make_subset(2, 5)), "x"); },
    {"`x`", "NaN", "row index 2"}
  ));
}

int main() {
  test_multiply_and_sum_last_three<int>();
  test_multiply_and_sum_last_three<float>();
  test_multiply_and_sum_last_three<double>();
  test_write_through_view<int>();
  test_write_through_view<float>();
  test_default_subset_and_composition();
  test_span_columns();
  test_assert_value_column_on_views();
  return report();
}
