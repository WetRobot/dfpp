// Unit tests for df::Column, the type-erased layer over the ValueColumn
// concept.
//
// Build and run (from the repository root): make -C tests

#include "../df.hpp"
#include "harness.hpp"

#include <array>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Compile-time tests
// ---------------------------------------------------------------------------

// Constructible from named borrowed contiguous ranges of double or int.
static_assert(std::constructible_from<df::Column, std::string, std::vector<double>&>);
static_assert(std::constructible_from<df::Column, std::string, const std::vector<int>&>);
static_assert(std::constructible_from<df::Column, std::string, std::span<const double>>);
static_assert(std::constructible_from<df::Column, std::string, std::span<int>>);
static_assert(std::constructible_from<df::Column, std::string, std::array<double, 3>&>);

// Not from temporaries that own their data, unsupported element types, or
// non-contiguous ranges.
static_assert(!std::constructible_from<df::Column, std::string, std::vector<double>>);
static_assert(!std::constructible_from<df::Column, std::string, std::vector<float>&>);
static_assert(!std::constructible_from<df::Column, std::string, std::vector<long>&>);
static_assert(!std::constructible_from<df::Column, std::string, std::vector<bool>&>);
static_assert(!std::constructible_from<df::Column, std::string, std::vector<std::string>&>);

// Column is the type-erased layer, not itself a ValueColumn; visit() hands
// out spans which are.
static_assert(!df::ValueColumn<df::Column>);
static_assert(df::ValueColumn<std::span<const double>>);
static_assert(df::WritableValueColumn<std::span<int>>);

// ---------------------------------------------------------------------------
// Runtime tests
// ---------------------------------------------------------------------------

static void test_construction_and_queries() {
  std::vector<double> d{1.0, 2.0, 3.0};
  const std::vector<int> i{1, 2};

  const df::Column cd("d", d);
  CHECK(cd.name() == "d");
  CHECK(cd.size() == 3);
  CHECK(cd.holds<double>() && !cd.holds<int>());
  CHECK(cd.is_writable());

  const df::Column ci("i", i);
  CHECK(ci.size() == 2);
  CHECK(ci.holds<int>() && !ci.holds<double>());
  CHECK(!ci.is_writable());

  const df::Column from_span("s", std::span<const double>(d));
  CHECK(!from_span.is_writable() && from_span.size() == 3);

  std::array<int, 4> arr{0, 1, 2, 3};
  const df::Column ca("a", arr);
  CHECK(ca.holds<int>() && ca.is_writable() && ca.size() == 4);

  const df::Column empty;
  CHECK(empty.size() == 0 && empty.name().empty() && !empty.is_writable());

  // Non-owning: the column sees later changes to the data.
  d[0] = 10.0;
  CHECK(cd.visit([](auto s) { return static_cast<double>(s[0]); }) == 10.0);
}

static void test_visit_gives_const_spans() {
  std::vector<double> d{1.5, 2.5};
  std::vector<int> i{3, 4};
  const df::Column cd("d", d);
  const df::Column ci("i", i);

  // The span handed to f is always read-only, whatever the column.
  auto sum = [](auto s) {
    static_assert(std::is_const_v<typename decltype(s)::element_type>);
    double total = 0.0;
    for (auto x : s) total += x;
    return total;
  };
  CHECK(cd.visit(sum) == 4.0);
  CHECK(ci.visit(sum) == 7.0);
}

static void test_visit_writable_and_as_const() {
  std::vector<double> d{1.0, 2.0};
  std::vector<int> i{1, 2};
  const df::Column cd("d", d);
  const df::Column ci("i", i);

  cd.visit_writable([](auto s) { s[1] = 20.0; });
  ci.visit_writable([](auto s) { s[0] = 10; });
  CHECK(d[1] == 20.0 && i[0] == 10);

  // Read-only columns refuse, naming the column.
  const df::Column ro = cd.as_const();
  CHECK(ro.name() == "d" && ro.holds<double>() && !ro.is_writable());
  CHECK(throws_invalid_argument_with(
    [&] { ro.visit_writable([](auto s) { s[0] = 0.0; }); },
    {"`d`", "read-only"}
  ));

  const std::vector<int> ci_data{1};
  CHECK(throws_invalid_argument_with(
    [&] { df::Column("lex_Cst", ci_data).visit_writable([](auto) {}); },
    {"`lex_Cst`", "read-only"}
  ));

  // visit_writable can return a value.
  CHECK(cd.visit_writable([](auto s) { return s.size(); }) == 2);
}

static void test_assert_value_column_on_column() {
  const std::vector<double> x{0.0, std::numeric_limits<double>::quiet_NaN()};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_value_column(df::Column("h_exp", x)); },
    {"`h_exp`", "NaN", "row index 1"}
  ));

  const std::vector<int> ok{1, 2, 3};
  CHECK(does_not_throw([&] { df::assert_value_column(df::Column("n", ok)); }));
}

// ---------------------------------------------------------------------------
// The two layers together
// ---------------------------------------------------------------------------

// Layer-1 algorithm: templated on the ValueColumn concept, no knowledge of
// Column. Sum of products over a subset form.
template <df::ValueColumn A, df::ValueColumn B, df::SubsetForm S>
static double dot(const A& a, const B& b, const S& subset) {
  const auto va = df::view(a, subset);
  const auto vb = df::view(b, subset);
  double total = 0.0;
  for (std::size_t k = 0; k < va.size(); ++k) {
    total += static_cast<double>(va[k]) * static_cast<double>(vb[k]);
  }
  return total;
}

// Layer-2 entry point: takes Columns and a Subset as a binding would, and
// dispatches once per argument to the concrete types.
static double dot(const df::Column& a, const df::Column& b, const df::Subset& subset) {
  return a.visit([&](auto sa) {
    return b.visit([&](auto sb) {
      return subset.visit([&](const auto& form) { return dot(sa, sb, form); });
    });
  });
}

static void test_two_layers() {
  // A heterogeneous table: one double column and one int column.
  const std::vector<double> a{1.0, 2.0, 3.0, 4.0, 5.0};
  const std::vector<int> b{10, 20, 30, 40, 50};
  const std::vector<df::Column> table{df::Column("a", a), df::Column("b", b)};

  // Multiply and sum the last three rows: 3*30 + 4*40 + 5*50.
  CHECK(dot(table[0], table[1], df::make_subset(2, 5)) == 500.0);

  const std::vector<int> idx{2, 3, 4};
  CHECK(dot(table[0], table[1], df::make_subset(idx)) == 500.0);

  // Write the element-wise product into a writable output Column.
  std::vector<double> out_data(5, 0.0);
  const df::Column out("prod", out_data);
  const df::Subset last_three = df::make_subset(2, 5);
  table[0].visit([&](auto sa) {
    table[1].visit([&](auto sb) {
      out.visit_writable([&](auto so) {
        last_three.visit([&](const auto& form) {
          const auto va = df::view(sa, form);
          const auto vb = df::view(sb, form);
          auto vo = df::view(so, form);
          for (std::size_t k = 0; k < vo.size(); ++k) {
            vo[k] = static_cast<double>(va[k]) * static_cast<double>(vb[k]);
          }
        });
      });
    });
  });
  CHECK((out_data == std::vector<double>{0.0, 0.0, 90.0, 160.0, 250.0}));
}

int main() {
  test_construction_and_queries();
  test_visit_gives_const_spans();
  test_visit_writable_and_as_const();
  test_assert_value_column_on_column();
  test_two_layers();
  return report();
}
