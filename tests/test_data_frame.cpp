// Unit tests for df::DataFrame, df::DataFrameView, and the subset-aware
// Column::visit / Column::visit_writable.
//
// Build and run (from the repository root): make -C tests

#include "../df.hpp"
#include "harness.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// Compile-time tests
// ---------------------------------------------------------------------------

// Views of temporaries are rejected, since they would dangle.
template <class D>
concept CanViewFrame = requires(D&& d) { std::forward<D>(d).view(); };
static_assert(CanViewFrame<df::DataFrame&>);
static_assert(CanViewFrame<const df::DataFrame&>);
static_assert(!CanViewFrame<df::DataFrame>);
static_assert(!std::constructible_from<df::DataFrameView, df::DataFrame, df::Subset>);
static_assert(std::constructible_from<df::DataFrameView, const df::DataFrame&, df::Subset>);

// ---------------------------------------------------------------------------
// Runtime tests
// ---------------------------------------------------------------------------

// A small Lexis-like table used by several tests.
struct Fixture {
  std::vector<double> ts_fut{0.0, 0.0, 1.0, 0.5, 2.0};
  std::vector<double> lex_dur{2.5, 1.0, 0.5, 3.0, 1.5};
  std::vector<int> stratum{0, 1, 0, 1, 1};
  std::vector<double> out{0.0, 0.0, 0.0, 0.0, 0.0};

  df::DataFrame frame() {
    return df::DataFrame({
      df::Column("ts_fut", std::as_const(ts_fut)),
      df::Column("lex_dur", std::as_const(lex_dur)),
      df::Column("stratum", std::as_const(stratum)),
      df::Column("out", out),
    });
  }
};

static void test_construction_and_lookup() {
  Fixture fx;
  const df::DataFrame d = fx.frame();

  CHECK(d.n_rows() == 5);
  CHECK(d.n_cols() == 4);
  CHECK(d.has("ts_fut") && d.has("out") && !d.has("ts_age"));
  CHECK((d.names() == std::vector<std::string>{"ts_fut", "lex_dur", "stratum", "out"}));

  CHECK(d["lex_dur"].holds<double>() && !d["lex_dur"].is_writable());
  CHECK(d["stratum"].holds<int>());
  CHECK(d["out"].is_writable());
  CHECK(d.column(2).name() == "stratum");
  CHECK(&d.columns()[1] == &d["lex_dur"]);

  CHECK(throws_invalid_argument_with(
    [&] { (void)d["ts_age"]; },
    {"no column `ts_age`", "`ts_fut`", "`out`"}
  ));
  bool out_of_range = false;
  try {
    (void)d.column(4);
  } catch (const std::out_of_range&) {
    out_of_range = true;
  }
  CHECK(out_of_range);

  // Empty table.
  const df::DataFrame empty;
  CHECK(empty.n_rows() == 0 && empty.n_cols() == 0 && empty.names().empty());
  CHECK(empty.view().n_rows() == 0);
}

static void test_validation() {
  const std::vector<double> a{1.0, 2.0, 3.0};
  const std::vector<double> b{1.0, 2.0};
  const std::vector<int> c{1, 2, 3};

  CHECK(throws_invalid_argument_with(
    [&] { df::DataFrame({df::Column("a", a), df::Column("b", b)}); },
    {"column `b` has 2 rows", "table has 3"}
  ));
  CHECK(throws_invalid_argument_with(
    [&] { df::DataFrame({df::Column("a", a), df::Column("a", c)}); },
    {"duplicate column name `a`"}
  ));
  CHECK(throws_invalid_argument_with(
    [&] { df::DataFrame({df::Column("", a)}); },
    {"non-empty"}
  ));

  // add() validates the same way and leaves the table unchanged on failure.
  df::DataFrame d({df::Column("a", a)});
  d.add(df::Column("c", c));
  CHECK(d.n_cols() == 2);
  CHECK(throws_invalid_argument_with([&] { d.add(df::Column("b", b)); }, {"`b`"}));
  CHECK(d.n_cols() == 2 && !d.has("b"));
}

static void test_select() {
  Fixture fx;
  const df::DataFrame d = fx.frame();

  const df::DataFrame s = d.select({"stratum", "ts_fut"});
  CHECK((s.names() == std::vector<std::string>{"stratum", "ts_fut"}));
  CHECK(s.n_rows() == 5);

  // Non-owning: selected columns see the same data.
  fx.ts_fut[4] = 9.0;
  CHECK(s["ts_fut"].visit([](auto x) { return static_cast<double>(x[4]); }) == 9.0);

  CHECK(throws_invalid_argument_with(
    [&] { (void)d.select({"ts_fut", "nope"}); },
    {"no column `nope`"}
  ));
  CHECK(throws_invalid_argument_with(
    [&] { (void)d.select({"ts_fut", "ts_fut"}); },
    {"duplicate column name `ts_fut`"}
  ));
}

static void test_column_visit_with_subset() {
  const std::vector<double> x{1.0, 2.0, 3.0, 4.0, 5.0};
  const std::vector<int> idx{4, 0};
  const df::Column c("x", x);

  auto sum = [](auto v) {
    static_assert(df::ValueColumn<decltype(v)>);
    return std::accumulate(v.begin(), v.end(), 0.0);
  };
  CHECK(c.visit(df::make_subset(2, 5), sum) == 12.0);
  CHECK(c.visit(df::make_subset(idx), sum) == 6.0);
  CHECK(c.visit(df::full_subset(5), sum) == 15.0);

  std::vector<int> y{0, 0, 0};
  const df::Column cy("y", y);
  cy.visit_writable(df::make_subset(1, 3), [](auto v) {
    static_assert(df::WritableValueColumn<decltype(v)>);
    for (std::size_t i = 0; i < v.size(); ++i) {
      v[i] = static_cast<int>(i) + 7;
    }
  });
  CHECK((y == std::vector<int>{0, 7, 8}));

  CHECK(throws_invalid_argument_with(
    [&] { c.visit_writable(df::make_subset(0, 1), [](auto) {}); },
    {"`x`", "read-only"}
  ));
}

static void test_frame_view() {
  Fixture fx;
  const df::DataFrame d = fx.frame();

  // All rows.
  const df::DataFrameView all = d.view();
  CHECK(all.n_rows() == 5 && all.n_cols() == 4);
  CHECK(&all.frame() == &d);
  CHECK(all.visit("lex_dur", [](auto v) {
          return std::accumulate(v.begin(), v.end(), 0.0);
        }) == 8.5);

  // The last three rows: multiply and sum two columns through the same view.
  const df::DataFrameView last_three = d.view(df::make_subset(2, 5));
  CHECK(last_three.n_rows() == 3);
  const double dot = last_three.visit("ts_fut", [&](auto t) {
    return last_three.visit("lex_dur", [&](auto dur) {
      return std::inner_product(t.begin(), t.end(), dur.begin(), 0.0);
    });
  });
  CHECK(dot == 1.0 * 0.5 + 0.5 * 3.0 + 2.0 * 1.5);

  // Write ts_fut + lex_dur (the exit time) into `out` for those rows.
  last_three.visit("ts_fut", [&](auto t) {
    last_three.visit("lex_dur", [&](auto dur) {
      last_three.visit_writable("out", [&](auto o) {
        for (std::size_t i = 0; i < o.size(); ++i) {
          o[i] = t[i] + dur[i];
        }
      });
    });
  });
  CHECK((fx.out == std::vector<double>{0.0, 0.0, 1.5, 3.5, 3.5}));

  // Index-form view: rows in stratum 1.
  const std::vector<int> rows_in_stratum_1{1, 3, 4};
  const auto s1 = d.view(df::make_subset(rows_in_stratum_1));
  CHECK(s1.visit("stratum", [](auto v) {
          return std::all_of(v.begin(), v.end(), [](int k) { return k == 1; });
        }));
  CHECK(s1.visit("lex_dur", [](auto v) {
          return std::accumulate(v.begin(), v.end(), 0.0);
        }) == 1.0 + 3.0 + 1.5);

  // Unknown names and read-only columns are reported by name.
  CHECK(throws_invalid_argument_with(
    [&] { last_three.visit("ts_age", [](auto) {}); },
    {"no column `ts_age`"}
  ));
  CHECK(throws_invalid_argument_with(
    [&] { last_three.visit_writable("lex_dur", [](auto) {}); },
    {"`lex_dur`", "read-only"}
  ));

  // assert_subset against the table's row count.
  CHECK(does_not_throw([&] { df::assert_subset(last_three.subset(), d.n_rows()); }));
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_subset(df::make_subset(3, 6), d.n_rows()); },
    {"row index 5"}
  ));
}

int main() {
  test_construction_and_lookup();
  test_validation();
  test_select();
  test_column_visit_with_subset();
  test_frame_view();
  return report();
}
