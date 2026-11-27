// Unit tests for df::ValueColumn, df::WritableValueColumn, and
// df::assert_value_column. Self-contained: no test framework required.
//
// Build and run: make -C src/lexis/df/tests

#include "../df.hpp"

#include <array>
#include <complex>
#include <cstdio>
#include <limits>
#include <list>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal test harness
// ---------------------------------------------------------------------------

static int n_failed = 0;
static int n_passed = 0;

#define CHECK(expr)                                                          \
  do {                                                                       \
    if (expr) {                                                              \
      ++n_passed;                                                            \
    } else {                                                                 \
      ++n_failed;                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);   \
    }                                                                        \
  } while (0)

// Run `stmt`; pass iff it throws std::invalid_argument whose message contains
// every substring in `...`.
template <class F>
static bool throws_invalid_argument_with(F&& f, std::vector<std::string> needles) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    for (const auto& needle : needles) {
      if (msg.find(needle) == std::string::npos) {
        std::fprintf(stderr, "  message `%s` lacks `%s`\n", msg.c_str(), needle.c_str());
        return false;
      }
    }
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

template <class F>
static bool does_not_throw(F&& f) {
  try {
    f();
    return true;
  } catch (...) {
    return false;
  }
}

// A user-defined arithmetic type, to show the concept is not tied to
// built-in types.
struct Money {
  long cents = 0;
  Money() = default;
  explicit Money(long c) : cents(c) {}
  friend Money operator+(Money a, Money b) { return Money(a.cents + b.cents); }
  friend Money operator-(Money a, Money b) { return Money(a.cents - b.cents); }
  friend Money operator*(Money a, Money b) { return Money(a.cents * b.cents); }
  friend Money operator/(Money a, Money b) { return Money(a.cents / b.cents); }
  friend bool operator==(Money, Money) = default;
};

// ---------------------------------------------------------------------------
// Compile-time tests: concepts
// ---------------------------------------------------------------------------

// Satisfy ValueColumn.
static_assert(df::ValueColumn<std::vector<int>>);
static_assert(df::ValueColumn<std::vector<float>>);
static_assert(df::ValueColumn<std::vector<double>>);
static_assert(df::ValueColumn<std::vector<long long>>);
static_assert(df::ValueColumn<std::array<double, 3>>);
static_assert(df::ValueColumn<std::span<const double>>);
static_assert(df::ValueColumn<std::span<int>>);
static_assert(df::ValueColumn<const std::vector<float>>);
static_assert(df::ValueColumn<std::vector<std::complex<double>>>);
static_assert(df::ValueColumn<std::vector<Money>>);

// Do not satisfy ValueColumn.
static_assert(!df::ValueColumn<std::vector<bool>>);         // logical, not value
static_assert(!df::ValueColumn<std::vector<std::string>>);  // no -, *, /
static_assert(!df::ValueColumn<std::list<double>>);         // not random access
static_assert(!df::ValueColumn<std::vector<int*>>);         // pointers: no * or /
static_assert(!df::ValueColumn<double>);                    // not a range

// Writability.
static_assert(df::WritableValueColumn<std::vector<int>>);
static_assert(df::WritableValueColumn<std::vector<float>>);
static_assert(df::WritableValueColumn<std::span<double>>);
static_assert(!df::WritableValueColumn<std::span<const double>>);
static_assert(!df::WritableValueColumn<const std::vector<float>>);

// ---------------------------------------------------------------------------
// Runtime tests: assert_value_column
// ---------------------------------------------------------------------------

static void test_int() {
  // Integers: every value is valid, including extremes.
  const std::vector<int> x{0, -1, 42, std::numeric_limits<int>::min(),
                           std::numeric_limits<int>::max()};
  CHECK(does_not_throw([&] { df::assert_value_column(x, "x"); }));
  CHECK(does_not_throw([&] {
    df::assert_value_column(x, "x", {.allow_infinite = false});
  }));

  const std::vector<int> empty;
  CHECK(does_not_throw([&] { df::assert_value_column(empty); }));
}

static void test_float() {
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr float inf = std::numeric_limits<float>::infinity();

  const std::vector<float> ok{0.0f, -1.5f, 2.25f, 1e30f, -0.0f};
  CHECK(does_not_throw([&] { df::assert_value_column(ok, "ok"); }));
  CHECK(does_not_throw([&] {
    df::assert_value_column(ok, "ok", {.allow_infinite = false});
  }));

  const std::vector<float> empty;
  CHECK(does_not_throw([&] { df::assert_value_column(empty); }));

  // NaN is always rejected; the first offending index is reported.
  const std::vector<float> has_nan{1.0f, 2.0f, nan, nan};
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_value_column(has_nan, "h_exp"); },
    {"`h_exp`", "NaN", "row index 2"}
  ));
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_value_column(has_nan, "h_exp", {.allow_infinite = false}); },
    {"NaN", "row index 2"}
  ));

  // NaN in the first and last positions.
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_value_column(std::vector<float>{nan}); },
    {"NaN", "row index 0"}
  ));
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_value_column(std::vector<float>{1.0f, 2.0f, nan}); },
    {"NaN", "row index 2"}
  ));

  // Infinity: allowed by default, rejected on request.
  const std::vector<float> has_inf{0.0f, 5.0f, inf, -inf};
  CHECK(does_not_throw([&] { df::assert_value_column(has_inf, "ts_fut_stop"); }));
  CHECK(throws_invalid_argument_with(
    [&] {
      df::assert_value_column(has_inf, "ts_fut_stop", {.allow_infinite = false});
    },
    {"`ts_fut_stop`", "infinite", "row index 2", "inf"}
  ));
  CHECK(throws_invalid_argument_with(
    [&] {
      df::assert_value_column(std::vector<float>{-inf}, "", {.allow_infinite = false});
    },
    {"infinite", "row index 0", "-inf"}
  ));

  // Without a name, the message has no backticked name.
  try {
    df::assert_value_column(has_nan);
    CHECK(false);
  } catch (const std::invalid_argument& e) {
    CHECK(std::string(e.what()).find('`') == std::string::npos);
  }
}

static void test_double_and_spans() {
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();

  // A span over a subrange: only the viewed elements are checked, and the
  // reported index is relative to the span.
  const std::vector<double> x{nan, 1.0, 2.0, nan};
  CHECK(does_not_throw([&] {
    df::assert_value_column(std::span<const double>(x).subspan(1, 2));
  }));
  CHECK(throws_invalid_argument_with(
    [&] { df::assert_value_column(std::span<const double>(x).subspan(1)); },
    {"NaN", "row index 2"}
  ));
}

static void test_non_floating_types() {
  // Non-floating ValueColumns compile and are accepted as-is.
  const std::vector<Money> m{Money(1), Money(-3)};
  CHECK(does_not_throw([&] { df::assert_value_column(m, "money"); }));

  const std::vector<std::complex<double>> z{{1.0, 2.0}};
  CHECK(does_not_throw([&] { df::assert_value_column(z, "z"); }));
}

int main() {
  test_int();
  test_float();
  test_double_and_spans();
  test_non_floating_types();

  std::printf("%d passed, %d failed\n", n_passed, n_failed);
  return n_failed == 0 ? 0 : 1;
}
