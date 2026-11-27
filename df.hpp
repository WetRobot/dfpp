// df.hpp: a small, language-agnostic tabular data toolkit.
//
// Nothing in this header depends on R, Rcpp, or Python. Columns are any
// random-access ranges satisfying the concepts below, e.g. std::vector,
// std::span over memory owned by R or numpy, or std::array.

#ifndef LEXIS_DF_HPP
#define LEXIS_DF_HPP

#if __cplusplus < 202002L
#error "df.hpp requires C++20 (std::span and concepts)."
#endif

#include <cmath>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace df {

// ---------------------------------------------------------------------------
// Element-level concept
// ---------------------------------------------------------------------------

// An element type we can do arithmetic on: +, -, *, / with results
// convertible back to T, regular (copyable, default-constructible,
// equality-comparable), and constructible from 0 (needed for accumulators).
//
// bool is excluded explicitly: it technically supports these operations via
// promotion to int, but a logical column is not a value column.
template <class T>
concept Arithmetic =
  std::regular<T> &&
  !std::same_as<std::remove_cv_t<T>, bool> &&
  requires(T a, T b) {
    { a + b } -> std::convertible_to<T>;
    { a - b } -> std::convertible_to<T>;
    { a * b } -> std::convertible_to<T>;
    { a / b } -> std::convertible_to<T>;
    T(0);
  };

// ---------------------------------------------------------------------------
// Column concepts
// ---------------------------------------------------------------------------

// A column whose elements we do arithmetic on: time scales, lex.dur, h_exp,
// output statistics, ...
template <class C>
concept ValueColumn =
  std::ranges::random_access_range<C> &&
  std::ranges::sized_range<C> &&
  Arithmetic<std::ranges::range_value_t<C>>;

// A ValueColumn whose elements can be assigned to. Used for output storage.
template <class C>
concept WritableValueColumn =
  ValueColumn<C> &&
  std::ranges::output_range<C, std::ranges::range_value_t<C>>;

// ---------------------------------------------------------------------------
// Runtime assertion
// ---------------------------------------------------------------------------

struct ValueColumnAssertOptions {
  // Infinite values are allowed by default because they have legitimate
  // uses, e.g. an open-ended last box `]5, Inf]`. Set to false to reject them.
  bool allow_infinite = true;
};

namespace detail {

template <class T>
std::string format_value(const T& x) {
  if constexpr (requires(std::ostringstream& os, const T& v) { os << v; }) {
    std::ostringstream os;
    os << x;
    return os.str();
  } else {
    return "<unprintable>";
  }
}

template <class T>
[[noreturn]] void throw_value_column_error(
  std::string_view column_name,
  std::size_t row,
  const T& value,
  std::string_view problem
) {
  std::ostringstream os;
  os << "ValueColumn";
  if (!column_name.empty()) {
    os << " `" << column_name << "`";
  }
  os << " contains " << problem
     << " at row index " << row << " (0-based); value: "
     << format_value(value);
  throw std::invalid_argument(os.str());
}

} // namespace detail

// Check that the values of a ValueColumn are numbers we can safely add,
// subtract, multiply, and divide.
//
// The ValueColumn concept already guarantees at compile time that the
// operations exist. This function checks the values at runtime:
//   - floating-point elements: no NaN (this also catches R's NA_real_), and
//     no infinite values unless options.allow_infinite is true.
//   - other element types (integers, user-defined types): every value is
//     considered valid; the function is a no-op apart from compiling.
//
// Nothing in df.hpp calls this implicitly; the caller decides when a full pass
// over the column is worth it.
//
// Throws std::invalid_argument naming the column, the first offending row
// index (0-based), and its value.
template <ValueColumn C>
void assert_value_column(
  const C& column,
  std::string_view column_name = {},
  ValueColumnAssertOptions options = {}
) {
  using T = std::ranges::range_value_t<C>;
  if constexpr (std::floating_point<T>) {
    const auto n = std::ranges::size(column);
    auto it = std::ranges::begin(column);
    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i, ++it) {
      const T x = *it;
      if (std::isnan(x)) {
        detail::throw_value_column_error(column_name, i, x, "NaN");
      }
      if (!options.allow_infinite && std::isinf(x)) {
        detail::throw_value_column_error(column_name, i, x, "an infinite value");
      }
    }
  }
}

} // namespace df

#endif // LEXIS_DF_HPP
