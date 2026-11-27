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
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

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
//   - floating-point elements: no NaN (this also catches R's NA_real_) and
//     no infinite values.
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
  std::string_view column_name = {}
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
      if (std::isinf(x)) {
        detail::throw_value_column_error(column_name, i, x, "an infinite value");
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Subset
// ---------------------------------------------------------------------------

// A selection of rows by position. There are two concrete forms,
// RangeSubset and IndexSubset, and one class, Subset, which holds either.
//
// Every form exposes the same interface:
//   - size(): the number of selected rows;
//   - operator[](i): the 0-based row index of the i-th selected row.
//
// Use Subset in interfaces (function parameters, bindings to R or Python):
// it is one concrete type whose form is decided at run time. In hot loops,
// call Subset::visit to dispatch once to the concrete form, so that the loop
// body is compiled per form without a branch per element.

// The contiguous rows [begin, end). No index vector is materialised.
class RangeSubset {
public:
  constexpr RangeSubset() = default;

  // Throws std::invalid_argument if begin > end.
  constexpr RangeSubset(std::size_t begin, std::size_t end)
    : begin_(begin), end_(end) {
    if (begin > end) {
      throw_begin_after_end(begin, end);
    }
  }

  constexpr std::size_t size() const noexcept { return end_ - begin_; }
  constexpr std::size_t operator[](std::size_t i) const noexcept {
    return begin_ + i;
  }
  constexpr std::size_t begin_row() const noexcept { return begin_; }
  constexpr std::size_t end_row() const noexcept { return end_; }

private:
  std::size_t begin_ = 0;
  std::size_t end_ = 0;

  // Not constexpr (std::ostringstream); only reached on invalid input, which
  // makes a constant expression ill-formed as intended.
  [[noreturn]] static void throw_begin_after_end(std::size_t begin, std::size_t end) {
    std::ostringstream os;
    os << "RangeSubset: begin (" << begin << ") > end (" << end << ")";
    throw std::invalid_argument(os.str());
  }
};

// Rows given by a span of 0-based row indices. Non-owning: the indices must
// outlive the subset. Indices need not be sorted or unique.
class IndexSubset {
public:
  constexpr IndexSubset() = default;
  constexpr explicit IndexSubset(std::span<const int> indices) noexcept
    : indices_(indices) {}

  constexpr std::size_t size() const noexcept { return indices_.size(); }
  constexpr std::size_t operator[](std::size_t i) const noexcept {
    return static_cast<std::size_t>(indices_[i]);
  }
  constexpr std::span<const int> indices() const noexcept { return indices_; }

private:
  std::span<const int> indices_;
};

// The concrete forms. A closed set: new forms (e.g. logical masks) are added
// here, in df.hpp, together with a matching alternative in Subset.
template <class S>
concept SubsetForm =
  std::same_as<std::remove_cvref_t<S>, RangeSubset> ||
  std::same_as<std::remove_cvref_t<S>, IndexSubset>;

// A Subset in either form.
class Subset {
public:
  // The empty subset: no rows.
  constexpr Subset() = default;

  // From a concrete form. Implicit, so a RangeSubset or IndexSubset can be
  // passed wherever a Subset is expected.
  constexpr Subset(RangeSubset form) noexcept : form_(form) {}
  constexpr Subset(IndexSubset form) noexcept : form_(form) {}

  // Begin-end form: rows [begin, end). Throws if begin > end.
  constexpr Subset(std::size_t begin, std::size_t end)
    : form_(RangeSubset(begin, end)) {}

  // Index-span form. Explicit, so that e.g. a std::vector<int> is never
  // silently taken as a Subset.
  constexpr explicit Subset(std::span<const int> indices) noexcept
    : form_(IndexSubset(indices)) {}

  // Default: all rows [0, n_rows). "No subset".
  static constexpr Subset full(std::size_t n_rows) noexcept {
    return Subset(RangeSubset(0, n_rows));
  }

  constexpr std::size_t size() const noexcept {
    if (const auto* r = std::get_if<RangeSubset>(&form_)) {
      return r->size();
    }
    return std::get_if<IndexSubset>(&form_)->size();
  }

  // Convenient, but branches on the form at every call. Prefer visit() in
  // hot loops.
  constexpr std::size_t operator[](std::size_t i) const noexcept {
    if (const auto* r = std::get_if<RangeSubset>(&form_)) {
      return (*r)[i];
    }
    return (*std::get_if<IndexSubset>(&form_))[i];
  }

  constexpr bool is_range() const noexcept {
    return std::holds_alternative<RangeSubset>(form_);
  }
  constexpr bool is_index() const noexcept {
    return std::holds_alternative<IndexSubset>(form_);
  }

  // Call f with the concrete form (const RangeSubset& or const IndexSubset&)
  // and return its result. f is typically a generic lambda; all its
  // instantiations must return the same type.
  template <class F>
  constexpr decltype(auto) visit(F&& f) const {
    return std::visit(std::forward<F>(f), form_);
  }

private:
  std::variant<RangeSubset, IndexSubset> form_;
};

// Construction helpers. All return a Subset.

// Index-span form.
constexpr Subset make_subset(std::span<const int> indices) noexcept {
  return Subset(indices);
}

// Begin-end form: rows [begin, end).
constexpr Subset make_subset(std::size_t begin, std::size_t end) {
  return Subset(begin, end);
}

// Default: all rows [0, n_rows). "No subset".
constexpr Subset full_subset(std::size_t n_rows) noexcept {
  return Subset::full(n_rows);
}

// Default: all rows of a sized range (e.g. a column).
template <std::ranges::sized_range C>
constexpr Subset full_subset(const C& column) noexcept {
  return Subset::full(static_cast<std::size_t>(std::ranges::size(column)));
}

// Check that every row index selected by `subset` is in [0, n_rows). For the
// index form this also catches negative indices (e.g. R's NA_integer_).
//
// Optional, like assert_value_column: views do not call it. O(1) for the
// range form, O(size) for the index form.
//
// Throws std::invalid_argument naming the subset, the first offending
// position in the subset, and the offending row index.
inline void assert_subset(
  const Subset& subset,
  std::size_t n_rows,
  std::string_view subset_name = {}
) {
  auto fail = [&](std::size_t position, long long row) {
    std::ostringstream os;
    os << "Subset";
    if (!subset_name.empty()) {
      os << " `" << subset_name << "`";
    }
    os << " selects row index " << row << " at position " << position
       << ", outside [0, " << n_rows << ")";
    throw std::invalid_argument(os.str());
  };
  subset.visit([&](const auto& s) {
    using S = std::remove_cvref_t<decltype(s)>;
    if constexpr (std::same_as<S, RangeSubset>) {
      // An empty range selects no rows, so it is valid wherever it starts.
      if (s.size() > 0 && s.end_row() > n_rows) {
        fail(s.size() - 1, static_cast<long long>(s.end_row() - 1));
      }
    } else {
      static_assert(std::same_as<S, IndexSubset>);
      const auto idx = s.indices();
      for (std::size_t i = 0; i < idx.size(); ++i) {
        if (idx[i] < 0 || static_cast<std::size_t>(idx[i]) >= n_rows) {
          fail(i, idx[i]);
        }
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Column views
// ---------------------------------------------------------------------------

namespace detail {

template <class S>
concept AnySubset = SubsetForm<S> || std::same_as<std::remove_cvref_t<S>, Subset>;

template <class C, class S>
constexpr auto make_view(C&& column, S subset) {
  auto base = std::views::all(std::forward<C>(column));
  using Base = decltype(base);
  return std::views::iota(std::size_t{0}, std::size_t{subset.size()}) |
         std::views::transform(
           [base, subset](std::size_t i) -> decltype(auto) {
             return base[static_cast<std::ranges::range_difference_t<Base>>(subset[i])];
           });
}

} // namespace detail

// A view into a ValueColumn through a subset: element i of the view is
// column[subset[i]]. Nothing is copied.
//
// The subset may be a Subset or one of its concrete forms (RangeSubset,
// IndexSubset). With a concrete form, element access has no branch on the
// form; with a Subset, each access branches (well predicted, but it may
// prevent vectorisation). In hot loops, either pass the concrete form or
// use Subset::visit:
//
//   subset.visit([&](const auto& s) {
//     auto v = df::view(column, s);  // concrete-form view
//     ...
//   });
//
// The view is itself a ValueColumn (random-access, sized, same element type),
// so views compose and work with assert_value_column and std algorithms.
// It is a WritableValueColumn exactly when the underlying column is: writing
// view[i] writes column[subset[i]].
//
// The column must be a borrowed range: an lvalue (e.g. a std::vector) or a
// non-owning range such as std::span. Views of temporaries that own their
// elements are rejected at compile time, since they would dangle. The column
// (and, for the index form, its indices) must outlive the view.
//
// Row indices are not bounds-checked; call assert_subset(subset, n_rows)
// first when the subset comes from untrusted input.
template <class C, detail::AnySubset S>
  requires ValueColumn<std::remove_reference_t<C>> &&
           std::ranges::borrowed_range<C>
constexpr auto view(C&& column, S subset) {
  return detail::make_view(std::forward<C>(column), std::move(subset));
}

// A view of all rows of the column (the default subset). Uses the range form
// directly, so element access has no branch.
template <class C>
  requires ValueColumn<std::remove_reference_t<C>> &&
           std::ranges::borrowed_range<C>
constexpr auto view(C&& column) {
  const RangeSubset all(0, static_cast<std::size_t>(std::ranges::size(column)));
  return detail::make_view(std::forward<C>(column), all);
}

} // namespace df

#endif // LEXIS_DF_HPP
