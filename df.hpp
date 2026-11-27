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
#include <functional>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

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

// A column whose elements are used as keys or positions, not for arithmetic:
// stratum ids, lex.Cst / lex.Xst codes, merge keys, Subset contents.
//
// Elements are integral (hence totally ordered); bool is excluded, as for
// ValueColumn. Note that an integer column satisfies both concepts: the role
// of a column is stated by the concept a function requires, and a
// floating-point column can never be used as an IndexColumn.
template <class C>
concept IndexColumn =
  std::ranges::random_access_range<C> &&
  std::ranges::sized_range<C> &&
  std::integral<std::ranges::range_value_t<C>> &&
  !std::same_as<std::remove_cv_t<std::ranges::range_value_t<C>>, bool>;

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

struct IndexColumnAssertOptions {
  // Require values in non-decreasing order (e.g. merge_df stratum ids).
  bool sorted = false;
  // Require every value to occur at most once (e.g. the indices of a Subset).
  bool unique = false;
};

namespace detail {

[[noreturn]] inline void throw_index_column_error(
  std::string_view column_name,
  const std::string& problem
) {
  std::ostringstream os;
  os << "IndexColumn";
  if (!column_name.empty()) {
    os << " `" << column_name << "`";
  }
  os << ' ' << problem;
  throw std::invalid_argument(os.str());
}

} // namespace detail

// Check that the values of an IndexColumn are usable as positions in or keys
// of something with n entries (e.g. the number of strata, or the number of
// rows of the target df):
//   - every value is in [0, n). This also catches R's NA_integer_, which is
//     INT_MIN and therefore negative;
//   - if options.sorted: values are non-decreasing;
//   - if options.unique: no value occurs twice. With options.sorted too, this
//     means strictly increasing.
//
// Optional, like assert_value_column: nothing in df.hpp calls it implicitly.
// One pass over the column; options.unique without options.sorted also
// allocates n bits.
//
// Throws std::invalid_argument naming the column, the first offending row
// index (0-based), and its value.
template <IndexColumn C>
void assert_index_column(
  const C& column,
  std::size_t n,
  std::string_view column_name = {},
  IndexColumnAssertOptions options = {}
) {
  const auto size = static_cast<std::size_t>(std::ranges::size(column));
  auto it = std::ranges::begin(column);
  std::vector<bool> seen;
  if (options.unique && !options.sorted) {
    seen.assign(n, false);
  }
  for (std::size_t i = 0; i < size; ++i) {
    const auto x = it[static_cast<std::ranges::range_difference_t<C>>(i)];
    std::ostringstream os;
    if (std::cmp_less(x, 0) || !std::cmp_less(x, n)) {
      os << "contains value " << +x << " at row index " << i
         << " (0-based), outside [0, " << n << ")";
      detail::throw_index_column_error(column_name, os.str());
    }
    if (options.sorted && i > 0) {
      const auto prev = it[static_cast<std::ranges::range_difference_t<C>>(i - 1)];
      if (x < prev) {
        os << "is not sorted: value " << +x << " at row index " << i
           << " (0-based) is less than the previous value " << +prev;
        detail::throw_index_column_error(column_name, os.str());
      }
      if (options.unique && x == prev) {
        os << "contains duplicate value " << +x << " at row index " << i
           << " (0-based), first seen at row index " << (i - 1);
        detail::throw_index_column_error(column_name, os.str());
      }
    }
    if (options.unique && !options.sorted) {
      const auto pos = static_cast<std::size_t>(x);
      if (seen[pos]) {
        std::size_t first = 0;
        while (it[static_cast<std::ranges::range_difference_t<C>>(first)] != x) {
          ++first;
        }
        os << "contains duplicate value " << +x << " at row index " << i
           << " (0-based), first seen at row index " << first;
        detail::throw_index_column_error(column_name, os.str());
      }
      seen[pos] = true;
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

// ---------------------------------------------------------------------------
// Column: the type-erased layer
// ---------------------------------------------------------------------------
//
// Two layers:
//   1. The ValueColumn concept is what algorithms require. Numeric code is
//      templated on it and runs on vectors, spans, or views at full speed.
//   2. Column is what a table stores and what bindings (R, Python) build. It
//      is one concrete type holding a named, non-owning span whose element
//      type is decided at run time. visit() hands the concrete span to code
//      of layer 1, so dispatch happens once per column, not per element.
//
// Supported element types are those the bindings produce: double and int
// (R's numeric and integer vectors). The set is closed; to add one (e.g.
// float or std::int64_t for numpy), add it to detail::ColumnElement and to
// Column::Storage.

namespace detail {

template <class T>
concept ColumnElement = std::same_as<T, double> || std::same_as<T, int>;

// A std::span over a supported element type, const or not.
template <class S>
concept ColumnSpan =
  requires { typename S::element_type; } &&
  std::same_as<S, std::span<typename S::element_type>> &&
  ColumnElement<std::remove_const_t<typename S::element_type>>;

// The dynamic-extent span over a contiguous range R, keeping constness:
// std::vector<double>& -> std::span<double>,
// const std::vector<double>& -> std::span<const double>,
// std::array<int, 3>& -> std::span<int>.
template <class R>
using dynamic_span_of =
  std::span<std::remove_reference_t<std::ranges::range_reference_t<R>>>;

[[noreturn]] inline void throw_read_only_column(std::string_view name) {
  std::ostringstream os;
  os << "Column";
  if (!name.empty()) {
    os << " `" << name << "`";
  }
  os << " is read-only; a writable column was required";
  throw std::invalid_argument(os.str());
}

} // namespace detail

class Column {
public:
  using Storage = std::variant<
    std::span<const double>,
    std::span<const int>,
    std::span<double>,
    std::span<int>
  >;

  // An empty, read-only double column with no name.
  Column() = default;

  // From a named contiguous range of a supported element type, e.g. a
  // std::vector<double>, a std::span<const int>, or a span over memory owned
  // by R or numpy. Non-owning: the data must outlive the Column.
  //
  // Writability follows the data: a non-const std::vector<double>& or a
  // std::span<double> gives a writable column; a const vector or a span of
  // const elements gives a read-only one. Temporaries that own their elements
  // (e.g. std::vector<double>{...}) are rejected, since they would dangle.
  template <std::ranges::contiguous_range R>
    requires std::ranges::sized_range<R> &&
             std::ranges::borrowed_range<R> &&
             detail::ColumnSpan<detail::dynamic_span_of<R>>
  Column(std::string name, R&& data)
    : name_(std::move(name)), data_(detail::dynamic_span_of<R>(data)) {}

  const std::string& name() const noexcept { return name_; }

  std::size_t size() const noexcept {
    return std::visit([](auto s) { return s.size(); }, data_);
  }

  // Whether the element type is T (double or int), regardless of constness.
  template <detail::ColumnElement T>
  bool holds() const noexcept {
    return std::holds_alternative<std::span<const T>>(data_) ||
           std::holds_alternative<std::span<T>>(data_);
  }

  bool is_writable() const noexcept {
    return std::holds_alternative<std::span<double>>(data_) ||
           std::holds_alternative<std::span<int>>(data_);
  }

  // The same column, read-only.
  Column as_const() const {
    Column out;
    out.name_ = name_;
    out.data_ = std::visit(
      [](auto s) -> Storage {
        using E = std::remove_const_t<typename decltype(s)::element_type>;
        return std::span<const E>(s);
      },
      data_);
    return out;
  }

  // Call f with the data as std::span<const double> or std::span<const int>
  // (a ValueColumn) and return its result. f is typically a generic lambda;
  // its instantiations must all return the same type.
  template <class F>
  decltype(auto) visit(F&& f) const {
    return std::visit(
      [&](auto s) -> decltype(auto) {
        using E = std::remove_const_t<typename decltype(s)::element_type>;
        return std::invoke(f, std::span<const E>(s));
      },
      data_);
  }

  // Call f with the data as std::span<double> or std::span<int> (a
  // WritableValueColumn). Throws std::invalid_argument naming the column if
  // it is read-only.
  template <class F>
  decltype(auto) visit_writable(F&& f) const {
    using Result = std::invoke_result_t<F&, std::span<double>>;
    return std::visit(
      [&](auto s) -> Result {
        if constexpr (std::is_const_v<typename decltype(s)::element_type>) {
          detail::throw_read_only_column(name_);
        } else {
          return std::invoke(f, s);
        }
      },
      data_);
  }

  // As visit(f), but f receives a read-only view of the rows selected by
  // `subset`, with the subset's concrete form (no per-element branch).
  // Dispatch: element type x subset form, once per call.
  template <class F>
  decltype(auto) visit(const Subset& subset, F&& f) const {
    return visit([&](auto s) -> decltype(auto) {
      return subset.visit([&](const auto& form) -> decltype(auto) {
        return std::invoke(f, df::view(s, form));
      });
    });
  }

  // As visit_writable(f), but f receives a writable view of the rows
  // selected by `subset`. Throws if the column is read-only.
  template <class F>
  decltype(auto) visit_writable(const Subset& subset, F&& f) const {
    return visit_writable([&](auto s) -> decltype(auto) {
      return subset.visit([&](const auto& form) -> decltype(auto) {
        return std::invoke(f, df::view(s, form));
      });
    });
  }

private:
  std::string name_;
  Storage data_ = std::span<const double>();
};

// assert_value_column for a Column: checks its values and names it in the
// error message.
inline void assert_value_column(const Column& column) {
  column.visit([&](auto s) { assert_value_column(s, column.name()); });
}

// assert_index_column for a Column: the column must hold an integral element
// type (int), and its values are checked as for an IndexColumn, naming the
// column in the error message.
inline void assert_index_column(
  const Column& column,
  std::size_t n,
  IndexColumnAssertOptions options = {}
) {
  column.visit([&](auto s) {
    if constexpr (IndexColumn<decltype(s)>) {
      assert_index_column(s, n, column.name(), options);
    } else {
      detail::throw_index_column_error(
        column.name(),
        "holds non-integer elements; an IndexColumn requires integers"
      );
    }
  });
}

// ---------------------------------------------------------------------------
// DataFrame: a table of named Columns
// ---------------------------------------------------------------------------
//
// A DataFrame is an ordered collection of Columns with unique, non-empty
// names and equal lengths. Like Column it is non-owning: copying a DataFrame
// copies the handles, not the data, so it is cheap to pass by value and the
// data must outlive it.
//
// Columns are looked up by name with a linear search. Tables in this project
// have few columns and lookups happen once per column per call, not per row;
// in hot code, look a column up once and keep the reference.

class DataFrameView;

class DataFrame {
public:
  // The empty table: no columns, no rows.
  DataFrame() = default;

  // Throws std::invalid_argument if a name is empty or repeated, or if the
  // columns differ in length.
  explicit DataFrame(std::vector<Column> columns) {
    columns_.reserve(columns.size());
    for (auto& c : columns) {
      add(std::move(c));
    }
  }

  // Append a column. Throws std::invalid_argument if its name is empty or
  // already taken, or its length differs from the table's.
  void add(Column column) {
    if (column.name().empty()) {
      throw std::invalid_argument("DataFrame: column names must be non-empty");
    }
    if (has(column.name())) {
      throw std::invalid_argument(
        "DataFrame: duplicate column name `" + column.name() + "`");
    }
    if (!columns_.empty() && column.size() != n_rows()) {
      std::ostringstream os;
      os << "DataFrame: column `" << column.name() << "` has " << column.size()
         << " rows; the table has " << n_rows();
      throw std::invalid_argument(os.str());
    }
    columns_.push_back(std::move(column));
  }

  std::size_t n_rows() const noexcept {
    return columns_.empty() ? 0 : columns_.front().size();
  }
  std::size_t n_cols() const noexcept { return columns_.size(); }

  bool has(std::string_view name) const noexcept {
    return find(name) != nullptr;
  }

  // The column named `name`. Throws std::invalid_argument listing the
  // available names if there is none.
  const Column& operator[](std::string_view name) const {
    if (const Column* c = find(name)) {
      return *c;
    }
    std::ostringstream os;
    os << "DataFrame has no column `" << name << "`; columns:";
    for (const auto& c : columns_) {
      os << " `" << c.name() << "`";
    }
    throw std::invalid_argument(os.str());
  }

  // The j-th column, 0-based. Throws std::out_of_range if j >= n_cols().
  const Column& column(std::size_t j) const { return columns_.at(j); }

  const std::vector<Column>& columns() const noexcept { return columns_; }

  std::vector<std::string> names() const {
    std::vector<std::string> out;
    out.reserve(columns_.size());
    for (const auto& c : columns_) {
      out.push_back(c.name());
    }
    return out;
  }

  // A new table with the named columns, in the given order. Throws like
  // operator[] for an unknown name, or like add() for a repeated one.
  DataFrame select(const std::vector<std::string>& names) const {
    DataFrame out;
    for (const auto& name : names) {
      out.add((*this)[name]);
    }
    return out;
  }

  // A view of the rows selected by `subset` (by default all rows). Defined
  // below DataFrameView. Not available on temporaries, which would dangle.
  DataFrameView view(Subset subset) const&;
  DataFrameView view() const&;
  DataFrameView view(Subset subset) const&& = delete;
  DataFrameView view() const&& = delete;

private:
  std::vector<Column> columns_;

  const Column* find(std::string_view name) const noexcept {
    for (const auto& c : columns_) {
      if (c.name() == name) {
        return &c;
      }
    }
    return nullptr;
  }
};

// A DataFrame seen through a Subset of its rows. Non-owning: holds a pointer
// to the DataFrame, which must outlive the view.
//
// visit(name, f) / visit_writable(name, f) hand f a view of that column's
// selected rows in its concrete element type and subset form, i.e. a
// (Writable)ValueColumn of layer 1.
//
// Row indices are not bounds-checked when the view is made; call
// assert_subset(subset, frame.n_rows()) first for untrusted input.
class DataFrameView {
public:
  DataFrameView(const DataFrame& frame, Subset subset)
    : frame_(&frame), subset_(subset) {}
  DataFrameView(const DataFrame&& frame, Subset subset) = delete;

  const DataFrame& frame() const noexcept { return *frame_; }
  const Subset& subset() const noexcept { return subset_; }

  std::size_t n_rows() const noexcept { return subset_.size(); }
  std::size_t n_cols() const noexcept { return frame_->n_cols(); }
  bool has(std::string_view name) const noexcept { return frame_->has(name); }

  template <class F>
  decltype(auto) visit(std::string_view name, F&& f) const {
    return (*frame_)[name].visit(subset_, std::forward<F>(f));
  }

  template <class F>
  decltype(auto) visit_writable(std::string_view name, F&& f) const {
    return (*frame_)[name].visit_writable(subset_, std::forward<F>(f));
  }

private:
  const DataFrame* frame_;
  Subset subset_;
};

inline DataFrameView DataFrame::view(Subset subset) const& {
  return DataFrameView(*this, subset);
}

inline DataFrameView DataFrame::view() const& {
  return DataFrameView(*this, full_subset(n_rows()));
}

} // namespace df

#endif // LEXIS_DF_HPP
