We assert C++20 for std::span and concepts.

# Goals

- **Subset**: a concept (or type) which can be supplied as input when making
  views into a df or a column. A Subset selects rows by position.
  + A Subset is one of two forms:
    * an index span: `std::span<const int>` of 0-based row indices. Converting
      R's 1-based indices happens in the binding, not in df.hpp.
    * a begin-end range: the contiguous rows `[begin, end)`, stored as two
      integers. No index vector is materialised.
  + Easy construction of a Subset:
    * from a `std::span<const int>` -> index-span form.
    * from `begin` and `end` -> begin-end form.
    * default: the begin-end of the whole df (or column), i.e. `[0, n_rows)`.
      This is "no subset" (use all rows) and is what a view gets when no
      Subset is supplied. It is built without materialising `0, 1, ..., n - 1`.
  + Both forms expose the same interface: the number of selected rows and the
    i-th selected row index.
  + `Subset` is a class holding either form (`RangeSubset` or `IndexSubset`),
    decided at run time. Interfaces (function parameters, R and Python
    bindings) take a `Subset`. Arbitrary index containers such as
    `std::vector<int>` are not silently accepted as a `Subset`.
  + Hot loops use `Subset::visit` to dispatch once to the concrete form, so
    there is no branch on the form per element.
  + The forms are a closed set (the `SubsetForm` concept). Later we may add
    further forms, e.g. logical masks, in df.hpp without breaking code that
    makes views.

- **ValueColumn**: a concept for columns whose elements we do arithmetic on
  (time scales, `lex.dur`, `h_exp`, output statistics, ...).
  + A random-access, sized range whose element type supports `+`, `-`, `*`,
    `/` (results convertible back to the element type), is regular, and can
    be constructed from `0` (needed for accumulators).
  + `std::span<const double>`, `std::vector<double>`, and spans over R or
    numpy buffers should all satisfy it. Nothing in the concept refers to R.
  + A writable variant (e.g. `WritableValueColumn`) adds the requirement that
    elements can be assigned to. Used for output storage.

- **assert_value_column**: a function which the user of df.hpp may call at
  runtime to check that a ValueColumn's contents are numbers we can safely
  add, subtract, multiply, and divide.
  + The concept already guarantees the operations exist at compile time. This
    function checks the values: no NaN (this also catches R's `NA_real_`) and
    no infinite values. Infinite values are always rejected; there is no
    option to allow them.
  + Optional: nothing in df.hpp calls it implicitly. lexis.hpp or the binding
    decides when it is worth the cost of a full pass over the column.
  + On failure it throws (e.g. `std::invalid_argument`) with the column name,
    the first offending row index, and its value.

- **Column**: the type-erased layer above the ValueColumn concept. Two layers:
  1. The ValueColumn concept is what algorithms require. Numeric code is
     templated on it and runs on vectors, spans, or views at full speed.
  2. `Column` is what a table stores and what bindings (R, Python) build: one
     concrete type holding a name and a non-owning span whose element type is
     decided at run time.
  + Supported element types are those the bindings produce: `double` and
    `int`. The set is closed; adding one (e.g. `float` or `std::int64_t` for
    numpy) is a change in df.hpp.
  + Writability follows the data: a non-const container or `std::span<T>`
    gives a writable column, const data a read-only one. `as_const()` makes a
    read-only copy of a writable column.
  + `visit(f)` calls `f` with a read-only span, `visit_writable(f)` with a
    writable span (or throws if the column is read-only). Dispatch happens
    once per column, not per element.
  + `assert_value_column(column)` checks a Column's values and names it in
    the error message.

- **IndexColumn**: a concept for columns whose elements are used as keys or
  positions, not for arithmetic (stratum ids, `lex.Cst` / `lex.Xst` codes,
  merge keys, Subset contents).
  + A random-access, sized range of integral elements which are totally
    ordered. `bool` is excluded.
  + Index columns are never added or multiplied. Keeping this separate from
    ValueColumn documents the role of each column, and passing a
    floating-point column where an IndexColumn is required is a compile
    error. An integer column satisfies both concepts, so the role is stated
    by the concept a function requires.

- **assert_index_column**: a function which the user of df.hpp may call at
  runtime to check an IndexColumn's values.
  + All values are in `[0, n)` for a caller-supplied `n` (e.g. the number of
    strata or the number of rows in the target df). This also catches R's
    `NA_integer_`, which is `INT_MIN` and therefore negative.
  + Optional extra checks, via `IndexColumnAssertOptions`: sorted
    (non-decreasing; needed e.g. for `merge_df` stratum ids) and unique
    (e.g. for a Subset). Both together mean strictly increasing.
  + An overload takes a `Column`, uses its name in messages, and refuses a
    column of non-integer elements.
  + Optional, like assert_value_column, and throws with the column name, the
    first offending row index, and its value.

- **DataFrame**: a table of named `Column`s.
  + Columns have unique, non-empty names and equal lengths; the constructor
    and `add()` check this and throw otherwise.
  + Non-owning, like `Column`: copying a DataFrame copies handles, not data.
  + Lookup by name (`df["ts_fut"]`, a linear search: tables are narrow and
    lookups happen per column, not per row), by position (`column(j)`), and
    `select(names)` for a table with a subset of the columns.
  + `view(subset)` gives a `DataFrameView`: the table seen through a Subset of
    its rows (all rows by default). Not available on temporaries.
  + `DataFrameView::visit(name, f)` and `visit_writable(name, f)` hand `f` a
    view of that column's selected rows in its concrete element type and
    subset form, i.e. a (Writable)ValueColumn of layer 1. The same is
    available on a single Column as `column.visit(subset, f)`.
