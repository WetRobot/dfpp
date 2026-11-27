// Minimal test harness shared by the df.hpp unit tests. No framework needed.

#ifndef LEXIS_DF_TESTS_HARNESS_HPP
#define LEXIS_DF_TESTS_HARNESS_HPP

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

inline int n_failed = 0;
inline int n_passed = 0;

#define CHECK(expr)                                                          \
  do {                                                                       \
    if (expr) {                                                              \
      ++n_passed;                                                            \
    } else {                                                                 \
      ++n_failed;                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);   \
    }                                                                        \
  } while (0)

// Run `f`; pass iff it throws std::invalid_argument whose message contains
// every substring in `needles`.
template <class F>
bool throws_invalid_argument_with(F&& f, std::vector<std::string> needles) {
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
bool does_not_throw(F&& f) {
  try {
    f();
    return true;
  } catch (...) {
    return false;
  }
}

inline int report() {
  std::printf("%d passed, %d failed\n", n_passed, n_failed);
  return n_failed == 0 ? 0 : 1;
}

#endif // LEXIS_DF_TESTS_HARNESS_HPP
