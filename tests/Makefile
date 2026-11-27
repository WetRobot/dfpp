CXX ?= g++
CXXFLAGS ?= -std=c++20 -Wall -Wextra -Wpedantic -Werror -g

TESTS := test_value_column test_subset test_view test_column test_index_column test_data_frame

.PHONY: test clean
test: $(TESTS)
	@for t in $(TESTS); do echo "== $$t"; ./$$t || exit 1; done

%: %.cpp ../df.hpp harness.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(TESTS)
