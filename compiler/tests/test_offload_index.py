"""Section bounds are the exact integers, and say when they cannot be."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_wide_bounds_are_the_exact_integers_and_say_when_they_cannot_be(
    tmp_path,
):
    cxx = shutil.which("g++-14") or shutil.which("g++")
    if cxx is None:
        pytest.skip("C++ compiler required")
    source = tmp_path / "wide.cpp"
    source.write_text(WIDE)
    build = subprocess.run(
        [
            cxx,
            "-O2",
            "-std=c++17",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
            str(Path(__file__).resolve().parents[1] / "runtime"),
            str(source),
            "-o",
            str(tmp_path / "wide"),
        ],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    run = subprocess.run(
        [str(tmp_path / "wide")], text=True, capture_output=True, timeout=30
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert (
        run.stdout.strip() == "CHECKS 200000 MISMATCHES 0 EDGES 1 0 1 0 0 0 1"
    )


# Bounds as the generated code writes them, against the same terms in the extended floating-point type that
# held them before: sums, products, quotients, least and greatest of sizes and bounds of the source.
WIDE = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include "offload.hpp"
using namespace generated_kernels;
long long reference_index(long double value, bool &valid) {
 if (!std::isfinite(value) || value < static_cast<long double>(std::numeric_limits<long long>::min()) ||
     value > static_cast<long double>(std::numeric_limits<long long>::max()) || std::trunc(value) != value) {
  valid = false; return 0;
 }
 return static_cast<long long>(value);
}
int main() {
 std::uint64_t rng = 0x9e3779b97f4a7c15ULL; std::size_t checked = 0, mismatches = 0;
 auto next = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
 for (int i = 0; i < 200000; ++i) {
  const int lb = static_cast<int>(next() % 2001) - 1000, n = static_cast<int>(next() % 100000), d = static_cast<int>(next() % 9) - 4;
  const std::size_t extent = static_cast<std::size_t>(next() % 4000000000ULL);
  const long long step = static_cast<long long>(next() % 2000001ULL) - 1000000LL;
  bool a = true, b = true;
  const auto wide = offload::index(offload::least({(offload::Wide(extent) * offload::Wide(step)) + (-offload::Wide(lb)),
      offload::greatest({offload::quotient(((offload::Wide(n) - offload::Wide(lb)) + offload::Wide(1LL)), offload::Wide(d)),
                         (+offload::Wide(n)) * offload::Wide(n)})}), a);
  long double q = (static_cast<long double>(n) - static_cast<long double>(lb) + 1.0L) / static_cast<long double>(d);
  const long double floating = std::min(static_cast<long double>(extent) * static_cast<long double>(step) - static_cast<long double>(lb),
      std::max(std::trunc(q), static_cast<long double>(n) * static_cast<long double>(n)));
  const auto reference = reference_index(floating, b);
  if (d == 0) { if (a) ++mismatches; } else if (a != b || wide != reference) ++mismatches;
  ++checked;
 }
 const long long big = std::numeric_limits<long long>::max();
 bool in_range = true, beyond = true, back = true, by_zero = true, left = true, lowest = true, exact = true;
 offload::index(offload::Wide(big), in_range);
 offload::index(offload::Wide(big) + offload::Wide(1LL), beyond);
 offload::index(offload::quotient(offload::Wide(big) * offload::Wide(4LL), offload::Wide(8LL)), back);
 offload::index(offload::quotient(offload::Wide(1LL), offload::Wide(0LL)), by_zero);
 const auto square = offload::Wide(big) * offload::Wide(big);
 offload::index(offload::quotient(square * square, square), left);
 offload::index(offload::Wide(std::numeric_limits<long long>::min()) - offload::Wide(1LL), lowest);
 exact = offload::index(-offload::Wide(std::numeric_limits<std::size_t>::max()) + offload::Wide(std::numeric_limits<std::size_t>::max()), exact) == 0 && exact;
 std::printf("CHECKS %zu MISMATCHES %zu EDGES %d %d %d %d %d %d %d\n", checked, mismatches, int(in_range), int(beyond), int(back),
             int(by_zero), int(left), int(lowest), int(exact));
 return mismatches != 0;
}
"""
