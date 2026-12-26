# Changelog

## 0.2.0

Fixed:
- Stationary distributions are solved directly; periodic chains used to get the uniform vector.
- Ergodicity of large systems no longer panics or takes exponential time, and follows the map's cycles.
- Unique-invariant-measure is decided from the closed classes; periodic chains were reported as not unique.
- Mixing is decided exactly; the old answer depended on the iteration chosen.
- Information rates use the measure, not a count of points.
- `symmetric_ring(1)` and `(2)` had rows that did not sum to 1.

Breaking:
- Most functions return `Option` or `Result`: unusable input, no convergence and undetermined values are no longer numbers.
- Mixing functions and `verify_convergence` lost their iteration arguments; `KolmogorovSinaiEntropy::entropy` returns 0 for any usable finite system.
- `BehaviorReport` fields that are not determined are `None`.
- Licence is MIT.

## 0.1.0

First release.
