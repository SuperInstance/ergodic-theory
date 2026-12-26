# ergodic-theory

[![crates.io](https://img.shields.io/badge/crates.io-0.2.0-orange)](https://crates.io/crates/ergodic-theory)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![docs](https://docs.rs/ergodic-theory/badge.svg)](https://docs.rs/ergodic-theory)

**Ergodic theory in Rust.** Time averages equal space averages.

---

## What This Does

Ergodic theory studies what happens to dynamical systems in the long run. If you iterate a transformation over and over on a space equipped with a probability measure, does the system "explore everywhere"? Or does it get trapped in sub-regions?

This library answers that question for **finite** systems, plus a few estimates for one and two dimensional maps. It gives you:

- **Measure spaces** and **measure-preserving transformations** on {0, …, n−1}
- **Birkhoff averages** and their exact limits
- **Ergodicity and mixing**, decided exactly from the cycles of the map
- **Entropy** of partitions, and the entropy rate of Markov chains
- **Lyapunov exponent** estimates
- **Perron-Frobenius operator** and **Markov chains**, with stationary distributions solved directly
- **Information rates** along orbits (Shannon-McMillan-Breiman)
- **Behavioral reports** — will an agent explore the full state space or get stuck?

---

## Key Idea

The central theorem of ergodic theory is deceptively simple:

> **Time average = Space average** (for ergodic systems, almost everywhere)

---

## Install

```toml
[dependencies]
ergodic-theory = "0.2"
```

---

## Quick Start

```rust
use ergodic_theory::measure::{Measure, MeasureSpace, Transformation};
use ergodic_theory::{BirkhoffAverage, ErgodicChecker, MarkovChain};

// Four states, uniform measure, one cycle through all of them
let space = MeasureSpace::new(Measure::uniform(4), Transformation::new(vec![1, 2, 3, 0]));
assert_eq!(ErgodicChecker::check_ergodic(&space), Ok(true));

// Birkhoff: the limit of the time average equals the space average
let observable = [1.0, 2.0, 3.0, 4.0];
let (_deviation, equal) =
    BirkhoffAverage::verify_convergence(&space, &observable, 1e-12).unwrap();
assert!(equal);

// A periodic chain still has a stationary distribution
let mut chain = MarkovChain::new(vec![
    vec![0.0, 1.0, 0.0],
    vec![0.5, 0.0, 0.5],
    vec![0.0, 1.0, 0.0],
]);
assert_eq!(chain.stationary().unwrap().weights, [0.25, 0.5, 0.25]);
```

---

## What you can call

| Type | Main functions |
|---|---|
| `Measure`, `Transformation`, `MeasureSpace` | `uniform`, `from_weights`, `dirac`, `apply`, `iterate`, `preimage`, `check`, `is_measure_preserving` |
| `BirkhoffAverage` | `time_average`, `space_average`, `verify_convergence`, `convergence_curve` |
| `ErgodicChecker` | `check_ergodic`, `is_ergodic`, `is_invariant`, `find_invariant_subsets` |
| `MixingChecker` | `correlation`, `mixing_rate`, `is_weak_mixing`, `is_strong_mixing` |
| `entropy::Partition`, `KolmogorovSinaiEntropy` | `entropy`, `partition_entropy`, `conditional_entropy`, `markov_entropy_rate` |
| `LyapunovExponent` | `compute_1d`, `logistic`, `compute_nearby_1d`, `spectrum_2d`, `arnold_cat` |
| `PerronFrobeniusOperator` | `from_markov_chain`, `find_invariant`, `spectral_gap`, `has_unique_invariant` |
| `MarkovChain` | `stationary`, `is_irreducible`, `is_ergodic`, `entropy_rate`, `simulate`, `n_step_probabilities` |
| `ShannonMcMillanBreiman` | `information_rate`, `aep_measure` |
| `AgentPredictor` | `analyze_deterministic`, `analyze_markov`, `analyze_1d_continuous` |

Input that cannot be used gives `None` or an error.

Two facts about finite systems shape the answers: a finite deterministic system has Kolmogorov-Sinai entropy 0, and it is mixing only when all the measure sits on one fixed point. Lyapunov values are finite-time estimates.

---

## The Math

### Measure-Preserving Systems

A **measure-preserving transformation** T on a probability space (X, 𝒜, μ) satisfies:

> μ(T⁻¹(A)) = μ(A) for all measurable A ∈ 𝒜

### Birkhoff's Ergodic Theorem

For an ergodic measure-preserving system (X, 𝒜, μ, T) and f ∈ L¹(μ):

> (1/N) Σᵢ₌₀ᴺ⁻¹ f(Tⁱx) → ∫ f dμ  almost everywhere as N → ∞

### Ergodicity

T is **ergodic** if every T-invariant set has measure 0 or 1:

> T⁻¹(A) = A ⟹ μ(A) ∈ {0, 1}

### Mixing

**Weak mixing**: (1/N) Σⁿ₌₀ᴺ⁻¹ |μ(T⁻ⁿ(A) ∩ B) − μ(A)μ(B)| → 0

**Strong mixing**: μ(T⁻ⁿ(A) ∩ B) → μ(A)μ(B) as n → ∞

Strong mixing ⟹ weak mixing ⟹ ergodic.

### Kolmogorov-Sinai Entropy

h(T) = sup_α h(T, α) where h(T, α) = lim (1/n) H(∨ᵢ₌₀ⁿ⁻¹ T⁻ⁱα)

### Lyapunov Exponents

λ = lim (1/n) Σ ln ‖DT(xᵢ)‖

Positive λ means nearby trajectories diverge exponentially — a hallmark of chaos.

### Shannon-McMillan-Breiman

For an ergodic system with partition α:

> −(1/n) log μ(αⁿ(x)) → h(T)  a.e.

---

## Version history

- **0.2.0** — see `CHANGELOG.md`; release dates: see crates.io.

## License

MIT
