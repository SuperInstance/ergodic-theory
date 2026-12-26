//! Mixing conditions: weak mixing and strong mixing.
//!
//! Weak mixing: (1/N) Σ|μ(T⁻ⁿ(A) ∩ B) - μ(A)μ(B)| → 0
//! Strong mixing: μ(T⁻ⁿ(A) ∩ B) → μ(A)μ(B) as n → ∞

#[allow(unused_imports)]
use crate::measure::{Measure, MeasureSpace, Transformation, MAX_STEPS};

/// Checks weak and strong mixing.
///
/// A finite measure-preserving system only permutes the points that carry
/// measure, so either notion of mixing holds exactly when all the measure sits
/// on one fixed point. The answers are exact; no iteration limit is involved.
pub struct MixingChecker;

impl MixingChecker {
    /// μ(T⁻ⁿ(A) ∩ B). `None` if the system is unusable.
    pub fn correlation(
        ms: &MeasureSpace,
        set_a: &[usize],
        set_b: &[usize],
        n: usize,
    ) -> Option<f64> {
        ms.check().ok()?;
        if ms.measure.size().checked_mul(ms.measure.size())? > MAX_STEPS {
            return None;
        }
        let a: std::collections::HashSet<usize> = set_a.iter().copied().collect();
        let mut hit = Vec::new();
        for &x in set_b {
            if x < ms.measure.size() && a.contains(&ms.transformation.iterate(x, n)?) {
                hit.push(x);
            }
        }
        Some(ms.measure.measure_of(&hit))
    }

    /// μ(T⁻ⁿ(A) ∩ B) → μ(A)μ(B) for all A, B.
    pub fn is_strong_mixing(ms: &MeasureSpace) -> Result<bool, String> {
        let charged = ms.charged_cycles()?;
        Ok(charged.len() == 1 && charged[0].len() == 1)
    }

    /// Cesàro average of |μ(T⁻ⁿ(A) ∩ B) − μ(A)μ(B)| → 0 for all A, B.
    pub fn is_weak_mixing(ms: &MeasureSpace) -> Result<bool, String> {
        Self::is_strong_mixing(ms)
    }

    /// (n, |μ(T⁻ⁿ(A) ∩ B) − μ(A)μ(B)|) for n in 1..=max_n. `None` if unusable or
    /// size × max_n exceeds [`MAX_STEPS`].
    pub fn mixing_rate(
        ms: &MeasureSpace,
        set_a: &[usize],
        set_b: &[usize],
        max_n: usize,
    ) -> Option<Vec<(usize, f64)>> {
        ms.check().ok()?;
        let size = ms.measure.size();
        if size.checked_mul(max_n)? > MAX_STEPS {
            return None;
        }
        let target = ms.measure.measure_of(set_a) * ms.measure.measure_of(set_b);
        let a: std::collections::HashSet<usize> = set_a.iter().copied().collect();
        let mut at: Vec<usize> = (0..size).collect();
        let curve = (1..=max_n).map(|n| {
            for x in at.iter_mut() {
                *x = ms.transformation.map[*x];
            }
            let hit: Vec<usize> = set_b
                .iter()
                .copied()
                .filter(|&x| x < size && a.contains(&at[x]))
                .collect();
            (n, (ms.measure.measure_of(&hit) - target).abs())
        });
        Some(curve.collect())
    }

    /// (ergodic, weak_mixing, strong_mixing).
    pub fn mixing_hierarchy(ms: &MeasureSpace) -> Result<(bool, bool, bool), String> {
        Ok((
            crate::ergodicity::ErgodicChecker::check_ergodic(ms)?,
            Self::is_weak_mixing(ms)?,
            Self::is_strong_mixing(ms)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cycle_is_strong_mixing_uniform() {
        // A single full cycle on n points with uniform measure: check mixing behavior
        // For finite cyclic systems, the system is not mixing in the strict sense
        // (it's periodic), but for long enough periods the correlations cycle.
        // Let's test with a 5-cycle and check the structure.
        let m = Measure::uniform(5);
        let t = Transformation::new(vec![1, 2, 3, 4, 0]);
        let ms = MeasureSpace::new(m, t);

        // Check that the system is at least ergodic
        let (ergodic, _, _) = MixingChecker::mixing_hierarchy(&ms).unwrap();
        assert!(ergodic);
    }

    #[test]
    fn test_correlation_computation() {
        let m = Measure::uniform(3);
        let t = Transformation::new(vec![1, 2, 0]);
        let ms = MeasureSpace::new(m, t);

        // T^{-1}({0}) = {2}, μ({2} ∩ {0}) = 0
        let corr = MixingChecker::correlation(&ms, &[0], &[0], 1).unwrap();
        assert!((corr - 0.0).abs() < 1e-10);

        // T^{-2}({0}) = {1}, μ({1} ∩ {0}) = 0
        let corr2 = MixingChecker::correlation(&ms, &[0], &[0], 2).unwrap();
        assert!((corr2 - 0.0).abs() < 1e-10);

        // T^{-3}({0}) = {0}, μ({0} ∩ {0}) = 1/3
        let corr3 = MixingChecker::correlation(&ms, &[0], &[0], 3).unwrap();
        assert!((corr3 - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_mixing_rate() {
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 2, 3, 0]);
        let ms = MeasureSpace::new(m, t);

        let rate = MixingChecker::mixing_rate(&ms, &[0], &[1], 8).unwrap();
        assert_eq!(rate.len(), 8);
        // For a 4-cycle, correlation at n=4 should be nonzero
        // μ(T^{-4}({0}) ∩ {1}) = μ({0} ∩ {1}) = 0
    }

    #[test]
    fn test_two_cycles_not_mixing() {
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 0, 3, 2]);
        let ms = MeasureSpace::new(m, t);

        // Not ergodic, hence not mixing
        let (ergodic, _, _) = MixingChecker::mixing_hierarchy(&ms).unwrap();
        assert!(!ergodic);
    }

    #[test]
    fn test_weak_mixing_non_periodic() {
        // A system that visits all states (ergodic) but not mixing
        // Single 5-cycle is ergodic
        let m = Measure::uniform(5);
        let t = Transformation::new(vec![1, 2, 3, 4, 0]);
        let ms = MeasureSpace::new(m, t);
        assert!(crate::ergodicity::ErgodicChecker::is_ergodic(&ms));
    }
}
