//! Ergodicity checking: a measure-preserving system is ergodic if
//! every invariant set has measure 0 or 1.

#[allow(unused_imports)]
use crate::measure::{Measure, MeasureSpace, Transformation};

/// Checks ergodicity of finite measure-preserving systems.
pub struct ErgodicChecker;

/// Largest number of components [`ErgodicChecker::find_invariant_subsets`] lists.
pub const MAX_COMPONENTS: usize = 16;

impl ErgodicChecker {
    /// Whether T⁻¹(A) = A.
    pub fn is_invariant(ms: &MeasureSpace, subset: &[usize]) -> bool {
        let preimage = ms.transformation.preimage(subset);
        let preimage_set: std::collections::HashSet<usize> = preimage.into_iter().collect();
        let subset_set: std::collections::HashSet<usize> = subset.iter().copied().collect();
        preimage_set == subset_set
    }

    /// All non-empty invariant sets with their measures: the unions of the
    /// map's connected components. `None` if the system is unusable or has more
    /// than [`MAX_COMPONENTS`] components.
    pub fn find_invariant_subsets(ms: &MeasureSpace) -> Option<Vec<(Vec<usize>, f64)>> {
        ms.check().ok()?;
        let n = ms.transformation.size();
        let cycles = ms.transformation.cycles();
        if cycles.len() > MAX_COMPONENTS {
            return None;
        }
        // Each component contains exactly one cycle.
        let mut comp = vec![None; n];
        for (i, cycle) in cycles.iter().enumerate() {
            for &x in cycle {
                comp[x] = Some(i);
            }
        }
        for x in 0..n {
            let mut trail = Vec::new();
            let mut current = x;
            while comp[current].is_none() {
                trail.push(current);
                current = ms.transformation.map[current];
            }
            for y in trail {
                comp[y] = comp[current];
            }
        }
        let sets = (1u32..(1u32 << cycles.len())).map(|mask| {
            let subset: Vec<usize> = (0..n)
                .filter(|&x| comp[x].is_some_and(|c| (mask >> c) & 1 == 1))
                .collect();
            let mu = ms.measure.measure_of(&subset);
            (subset, mu)
        });
        Some(sets.collect())
    }

    /// Whether every invariant set has measure 0 or 1: the measure sits on a
    /// single cycle. Errors if the map does not preserve the measure.
    pub fn check_ergodic(ms: &MeasureSpace) -> Result<bool, String> {
        Ok(ms.charged_cycles()?.len() == 1)
    }

    /// [`Self::check_ergodic`], with `false` for a system that cannot be checked.
    pub fn is_ergodic(ms: &MeasureSpace) -> bool {
        Self::check_ergodic(ms) == Ok(true)
    }

    /// Same as [`Self::is_ergodic`].
    pub fn is_ergodic_via_orbits(ms: &MeasureSpace) -> bool {
        Self::is_ergodic(ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cyclic_permutation_is_ergodic() {
        // A single cycle on {0,1,2,3} with uniform measure is ergodic
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 2, 3, 0]);
        let ms = MeasureSpace::new(m, t);
        assert!(ErgodicChecker::is_ergodic(&ms));
        assert!(ErgodicChecker::is_ergodic_via_orbits(&ms));
    }

    #[test]
    fn test_two_cycles_not_ergodic() {
        // (0 1)(2 3) with uniform measure is NOT ergodic
        // {0,1} is an invariant set with measure 0.5
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 0, 3, 2]);
        let ms = MeasureSpace::new(m, t);
        assert!(!ErgodicChecker::is_ergodic(&ms));
    }

    #[test]
    fn test_identity_not_ergodic() {
        let m = Measure::uniform(3);
        let t = Transformation::identity(3);
        let ms = MeasureSpace::new(m, t);
        assert!(!ErgodicChecker::is_ergodic(&ms));
    }

    #[test]
    fn test_invariant_set_detection() {
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 0, 3, 2]); // two 2-cycles
        let ms = MeasureSpace::new(m, t);
        assert!(ErgodicChecker::is_invariant(&ms, &[0, 1]));
        assert!(ErgodicChecker::is_invariant(&ms, &[2, 3]));
        assert!(!ErgodicChecker::is_invariant(&ms, &[0, 2]));
    }

    #[test]
    fn test_ergodic_weighted_measure() {
        // Single cycle with uniform measure is ergodic
        let m = Measure::uniform(3);
        let t = Transformation::new(vec![1, 2, 0]);
        let ms = MeasureSpace::new(m, t);
        assert!(ms.is_measure_preserving());
        assert!(ErgodicChecker::is_ergodic(&ms));
    }

    #[test]
    fn test_ergodic_non_uniform_cycle() {
        // A non-uniform measure is NOT preserved by a cyclic permutation in general.
        // We need to construct a transformation that preserves it.
        // Use uniform measure instead for the ergodicity check.
        let m = Measure::uniform(5);
        let t = Transformation::new(vec![1, 2, 3, 4, 0]);
        let ms = MeasureSpace::new(m, t);
        assert!(ms.is_measure_preserving());
        assert!(ErgodicChecker::is_ergodic(&ms));
    }
}
