//! Measure-preserving transformations and measure spaces.

use serde::{Deserialize, Serialize};

/// Largest state space these types build or analyse.
pub const MAX_POINTS: usize = 1 << 20;
/// Largest number of map applications (or points × steps) one call performs.
pub const MAX_STEPS: usize = 1 << 26;

/// A measure over a finite set of states, one weight per state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Measure {
    /// Measure values for each element. Should sum to 1.0 for probability measures.
    pub weights: Vec<f64>,
}

impl Measure {
    /// Uniform probability measure over `n` elements.
    ///
    /// Empty if `n` is 0 or above [`MAX_POINTS`]; analyses reject an empty measure.
    pub fn uniform(n: usize) -> Self {
        if n == 0 || n > MAX_POINTS {
            return Measure { weights: vec![] };
        }
        Measure {
            weights: vec![1.0 / n as f64; n],
        }
    }

    /// Normalise non-negative finite weights with a positive finite sum.
    pub fn from_weights(weights: Vec<f64>) -> Option<Self> {
        let total: f64 = weights.iter().sum();
        let usable = weights.iter().all(|w| w.is_finite() && *w >= 0.0);
        if !usable || !total.is_finite() || total <= 0.0 {
            return None;
        }
        Some(Measure {
            weights: weights.into_iter().map(|w| w / total).collect(),
        })
    }

    /// Point mass at index `i` of `n` elements.
    pub fn dirac(n: usize, i: usize) -> Option<Self> {
        if i >= n || n > MAX_POINTS {
            return None;
        }
        let mut weights = vec![0.0; n];
        weights[i] = 1.0;
        Some(Measure { weights })
    }

    /// Measure of a set of indices; repeats and unknown indices count nothing.
    pub fn measure_of(&self, subset: &[usize]) -> f64 {
        let set: std::collections::BTreeSet<usize> = subset.iter().copied().collect();
        set.into_iter().filter_map(|i| self.weights.get(i)).sum()
    }

    /// Total measure (should be 1.0 for probability measures).
    pub fn total(&self) -> f64 {
        self.weights.iter().sum()
    }

    /// Number of points in the space.
    pub fn size(&self) -> usize {
        self.weights.len()
    }
}

/// A deterministic transformation T: X -> X on a finite set {0, ..., n-1}.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transformation {
    /// T[i] = image of point i under the transformation.
    pub map: Vec<usize>,
}

impl Transformation {
    /// Create a new transformation from a mapping.
    pub fn new(map: Vec<usize>) -> Self {
        Transformation { map }
    }

    /// Identity transformation on `n` points (empty above [`MAX_POINTS`]).
    pub fn identity(n: usize) -> Self {
        let n = if n > MAX_POINTS { 0 } else { n };
        Transformation {
            map: (0..n).collect(),
        }
    }

    /// Whether every image lies inside the space.
    pub fn is_valid(&self) -> bool {
        let n = self.map.len();
        n <= MAX_POINTS && self.map.iter().all(|&y| y < n)
    }

    /// Image of a point, or `None` if the point or its image is outside.
    pub fn apply(&self, x: usize) -> Option<usize> {
        self.map.get(x).copied().filter(|&y| y < self.map.len())
    }

    /// Preimage T⁻¹(A): all x such that T(x) ∈ A.
    pub fn preimage(&self, subset: &[usize]) -> Vec<usize> {
        let target_set: std::collections::HashSet<usize> = subset.iter().copied().collect();
        (0..self.map.len())
            .filter(|&i| target_set.contains(&self.map[i]))
            .collect()
    }

    /// Forward image T(A), or `None` if a point is outside the space.
    pub fn image(&self, subset: &[usize]) -> Option<Vec<usize>> {
        let set: std::collections::BTreeSet<usize> = subset
            .iter()
            .map(|&i| self.apply(i))
            .collect::<Option<_>>()?;
        Some(set.into_iter().collect())
    }

    /// T^k(x). Any `k` is cheap: the orbit's cycle is used to shorten it.
    pub fn iterate(&self, x: usize, k: usize) -> Option<usize> {
        if !self.is_valid() || x >= self.map.len() {
            return None;
        }
        let (path, entry) = self.path(x);
        Some(at(&path, entry, k))
    }

    /// The first `len` points of the orbit of `x` (`len` ≤ [`MAX_STEPS`]).
    pub fn orbit(&self, x: usize, len: usize) -> Option<Vec<usize>> {
        if !self.is_valid() || x >= self.map.len() || len > MAX_STEPS {
            return None;
        }
        let (path, entry) = self.path(x);
        Some((0..len).map(|k| at(&path, entry, k)).collect())
    }

    /// Distinct points visited from `x`, and where the cycle starts among them.
    /// The map must be valid.
    pub(crate) fn path(&self, x: usize) -> (Vec<usize>, usize) {
        let mut seen = std::collections::HashMap::new();
        let mut path = Vec::new();
        let mut current = x;
        loop {
            if let Some(&entry) = seen.get(&current) {
                return (path, entry);
            }
            seen.insert(current, path.len());
            path.push(current);
            current = self.map[current];
        }
    }

    /// The cycles of a valid map.
    pub(crate) fn cycles(&self) -> Vec<Vec<usize>> {
        let mut walk = vec![usize::MAX; self.map.len()];
        let mut cycles = Vec::new();
        for start in 0..self.map.len() {
            let mut current = start;
            while walk[current] == usize::MAX {
                walk[current] = start;
                current = self.map[current];
            }
            if walk[current] == start {
                let mut cycle = vec![current];
                let mut next = self.map[current];
                while next != current {
                    cycle.push(next);
                    next = self.map[next];
                }
                cycles.push(cycle);
            }
        }
        cycles
    }

    /// Number of points.
    pub fn size(&self) -> usize {
        self.map.len()
    }
}

fn at(path: &[usize], entry: usize, k: usize) -> usize {
    if k < path.len() {
        path[k]
    } else {
        path[entry + (k - entry) % (path.len() - entry)]
    }
}

/// A measure space (X, Σ, μ) with a transformation T.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasureSpace {
    /// The probability measure μ.
    pub measure: Measure,
    /// The transformation T.
    pub transformation: Transformation,
}

impl MeasureSpace {
    /// Create a new measure space.
    pub fn new(measure: Measure, transformation: Transformation) -> Self {
        MeasureSpace {
            measure,
            transformation,
        }
    }

    /// Check that the map stays in the space and the measure is a probability on it.
    pub fn check(&self) -> Result<(), String> {
        let w = &self.measure.weights;
        if w.is_empty() || w.len() != self.transformation.size() {
            return Err("measure and map need the same non-zero size".to_string());
        }
        if !self.transformation.is_valid() {
            return Err("the map leaves the space or is too large".to_string());
        }
        if !w.iter().all(|x| x.is_finite() && *x >= 0.0)
            || (self.measure.total() - 1.0).abs() > 1e-9
        {
            return Err("the weights are not a probability measure".to_string());
        }
        Ok(())
    }

    /// Check μ(T⁻¹(A)) = μ(A). Singletons suffice on a finite space.
    pub fn is_measure_preserving(&self) -> bool {
        self.is_measure_preserving_tol(1e-10)
    }

    /// As [`Self::is_measure_preserving`] with a tolerance; false if unusable.
    pub fn is_measure_preserving_tol(&self, tol: f64) -> bool {
        if self.check().is_err() {
            return false;
        }
        let mut pushed = vec![0.0; self.measure.size()];
        for (x, &y) in self.transformation.map.iter().enumerate() {
            pushed[y] += self.measure.weights[x];
        }
        pushed
            .iter()
            .zip(&self.measure.weights)
            .all(|(a, b)| (a - b).abs() <= tol)
    }

    /// The cycles that carry measure, or why the system cannot be analysed.
    pub(crate) fn charged_cycles(&self) -> Result<Vec<Vec<usize>>, String> {
        self.check()?;
        if !self.is_measure_preserving() {
            return Err("the map does not preserve the measure".to_string());
        }
        Ok(self
            .transformation
            .cycles()
            .into_iter()
            .filter(|c| self.measure.measure_of(c) > 1e-10)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uniform_measure() {
        let m = Measure::uniform(4);
        assert!((m.total() - 1.0).abs() < 1e-10);
        assert!((m.weights[0] - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_dirac_measure() {
        let m = Measure::dirac(5, 2).unwrap();
        assert!((m.measure_of(&[2]) - 1.0).abs() < 1e-10);
        assert!((m.measure_of(&[0]) - 0.0).abs() < 1e-10);
        assert!((m.total() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_from_weights() {
        let m = Measure::from_weights(vec![1.0, 2.0, 3.0]).unwrap();
        assert!((m.total() - 1.0).abs() < 1e-10);
        assert!((m.weights[0] - 1.0 / 6.0).abs() < 1e-10);
        assert!((m.weights[1] - 2.0 / 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_identity_preserves_measure() {
        let m = Measure::uniform(4);
        let t = Transformation::identity(4);
        let ms = MeasureSpace::new(m, t);
        assert!(ms.is_measure_preserving());
    }

    #[test]
    fn test_permutation_preserves_uniform() {
        // A permutation on {0,1,2,3} preserves uniform measure
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![2, 3, 0, 1]); // swap pairs
        let ms = MeasureSpace::new(m, t);
        assert!(ms.is_measure_preserving());
    }

    #[test]
    fn test_non_preserving() {
        // Constant map doesn't preserve non-degenerate measures
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![0, 0, 0, 0]); // everything maps to 0
        let ms = MeasureSpace::new(m, t);
        assert!(!ms.is_measure_preserving());
    }

    #[test]
    fn test_preimage() {
        let t = Transformation::new(vec![1, 2, 0]); // cyclic permutation
        let pre = t.preimage(&[0]);
        assert_eq!(pre, vec![2]);
    }

    #[test]
    fn test_orbit() {
        let t = Transformation::new(vec![1, 2, 0]); // 3-cycle
        let orbit = t.orbit(0, 6).unwrap();
        assert_eq!(orbit, vec![0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn test_iterate() {
        let t = Transformation::new(vec![1, 2, 0]);
        assert_eq!(t.iterate(0, 3).unwrap(), 0);
        assert_eq!(t.iterate(0, 1).unwrap(), 1);
    }
}
