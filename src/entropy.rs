//! Kolmogorov-Sinai entropy: measure-theoretic entropy via partitions.

use crate::measure::{Measure, MeasureSpace, MAX_STEPS};
use serde::{Deserialize, Serialize};

/// A partition of the state space into disjoint subsets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Partition {
    /// Each element is a set of state indices forming one cell of the partition.
    pub cells: Vec<Vec<usize>>,
}

impl Partition {
    /// Create a partition from cells.
    pub fn new(cells: Vec<Vec<usize>>) -> Self {
        Partition { cells }
    }

    /// The trivial partition: each point is its own cell.
    pub fn point_partition(n: usize) -> Self {
        let n = n.min(crate::measure::MAX_POINTS);
        Partition {
            cells: (0..n).map(|i| vec![i]).collect(),
        }
    }

    /// The coarse partition: one cell containing everything.
    pub fn trivial_partition(n: usize) -> Self {
        let n = n.min(crate::measure::MAX_POINTS);
        Partition {
            cells: vec![(0..n).collect()],
        }
    }

    /// Compute the Shannon entropy of the partition: H(α) = -Σ μ(Aᵢ) ln μ(Aᵢ).
    pub fn entropy(&self, measure: &Measure) -> f64 {
        self.cells
            .iter()
            .map(|cell| {
                let mu = measure.measure_of(cell);
                if mu > 0.0 {
                    -mu * mu.ln()
                } else {
                    0.0
                }
            })
            .sum()
    }

    /// Join (common refinement) of two partitions.
    pub fn join(&self, other: &Partition) -> Partition {
        let mut cells = Vec::new();
        for a in &self.cells {
            let a_set: std::collections::HashSet<usize> = a.iter().copied().collect();
            for b in &other.cells {
                let intersection: Vec<usize> =
                    b.iter().copied().filter(|x| a_set.contains(x)).collect();
                if !intersection.is_empty() {
                    cells.push(intersection);
                }
            }
        }
        Partition { cells }
    }

    /// Refine a partition by applying the transformation.
    /// T⁻¹(α) = {T⁻¹(A) : A ∈ α}
    pub fn preimage_partition(&self, transformation: &crate::measure::Transformation) -> Partition {
        Partition {
            cells: self
                .cells
                .iter()
                .map(|cell| {
                    let mut pre = transformation.preimage(cell);
                    pre.sort();
                    pre.dedup();
                    pre
                })
                .collect(),
        }
    }

    /// Number of cells.
    pub fn num_cells(&self) -> usize {
        self.cells.len()
    }

    /// Cell index of each of `n` points, or `None` if the cells are not disjoint
    /// sets covering 0..n.
    pub(crate) fn labels(&self, n: usize) -> Option<Vec<usize>> {
        let mut label = vec![usize::MAX; n];
        for (i, cell) in self.cells.iter().enumerate() {
            for &x in cell {
                if *label.get(x)? != usize::MAX {
                    return None;
                }
                label[x] = i;
            }
        }
        label.iter().all(|&l| l != usize::MAX).then_some(label)
    }
}

/// Class of each point under "same cells for the first `n_steps` steps": the
/// atoms of ∨_{k<n} T⁻ᵏα. The classes stop splitting within `size` steps.
pub(crate) fn cylinders(
    ms: &MeasureSpace,
    partition: &Partition,
    n_steps: usize,
) -> Option<Vec<usize>> {
    ms.check().ok()?;
    let n = ms.measure.size();
    let rounds = n_steps.min(n);
    if n.checked_mul(rounds)? > MAX_STEPS {
        return None;
    }
    let label = partition.labels(n)?;
    let mut class = vec![0usize; n];
    let mut point: Vec<usize> = (0..n).collect();
    for _ in 0..rounds {
        let mut ids = std::collections::HashMap::new();
        for x in 0..n {
            let next = ids.len();
            class[x] = *ids.entry((class[x], label[point[x]])).or_insert(next);
            point[x] = ms.transformation.map[point[x]];
        }
    }
    Some(class)
}

/// Kolmogorov-Sinai entropy computation.
pub struct KolmogorovSinaiEntropy;

impl KolmogorovSinaiEntropy {
    /// H(∨_{k<n} T⁻ᵏα) / n, the n-step term whose limit is h(T, α).
    ///
    /// `None` for n = 0, an unusable system or cells that are not a partition.
    pub fn partition_entropy(
        ms: &MeasureSpace,
        partition: &Partition,
        n_steps: usize,
    ) -> Option<f64> {
        if n_steps == 0 {
            return None;
        }
        let class = cylinders(ms, partition, n_steps)?;
        let mut mass = vec![0.0; class.len()];
        for (x, &c) in class.iter().enumerate() {
            mass[c] += ms.measure.weights[x];
        }
        let h: f64 = mass
            .iter()
            .filter(|&&m| m > 0.0)
            .map(|&m| -m * m.ln())
            .sum();
        Some(h / n_steps as f64)
    }

    /// h(T) for a finite deterministic system, which is always 0: the joined
    /// partitions stop splitting, so H/n vanishes. `None` if unusable.
    pub fn entropy(ms: &MeasureSpace) -> Option<f64> {
        ms.is_measure_preserving().then_some(0.0)
    }

    /// Compute the conditional entropy H(α | β).
    pub fn conditional_entropy(measure: &Measure, alpha: &Partition, beta: &Partition) -> f64 {
        let mut h = 0.0;
        for b_cell in &beta.cells {
            let mu_b = measure.measure_of(b_cell);
            if mu_b <= 0.0 {
                continue;
            }
            let b_set: std::collections::HashSet<usize> = b_cell.iter().copied().collect();
            for a_cell in &alpha.cells {
                let intersection: Vec<usize> = a_cell
                    .iter()
                    .copied()
                    .filter(|x| b_set.contains(x))
                    .collect();
                let mu_intersection = measure.measure_of(&intersection);
                if mu_intersection > 0.0 {
                    h -= mu_intersection * (mu_intersection / mu_b).ln();
                }
            }
        }
        h
    }

    /// Entropy rate −Σ πᵢ Pᵢⱼ ln Pᵢⱼ. `None` unless the matrix is stochastic and
    /// the distribution matches its size.
    pub fn markov_entropy_rate(
        transition_matrix: &[Vec<f64>],
        stationary: &Measure,
    ) -> Option<f64> {
        crate::markov::check_stochastic(transition_matrix).ok()?;
        if stationary.size() != transition_matrix.len() {
            return None;
        }
        let mut h = 0.0;
        for (pi, row) in stationary.weights.iter().zip(transition_matrix) {
            for &p in row.iter().filter(|&&p| p > 0.0) {
                h -= pi * p * p.ln();
            }
        }
        Some(h).filter(|h| h.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measure::Transformation;

    #[test]
    fn test_partition_entropy_uniform() {
        let m = Measure::uniform(4);
        let p = Partition::point_partition(4);
        let h = p.entropy(&m);
        assert!((h - 4.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_partition_entropy_trivial() {
        let m = Measure::uniform(4);
        let p = Partition::trivial_partition(4);
        let h = p.entropy(&m);
        assert!((h - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_partition_join() {
        let p1 = Partition::new(vec![vec![0, 1], vec![2, 3]]);
        let p2 = Partition::new(vec![vec![0, 2], vec![1, 3]]);
        let joined = p1.join(&p2);
        assert_eq!(joined.num_cells(), 4);
    }

    #[test]
    fn test_conditional_entropy() {
        let m = Measure::uniform(4);
        let alpha = Partition::point_partition(4);
        let beta = Partition::new(vec![vec![0, 1], vec![2, 3]]);
        let h = KolmogorovSinaiEntropy::conditional_entropy(&m, &alpha, &beta);
        // H(α|β) = H(α) - H(β) = ln(4) - ln(2) = ln(2)
        assert!((h - 2.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_markov_entropy_rate() {
        // Uniform 2-state Markov chain with P(i,j) = 0.5
        let p = vec![vec![0.5, 0.5], vec![0.5, 0.5]];
        let stat = Measure::uniform(2);
        let h = KolmogorovSinaiEntropy::markov_entropy_rate(&p, &stat).unwrap();
        assert!((h - 2.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_ks_entropy_cycle() {
        // For a cyclic permutation, KS entropy should be 0
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 2, 3, 0]);
        let ms = MeasureSpace::new(m, t);
        let h = KolmogorovSinaiEntropy::entropy(&ms).unwrap();
        // For a finite cyclic permutation, h(T) = 0
        assert!(h >= -0.01);
    }

    #[test]
    fn test_preimage_partition() {
        let t = Transformation::new(vec![1, 2, 0]);
        let p = Partition::point_partition(3);
        let pre = p.preimage_partition(&t);
        assert_eq!(pre.num_cells(), 3);
    }
}
