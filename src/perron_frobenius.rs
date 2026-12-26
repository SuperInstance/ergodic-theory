//! Perron-Frobenius operator (transfer operator) for computing invariant measures.

use crate::markov::{check_stochastic, closed_classes, MAX_STATES};
use crate::measure::{Measure, MAX_STEPS};
use nalgebra::DMatrix;

/// The Perron-Frobenius operator P acting on densities.
///
/// For a finite system it is the transpose of the transition matrix, so its
/// columns are distributions.
pub struct PerronFrobeniusOperator;

impl PerronFrobeniusOperator {
    /// P[j][i] = 1 if T(i) = j. `None` if the map leaves the space.
    pub fn from_deterministic_map(map: &[usize]) -> Option<DMatrix<f64>> {
        let rows: Vec<Vec<(usize, f64)>> = map.iter().map(|&j| vec![(j, 1.0)]).collect();
        Self::from_stochastic_map(&rows)
    }

    /// The transpose of a stochastic transition matrix.
    pub fn from_markov_chain(transition_matrix: &[Vec<f64>]) -> Option<DMatrix<f64>> {
        check_stochastic(transition_matrix).ok()?;
        let n = transition_matrix.len();
        Some(DMatrix::from_fn(n, n, |j, i| transition_matrix[i][j]))
    }

    /// Point i moves to j with probability p. `None` unless every point's
    /// entries form a distribution over at most [`MAX_STATES`] points.
    pub fn from_stochastic_map(probabilities: &[Vec<(usize, f64)>]) -> Option<DMatrix<f64>> {
        let n = probabilities.len();
        if n == 0 || n > MAX_STATES {
            return None;
        }
        let mut rows = vec![vec![0.0; n]; n];
        for (i, transitions) in probabilities.iter().enumerate() {
            for &(j, p) in transitions {
                if p < 0.0 {
                    return None;
                }
                *rows[i].get_mut(j)? += p;
            }
        }
        Self::from_markov_chain(&rows)
    }

    /// The transition matrix back from a column-stochastic operator.
    fn chain(pf: &DMatrix<f64>) -> Option<Vec<Vec<f64>>> {
        if pf.nrows() != pf.ncols() || pf.nrows() > MAX_STATES {
            return None;
        }
        let rows: Vec<Vec<f64>> = pf
            .column_iter()
            .map(|c| c.iter().copied().collect())
            .collect();
        check_stochastic(&rows).ok()?;
        Some(rows)
    }

    /// One step of the operator. `None` if the sizes differ.
    pub fn apply(pf: &DMatrix<f64>, density: &Measure) -> Option<Measure> {
        if pf.ncols() != density.size() {
            return None;
        }
        let d = nalgebra::DVector::from_vec(density.weights.clone());
        let result = pf * d;
        Some(Measure {
            weights: result.iter().copied().collect(),
        })
    }

    /// Iterate from the uniform density until the step change is below `tol`.
    ///
    /// `None` if it has not settled after `n_iterations` (a periodic operator
    /// may never settle) or the input is unusable.
    pub fn find_invariant(pf: &DMatrix<f64>, n_iterations: usize, tol: f64) -> Option<Measure> {
        Self::chain(pf)?;
        let n = pf.nrows();
        if tol.is_nan() || n_iterations.checked_mul(n * n)? > MAX_STEPS * 16 {
            return None;
        }
        let mut density = nalgebra::DVector::from_element(n, 1.0 / n as f64);
        for _ in 0..n_iterations {
            let mut next = pf * &density;
            next /= next.sum();
            let diff: f64 = (&next - &density).iter().map(|x| x.abs()).sum();
            density = next;
            if diff <= tol {
                return Some(Measure {
                    weights: density.iter().copied().collect(),
                });
            }
        }
        None
    }

    /// |λ₁| − |λ₂|. It is 0 for periodic and reducible operators. `None` if the
    /// eigenvalue iteration does not finish or the input is unusable.
    pub fn spectral_gap(pf: &DMatrix<f64>) -> Option<f64> {
        Self::chain(pf)?;
        if pf.nrows() < 2 {
            return Some(1.0);
        }
        let schur = pf.clone().try_schur(f64::EPSILON, 10_000)?;
        let mut magnitudes: Vec<f64> = schur
            .complex_eigenvalues()
            .iter()
            .map(|z| z.norm())
            .collect();
        magnitudes.sort_by(|a, b| b.total_cmp(a));
        Some((magnitudes[0] - magnitudes[1]).max(0.0))
    }

    /// Whether exactly one invariant probability exists: the chain has one closed
    /// class. Decided from which entries are positive. False if unusable.
    pub fn has_unique_invariant(pf: &DMatrix<f64>) -> bool {
        Self::chain(pf).is_some_and(|rows| closed_classes(&rows).len() == 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pf_deterministic_cycle() {
        let pf = PerronFrobeniusOperator::from_deterministic_map(&[1, 2, 0]).unwrap();
        let inv = PerronFrobeniusOperator::find_invariant(&pf, 1000, 1e-12).unwrap();
        // Should be uniform for a cycle
        for w in &inv.weights {
            assert!((w - 1.0 / 3.0).abs() < 1e-6, "w = {w}");
        }
    }

    #[test]
    fn test_pf_markov_chain() {
        let pf =
            PerronFrobeniusOperator::from_markov_chain(&[vec![0.5, 0.5], vec![0.3, 0.7]]).unwrap();
        let inv = PerronFrobeniusOperator::find_invariant(&pf, 1000, 1e-12).unwrap();
        // π(0)*0.5 + π(1)*0.3 = π(0) → π(1)*0.3 = π(0)*0.5 → π(0)/π(1) = 3/5
        let ratio = inv.weights[0] / inv.weights[1];
        assert!((ratio - 0.6).abs() < 1e-6, "ratio = {ratio}");
    }

    #[test]
    fn test_pf_apply_preserves_total() {
        let pf = PerronFrobeniusOperator::from_deterministic_map(&[1, 2, 0]).unwrap();
        let density = Measure::uniform(3);
        let result = PerronFrobeniusOperator::apply(&pf, &density).unwrap();
        assert!((result.total() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pf_identity() {
        let pf = PerronFrobeniusOperator::from_deterministic_map(&[0, 1, 2]).unwrap();
        let inv = PerronFrobeniusOperator::find_invariant(&pf, 100, 1e-12).unwrap();
        // Any measure is invariant for the identity; power method converges to initial
        assert!((inv.total() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_spectral_gap() {
        let pf =
            PerronFrobeniusOperator::from_markov_chain(&[vec![0.5, 0.5], vec![0.5, 0.5]]).unwrap();
        let gap = PerronFrobeniusOperator::spectral_gap(&pf).unwrap();
        // For iid chain, second eigenvalue is 0
        assert!(gap > 0.5, "gap = {gap}");
    }

    #[test]
    fn test_unique_invariant() {
        let pf =
            PerronFrobeniusOperator::from_markov_chain(&[vec![0.5, 0.5], vec![0.5, 0.5]]).unwrap();
        assert!(PerronFrobeniusOperator::has_unique_invariant(&pf));
    }

    #[test]
    fn test_stochastic_map() {
        let pf = PerronFrobeniusOperator::from_stochastic_map(&[
            vec![(0, 0.5), (1, 0.5)],
            vec![(0, 0.3), (1, 0.7)],
        ])
        .unwrap();
        let inv = PerronFrobeniusOperator::find_invariant(&pf, 1000, 1e-12).unwrap();
        assert!((inv.total() - 1.0).abs() < 1e-10);
    }
}
