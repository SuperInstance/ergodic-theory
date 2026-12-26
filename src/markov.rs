//! Markov chains as measure-preserving systems.
//! A finite-state Markov chain with stationary distribution induces a
//! measure-preserving transformation on the sequence space.

use crate::entropy::KolmogorovSinaiEntropy;
use crate::measure::{Measure, MAX_STEPS};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// A finite-state Markov chain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarkovChain {
    /// Number of states.
    pub n_states: usize,
    /// Transition matrix P[i][j] = P(X_{n+1} = j | X_n = i).
    pub transition_matrix: Vec<Vec<f64>>,
    /// Stationary distribution (if computed).
    pub stationary: Option<Measure>,
}

impl MarkovChain {
    /// Create a new Markov chain from a transition matrix.
    pub fn new(transition_matrix: Vec<Vec<f64>>) -> Self {
        let n = transition_matrix.len();
        MarkovChain {
            n_states: n,
            transition_matrix,
            stationary: None,
        }
    }

    /// Symmetric random walk on a ring of `n` states (1 ≤ n ≤ [`MAX_STATES`]).
    pub fn symmetric_ring(n: usize) -> Option<Self> {
        if n == 0 || n > MAX_STATES {
            return None;
        }
        let mut p = vec![vec![0.0; n]; n];
        for i in 0..n {
            p[i][(i + 1) % n] += 0.5;
            p[i][(i + n - 1) % n] += 0.5;
        }
        Some(MarkovChain::new(p))
    }

    /// A chain whose columns also sum to 1, so the uniform measure is stationary.
    pub fn doubly_stochastic(transition_matrix: Vec<Vec<f64>>) -> Option<Self> {
        check_stochastic(&transition_matrix).ok()?;
        let n = transition_matrix.len();
        for j in 0..n {
            let column: f64 = transition_matrix.iter().map(|row| row[j]).sum();
            if (column - 1.0).abs() > 1e-9 {
                return None;
            }
        }
        Some(MarkovChain::new(transition_matrix))
    }

    fn check(&self) -> Result<(), String> {
        if self.n_states != self.transition_matrix.len() {
            return Err("n_states does not match the matrix".to_string());
        }
        check_stochastic(&self.transition_matrix)
    }

    /// Solve πP = π, Σπ = 1. Works for periodic chains.
    ///
    /// Errors if the matrix is not stochastic or has more than one closed class,
    /// so that the stationary distribution is not unique.
    pub fn compute_stationary(&mut self) -> Result<&Measure, String> {
        self.stationary = None;
        self.check()?;
        let p = &self.transition_matrix;
        let classes = closed_classes(p);
        let [class] = classes.as_slice() else {
            return Err(format!(
                "{} closed classes: no unique stationary distribution",
                classes.len()
            ));
        };
        let pi = gth(p, class).ok_or("the chain is too ill-conditioned to solve")?;
        Ok(self.stationary.insert(Measure { weights: pi }))
    }

    /// The stationary distribution, computed from the current matrix.
    pub fn stationary(&mut self) -> Result<&Measure, String> {
        self.compute_stationary()
    }

    /// Every state reachable from every other. False for an unusable matrix.
    pub fn is_irreducible(&self) -> bool {
        if self.check().is_err() {
            return false;
        }
        let classes = closed_classes(&self.transition_matrix);
        classes.len() == 1 && classes[0].len() == self.n_states
    }

    /// Irreducible and aperiodic.
    pub fn is_ergodic(&self) -> bool {
        if !self.is_irreducible() {
            return false;
        }
        // Period = gcd of level(u) + 1 - level(v) over edges, levels from a BFS.
        let p = &self.transition_matrix;
        let mut level = vec![usize::MAX; self.n_states];
        level[0] = 0;
        let mut queue = std::collections::VecDeque::from([0usize]);
        let mut period = 0;
        while let Some(u) = queue.pop_front() {
            for (v, &x) in p[u].iter().enumerate() {
                if x <= 0.0 {
                    continue;
                }
                if level[v] == usize::MAX {
                    level[v] = level[u] + 1;
                    queue.push_back(v);
                } else {
                    period = gcd(period, (level[u] + 1).abs_diff(level[v]));
                }
            }
        }
        period == 1
    }

    /// A trajectory of `n_steps` states. `rng` must give numbers in [0, 1).
    pub fn simulate(
        &self,
        start: usize,
        n_steps: usize,
        rng: &mut impl FnMut() -> f64,
    ) -> Option<Vec<usize>> {
        if self.check().is_err() || start >= self.n_states || n_steps > MAX_STEPS {
            return None;
        }
        let mut trajectory = Vec::with_capacity(n_steps);
        let mut current = start;
        for _ in 0..n_steps {
            trajectory.push(current);
            let r = rng();
            if !(0.0..1.0).contains(&r) {
                return None;
            }
            let row = &self.transition_matrix[current];
            let mut cumsum = 0.0;
            let mut next = current;
            // If rounding leaves the sum just below r, the last possible state stays.
            for (j, &x) in row.iter().enumerate().filter(|(_, &x)| x > 0.0) {
                cumsum += x;
                next = j;
                if r < cumsum {
                    break;
                }
            }
            current = next;
        }
        Some(trajectory)
    }

    /// Entropy rate of the stationary chain.
    pub fn entropy_rate(&mut self) -> Result<f64, String> {
        let stat = self.stationary()?.clone();
        KolmogorovSinaiEntropy::markov_entropy_rate(&self.transition_matrix, &stat)
            .ok_or_else(|| "entropy rate is not defined".to_string())
    }

    /// The n-step transition matrix Pⁿ (n = 0 gives the identity).
    pub fn n_step_probabilities(&self, n_steps: usize) -> Option<DMatrix<f64>> {
        self.check().ok()?;
        let n = self.n_states;
        let mut base = DMatrix::from_row_iterator(
            n,
            n,
            self.transition_matrix
                .iter()
                .flat_map(|row| row.iter().copied()),
        );
        let mut result = DMatrix::identity(n, n);
        let mut k = n_steps;
        while k > 0 {
            if k & 1 == 1 {
                result = &result * &base;
            }
            k >>= 1;
            if k > 0 {
                base = &base * &base;
                // Keep rows summing to 1 so rounding does not compound.
                for mut row in base.row_iter_mut() {
                    let s: f64 = row.iter().sum();
                    row /= s;
                }
            }
        }
        Some(result)
    }

    /// Convert to a deterministic measure-preserving system by using the shift map
    /// on pairs of (state, position_in_cycle). Returns a transformation on n_states points
    /// that represents the "most likely" deterministic dynamics.
    pub fn to_deterministic_map(&self) -> Vec<usize> {
        // Map each state to its most likely successor
        (0..self.n_states)
            .map(|i| {
                self.transition_matrix[i]
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(j, _)| j)
                    .unwrap_or(i)
            })
            .collect()
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Largest chain accepted; the solvers are cubic in the number of states.
pub const MAX_STATES: usize = 1024;

/// A square matrix of non-negative finite entries whose rows sum to 1.
pub(crate) fn check_stochastic(p: &[Vec<f64>]) -> Result<(), String> {
    let n = p.len();
    if n == 0 || n > MAX_STATES {
        return Err(format!("a chain needs 1 to {MAX_STATES} states"));
    }
    for (i, row) in p.iter().enumerate() {
        let entries_ok = row.iter().all(|x| x.is_finite() && *x >= 0.0);
        if row.len() != n || !entries_ok || (row.iter().sum::<f64>() - 1.0).abs() > 1e-9 {
            return Err(format!("row {i} is not a distribution over {n} states"));
        }
    }
    Ok(())
}

/// The sets of states that reach each other and nothing else.
pub(crate) fn closed_classes(p: &[Vec<f64>]) -> Vec<Vec<usize>> {
    let n = p.len();
    let reach: Vec<Vec<bool>> = (0..n)
        .map(|start| {
            let mut seen = vec![false; n];
            seen[start] = true;
            let mut stack = vec![start];
            while let Some(u) = stack.pop() {
                for v in 0..n {
                    if p[u][v] > 0.0 && !seen[v] {
                        seen[v] = true;
                        stack.push(v);
                    }
                }
            }
            seen
        })
        .collect();
    (0..n)
        .filter(|&i| (0..n).all(|j| !reach[i][j] || reach[j][i]))
        .filter(|&i| (0..i).all(|j| !reach[i][j]))
        .map(|i| (0..n).filter(|&j| reach[i][j]).collect())
        .collect()
}

/// Grassmann-Taksar-Heyman elimination on one closed class: no subtractions, so
/// small probabilities keep their accuracy.
fn gth(p: &[Vec<f64>], class: &[usize]) -> Option<Vec<f64>> {
    let m = class.len();
    let mut a: Vec<Vec<f64>> = class
        .iter()
        .map(|&i| class.iter().map(|&j| p[i][j]).collect())
        .collect();
    for k in (1..m).rev() {
        let s: f64 = a[k][..k].iter().sum();
        if s <= 0.0 {
            return None;
        }
        for i in 0..k {
            a[i][k] /= s;
            for j in 0..k {
                a[i][j] += a[i][k] * a[k][j];
            }
        }
    }
    let mut x = vec![0.0; m];
    x[0] = 1.0;
    for k in 1..m {
        x[k] = (0..k).map(|i| x[i] * a[i][k]).sum();
    }
    let total: f64 = x.iter().sum();
    let mut pi = vec![0.0; p.len()];
    for (&state, v) in class.iter().zip(x) {
        pi[state] = v / total;
    }
    pi.iter().all(|v| v.is_finite()).then_some(pi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symmetric_ring_stationary() {
        let mut mc = MarkovChain::symmetric_ring(4).unwrap();
        let stat = mc.stationary().unwrap();
        // Should be uniform
        for w in &stat.weights {
            assert!((w - 0.25).abs() < 1e-10);
        }
    }

    #[test]
    fn test_symmetric_ring_irreducible() {
        let mc = MarkovChain::symmetric_ring(4).unwrap();
        assert!(mc.is_irreducible());
    }

    #[test]
    fn test_symmetric_ring_ergodic() {
        // 5-state symmetric ring: has self-loops? No, period is 2 for even, but...
        // Actually, the symmetric ring has period 2 for even n.
        // Use odd n for aperiodicity, or add a self-loop.
        let mc = MarkovChain::symmetric_ring(5).unwrap();
        assert!(mc.is_irreducible());
        assert!(mc.is_ergodic()); // odd n => aperiodic for ring
    }

    #[test]
    fn test_two_state_chain() {
        // Two-state chain: 0→1, 1→0 (periodic, not ergodic)
        let mc = MarkovChain::new(vec![vec![0.0, 1.0], vec![1.0, 0.0]]);
        assert!(mc.is_irreducible());
        assert!(!mc.is_ergodic()); // period 2
    }

    #[test]
    fn test_two_state_ergodic() {
        let mc = MarkovChain::new(vec![vec![0.3, 0.7], vec![0.4, 0.6]]);
        assert!(mc.is_irreducible());
        assert!(mc.is_ergodic());
    }

    #[test]
    fn test_stationary_computation() {
        let mut mc = MarkovChain::new(vec![vec![0.3, 0.7], vec![0.4, 0.6]]);
        let stat = mc.stationary().unwrap();
        // π(0)*0.3 + π(1)*0.4 = π(0) → π(1)*0.4 = π(0)*0.7 → π(0)/π(1) = 4/7
        let ratio = stat.weights[0] / stat.weights[1];
        assert!((ratio - 4.0 / 7.0).abs() < 1e-6);
    }

    #[test]
    fn test_entropy_rate() {
        let mut mc = MarkovChain::doubly_stochastic(vec![vec![0.5, 0.5], vec![0.5, 0.5]]).unwrap();
        let h = mc.entropy_rate().unwrap();
        // Independent coin flips: entropy = ln(2)
        assert!((h - 2.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_n_step_probabilities() {
        let mc = MarkovChain::new(vec![vec![0.5, 0.5], vec![0.5, 0.5]]);
        let p2 = mc.n_step_probabilities(2).unwrap();
        // P^2 = P for this chain
        assert!((p2[(0, 0)] - 0.5).abs() < 1e-10);
        assert!((p2[(0, 1)] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_deterministic_map() {
        let mc = MarkovChain::new(vec![vec![0.1, 0.9], vec![0.8, 0.2]]);
        let map = mc.to_deterministic_map();
        assert_eq!(map[0], 1); // most likely transition from 0 is to 1
        assert_eq!(map[1], 0); // most likely transition from 1 is to 0
    }

    #[test]
    fn test_simulation() {
        let mc = MarkovChain::new(vec![vec![0.5, 0.5], vec![0.5, 0.5]]);
        let mut rng = || 0.3; // deterministic "random"
        let traj = mc.simulate(0, 10, &mut rng).unwrap();
        assert_eq!(traj.len(), 10);
    }
}
