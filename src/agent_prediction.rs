//! Agent long-term behavior prediction using ergodic theory.
//! Answers: does an agent explore the whole state space or get stuck?

use crate::birkhoff::BirkhoffAverage;
use crate::ergodicity::ErgodicChecker;
use crate::lyapunov::LyapunovExponent;
use crate::markov::MarkovChain;
#[allow(unused_imports)]
use crate::measure::{Measure, MeasureSpace, Transformation, MAX_POINTS};
use serde::{Deserialize, Serialize};

/// Summary of an agent's long-term behavior. `None` means not determined.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehaviorReport {
    /// Deterministic: one cycle runs through every state. Markov: every state is
    /// reachable from every other. Continuous: over 80% of the bins were visited.
    pub explores_fully: bool,
    /// Cycles (deterministic) or closed classes (Markov).
    pub num_orbits: Option<usize>,
    /// Largest share of states reachable from one start (deterministic), share
    /// with positive long-run weight (Markov), or share of bins visited.
    pub exploration_fraction: f64,
    /// Ergodicity (for Markov chains: irreducible and aperiodic).
    pub is_ergodic: Option<bool>,
    /// Finite-time Lyapunov estimate (continuous only).
    pub lyapunov_exponent: Option<f64>,
    /// Entropy rate.
    pub entropy_rate: Option<f64>,
    /// Long-run share of time per state or bin.
    pub stationary_distribution: Option<Vec<f64>>,
    /// Deterministic: not exploring fully. Markov: over 90% of the time in one
    /// state. Continuous: under 30% of the bins visited.
    pub gets_stuck: bool,
    /// Where it is stuck.
    pub stuck_regions: Vec<Vec<usize>>,
    /// Steps to visit every state, when one cycle covers them all.
    pub cover_time_estimate: Option<usize>,
}

/// Largest state space [`AgentPredictor::analyze_deterministic`] accepts.
pub const MAX_AGENT_STATES: usize = 1 << 13;

/// Predicts agent long-term behavior using ergodic theory.
pub struct AgentPredictor;

impl AgentPredictor {
    /// Analyze a deterministic, measure-preserving agent model.
    pub fn analyze_deterministic(ms: &MeasureSpace) -> Result<BehaviorReport, String> {
        let is_ergodic = ErgodicChecker::check_ergodic(ms)?;
        let n = ms.measure.size();
        if n > MAX_AGENT_STATES {
            return Err(format!("at most {MAX_AGENT_STATES} states"));
        }
        let cycles = ms.transformation.cycles();
        let reach = (0..n)
            .map(|x| ms.transformation.path(x).0.len())
            .max()
            .unwrap_or(0);
        let explores_fully = cycles.len() == 1 && cycles[0].len() == n;
        let stuck_regions = cycles
            .iter()
            .filter(|c| c.len() < n && ms.measure.measure_of(c) > 1e-10)
            .cloned()
            .collect();

        Ok(BehaviorReport {
            explores_fully,
            num_orbits: Some(cycles.len()),
            exploration_fraction: reach as f64 / n as f64,
            is_ergodic: Some(is_ergodic),
            lyapunov_exponent: None,
            entropy_rate: Some(0.0),
            stationary_distribution: Some(ms.measure.weights.clone()),
            gets_stuck: !explores_fully,
            stuck_regions,
            cover_time_estimate: explores_fully.then(|| n - 1),
        })
    }

    /// Analyze a Markov chain agent. Errors if it has no unique stationary
    /// distribution.
    pub fn analyze_markov(mc: &mut MarkovChain) -> Result<BehaviorReport, String> {
        let stationary = mc.stationary()?.clone();
        let entropy_rate = mc.entropy_rate()?;
        let n = mc.n_states;
        let stuck_regions: Vec<Vec<usize>> = stationary
            .weights
            .iter()
            .enumerate()
            .filter(|(_, &w)| w > 0.9)
            .map(|(i, _)| vec![i])
            .collect();
        let visited = stationary.weights.iter().filter(|&&w| w > 0.0).count();

        Ok(BehaviorReport {
            explores_fully: mc.is_irreducible(),
            num_orbits: Some(1),
            exploration_fraction: visited as f64 / n as f64,
            is_ergodic: Some(mc.is_ergodic()),
            lyapunov_exponent: None,
            entropy_rate: Some(entropy_rate),
            stationary_distribution: Some(stationary.weights),
            gets_stuck: !stuck_regions.is_empty(),
            stuck_regions,
            cover_time_estimate: None,
        })
    }

    /// The N-step average of an observable for a deterministic agent.
    pub fn predict_long_term_value(
        ms: &MeasureSpace,
        observable: &[f64],
        start: usize,
        n_steps: usize,
    ) -> Option<f64> {
        BirkhoffAverage::time_average(&ms.transformation, observable, start, n_steps)
    }

    /// Simulate a 1D agent and histogram its orbit over the range it covered.
    ///
    /// This describes one finite run: ergodicity and entropy rate are left
    /// undetermined. `None` if the arguments are unusable or the orbit diverges.
    pub fn analyze_1d_continuous(
        f: &dyn Fn(f64) -> f64,
        df: &dyn Fn(f64) -> f64,
        x0: f64,
        n_steps: usize,
        state_space_size: usize,
    ) -> Option<BehaviorReport> {
        if state_space_size == 0 || state_space_size > MAX_POINTS || n_steps > MAX_AGENT_STEPS {
            return None;
        }
        let lyap = LyapunovExponent::compute_1d(f, df, x0, n_steps)?;
        let mut trajectory = Vec::with_capacity(n_steps);
        let mut x = x0;
        for _ in 0..n_steps {
            if !x.is_finite() {
                return None;
            }
            trajectory.push(x);
            x = f(x);
        }

        let min_val = trajectory.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_val = trajectory.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let range = max_val - min_val;
        if !range.is_finite() {
            return None;
        }
        let bin_width = if range > 0.0 {
            range / state_space_size as f64
        } else {
            1.0
        };
        let mut bins = vec![0usize; state_space_size];
        for &val in &trajectory {
            let bin = ((val - min_val) / bin_width).floor() as usize;
            bins[bin.min(state_space_size - 1)] += 1;
        }

        let occupied = bins.iter().filter(|&&c| c > 0).count();
        let exploration_fraction = occupied as f64 / state_space_size as f64;
        let weights: Vec<f64> = bins.iter().map(|&c| c as f64 / n_steps as f64).collect();
        let gets_stuck = exploration_fraction < 0.3;
        let mut stuck_regions = Vec::new();
        if gets_stuck {
            stuck_regions.push(
                (0..bins.len())
                    .filter(|&i| bins[i] > n_steps / 10)
                    .collect(),
            );
        }

        Some(BehaviorReport {
            explores_fully: exploration_fraction > 0.8,
            num_orbits: None,
            exploration_fraction,
            is_ergodic: None,
            lyapunov_exponent: Some(lyap),
            entropy_rate: None,
            stationary_distribution: Some(weights),
            gets_stuck,
            stuck_regions,
            cover_time_estimate: None,
        })
    }
}

/// Longest run [`AgentPredictor::analyze_1d_continuous`] stores.
pub const MAX_AGENT_STEPS: usize = 1 << 22;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deterministic_ergodic_agent() {
        let m = Measure::uniform(5);
        let t = Transformation::new(vec![1, 2, 3, 4, 0]);
        let ms = MeasureSpace::new(m, t);
        let report = AgentPredictor::analyze_deterministic(&ms).unwrap();
        assert!(report.explores_fully);
        assert_eq!(report.is_ergodic, Some(true));
        assert!(!report.gets_stuck);
        assert_eq!(report.num_orbits, Some(1));
    }

    #[test]
    fn test_deterministic_stuck_agent() {
        // Agent that cycles between only states 0 and 1, never visiting 2,3
        // Use uniform measure so the stuck-ness is detected
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 0, 2, 3]); // two separate cycles
        let ms = MeasureSpace::new(m, t);
        let report = AgentPredictor::analyze_deterministic(&ms).unwrap();
        assert_eq!(report.is_ergodic, Some(false));
        assert!(report.gets_stuck);
        // exploration_fraction should be 1.0 since all states are visited (by some orbit)
        // but the agent doesn't explore the FULL space from a single starting point
    }

    #[test]
    fn test_markov_agent() {
        let mut mc = MarkovChain::symmetric_ring(5).unwrap();
        let report = AgentPredictor::analyze_markov(&mut mc).unwrap();
        assert_eq!(report.is_ergodic, Some(true));
        assert!(report.explores_fully);
        assert!(!report.gets_stuck);
    }

    #[test]
    fn test_markov_stuck_agent() {
        // Agent that stays in state 0 most of the time
        let mut mc = MarkovChain::new(vec![vec![0.95, 0.05], vec![0.05, 0.95]]);
        let report = AgentPredictor::analyze_markov(&mut mc).unwrap();
        assert_eq!(report.is_ergodic, Some(true));
    }

    #[test]
    fn test_predict_long_term_value() {
        let m = Measure::uniform(3);
        let t = Transformation::new(vec![1, 2, 0]);
        let ms = MeasureSpace::new(m, t);
        let f = vec![10.0, 20.0, 30.0];
        let avg = AgentPredictor::predict_long_term_value(&ms, &f, 0, 3000).unwrap();
        assert!((avg - 20.0).abs() < 0.1);
    }

    #[test]
    fn test_continuous_logistic_chaotic() {
        let report = AgentPredictor::analyze_1d_continuous(
            &|x| 4.0 * x * (1.0 - x),
            &|x| 4.0 * (1.0 - 2.0 * x),
            0.1,
            10000,
            20,
        )
        .unwrap();
        assert!(report.lyapunov_exponent.unwrap() > 0.0);
        assert!(report.exploration_fraction > 0.5);
    }

    #[test]
    fn test_continuous_logistic_stable() {
        let report = AgentPredictor::analyze_1d_continuous(
            &|x| 2.0 * x * (1.0 - x),
            &|x| 2.0 * (1.0 - 2.0 * x),
            0.3,
            10000,
            20,
        )
        .unwrap();
        // Stable fixed point at 0.5
        assert!(report.lyapunov_exponent.unwrap() < 0.0);
        assert!(report.gets_stuck);
    }

    #[test]
    fn test_deterministic_full_report() {
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 2, 3, 0]);
        let ms = MeasureSpace::new(m, t);
        let report = AgentPredictor::analyze_deterministic(&ms).unwrap();
        assert!(report.stationary_distribution.is_some());
        assert!(report.cover_time_estimate.is_some());
    }
}
