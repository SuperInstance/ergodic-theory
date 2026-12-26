//! Birkhoff's Ergodic Theorem: for an ergodic measure-preserving system,
//! the time average of an observable equals the space average almost everywhere.

use crate::measure::{Measure, MeasureSpace, Transformation, MAX_STEPS};

/// Computes Birkhoff (time) averages and compares them with space averages.
pub struct BirkhoffAverage;

impl BirkhoffAverage {
    fn usable(transformation: &Transformation, observable: &[f64]) -> bool {
        transformation.is_valid()
            && observable.len() == transformation.size()
            && observable.iter().all(|f| f.is_finite())
    }

    /// (1/N) Σ_{k<N} f(T^k(x)). `None` for N = 0 or input that does not fit
    /// together. The cycle is used to sum large N quickly.
    pub fn time_average(
        transformation: &Transformation,
        observable: &[f64],
        start: usize,
        n_steps: usize,
    ) -> Option<f64> {
        if n_steps == 0 || start >= observable.len() || !Self::usable(transformation, observable) {
            return None;
        }
        let (path, entry) = transformation.path(start);
        let sum = |p: &[usize]| p.iter().map(|&x| observable[x]).sum::<f64>();
        let total = if n_steps <= path.len() {
            sum(&path[..n_steps])
        } else {
            let cycle = &path[entry..];
            let rest = n_steps - entry;
            sum(&path[..entry])
                + (rest / cycle.len()) as f64 * sum(cycle)
                + sum(&cycle[..rest % cycle.len()])
        };
        Some(total / n_steps as f64).filter(|a| a.is_finite())
    }

    /// The space average ∫ f dμ = Σ f(i) μ(i). `None` if the lengths differ.
    pub fn space_average(measure: &Measure, observable: &[f64]) -> Option<f64> {
        if measure.size() != observable.len() || observable.is_empty() {
            return None;
        }
        let avg: f64 = measure
            .weights
            .iter()
            .zip(observable)
            .map(|(w, f)| w * f)
            .sum();
        Some(avg).filter(|a| a.is_finite())
    }

    /// (start, time average) for every starting point. `None` if unusable or
    /// size² exceeds [`MAX_STEPS`].
    pub fn all_time_averages(
        transformation: &Transformation,
        observable: &[f64],
        n_steps: usize,
    ) -> Option<Vec<(usize, f64)>> {
        let n = transformation.size();
        if n.checked_mul(n)? > MAX_STEPS {
            return None;
        }
        (0..n)
            .map(|s| {
                Some((
                    s,
                    Self::time_average(transformation, observable, s, n_steps)?,
                ))
            })
            .collect()
    }

    /// Compare the exact limit of the time average with the space average over
    /// every point of positive measure. Returns (largest deviation, within
    /// `tolerance`). `None` if the map does not preserve the measure.
    pub fn verify_convergence(
        ms: &MeasureSpace,
        observable: &[f64],
        tolerance: f64,
    ) -> Option<(f64, bool)> {
        if !Self::usable(&ms.transformation, observable) || tolerance.is_nan() {
            return None;
        }
        let space = Self::space_average(&ms.measure, observable)?;
        let mut worst = 0.0f64;
        for cycle in ms.charged_cycles().ok()? {
            let limit = cycle.iter().map(|&x| observable[x]).sum::<f64>() / cycle.len() as f64;
            worst = worst.max((limit - space).abs());
        }
        Some((worst, worst <= tolerance))
    }

    /// (N, largest deviation from the space average over all starts).
    pub fn convergence_curve(
        ms: &MeasureSpace,
        observable: &[f64],
        step_sizes: &[usize],
    ) -> Option<Vec<(usize, f64)>> {
        let space = Self::space_average(&ms.measure, observable)?;
        if step_sizes.len() > 1024 {
            return None;
        }
        step_sizes
            .iter()
            .map(|&n| {
                let all = Self::all_time_averages(&ms.transformation, observable, n)?;
                let worst = all
                    .iter()
                    .fold(0.0f64, |m, (_, a)| m.max((a - space).abs()));
                Some((n, worst))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_time_average_identity() {
        // Identity map: time average = f(start)
        let t = Transformation::identity(3);
        let f = vec![1.0, 2.0, 3.0];
        let avg = BirkhoffAverage::time_average(&t, &f, 1, 100).unwrap();
        assert!((avg - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_time_average_cycle() {
        // 3-cycle: time average of f should be (f(0)+f(1)+f(2))/3 for large N
        let t = Transformation::new(vec![1, 2, 0]);
        let f = vec![1.0, 2.0, 3.0];
        let avg = BirkhoffAverage::time_average(&t, &f, 0, 3000).unwrap();
        let expected = (1.0 + 2.0 + 3.0) / 3.0;
        assert!((avg - expected).abs() < 1e-3);
    }

    #[test]
    fn test_space_average() {
        let m = Measure::uniform(4);
        let f = vec![1.0, 2.0, 3.0, 4.0];
        let avg = BirkhoffAverage::space_average(&m, &f).unwrap();
        assert!((avg - 2.5).abs() < 1e-10);
    }

    #[test]
    fn test_birkhoff_convergence_ergodic() {
        // Ergodic system: Birkhoff averages converge to space average
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 2, 3, 0]); // 4-cycle
        let ms = MeasureSpace::new(m, t);
        let f = vec![1.0, 3.0, 5.0, 7.0];
        let (max_dev, converged) = BirkhoffAverage::verify_convergence(&ms, &f, 0.01).unwrap();
        assert!(converged, "max_dev = {max_dev}");
    }

    #[test]
    fn test_birkhoff_non_ergodic_doesnt_converge() {
        // Non-ergodic: time averages may not equal space average
        let t = Transformation::new(vec![1, 0, 3, 2]); // two 2-cycles
        let f = vec![1.0, 3.0, 10.0, 20.0];
        // Starting from 0: avg = (1+3)/2 = 2
        // Starting from 2: avg = (10+20)/2 = 15
        // Space average = (1+3+10+20)/4 = 8.5
        let avg0 = BirkhoffAverage::time_average(&t, &f, 0, 1000).unwrap();
        let avg2 = BirkhoffAverage::time_average(&t, &f, 2, 1000).unwrap();
        assert!((avg0 - 2.0).abs() < 0.1);
        assert!((avg2 - 15.0).abs() < 0.1);
        // Neither equals the space average of 8.5
        assert!((avg0 - 8.5).abs() > 1.0);
        assert!((avg2 - 8.5).abs() > 1.0);
    }

    #[test]
    fn test_convergence_curve() {
        let m = Measure::uniform(3);
        let t = Transformation::new(vec![1, 2, 0]);
        let ms = MeasureSpace::new(m, t);
        let f = vec![1.0, 2.0, 3.0];
        let curve = BirkhoffAverage::convergence_curve(&ms, &f, &[10, 100, 1000, 10000]).unwrap();
        // Deviation should generally decrease
        assert!(curve.last().unwrap().1 < curve.first().unwrap().1);
    }

    #[test]
    fn test_birkhoff_weighted_measure() {
        // Uniform measure with 3-cycle
        let m = Measure::uniform(3);
        let t = Transformation::new(vec![1, 2, 0]);
        let _ms = MeasureSpace::new(m.clone(), t.clone());
        let f = vec![10.0, 20.0, 30.0];
        let space_avg = BirkhoffAverage::space_average(&m, &f).unwrap();
        let time_avg = BirkhoffAverage::time_average(&t, &f, 0, 6000).unwrap();
        assert!((time_avg - space_avg).abs() < 0.1);
    }
}
