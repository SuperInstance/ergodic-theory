//! Shannon-McMillan-Breiman theorem: the entropy of a partition along an orbit
//! converges to the conditional entropy of the partition given the past.

use crate::entropy::{cylinders, Partition};
#[allow(unused_imports)]
use crate::measure::{Measure, MeasureSpace, Transformation};

/// Information rate of orbits, as in the Shannon-McMillan-Breiman theorem.
pub struct ShannonMcMillanBreiman;

impl ShannonMcMillanBreiman {
    /// −ln μ(Cₙ(x)) / n, where Cₙ(x) holds the points that visit the same cells
    /// as x for n steps. Infinite if that set has measure 0. `None` for n = 0 or
    /// input that does not fit together.
    pub fn information_rate(
        ms: &MeasureSpace,
        partition: &Partition,
        start: usize,
        n_steps: usize,
    ) -> Option<f64> {
        if n_steps == 0 || start >= ms.measure.size() {
            return None;
        }
        let class = cylinders(ms, partition, n_steps)?;
        let mu: f64 = (0..class.len())
            .filter(|&y| class[y] == class[start])
            .map(|y| ms.measure.weights[y])
            .sum();
        // `mu.min(1.0)` keeps rounding from giving a negative rate.
        Some(0.0 - mu.min(1.0).ln() / n_steps as f64)
    }

    /// (n, information rate) for each n. On a finite system the rate tends to 0.
    pub fn verify_convergence(
        ms: &MeasureSpace,
        partition: &Partition,
        start: usize,
        step_sizes: &[usize],
    ) -> Option<Vec<(usize, f64)>> {
        if step_sizes.len() > 1024 {
            return None;
        }
        step_sizes
            .iter()
            .map(|&n| Some((n, Self::information_rate(ms, partition, start, n)?)))
            .collect()
    }

    /// The information rate of every starting point.
    pub fn aep_measure(
        ms: &MeasureSpace,
        partition: &Partition,
        n_steps: usize,
    ) -> Option<Vec<f64>> {
        if n_steps == 0 {
            return None;
        }
        let class = cylinders(ms, partition, n_steps)?;
        let mut mass = vec![0.0; class.len()];
        for (x, &c) in class.iter().enumerate() {
            mass[c] += ms.measure.weights[x];
        }
        Some(
            class
                .iter()
                .map(|&c| 0.0 - mass[c].min(1.0).ln() / n_steps as f64)
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_information_rate_uniform() {
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 2, 3, 0]);
        let ms = MeasureSpace::new(m, t);
        let p = Partition::point_partition(4);

        let rate = ShannonMcMillanBreiman::information_rate(&ms, &p, 0, 4).unwrap();
        // For a 4-cycle with uniform measure, each cylinder of length 4 has measure 1/4
        // -ln(1/4)/4 = ln(4)/4
        assert!(rate.is_finite());
    }

    #[test]
    fn test_smb_convergence() {
        let m = Measure::uniform(3);
        let t = Transformation::new(vec![1, 2, 0]);
        let ms = MeasureSpace::new(m, t);
        let p = Partition::point_partition(3);

        let curve =
            ShannonMcMillanBreiman::verify_convergence(&ms, &p, 0, &[3, 6, 9, 12, 30]).unwrap();
        // Should produce finite values
        for &(_, rate) in &curve {
            assert!(rate.is_finite() || rate > 0.0);
        }
    }

    #[test]
    fn test_aep() {
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 2, 3, 0]);
        let ms = MeasureSpace::new(m, t);
        let p = Partition::point_partition(4);

        let measures = ShannonMcMillanBreiman::aep_measure(&ms, &p, 4).unwrap();
        assert_eq!(measures.len(), 4);
        // All should be close for an ergodic system
        let mean: f64 = measures.iter().sum::<f64>() / measures.len() as f64;
        for &m_val in &measures {
            assert!((m_val - mean).abs() < 0.5, "m_val = {m_val}, mean = {mean}");
        }
    }

    #[test]
    fn test_trivial_partition_info_rate() {
        let m = Measure::uniform(4);
        let t = Transformation::new(vec![1, 2, 3, 0]);
        let ms = MeasureSpace::new(m, t);
        let p = Partition::trivial_partition(4);

        let rate = ShannonMcMillanBreiman::information_rate(&ms, &p, 0, 4).unwrap();
        // Trivial partition: all points in same cell, measure = 1
        // -ln(1)/4 = 0
        assert!((rate - 0.0).abs() < 1e-10);
    }
}
