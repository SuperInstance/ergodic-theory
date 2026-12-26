//! Lyapunov exponents: measure the exponential rate of separation of
//! infinitesimally close trajectories.

use crate::measure::MAX_STEPS;

/// Lyapunov exponent computation for dynamical systems.
pub struct LyapunovExponent;

impl LyapunovExponent {
    /// (1/N) Σ ln|f'(xₙ)| over N steps, an estimate of λ.
    ///
    /// −∞ if the orbit meets a zero derivative. `None` if N is 0 or above
    /// [`MAX_STEPS`], or the orbit stops being finite.
    pub fn compute_1d(
        f: &dyn Fn(f64) -> f64,
        df: &dyn Fn(f64) -> f64,
        x0: f64,
        n_steps: usize,
    ) -> Option<f64> {
        if n_steps == 0 || n_steps > MAX_STEPS {
            return None;
        }
        let mut sum = 0.0;
        let mut x = x0;
        for _ in 0..n_steps {
            let deriv = df(x).abs();
            if !x.is_finite() || !deriv.is_finite() {
                return None;
            }
            sum += deriv.ln();
            x = f(x);
        }
        Some(sum / n_steps as f64)
    }

    /// [`Self::compute_1d`] for the logistic map x → r x (1 − x).
    pub fn logistic(r: f64, x0: f64, n_steps: usize) -> Option<f64> {
        Self::compute_1d(
            &|x| r * x * (1.0 - x),
            &|x| r * (1.0 - 2.0 * x),
            x0,
            n_steps,
        )
    }

    /// Compute the Lyapunov exponent for the baker's map.
    /// (x, y) → (2x mod 1, (y + floor(2x)) / 2)
    /// Lyapunov exponent in x-direction: λ_x = ln(2).
    pub fn bakers_map(_n_steps: usize) -> f64 {
        // The baker's map has λ = ln(2) in the expanding direction
        (2.0_f64).ln()
    }

    /// Compute the Lyapunov exponents for the Arnold cat map.
    /// A = [[2, 1], [1, 1]], eigenvalues determine Lyapunov exponents.
    /// λ₁ = ln((3+√5)/2), λ₂ = -ln((3+√5)/2)
    pub fn arnold_cat() -> (f64, f64) {
        // Eigenvalues of [[2,1],[1,1]] are (3±√5)/2
        let sqrt5 = 5.0_f64.sqrt();
        let lambda1 = ((3.0 + sqrt5) / 2.0).ln();
        let lambda2 = -lambda1; // determinant = 1, so λ₁ + λ₂ = 0
        (lambda1, lambda2)
    }

    /// Estimate λ by following two nearby orbits, renormalising their distance.
    ///
    /// `None` if the arguments are unusable, or the orbits meet or stop being
    /// finite, when no estimate is possible.
    pub fn compute_nearby_1d(
        f: &dyn Fn(f64) -> f64,
        x0: f64,
        delta: f64,
        n_steps: usize,
        renorm_interval: usize,
    ) -> Option<f64> {
        let intervals = n_steps.checked_div(renorm_interval)?;
        if intervals == 0 || n_steps > MAX_STEPS || !delta.is_finite() || delta == 0.0 {
            return None;
        }
        let mut x1 = x0;
        let mut x2 = x0 + delta;
        let mut total = 0.0;
        for _ in 0..intervals {
            for _ in 0..renorm_interval {
                x1 = f(x1);
                x2 = f(x2);
            }
            let separation = (x2 - x1).abs();
            if !separation.is_finite() || separation == 0.0 {
                return None;
            }
            total += (separation / delta.abs()).ln();
            x2 = x1 + delta.abs().copysign(x2 - x1);
        }
        Some(total / (intervals * renorm_interval) as f64)
    }

    /// Both exponents of a 2D map by repeated QR of the Jacobians.
    ///
    /// `None` for N = 0 or above [`MAX_STEPS`], a non-finite orbit or a singular
    /// step.
    pub fn spectrum_2d(
        f: &dyn Fn(f64, f64) -> (f64, f64),
        jacobian: &dyn Fn(f64, f64) -> [[f64; 2]; 2],
        x0: f64,
        y0: f64,
        n_steps: usize,
    ) -> Option<(f64, f64)> {
        if n_steps == 0 || n_steps > MAX_STEPS {
            return None;
        }
        let (mut x, mut y) = (x0, y0);
        let mut q = [[1.0, 0.0], [0.0, 1.0]];
        let (mut sum1, mut sum2) = (0.0, 0.0);
        for _ in 0..n_steps {
            let j = jacobian(x, y);
            let col = |k: usize| {
                [
                    j[0][0] * q[0][k] + j[0][1] * q[1][k],
                    j[1][0] * q[0][k] + j[1][1] * q[1][k],
                ]
            };
            let (a, b) = (col(0), col(1));
            let norm0 = a[0].hypot(a[1]);
            if !norm0.is_finite() || norm0 == 0.0 {
                return None;
            }
            let e = [a[0] / norm0, a[1] / norm0];
            let dot = b[0] * e[0] + b[1] * e[1];
            let p = [b[0] - dot * e[0], b[1] - dot * e[1]];
            let norm1 = p[0].hypot(p[1]);
            if !norm1.is_finite() || norm1 == 0.0 {
                return None;
            }
            sum1 += norm0.ln();
            sum2 += norm1.ln();
            q = [[e[0], p[0] / norm1], [e[1], p[1] / norm1]];
            (x, y) = f(x, y);
        }
        Some((sum1 / n_steps as f64, sum2 / n_steps as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_logistic_chaotic() {
        // r = 4: fully chaotic logistic map, λ = ln(2)
        let lambda = LyapunovExponent::logistic(4.0, 0.1, 100000).unwrap();
        assert!((lambda - 2.0_f64.ln()).abs() < 0.05, "lambda = {lambda}");
    }

    #[test]
    fn test_logistic_stable() {
        // r = 2: stable fixed point, λ < 0
        let lambda = LyapunovExponent::logistic(2.0, 0.3, 10000).unwrap();
        assert!(lambda < 0.0, "lambda = {lambda}");
    }

    #[test]
    fn test_logistic_periodic() {
        // r = 3.2: period-2 cycle, λ < 0
        let lambda = LyapunovExponent::logistic(3.2, 0.5, 100000).unwrap();
        assert!(lambda < 0.01, "lambda = {lambda}");
    }

    #[test]
    fn test_bakers_map_lyapunov() {
        let lambda = LyapunovExponent::bakers_map(1000);
        assert!((lambda - 2.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_arnold_cat_lyapunov() {
        let (l1, l2) = LyapunovExponent::arnold_cat();
        assert!(l1 > 0.0, "l1 = {l1}");
        assert!(l2 < 0.0, "l2 = {l2}");
        // λ₁ + λ₂ = 0 (area-preserving)
        assert!((l1 + l2).abs() < 1e-10);
        let sqrt5 = 5.0_f64.sqrt();
        let expected = ((3.0 + sqrt5) / 2.0).ln();
        assert!((l1 - expected).abs() < 1e-10);
    }

    #[test]
    fn test_nearby_trajectories_logistic() {
        let lambda =
            LyapunovExponent::compute_nearby_1d(&|x| 4.0 * x * (1.0 - x), 0.1, 1e-10, 10000, 10)
                .unwrap();
        // Should be approximately ln(2)
        assert!((lambda - 2.0_f64.ln()).abs() < 0.2, "lambda = {lambda}");
    }

    #[test]
    fn test_2d_spectrum_arnold_cat() {
        let (l1, l2) = LyapunovExponent::spectrum_2d(
            &|x, y| {
                let nx = (2.0 * x + y) % 1.0;
                let ny = (x + y) % 1.0;
                (
                    if nx < 0.0 { nx + 1.0 } else { nx },
                    if ny < 0.0 { ny + 1.0 } else { ny },
                )
            },
            &|_x, _y| [[2.0, 1.0], [1.0, 1.0]],
            0.3,
            0.7,
            10000,
        )
        .unwrap();
        let sqrt5 = 5.0_f64.sqrt();
        let expected = ((3.0 + sqrt5) / 2.0).ln();
        // Should be close to the analytical values
        assert!(
            (l1 - expected).abs() < 0.1,
            "l1 = {l1}, expected = {expected}"
        );
        assert!((l2 + expected).abs() < 0.1, "l2 = {l2}");
    }

    #[test]
    fn test_logistic_r3_bifurcation() {
        // r = 3.0: onset of period-2, λ ≈ 0
        let lambda = LyapunovExponent::logistic(3.0, 0.2, 100000).unwrap();
        assert!(lambda.abs() < 0.1, "lambda = {lambda}");
    }
}
