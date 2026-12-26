use ergodic_theory::*;

#[test]
fn identity_on_32_points_is_not_ergodic() {
    let ms = MeasureSpace::new(Measure::uniform(32), measure::Transformation::identity(32));
    assert!(!ErgodicChecker::is_ergodic(&ms));
}

#[test]
fn path_chain_stationary() {
    let mut mc = MarkovChain::new(vec![
        vec![0.0, 1.0, 0.0],
        vec![0.5, 0.0, 0.5],
        vec![0.0, 1.0, 0.0],
    ]);
    let s = mc.stationary().unwrap().clone();
    for (got, want) in s.weights.iter().zip([0.25, 0.5, 0.25]) {
        assert!((got - want).abs() < 1e-12, "{:?}", s.weights);
    }
}

#[test]
fn flip_chain_has_one_invariant_measure() {
    let pf = PerronFrobeniusOperator::from_markov_chain(&[vec![0.0, 1.0], vec![1.0, 0.0]]).unwrap();
    assert!(PerronFrobeniusOperator::has_unique_invariant(&pf));
}

fn rng(mut s: u64) -> impl FnMut(u64) -> usize {
    move |n| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % n) as usize
    }
}

#[test]
fn chains_agree_with_matrix_powers() {
    let mut next = rng(0x2545_f491_4f6c_dd1d);
    for _ in 0..600 {
        let n = 1 + next(5);
        let p: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut row: Vec<f64> = (0..n).map(|_| [0.0, 0.0, 1.0, 2.0][next(4)]).collect();
                if row.iter().all(|&x| x == 0.0) {
                    row[(i + 1) % n] = 1.0;
                }
                let s: f64 = row.iter().sum();
                row.into_iter().map(|x| x / s).collect()
            })
            .collect();
        let mut mc = MarkovChain::new(p.clone());
        // Wielandt: a primitive matrix has P^((n-1)^2+1) all positive.
        let power = mc.n_step_probabilities((n - 1) * (n - 1) + 1).unwrap();
        assert_eq!(mc.is_ergodic(), power.iter().all(|&x| x > 0.0), "{p:?}");
        // The lazy chain (I+P)/2 has the same stationary laws and no period.
        let lazy = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (p[i][j] + f64::from(i == j)) / 2.0)
                    .collect()
            })
            .collect();
        let far = MarkovChain::new(lazy)
            .n_step_probabilities(1 << 40)
            .unwrap();
        let unique = (0..n).all(|i| (0..n).all(|j| (far[(i, j)] - far[(0, j)]).abs() < 1e-7));
        match mc.stationary() {
            Ok(pi) => {
                assert!(unique, "{p:?}");
                for j in 0..n {
                    assert!((pi.weights[j] - far[(0, j)]).abs() < 1e-7, "{p:?}");
                }
            }
            Err(_) => assert!(!unique, "{p:?}"),
        }
    }
}

#[test]
fn ergodicity_agrees_with_enumerating_subsets() {
    let mut next = rng(0x9e37_79b9_7f4a_7c15);
    for _ in 0..600 {
        let n = 1 + next(6);
        // A random permutation preserves the uniform measure.
        let mut map: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            map.swap(i, next(i as u64 + 1));
        }
        let ms = MeasureSpace::new(Measure::uniform(n), measure::Transformation::new(map));
        let invariant: Vec<Vec<usize>> = (1u32..1 << n)
            .map(|m| (0..n).filter(|&i| m >> i & 1 == 1).collect::<Vec<_>>())
            .filter(|a| ErgodicChecker::is_invariant(&ms, a))
            .collect();
        assert_eq!(ErgodicChecker::is_ergodic(&ms), invariant.len() == 1);
        let listed = ErgodicChecker::find_invariant_subsets(&ms).unwrap();
        assert_eq!(listed.len(), invariant.len());
        assert!(listed.iter().all(|(a, _)| invariant.contains(a)));
    }
}

#[test]
fn time_average_agrees_with_summing() {
    let mut next = rng(0x853c_49e6_748f_ea9b);
    for _ in 0..600 {
        let n = 1 + next(8);
        let t = measure::Transformation::new((0..n).map(|_| next(n as u64)).collect());
        let f: Vec<f64> = (0..n).map(|_| next(100) as f64).collect();
        let (start, steps) = (next(n as u64), 1 + next(60));
        let mut x = start;
        let mut sum = 0.0;
        for k in 0..steps {
            assert_eq!(t.iterate(start, k), Some(x));
            sum += f[x];
            x = t.apply(x).unwrap();
        }
        let got = BirkhoffAverage::time_average(&t, &f, start, steps).unwrap();
        assert!((got - sum / steps as f64).abs() < 1e-9);
    }
}

#[test]
fn unusable_input_is_refused() {
    let bad = MeasureSpace::new(
        Measure::uniform(3),
        measure::Transformation::new(vec![0, 9, 1]),
    );
    assert!(!ErgodicChecker::is_ergodic(&bad) && !bad.is_measure_preserving());
    assert!(Measure::from_weights(vec![f64::NAN]).is_none());
    assert!(MarkovChain::symmetric_ring(0).is_none());
    assert!(MarkovChain::new(vec![vec![1.0], vec![]])
        .stationary()
        .is_err());
    assert_eq!(
        MarkovChain::symmetric_ring(2)
            .unwrap()
            .stationary()
            .unwrap()
            .weights,
        [0.5, 0.5]
    );
}
