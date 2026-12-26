#![deny(unsafe_code)]
//! # ergodic-theory
//!
//! Ergodic theory library implementing the mathematics of long-term statistical
//! behavior of dynamical systems. Covers measure-preserving transformations,
//! ergodicity, Birkhoff's ergodic theorem, mixing, Kolmogorov-Sinai entropy,
//! Lyapunov exponents, Perron-Frobenius operators, and behavioral prediction.

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;

pub mod agent_prediction;
pub mod birkhoff;
pub mod entropy;
pub mod ergodicity;
pub mod lyapunov;
pub mod markov;
pub mod measure;
pub mod mixing;
pub mod perron_frobenius;
pub mod shannon_mcmillan;

pub use agent_prediction::AgentPredictor;
pub use birkhoff::BirkhoffAverage;
pub use entropy::KolmogorovSinaiEntropy;
pub use ergodicity::ErgodicChecker;
pub use lyapunov::LyapunovExponent;
pub use markov::MarkovChain;
pub use measure::{Measure, MeasureSpace, Transformation};
pub use mixing::MixingChecker;
pub use perron_frobenius::PerronFrobeniusOperator;
pub use shannon_mcmillan::ShannonMcMillanBreiman;
