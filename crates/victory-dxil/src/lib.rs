//! Pure-Rust LLVM 3.7 / DXIL bitcode IR, optimization passes, and instruction
//! census.

pub mod bitcode;
#[cfg(feature = "profiling")]
pub mod profile;
