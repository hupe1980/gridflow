//! Bounds on input size, checked before parsing and before allocating per-element storage.

/// Bounds on input size. The defaults suit grids and batches far larger than any real feeder;
/// raise them for bigger studies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Largest input text in bytes (default 256 MiB).
    pub bytes: usize,
    /// Most elements of all kinds in one grid (default 1,000,000).
    pub elements: usize,
    /// Most scenarios in one batch (default 1,000,000).
    pub scenarios: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { bytes: 256 << 20, elements: 1_000_000, scenarios: 1_000_000 }
    }
}

impl Limits {
    pub(crate) fn check(what: &'static str, limit: usize, actual: usize) -> Result<(), crate::Error> {
        if actual > limit {
            Err(crate::Error::Limit { what, limit: limit as u64, actual: actual as u64 })
        } else {
            Ok(())
        }
    }

    pub(crate) fn check_bytes(&self, text: &str) -> Result<(), crate::Error> {
        Self::check("bytes", self.bytes, text.len())
    }
}
