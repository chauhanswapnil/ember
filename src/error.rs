//! One error type for the whole crate.
//!
//! Every failure Ember reports today is about bad input: a missing file, a
//! malformed checkpoint or an unsupported configuration. Callers can only show
//! these to a person, so an explanation is enough and a set of variants would
//! add nothing.

use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub struct Error(String);

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Error(message.into())
    }

    /// Names the file that an error came from.
    pub fn in_file(path: &Path, cause: impl fmt::Display) -> Self {
        Error(format!("{}: {cause}", path.display()))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// Returns early with an [`Error`] built from a format string.
macro_rules! bail {
    ($($arg:tt)*) => {
        return Err($crate::error::Error::new(format!($($arg)*)))
    };
}
pub(crate) use bail;
