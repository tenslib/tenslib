//! # Errors of the downloads
//!
//! Each message is written for the person running the program: what went wrong and, where there is one, what to do.

use std::path::PathBuf;

/// What can go wrong while finding or downloading a model on the Hub.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A file or directory of the cache could not be read or written.
    Io {
        /// The file or directory.
        path: PathBuf,
        /// What the operating system said.
        source: std::io::Error,
    },
    /// The Hugging Face Hub refused, could not be reached, or answered something unexpected.
    Hub(String),
    /// A file downloaded whole does not have the identity the Hub gave for it.
    Checksum {
        /// The file, in its repository.
        file: String,
        /// The Hub's identity (SHA-256, or git's blob id).
        expected: String,
        /// The download's.
        found: String,
    },
    /// The download was stopped ([`crate::hub::Hub::stop_when`]); what arrived is kept, to be resumed.
    Stopped,
}

impl Error {
    /// An [`Error::Io`] for `path`.
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Error {
        Error::Io { path: path.into(), source }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Hub(message) => write!(f, "the Hugging Face Hub: {message}"),
            Error::Checksum { file, expected, found } => write!(
                f,
                "{file}: the download's identity is {found}, not {expected} as the Hub says; it was removed, try again"
            ),
            Error::Stopped => write!(f, "the download was stopped; what arrived is kept, and a later one resumes it"),
        }
    }
}

impl std::error::Error for Error {}

/// The downloads' result type.
pub type Result<T> = std::result::Result<T, Error>;
