//! # Downloads from the Hugging Face Hub (the `hub` feature)
//!
//! A repository name (`org/name[:quant | :path/file][@revision]`, [`HubRef`]) is resolved by asking the Hub which
//! files it means, and those are downloaded into the Hugging Face cache, in the layout huggingface_hub writes, so that
//! huggingface_hub, transformers and other local tools share the files; each file is checked against the identity
//! the Hub gives. A model already in the cache opens without the network ([`locate`]).
//!
//! ```no_run
//! use tenslib::hub::{Environment, Hub, HubRef, Located, locate};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let env = Environment::from_process();
//! let name = HubRef::parse("Qwen/Qwen3-0.6B-GGUF:Q8_0").ok_or("not a repository name")?;
//! // A copy in the cache first; otherwise what the Hub would send, then fetched.
//! let path = match locate(&name, &env, true)? {
//!     Located::Here(path) => path,
//!     Located::Fetch(plan) => Hub::new(&env).fetch(&plan, &mut |_| {})?,
//!     _ => unreachable!("the cases of this version"),
//! };
//! println!("{}", path.display());
//! # Ok(())
//! # }
//! ```
//!
//! The environment is read as huggingface_hub reads it: `HF_ENDPOINT`, `HF_TOKEN` (or the token file),
//! `HF_HUB_OFFLINE`, `HF_HUB_CACHE` and `HF_HOME`.
//!
//! ```text
//!   name.rs       HubRef: the name
//!   files.rs      GGUF file names, and the file a quant tag picks
//!   cache.rs      where the cache is; locate (a cached copy first when opening, the Hub first for a pull),
//!                 cached (the cache alone)
//!   download.rs   Hub: plan (refs, the tree listing, the choice), fetch (resumable, checked, locked, linked)
//!   env.rs        the environment variables read, from the process or a map (tests)
//! ```

mod cache;
mod download;
mod env;
mod error;
mod files;
mod name;
#[cfg(test)]
mod tests;

pub use cache::{Located, cached, hub_cache, locate};
pub use download::{Hub, Plan, Progress};
pub use env::Environment;
pub use error::{Error, Result};
pub use name::HubRef;
