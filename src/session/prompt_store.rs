//! # The prompt cache's copy on disk
//!
//! A session's prompt cache ([`super::SessionOptions::prompt_cache_bytes`]) lives as long as the session. Its copy on
//! disk ([`super::SessionOptions::prompt_cache_dir`]) keeps a prompt's beginning across sessions and programs: a
//! one-off run, a server started again. A beginning is written the second time it is seen (so a text read once costs
//! no writing), in the background, and read back when a later prompt begins with it and it is long enough to be worth
//! reading.
//!
//! ```text
//!   <dir>/<identity>/seen          beginnings seen: one hash a line (the latest few thousand)
//!   <dir>/<identity>/<hash>.kv     a beginning's tokens and keys and values (`SavedPrefix::write`)
//! ```
//!
//! `identity` is a hash of what decides the keys and values: the model and how it runs (the caller's description of
//! it, with the session's mode, cache types, device and context). A beginning is known by the hash of its tokens at
//! a whole number of [`BOUNDARY`] tokens; a file holds the tokens themselves, which are compared before it is used,
//! so a hash that two beginnings share costs a read, never a wrong cache. Files are written under a temporary name
//! and renamed, so a file is whole or absent. Beyond the size limit (all identities together) the files least
//! recently used go; one read is marked used by its time of modification. Directories and files are the user's
//! alone (mode 0700 and 0600 on Unix).

use std::collections::HashSet;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};

use crate::model::kv_cache::SavedPrefix;

/// Beginnings are known at whole numbers of this many tokens.
pub(super) const BOUNDARY: usize = 256;
/// The most hashes kept in a `seen` file.
const SEEN_MOST: usize = 4096;
/// The first bytes of a `.kv` file: the format's name and version.
const FILE_MAGIC: &[u8; 8] = b"TLPROMPT";

/// A store of prompt beginnings on disk for one model as it runs.
#[derive(Debug)]
pub(super) struct DiskStore {
    root: PathBuf,
    dir: PathBuf,
    limit: u64,
    seen: HashSet<u64>,
    seen_order: Vec<u64>,
    writers: Vec<std::thread::JoinHandle<()>>,
}

/// FNV-1a over `bytes`, from `hash`: a hash that is the same in every program and on every machine.
fn fnv(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}
const FNV_START: u64 = 0xCBF2_9CE4_8422_2325;

/// Creates `dir` (and its parents) as the user's alone.
pub(crate) fn make_private_dir(dir: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)
}

impl DiskStore {
    /// The store under `root` for a model described by `identity`, with at most `limit` bytes of files under `root`.
    /// `None` where the directory cannot be made.
    pub(super) fn open(root: &Path, identity: &str, limit: u64) -> Option<DiskStore> {
        let dir = root.join(format!("{:016x}", fnv(FNV_START, identity.as_bytes())));
        if let Err(e) = make_private_dir(&dir) {
            log::warn!("the prompt cache on disk is off: {}: {e}", dir.display());
            return None;
        }
        let mut store = DiskStore {
            root: root.to_path_buf(),
            dir,
            limit,
            seen: HashSet::new(),
            seen_order: Vec::new(),
            writers: Vec::new(),
        };
        if let Ok(file) = std::fs::File::open(store.dir.join("seen")) {
            for line in std::io::BufReader::new(file).lines().map_while(Result::ok) {
                if let Ok(hash) = u64::from_str_radix(line.trim(), 16)
                    && store.seen.insert(hash)
                {
                    store.seen_order.push(hash);
                }
            }
        }
        Some(store)
    }

    /// The hashes of `prompt`'s beginnings at whole numbers of [`BOUNDARY`] tokens, shortest first, each with its
    /// length: the prompt but its last token, which is always run (for its logits).
    pub(super) fn beginnings(prompt: &[u32]) -> Vec<(usize, u64)> {
        let usable = prompt.len().saturating_sub(1);
        let mut hash = FNV_START;
        let mut out = Vec::new();
        for (i, chunk) in prompt[..usable].chunks(BOUNDARY).enumerate() {
            if chunk.len() < BOUNDARY {
                break;
            }
            for t in chunk {
                hash = fnv(hash, &t.to_le_bytes());
            }
            out.push(((i + 1) * BOUNDARY, hash));
        }
        out
    }

    fn file(&self, hash: u64) -> PathBuf {
        self.dir.join(format!("{hash:016x}.kv"))
    }

    /// The longest of `beginnings` that has a file, and its length.
    pub(super) fn longest_saved(&self, beginnings: &[(usize, u64)]) -> Option<(usize, u64)> {
        beginnings.iter().rev().find(|(_, h)| self.file(*h).is_file()).copied()
    }

    /// Whether the beginning of hash `hash` has a file.
    pub(super) fn has(&self, hash: u64) -> bool {
        self.file(hash).is_file()
    }

    /// The longest of `beginnings` seen before, and its hash.
    pub(super) fn longest_seen(&self, beginnings: &[(usize, u64)]) -> Option<(usize, u64)> {
        beginnings.iter().rev().find(|(_, h)| self.seen.contains(h)).copied()
    }

    /// Records `beginnings` as seen, in memory and in the `seen` file (the latest [`SEEN_MOST`] kept).
    pub(super) fn record(&mut self, beginnings: &[(usize, u64)]) {
        let new: Vec<u64> = beginnings.iter().map(|&(_, h)| h).filter(|h| !self.seen.contains(h)).collect();
        if new.is_empty() {
            return;
        }
        for &h in &new {
            self.seen.insert(h);
            self.seen_order.push(h);
        }
        let path = self.dir.join("seen");
        let result = if self.seen_order.len() > 2 * SEEN_MOST {
            let drop = self.seen_order.len() - SEEN_MOST;
            for h in self.seen_order.drain(..drop) {
                self.seen.remove(&h);
            }
            let text: String = self.seen_order.iter().map(|h| format!("{h:016x}\n")).collect();
            write_whole(&path, text.as_bytes())
        } else {
            let mut options = std::fs::OpenOptions::new();
            options.create(true).append(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
            options.open(&path).and_then(|mut file| new.iter().try_for_each(|h| writeln!(file, "{h:016x}")))
        };
        if let Err(e) = result {
            log::debug!("prompt cache: {}: {e}", path.display());
        }
    }

    /// The beginning of hash `hash`, if its file holds exactly `tokens`: its keys and values. The file is marked used.
    pub(super) fn read(&self, hash: u64, tokens: &[u32]) -> Option<SavedPrefix> {
        let path = self.file(hash);
        let read = || -> std::io::Result<Option<SavedPrefix>> {
            let mut input = std::io::BufReader::new(std::fs::File::open(&path)?);
            let mut magic = [0u8; 8];
            input.read_exact(&mut magic)?;
            let mut count = [0u8; 8];
            input.read_exact(&mut count)?;
            if &magic != FILE_MAGIC || u64::from_le_bytes(count) != tokens.len() as u64 {
                return Ok(None);
            }
            let mut ids = vec![0u8; 4 * tokens.len()];
            input.read_exact(&mut ids)?;
            if ids.as_chunks::<4>().0.iter().zip(tokens).any(|(b, &t)| u32::from_le_bytes(*b) != t) {
                return Ok(None);
            }
            SavedPrefix::read(&mut input).map(Some)
        };
        match read() {
            Ok(Some(saved)) => {
                if let Ok(file) = std::fs::File::options().write(true).open(&path) {
                    let _ = file.set_modified(std::time::SystemTime::now());
                }
                Some(saved)
            }
            Ok(None) => None,
            Err(e) => {
                log::debug!("prompt cache: {}: {e}", path.display());
                None
            }
        }
    }

    /// Writes the beginning `tokens` (of hash `hash`) and its keys and values, in the background, then holds the
    /// store within its limit. A session waits for its writes when it is dropped.
    pub(super) fn write(&mut self, hash: u64, tokens: Vec<u32>, saved: SavedPrefix) {
        self.writers.retain(|w| !w.is_finished());
        let (path, root, limit) = (self.file(hash), self.root.clone(), self.limit);
        let started = std::time::Instant::now();
        let writer = std::thread::spawn(move || {
            let mut bytes = Vec::with_capacity(saved.bytes() + 16 + 4 * tokens.len());
            bytes.extend_from_slice(FILE_MAGIC);
            bytes.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
            tokens.iter().for_each(|t| bytes.extend_from_slice(&t.to_le_bytes()));
            let written = saved.write(&mut bytes).and_then(|()| write_whole(&path, &bytes));
            match written {
                Ok(()) => log::debug!(
                    "prompt cache: wrote {} tokens to {} ({} MiB, {:.0} ms)",
                    tokens.len(),
                    path.display(),
                    bytes.len() >> 20,
                    started.elapsed().as_secs_f64() * 1e3
                ),
                Err(e) => log::debug!("prompt cache: {}: {e}", path.display()),
            }
            hold_within(&root, limit, &path);
        });
        self.writers.push(writer);
    }
}

impl Drop for DiskStore {
    fn drop(&mut self) {
        for writer in self.writers.drain(..) {
            let _ = writer.join();
        }
    }
}

/// Writes `bytes` to `path` under a temporary name first, then renames it: the file is whole or absent.
pub(crate) fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let temporary = path.with_extension(format!("part{}", std::process::id()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let result = options
        .open(&temporary)
        .and_then(|mut file| file.write_all(bytes))
        .and_then(|()| std::fs::rename(&temporary, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// Removes the `.kv` files under `root` (one level of identities down) least recently used first, while they take
/// more than `limit` bytes; `keep` is not removed.
fn hold_within(root: &Path, limit: u64, keep: &Path) {
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    for identity in std::fs::read_dir(root).into_iter().flatten().flatten() {
        for entry in std::fs::read_dir(identity.path()).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "kv")
                && let Ok(meta) = entry.metadata()
            {
                files.push((meta.modified().unwrap_or(std::time::UNIX_EPOCH), meta.len(), path));
            }
        }
    }
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort();
    for (_, len, path) in files {
        if total <= limit {
            break;
        }
        if path != keep && std::fs::remove_file(&path).is_ok() {
            total -= len;
            log::debug!("prompt cache: removed {} (the size limit)", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Beginnings are hashed at whole boundaries, the same in every run; a file is read back only for its own tokens;
    /// a beginning is seen after it is recorded, across a store opened again; the size limit removes the oldest.
    #[test]
    fn beginnings_are_kept_and_found_again() {
        let root = std::env::temp_dir().join(format!("tenslib-prompt-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let prompt: Vec<u32> = (0..(2 * BOUNDARY as u32 + 10)).collect();
        let beginnings = DiskStore::beginnings(&prompt);
        assert_eq!(beginnings.iter().map(|b| b.0).collect::<Vec<_>>(), [BOUNDARY, 2 * BOUNDARY]);
        assert_eq!(DiskStore::beginnings(&prompt[..BOUNDARY]), [], "the last token is always run");
        let mut store = DiskStore::open(&root, "model a", 1 << 30).unwrap();
        assert_eq!(store.longest_seen(&beginnings), None);
        store.record(&beginnings);
        assert_eq!(store.longest_seen(&beginnings), Some(beginnings[1]));
        let saved = |n: usize| {
            let mut cache = crate::model::kv_cache::KvCache::new(vec![4], 4000);
            cache.push_positions(&(0..n).collect::<Vec<_>>());
            cache.append(0, &vec![0.5; 4 * n], &vec![0.25; 4 * n]);
            cache.save_prefix(n).unwrap().unwrap()
        };
        let (n, hash) = beginnings[1];
        store.write(hash, prompt[..n].to_vec(), saved(n));
        drop(store);
        let store = DiskStore::open(&root, "model a", 1 << 30).unwrap();
        assert_eq!(store.longest_seen(&beginnings), Some(beginnings[1]), "the seen file is read back");
        assert_eq!(store.longest_saved(&beginnings), Some(beginnings[1]));
        assert_eq!(store.read(hash, &prompt[..n]).map(|s| s.len()), Some(n));
        let other: Vec<u32> = (1..=n as u32).collect();
        assert!(store.read(hash, &other).is_none(), "other tokens under the same hash are not taken");
        // Another model's store is apart.
        let another = DiskStore::open(&root, "model b", 1 << 30).unwrap();
        assert_eq!(another.longest_saved(&beginnings), None);
        // The size limit: a second file, and a limit that holds one, leaves the newer.
        drop(store);
        let mut store = DiskStore::open(&root, "model a", 1).unwrap();
        let (n1, h1) = beginnings[0];
        std::thread::sleep(std::time::Duration::from_millis(20));
        store.write(h1, prompt[..n1].to_vec(), saved(n1));
        drop(store);
        let store = DiskStore::open(&root, "model a", 1).unwrap();
        assert!(store.has(h1) && !store.has(hash));
        let _ = std::fs::remove_dir_all(&root);
    }
}
