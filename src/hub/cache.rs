//! # The Hugging Face cache: where it is, and what a name means when the Hub cannot be asked
//!
//! [`locate`] says where the model a [`HubRef`] names is: the Hub is asked which files the name means (from its
//! listing of the repository), and those are looked for in the caches; when the Hub cannot be asked (offline,
//! unreachable, refusing), the choice is made from the cache alone ([`cached`]).
//!
//! ```text
//!   the caches   the Hugging Face cache, and LLAMA_CACHE when set (the same layout; read, never written)
//!   online       Hub::plan -> the commit and files -> here, or to fetch
//!   offline      refs/main, else the first other ref, else nothing; a revision: a full commit as itself, anything
//!                else through refs/; the file the tag picks, or the model directory
//! ```

// DECISION: the cache is read here directly, in huggingface_hub's layout, rather than through another library's
// listing, so that these downloads keep one meaning whatever that library's interface becomes.

use std::path::{Path, PathBuf};

use super::download::{Hub, Plan};
use super::env::Environment;
use super::error::Result;
use super::files::best_model;
use super::name::HubRef;

/// Where a repository's model is.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Located {
    /// On this machine: what a reader opens (a GGUF file, the first part of a split one, or the snapshot folder).
    Here(PathBuf),
    /// Not on this machine: what [`Hub::fetch`] would download.
    Fetch(Plan),
}

/// The Hugging Face cache directory, and which variable chose it: the cache downloads go into.
///
/// As huggingface_hub finds it: HF_HUB_CACHE, else HUGGINGFACE_HUB_CACHE, else `$HF_HOME/hub`, where HF_HOME defaults
/// to `$XDG_CACHE_HOME/huggingface`, else `~/.cache/huggingface`; `~` and `$VAR` in them are expanded.
pub fn hub_cache(env: &Environment) -> (PathBuf, &'static str) {
    if let Some(path) = env.var("HF_HUB_CACHE") {
        (env.expand_all(&path), "HF_HUB_CACHE")
    } else if let Some(path) = env.var("HUGGINGFACE_HUB_CACHE") {
        (env.expand_all(&path), "HUGGINGFACE_HUB_CACHE")
    } else if env.var("HF_HOME").is_some() {
        (hf_home(env).join("hub"), "HF_HOME")
    } else {
        let home = env.home().unwrap_or_else(|| PathBuf::from("."));
        (env.path("XDG_CACHE_HOME").unwrap_or_else(|| home.join(".cache")).join("huggingface").join("hub"), "default")
    }
}

/// `$HF_HOME`, defaulting as huggingface_hub defaults it: where its token file lives.
pub fn hf_home(env: &Environment) -> PathBuf {
    env.var("HF_HOME").map(|h| env.expand_all(&h)).unwrap_or_else(|| {
        let home = env.home().unwrap_or_else(|| PathBuf::from("."));
        env.path("XDG_CACHE_HOME").unwrap_or_else(|| home.join(".cache")).join("huggingface")
    })
}

/// The caches a repository's files may be in: the Hugging Face cache, and LLAMA_CACHE when set (another tool's
/// cache in the same layout, read but never written).
// llama.cpp's `-hf` downloads into LLAMA_CACHE, when it is set, in the Hugging Face cache's layout.
pub fn caches(env: &Environment) -> Vec<PathBuf> {
    let mut caches = vec![hub_cache(env).0];
    caches.extend(env.path("LLAMA_CACHE").filter(|p| !caches.contains(p)));
    caches
}

/// Where the model `hub` names is: here, or a plan to fetch it (see the module's comment).
///
/// With `cached_first`, a copy already in a cache ([`cached`]) is used without asking the Hub, so that a model on
/// this machine opens at once and without a network; the Hub is asked only when nothing suitable is cached. Without
/// it (as for a program's "pull"), the choice is made over the Hub's listing, so that a newer commit of the repository is
/// fetched and a name means the same file on every machine; the cache then decides only offline or when the listing
/// fails.
///
/// # Errors
///
/// The Hub's error when it cannot be asked and nothing suitable is cached.
pub fn locate(hub: &HubRef, env: &Environment, cached_first: bool) -> Result<Located> {
    if cached_first && let Some(path) = cached(hub, env) {
        log::info!("{hub}: on this machine, {}", path.display());
        return Ok(Located::Here(path));
    }
    let plan = match Hub::new(env).plan(hub) {
        Ok(plan) => plan,
        Err(error) => {
            return match cached(hub, env) {
                Some(path) => {
                    log::info!("{hub}: the Hub could not be asked ({error}); using {}", path.display());
                    Ok(Located::Here(path))
                }
                None => Err(error),
            };
        }
    };
    let folder = format!("models--{}", plan.repo.replace('/', "--"));
    for cache in caches(env) {
        let snapshot = cache.join(&folder).join("snapshots").join(&plan.commit);
        if plan.files.iter().all(|f| snapshot.join(f).is_file()) {
            return Ok(Located::Here(if plan.model.is_empty() { snapshot } else { snapshot.join(&plan.model) }));
        }
    }
    Ok(Located::Fetch(plan))
}

/// The cached model `hub` names, without asking the Hub, in the first cache that has it.
///
/// With no revision, the snapshot of refs/main (as huggingface_hub takes it), else of the first other ref by name: a
/// file directly in refs/ (not refs/pr/1) whose first line is a commit, 40 hex digits (`ref_commit`). Offline, a
/// revision of 40 hex digits is a commit, anything else is looked up in refs/. In that snapshot: the file
/// `hub` names, else the GGUF file its tag picks, else, with no tag and no GGUF file, the snapshot as a model
/// directory (config.json and its weights).
// UPSTREAM llama.cpp a9d9b7e28652 common/hf-cache.cpp get_cached_ref: with no refs/main, the first other ref, in the
// directory's order there; by name here, so that the choice is the same on every system.
pub fn cached(hub: &HubRef, env: &Environment) -> Option<PathBuf> {
    caches(env).into_iter().find_map(|cache| cached_in(hub, &cache))
}

fn cached_in(hub: &HubRef, cache: &Path) -> Option<PathBuf> {
    let repo = cache.join(format!("models--{}", hub.repo.replace('/', "--")));
    let commit = match hub.revision.as_deref() {
        Some(r) if r.len() == 40 && r.bytes().all(|b| b.is_ascii_hexdigit()) => r.to_ascii_lowercase(),
        // A name that would lead outside refs/ (`/etc/x`, `../x`) is no ref of the repository's.
        Some(r) if !super::name::plain_ref(r) => return None,
        Some(r) => ref_commit(&repo.join("refs").join(r))?,
        None => match ref_commit(&repo.join("refs").join("main")) {
            Some(commit) => commit,
            None => {
                // The other files directly in refs/, by name.
                let mut refs: Vec<PathBuf> = std::fs::read_dir(repo.join("refs"))
                    .ok()?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.is_file() && p.file_name().is_some_and(|n| n != "main"))
                    .collect();
                refs.sort();
                refs.iter().find_map(|r| ref_commit(r))?
            }
        },
    };
    let snapshot = repo.join("snapshots").join(commit.trim());
    if let Some(file) = &hub.file {
        return Some(snapshot.join(file)).filter(|p| p.is_file());
    }
    let mut files = Vec::new();
    list(&snapshot, &snapshot, &mut files);
    files.sort();
    if let Some(model) = best_model(files.iter().map(String::as_str), hub.tag.as_deref()) {
        let path = snapshot.join(model);
        // Every part of a split model must be there.
        let name = super::files::GgufName::parse(model)?;
        return (1..=name.count).all(|i| snapshot.join(name.part(i)).is_file()).then_some(path);
    }
    let weights = files.iter().any(|f| !f.contains('/') && (f.ends_with(".safetensors") || f.ends_with(".bin")));
    (hub.tag.is_none() && files.iter().any(|f| f == "config.json") && weights && every_shard(&snapshot, &files))
        .then_some(snapshot)
}

/// Whether a model directory has every weight file its index names (`model.safetensors.index.json`, or
/// `pytorch_model.bin.index.json`): a download cut short leaves some out, and such a directory is not a model yet.
/// A directory without an index has its weights in one file.
fn every_shard(snapshot: &Path, files: &[String]) -> bool {
    ["model.safetensors.index.json", "pytorch_model.bin.index.json"]
        .iter()
        .filter(|i| files.iter().any(|f| f == *i))
        .all(|index| {
            let Ok(text) = std::fs::read_to_string(snapshot.join(index)) else { return false };
            let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else { return false };
            json.get("weight_map").and_then(serde_json::Value::as_object).is_some_and(|map| {
                map.values()
                    .filter_map(serde_json::Value::as_str)
                    .all(|file| super::name::plain_ref(file) && snapshot.join(file).is_file())
            })
        })
}

/// The files under `dir`, relative to `root` with `/` between parts, leaving out the partial and side files that
/// downloads leave in a cache (`.incomplete`, `.downloadInProgress`, `.etag`, `.lock`).
/// The commit a ref file names: its first line, when that is 40 hex digits; `None` for a missing file or another line
/// (an empty file, a name), which llama.cpp passes over with a warning.
// UPSTREAM llama.cpp a9d9b7e28652 common/hf-cache.cpp get_cached_ref, is_valid_commit
fn ref_commit(file: &Path) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    let line = text.lines().next()?.trim();
    if line.len() == 40 && line.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(line.to_ascii_lowercase())
    } else {
        log::info!("{}: not a commit, passed over", file.display());
        None
    }
}

fn list(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(read) = std::fs::read_dir(dir) else { return };
    for e in read.filter_map(|e| e.ok()) {
        let path = e.path();
        if path.is_dir() {
            list(root, &path, out);
        } else if path.is_file() {
            let name = path.to_string_lossy();
            if [".incomplete", ".downloadInProgress", ".etag", ".lock"].iter().any(|s| name.ends_with(s)) {
                continue;
            }
            let rel = path.strip_prefix(root).unwrap_or(&path);
            out.push(rel.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Offline, a revision is looked up in the repository's refs/ folder, `pr/1` style names included; a name that
    /// leads outside it (an absolute path, `..`) finds nothing, even where the file it names holds a commit.
    #[test]
    fn an_offline_revision_stays_in_the_refs_folder() {
        let cache = std::env::temp_dir().join(format!("tenslib-refs-{}", std::process::id()));
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let repo = cache.join("models--o--m");
        std::fs::create_dir_all(repo.join("refs/pr")).unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join(commit)).unwrap();
        std::fs::write(repo.join("snapshots").join(commit).join("m-Q4_K_M.gguf"), b"GGUF").unwrap();
        std::fs::write(repo.join("refs/pr/1"), commit).unwrap();
        let outside = cache.join("outside");
        std::fs::write(&outside, commit).unwrap();
        let at = |revision: &str| {
            let hub = HubRef { repo: "o/m".into(), tag: None, revision: Some(revision.into()), file: None };
            cached_in(&hub, &cache)
        };
        assert_eq!(at("pr/1"), Some(repo.join("snapshots").join(commit).join("m-Q4_K_M.gguf")));
        assert_eq!(at(&outside.to_string_lossy()), None);
        assert_eq!(at("../../outside"), None);
        assert_eq!(at("pr/../../../outside"), None);
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// A model directory whose index names a weight file that is not there (a download cut short) is not taken
    /// from the cache; with every file there it is.
    /// With no refs/main, the first other ref directly in refs/ that names a commit: not one in a subfolder, not an empty
    /// one; only the first line counts.
    #[test]
    fn refs_are_read_as_llama_cpp_reads_them() {
        let cache = std::env::temp_dir().join(format!("tenslib-refs-only-{}", std::process::id()));
        let (a, b) = ("0123456789abcdef0123456789abcdef01234567", "fedcba9876543210fedcba9876543210fedcba98");
        let repo = cache.join("models--o--r");
        for c in [a, b] {
            std::fs::create_dir_all(repo.join("snapshots").join(c)).unwrap();
            std::fs::write(repo.join("snapshots").join(c).join("m-Q8_0.gguf"), b"x").unwrap();
        }
        std::fs::create_dir_all(repo.join("refs/pr")).unwrap();
        std::fs::write(repo.join("refs/pr/1"), a).unwrap();
        std::fs::write(repo.join("refs/a-empty"), "").unwrap();
        std::fs::write(repo.join("refs/b-release"), format!("{b}\nmore")).unwrap();
        let hub = HubRef { repo: "o/r".into(), tag: None, revision: None, file: None };
        assert_eq!(cached_in(&hub, &cache), Some(repo.join("snapshots").join(b).join("m-Q8_0.gguf")));
        std::fs::write(repo.join("refs/main"), "not a commit").unwrap();
        assert_eq!(cached_in(&hub, &cache), Some(repo.join("snapshots").join(b).join("m-Q8_0.gguf")));
        std::fs::write(repo.join("refs/main"), a).unwrap();
        assert_eq!(cached_in(&hub, &cache), Some(repo.join("snapshots").join(a).join("m-Q8_0.gguf")));
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn a_model_directory_is_taken_only_whole() {
        let cache = std::env::temp_dir().join(format!("tenslib-shards-{}", std::process::id()));
        let commit = "89abcdef0123456789abcdef0123456789abcdef";
        let repo = cache.join("models--o--d");
        let snapshot = repo.join("snapshots").join(commit);
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(repo.join("refs/main"), commit).unwrap();
        std::fs::write(snapshot.join("config.json"), "{}").unwrap();
        let index =
            r#"{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}"#;
        std::fs::write(snapshot.join("model.safetensors.index.json"), index).unwrap();
        std::fs::write(snapshot.join("model-00001-of-00002.safetensors"), b"x").unwrap();
        let hub = HubRef { repo: "o/d".into(), tag: None, revision: None, file: None };
        assert_eq!(cached_in(&hub, &cache), None);
        std::fs::write(snapshot.join("model-00002-of-00002.safetensors"), b"x").unwrap();
        assert_eq!(cached_in(&hub, &cache), Some(snapshot));
        let _ = std::fs::remove_dir_all(&cache);
    }
}
