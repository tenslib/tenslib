//! # Downloading from the Hugging Face Hub into its cache
//!
//! [`Hub::plan`] and [`Hub::fetch`] fetch what a [`HubRef`] names into the Hugging Face cache, in the layout huggingface_hub
//! writes, so that huggingface_hub, transformers and other local tools find the files there, and this module finds
//! theirs:
//!
//! ```text
//!   GET  <endpoint>/api/models/<repo>/refs              with no revision: the commit of main (or the first branch)
//!   GET  <endpoint>/api/models/<repo>/tree/<revision>?recursive=true   the files, in the Hub's order, every page
//!        choose: the GGUF model by quant tag (every part of a split one), or a model directory's files
//!   for each file:
//!   HEAD <endpoint>/<repo>/resolve/<commit>/<file>      its identity (ETag) and size, and where its bytes are
//!   GET  <where its bytes are>  (Range, to resume)      -> blobs/<etag>.incomplete -> blobs/<etag>
//!        snapshots/<commit>/<file> -> ../../blobs/<etag> (a relative symlink)
//!   refs/<rev> = <commit>
//! ```
//!
//! A file's ETag is its identity: the SHA-256 of its bytes for a large (LFS) file, git's blob id for a file kept in
//! git; a download is checked against it.
//!
//! A named revision is resolved by the Hub; the file's identity, the cache's layout and its locks are as
//! huggingface_hub writes them, so that either can read and continue what the other wrote.
//!
//! The only directory written is the Hugging Face cache. Nothing here decides *whether* to download: a caller asks.

// The listing and the choice of files follow llama.cpp's `-hf` (UPSTREAM llama.cpp a9d9b7e28652 common/hf-cache.cpp
// get_repo_commit and get_repo_files), so that both take the same file for a name; every page of the listing is read,
// where llama.cpp reads the first.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::cache::{hf_home, hub_cache};
use super::env::Environment;
use super::error::{Error, Result};
use super::files::{GgufName, best_model, is_gguf_model};
use super::name::HubRef;

/// The Hub's address when HF_ENDPOINT is not set (a trailing '/' of HF_ENDPOINT is removed).
const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// How many times a download that stops part-way is resumed before giving up.
const RESUMES: usize = 5;

/// What to fetch for a [`HubRef`]: the commit, the files, and which of them a reader opens.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Plan {
    /// The repository.
    pub repo: String,
    /// The ref the revision is recorded as in refs/ (a branch, a tag or a short commit), or `None` for a full
    /// commit.
    pub reference: Option<String>,
    /// The commit the revision is at.
    pub commit: String,
    /// The files to fetch, as named in the repository.
    pub files: Vec<String>,
    /// The GGUF file a reader opens (the first part of a split model), or empty for a model directory.
    pub model: String,
}

/// How a download is getting on, for a progress display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Progress<'a> {
    /// The file is already in the cache.
    Have {
        /// The file, in its repository.
        file: &'a str,
    },
    /// The file has arrived, and is being read through to see that it did so undamaged.
    Checking {
        /// The file, in its repository.
        file: &'a str,
        /// The bytes checked so far.
        done: u64,
        /// The file's size.
        total: u64,
    },
    /// Bytes of the file have arrived.
    Receiving {
        /// The file, in its repository.
        file: &'a str,
        /// The bytes in hand, counting any kept from an earlier attempt.
        done: u64,
        /// The file's size, when the Hub gave it.
        total: Option<u64>,
    },
    /// The file is complete and checked.
    Received {
        /// The file, in its repository.
        file: &'a str,
    },
}

/// The token requests to the Hub carry, and where it was found.
struct Token {
    text: String,
    /// Said to the user when the Hub refuses it: a variable's name or the file.
    from: String,
}

/// The tokens the Hub has refused in this process, answering without them: not sent again, and told of once.
static REFUSED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

impl Token {
    fn refused(&self) -> bool {
        REFUSED.lock().unwrap_or_else(|e| e.into_inner()).contains(&self.text)
    }
}

/// The Hub, as seen from this machine: its address, the token, whether the network may be used, and the cache.
pub struct Hub {
    endpoint: String,
    token: Option<Token>,
    offline: bool,
    cache: PathBuf,
    /// Follows redirects (downloads).
    agent: ureq::Agent,
    /// Follows none, so that a HEAD's own headers are seen (the file's identity is on the redirect).
    head: ureq::Agent,
    /// When set, a download stops ([`Hub::stop_when`]).
    stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

/// What a HEAD request says about a file.
#[derive(Debug)]
struct Metadata {
    commit: Option<String>,
    etag: String,
    size: Option<u64>,
    location: String,
}

/// A repository's branches (`/api/models/<repo>/refs`; its tags are not needed: a named revision is resolved by
/// the Hub).
#[derive(Deserialize)]
struct Refs {
    #[serde(default)]
    branches: Vec<Ref>,
}

#[derive(Deserialize)]
struct Ref {
    name: String,
    #[serde(rename = "targetCommit")]
    target_commit: String,
}

/// One entry of the tree listing (`/api/models/<repo>/tree/<commit>?recursive=true`).
#[derive(Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
}

impl Hub {
    /// The Hub as the environment describes it: HF_ENDPOINT, the token, the offline switch and the Hugging Face cache
    /// (the cache downloads go into). Requests name this library (`User-Agent: tenslib/<version>`); a program names
    /// itself with [`Hub::with_user_agent`].
    pub fn new(env: &Environment) -> Hub {
        Hub::with_user_agent(env, &format!("tenslib/{}", env!("CARGO_PKG_VERSION")))
    }

    /// [`Hub::new`], with requests naming the program as `user_agent` (`myprogram/1.2`).
    pub fn with_user_agent(env: &Environment, user_agent: &str) -> Hub {
        // The token as huggingface_hub finds it: HF_TOKEN, else HUGGING_FACE_HUB_TOKEN, else the file at
        // HF_TOKEN_PATH (default $HF_HOME/token). (Colab's secret store, asked first there, does not apply.)
        let variable = |name: &str| env.var(name).map(|text| (text, name.to_string()));
        let token = variable("HF_TOKEN").or_else(|| variable("HUGGING_FACE_HUB_TOKEN")).or_else(|| {
            let path = env.path("HF_TOKEN_PATH").unwrap_or_else(|| hf_home(env).join("token"));
            let text = std::fs::read_to_string(&path).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
            text.map(|text| (text, path.display().to_string()))
        });
        let token = token.map(|(text, from)| Token { text, from });
        // rustls with ring's cryptography, for every connection of these agents.
        // DECISION (2026-12-12): ring, not aws-lc-rs (ureq's choice from 3.6). aws-lc-rs is a C library whose build
        // needs CMake on each platform a binary is made for (the Python wheels and Node packages are built for five);
        // ring builds with a C compiler alone. rustls 0.23.49 marks ring's provider deprecated, as it has no
        // post-quantum key exchange; downloads over today's TLS do not need it. To be looked at again before a rustls
        // that drops it.
        #[allow(deprecated)]
        let provider = rustls::crypto::ring::default_provider();
        let tls =
            ureq::tls::TlsConfig::builder().unversioned_rustls_crypto_provider(std::sync::Arc::new(provider)).build();
        let agent = |redirects| {
            let config = ureq::Agent::config_builder()
                .tls_config(tls.clone())
                .http_status_as_error(false)
                .max_redirects(redirects)
                .user_agent(user_agent)
                .timeout_connect(Some(Duration::from_secs(30)))
                .timeout_recv_response(Some(Duration::from_secs(60)))
                .timeout_per_read(Some(Duration::from_secs(60)))
                .build();
            ureq::Agent::new_with_config(config)
        };
        Hub {
            endpoint: env
                .var("HF_ENDPOINT")
                .unwrap_or_else(|| DEFAULT_ENDPOINT.to_string())
                .trim_end_matches('/')
                .to_string(),
            token,
            // Offline, as huggingface_hub is, when HF_HUB_OFFLINE, else TRANSFORMERS_OFFLINE, is true (1, ON, YES or
            // TRUE, any case).
            offline: env.flag("HF_HUB_OFFLINE") || env.flag("TRANSFORMERS_OFFLINE"),
            cache: hub_cache(env).0,
            agent: agent(10),
            head: agent(0),
            stop: None,
        }
    }

    /// This Hub, whose downloads stop with [`Error::Stopped`] once `flag` is set: it is read between files and after
    /// each mebibyte that arrives (a program sets it on Ctrl-C, or from another thread). What arrived of a file is
    /// kept in the cache, and a later download resumes it.
    #[must_use]
    pub fn stop_when(mut self, flag: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Hub {
        self.stop = Some(flag);
        self
    }

    /// Whether a download is to stop ([`Hub::stop_when`]).
    fn stopped(&self) -> Result<()> {
        match &self.stop {
            Some(flag) if flag.load(std::sync::atomic::Ordering::Relaxed) => Err(Error::Stopped),
            _ => Ok(()),
        }
    }

    /// The repository's folder in the cache: `models--<org>--<name>`.
    fn folder(&self, repo: &str) -> PathBuf {
        self.cache.join(format!("models--{}", repo.replace('/', "--")))
    }

    /// Asks the Hub for the revision's commit and files, and chooses what to fetch.
    ///
    /// # Errors
    ///
    /// [`Error::Hub`] when offline, when the Hub cannot be reached or refuses, or when the repository has no
    /// GGUF file the tag picks and no model directory.
    pub fn plan(&self, hub: &HubRef) -> Result<Plan> {
        self.planned(hub, true)
    }

    /// The plan for `hub`: its files chosen as [`Hub::plan`] says when `choosing`, else every file.
    fn planned(&self, hub: &HubRef, choosing: bool) -> Result<Plan> {
        if self.offline {
            return Err(Error::Hub(format!("{hub}: the network is off (HF_HUB_OFFLINE), so the Hub cannot be asked")));
        }
        let (listing, reference, commit) = self.revision(hub)?;
        let names = self.tree(&hub.repo, &listing)?;
        let (files, model) = if choosing {
            choose(&names, hub)?
        } else if names.is_empty() {
            return Err(Error::Hub(format!("{hub}: the repository has no files")));
        } else {
            (names, String::new())
        };
        let commit = match commit {
            Some(commit) => commit,
            // The Hub resolves the revision in a resolve URL; its X-Repo-Commit is the commit.
            None => {
                let url = format!(
                    "{}/{}/resolve/{}/{}",
                    self.endpoint,
                    hub.repo,
                    quote(&listing, false),
                    quote(&files[0], true)
                );
                let meta = self.metadata(&url, &hub.repo)?;
                meta.commit
                    .filter(|c| is_commit(c))
                    .map(|c| c.to_ascii_lowercase())
                    .ok_or_else(|| Error::Hub(format!("{hub}: the Hub named no commit for the revision")))?
            }
        };
        Ok(Plan { repo: hub.repo.clone(), reference, commit, files, model })
    }

    /// The revision to list the files at, the ref to record it as (`None` for a full commit), and the commit when
    /// it is known before the listing.
    ///
    /// A revision given (a branch, a tag, a full or short commit) is resolved by the Hub, as huggingface_hub passes
    /// it; a full commit (40 hex) is recorded in no ref, anything else is. With none: the refs answer's branch
    /// `main`, else its first branch with a valid commit.
    fn revision(&self, hub: &HubRef) -> Result<(String, Option<String>, Option<String>)> {
        match hub.revision.as_deref() {
            Some(commit) if is_commit(commit) => {
                let commit = commit.to_ascii_lowercase();
                Ok((commit.clone(), None, Some(commit)))
            }
            Some(revision) => Ok((revision.to_string(), Some(revision.to_string()), None)),
            None => {
                let (name, commit) = self.commit(hub)?;
                Ok((commit.clone(), Some(name), Some(commit)))
            }
        }
    }

    /// The branch taken for a repository named without a revision, and its commit: from the refs answer, `main`,
    /// else the first branch with a valid commit (40 hex).
    // UPSTREAM llama.cpp a9d9b7e28652 common/hf-cache.cpp get_repo_commit: the same choice.
    fn commit(&self, hub: &HubRef) -> Result<(String, String)> {
        let url = format!("{}/api/models/{}/refs", self.endpoint, hub.repo);
        let (refs, _): (Refs, _) = self.get_json(&url, &hub.repo)?;
        let valid = |r: &&Ref| is_commit(&r.target_commit);
        let found =
            refs.branches.iter().filter(valid).find(|b| b.name == "main").or_else(|| refs.branches.iter().find(valid));
        let found = found.ok_or_else(|| Error::Hub(format!("{hub}: the repository has no branch")))?;
        Ok((found.name.clone(), found.target_commit.to_ascii_lowercase()))
    }

    /// The paths of the files of `repo` at `commit`, in the order the Hub lists them, every page of the listing.
    ///
    /// The recursive tree listing, entries of type `file`. The listing comes in pages linked by
    /// `Link: <...>; rel="next"`; they are followed, as huggingface_hub follows them.
    // UPSTREAM llama.cpp a9d9b7e28652 common/hf-cache.cpp get_repo_files: the same listing, of which llama.cpp reads
    // the first page only.
    fn tree(&self, repo: &str, revision: &str) -> Result<Vec<String>> {
        let mut url =
            Some(format!("{}/api/models/{repo}/tree/{}?recursive=true", self.endpoint, quote(revision, false)));
        let mut names = Vec::new();
        for _ in 0..10_000 {
            let Some(page) = url.take() else { return Ok(names) };
            let (entries, next): (Vec<TreeEntry>, _) = self.get_json(&page, repo)?;
            names.extend(entries.into_iter().filter(|e| e.kind == "file" && safe_path(&e.path)).map(|e| e.path));
            url = next.map(|n| if n.starts_with('/') { format!("{}{n}", origin(&page)) } else { n });
        }
        Err(Error::Hub(format!("{repo}: the file listing has more than 10,000 pages")))
    }

    /// A GET of the Hub's API: its JSON, and the next page's address from a `Link` header.
    fn get_json<T: serde::de::DeserializeOwned>(&self, url: &str, repo: &str) -> Result<(T, Option<String>)> {
        let answer = self.send(url, || self.agent.get(url))?;
        self.check(answer.status().as_u16(), repo)?;
        let next = answer.headers().get("link").and_then(|v| v.to_str().ok()).and_then(next_link);
        let text = answer.into_body().read_to_string().map_err(|e| Error::Hub(format!("{url}: {e}")))?;
        let value = serde_json::from_str(&text).map_err(|e| Error::Hub(format!("{url}: {e}")))?;
        Ok((value, next))
    }

    /// Downloads what `hub` names into the cache (files already there are not fetched again), and returns what a
    /// reader opens: the GGUF file, or the model directory.
    ///
    /// # Errors
    ///
    /// As for [`Hub::plan`]; [`Error::Io`] when the cache cannot be written; [`Error::Checksum`] when a file's
    /// bytes are not those the Hub named; [`Error::Hub`] when a download keeps stopping.
    #[cfg(test)]
    pub fn download(&self, hub: &HubRef, progress: &mut dyn FnMut(Progress<'_>)) -> Result<PathBuf> {
        self.fetch(&self.plan(hub)?, progress)
    }

    /// Downloads what `plan` names into the cache (files already there are not fetched again), and returns what a
    /// reader opens.
    ///
    /// # Errors
    ///
    /// As for [`Hub::plan`]; [`Error::Io`] when the cache cannot be written; [`Error::Checksum`] when a file's bytes
    /// are not those the Hub named; [`Error::Hub`] when a download keeps stopping; [`Error::Stopped`] when stopped
    /// ([`Hub::stop_when`]).
    pub fn fetch(&self, plan: &Plan, progress: &mut dyn FnMut(Progress<'_>)) -> Result<PathBuf> {
        // A plan's names are checked as the Hub's listing's are.
        if let Some(bad) = plan.files.iter().find(|f| !safe_path(f)) {
            return Err(Error::Hub(format!("{}: {bad:?} is not a file path in a repository", plan.repo)));
        }
        if !plan.model.is_empty() && !plan.files.contains(&plan.model) {
            return Err(Error::Hub(format!("{}: the plan's model {:?} is not among its files", plan.repo, plan.model)));
        }
        let folder = self.folder(&plan.repo);
        let snapshot = folder.join("snapshots").join(&plan.commit);
        // A resolved branch or tag is recorded in refs/<name> as the commit, with no newline, as huggingface_hub
        // records it; a commit given as one is not. Written only when it changes, as huggingface_hub does.
        // A name that would lead outside refs/ (from a revision given, or a branch the Hub names) is not recorded.
        if let Some(name) = plan.reference.as_ref().filter(|name| super::name::plain_ref(name)) {
            let reference = folder.join("refs").join(name);
            if std::fs::read_to_string(&reference).ok().as_deref() != Some(plan.commit.as_str()) {
                create_parent(&reference)?;
                std::fs::write(&reference, &plan.commit).map_err(|e| Error::io(&reference, e))?;
            }
        }
        for file in &plan.files {
            self.fetch_file(plan, file, &folder, progress)?;
        }
        Ok(if plan.model.is_empty() { snapshot } else { snapshot.join(&plan.model) })
    }

    /// One file of the plan into the cache.
    fn fetch_file(&self, plan: &Plan, file: &str, folder: &Path, progress: &mut dyn FnMut(Progress<'_>)) -> Result<()> {
        self.stopped()?;
        let pointer = folder.join("snapshots").join(&plan.commit).join(file);
        if pointer.is_file() {
            progress(Progress::Have { file });
            return Ok(());
        }
        let url = format!("{}/{}/resolve/{}/{}", self.endpoint, plan.repo, plan.commit, quote(file, true));
        let meta = self.metadata(&url, &plan.repo)?;
        if meta.commit.as_deref().is_some_and(|c| c != plan.commit) {
            log::debug!("{file}: the Hub names commit {:?} for it, not {}", meta.commit, plan.commit);
        }
        if meta.etag.is_empty() || !meta.etag.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b)) {
            return Err(Error::Hub(format!("{url}: no usable ETag ({:?})", meta.etag)));
        }
        let blob = folder.join("blobs").join(&meta.etag);
        // .locks/<repository folder>/<blob>.lock is held while the blob and the snapshot entry are written, the lock
        // huggingface_hub takes (and llama.cpp: common/hf-cache.cpp get_lock_path).
        let lock =
            self.cache.join(".locks").join(folder.file_name().unwrap_or_default()).join(format!("{}.lock", meta.etag));
        create_parent(&lock)?;
        let held = File::create(&lock).map_err(|e| Error::io(&lock, e))?;
        held.lock().map_err(|e| Error::io(&lock, e))?;
        if !blob.is_file() {
            self.receive(&meta, file, &blob, progress)?;
        }
        link(&blob, &pointer)?;
        drop(held);
        progress(Progress::Received { file });
        Ok(())
    }

    /// HEAD of a file's resolve URL, following only redirects within the Hub, as huggingface_hub does: a renamed
    /// repository, and a file kept in git, which the Hub answers with a relative redirect to its resolve cache
    /// (whose Content-Length is the redirect's own, so the size is taken from the final answer). A large file's
    /// answer is a redirect to another host: the identity is in its headers, and the bytes are there.
    fn metadata(&self, url: &str, repo: &str) -> Result<Metadata> {
        let mut url = url.to_string();
        for _ in 0..10 {
            let answer = self.send(&url, || self.head.head(&url).header("Accept-Encoding", "identity"))?;
            let header = |name: &str| answer.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_string);
            let status = answer.status().as_u16();
            if (300..400).contains(&status)
                && let Some(location) = header("location").filter(|l| l.starts_with('/'))
            {
                url = format!("{}{location}", origin(&url));
                continue;
            }
            self.check(status, repo)?;
            // X-Linked-Etag, else ETag, normalized as huggingface_hub's `_normalize_etag` does (the characters 'W' and '/' stripped from the left, then '"' from both ends);
            // X-Linked-Size, else Content-Length; X-Repo-Commit.
            let etag = header("x-linked-etag").or_else(|| header("etag")).unwrap_or_default();
            let etag = etag.trim_start_matches(['W', '/']).trim_matches('"').to_string();
            let size = header("x-linked-size").or_else(|| header("content-length")).and_then(|s| s.parse().ok());
            let location = header("location").unwrap_or_else(|| url.clone());
            return Ok(Metadata { commit: header("x-repo-commit"), etag, size, location });
        }
        Err(Error::Hub(format!("{url}: more than 10 redirects")))
    }

    /// The bytes of a file into `blob`: through `<blob>.incomplete`, resumed where an earlier attempt stopped,
    /// checked against the ETag, then renamed into place.
    ///
    /// An LFS file's blob name is the SHA-256 of its content, a git file's is git's blob id (SHA-1 of
    /// `"blob <size>\0"` and the content, as the Hub gives it). A blob name of another form is not checked. The
    /// partial file is `blobs/<blob>.incomplete`, as huggingface_hub names it.
    fn receive(&self, meta: &Metadata, file: &str, blob: &Path, progress: &mut dyn FnMut(Progress<'_>)) -> Result<()> {
        let part = PathBuf::from(format!("{}.incomplete", blob.display()));
        create_parent(&part)?;
        let mut tries = 0;
        let mut sum = Sum::default();
        loop {
            let before = std::fs::metadata(&part).map_or(0, |m| m.len());
            match self.receive_once(meta, file, &part, &mut sum, progress) {
                Ok(()) => break,
                Err(Error::Stopped) => return Err(Error::Stopped),
                Err(error) => {
                    let after = std::fs::metadata(&part).map_or(0, |m| m.len());
                    tries += 1;
                    if after <= before || tries > RESUMES {
                        return Err(error);
                    }
                    log::info!("{file}: the download stopped at {after} bytes ({error}); resuming");
                }
            }
        }
        let have = std::fs::metadata(&part).map_or(0, |m| m.len());
        if meta.size.is_some_and(|size| size != have) {
            return Err(Error::Hub(format!(
                "{file}: {have} bytes arrived, not {:?}; run it again to resume",
                meta.size
            )));
        }
        let mut checked = |done, total| progress(Progress::Checking { file, done, total });
        // Worked out while the bytes arrived, where all of them came in this run.
        let found = match sum.of(have).filter(|_| is_hex(&meta.etag, 64)) {
            Some(found) => Some(found),
            None => identity(&part, &meta.etag, &mut checked)?,
        };
        if let Some(found) = found
            && found != meta.etag
        {
            let _ = std::fs::remove_file(&part);
            return Err(Error::Checksum { file: file.to_string(), expected: meta.etag.clone(), found });
        }
        std::fs::rename(&part, blob).map_err(|e| Error::io(blob, e))
    }

    fn receive_once(
        &self,
        meta: &Metadata,
        file: &str,
        part: &Path,
        sum: &mut Sum,
        progress: &mut dyn FnMut(Progress<'_>),
    ) -> Result<()> {
        let mut have = std::fs::metadata(part).map_or(0, |m| m.len());
        if meta.size.is_some_and(|size| have > size) {
            have = 0;
        }
        if have > 0 && meta.size == Some(have) {
            return Ok(());
        }
        let answer = self.send(&meta.location, || {
            let request = self.agent.get(&meta.location);
            if have > 0 { request.header("Range", &format!("bytes={have}-")) } else { request }
        })?;
        let status = answer.status().as_u16();
        let append = match status {
            206 => true,
            200 => {
                have = 0;
                false
            }
            _ => return Err(Error::Hub(format!("{file}: the download answered {status}"))),
        };
        let mut out = OpenOptions::new()
            .create(true)
            .append(append)
            .write(true)
            .truncate(!append)
            .open(part)
            .map_err(|e| Error::io(part, e))?;
        let mut body = answer.into_body().into_reader();
        let mut buffer = vec![0u8; 1 << 20];
        progress(Progress::Receiving { file, done: have, total: meta.size });
        loop {
            let n = body.read(&mut buffer).map_err(|e| Error::Hub(format!("{file}: {e}")))?;
            if n == 0 {
                break;
            }
            out.write_all(&buffer[..n]).map_err(|e| Error::io(part, e))?;
            sum.add(have, &buffer[..n]);
            have += n as u64;
            progress(Progress::Receiving { file, done: have, total: meta.size });
            if self.stopped().is_err() {
                out.flush().map_err(|e| Error::io(part, e))?;
                return Err(Error::Stopped);
            }
        }
        out.flush().map_err(|e| Error::io(part, e))
    }

    /// The answer to the request `make` makes for `url`, with the token when there is one and `url` is the Hub's own address.
    /// A file's bytes are often elsewhere (a content network), which is not given the token.
    ///
    /// The Hub refuses a token that has expired or was withdrawn even where the repository is open to everyone. So a request
    /// refused with the token is made once more without it: where that is answered the token is left out from there on,
    /// and the user told. Where it is refused as well, the first answer stands. (huggingface_hub reports the first.)
    ///
    // UPSTREAM huggingface_hub 0.36.2 file_download.py: the authorization header is removed when the download's host
    // differs from the request's.
    fn send(
        &self,
        url: &str,
        make: impl Fn() -> ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    ) -> Result<ureq::http::Response<ureq::Body>> {
        let bare = || make().call().map_err(|e| unreachable(url, &e));
        let ours = origin(url) == origin(&self.endpoint);
        let Some(token) = self.token.as_ref().filter(|t| ours && !t.refused()) else { return bare() };
        let request = make().header("Authorization", &format!("Bearer {}", token.text));
        let answer = request.call().map_err(|e| unreachable(url, &e))?;
        let status = answer.status().as_u16();
        if !matches!(status, 401 | 403) {
            return Ok(answer);
        }
        let again = bare()?;
        if again.status().as_u16() >= 400 {
            return Ok(answer);
        }
        REFUSED.lock().unwrap_or_else(|e| e.into_inner()).push(token.text.clone());
        log::warn!(
            "Hugging Face refused your token, which may have expired. This model is public, so it is downloaded without \
             it. (The token is in {}.)",
            token.from
        );
        Ok(again)
    }

    /// An error for a Hub answer that is not a success.
    fn check(&self, status: u16, repo: &str) -> Result<()> {
        match status {
            200..=399 => Ok(()),
            401 | 403 => {
                let what = match &self.token {
                    Some(token) => format!(
                        "It is gated, private or does not exist, and the token in {} does not open it: accept its terms on \
                         huggingface.co, or give another token in HF_TOKEN (or `hf auth login`)",
                        token.from
                    ),
                    None => {
                        "If it is gated or private, accept its terms on huggingface.co and give a token in HF_TOKEN \
                             (or `hf auth login`)"
                            .to_string()
                    }
                };
                Err(Error::Hub(format!("{repo}: access refused ({status}). {what}")))
            }
            404 => Err(Error::Hub(format!("{repo}: not found (404): check the repository, file and revision"))),
            _ => Err(Error::Hub(format!("{repo}: the Hub answered {status}"))),
        }
    }
}

/// The top-level files of a model directory fetched when the repository has them, besides its safetensors weights
/// (`<prefix>*.safetensors` with their `.safetensors.index.json`), Mistral's `tokenizer.model.v<N>`, the files of
/// `additional_chat_templates/`, and the configuration and weights of sentence-transformers modules
/// (`<N>_<Name>/config.json`, `<N>_<Name>/*.safetensors`).
///
/// The files a model directory is read from, and no others: always config.json, the weights and index, README.md
/// (the model card) and generation_config.json; the tokenizer files (tokenizer.json, tokenizer_config.json,
/// special_tokens_map.json, added_tokens.json, vocab.json, merges.txt, tokenizer.model, spiece.model,
/// sentencepiece.bpe.model, tokenizer.jsonl, rwkv_vocab_v20230424.txt, and for a Mistral-format directory
/// params.json, tekken.json or `tokenizer.model.v<N>`); chat_template.jinja, chat_template.json and
/// additional_chat_templates/; the sentence-transformers modules.json and the pooling module's config.json, and
/// side files such as 1_Dense/. The weights are the safetensors files, else (a repository with none)
/// `pytorch_model*.bin` and pytorch_model.bin.index.json.
// The files llama.cpp's converter reads (UPSTREAM llama.cpp a9d9b7e28652 convert_hf_to_gguf.py).
// DECISION: the sentence-transformers modules are taken as every `<digits>_<Name>/` directory's config.json and
// safetensors files, rather than by the module classes that read them, which would need modules.json first.
const DIRECTORY_FILES: [&str; 20] = [
    "config.json",
    "generation_config.json",
    "README.md",
    "params.json",
    "modules.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
    "tekken.json",
    "sentencepiece.bpe.model",
    "spiece.model",
    "tokenizer.jsonl",
    "rwkv_vocab_v20230424.txt",
    // A draft table for the directory (tenslib's draft_table): optional, used where it fits the vocabulary.
    "draft-table.tdt",
];

/// The files to fetch for `hub` among a repository's `files`, and the model file (empty for a directory).
///
/// A repository with GGUF files (or a tag) gives the file the tag picks, every part of it, and a draft table beside it
/// where the repository has one (`<name>.tdt` for the file, else `draft-table.tdt` in its folder: the first of
/// `crate::draft_table::file_names`); otherwise a model directory gives the top-level files [`DIRECTORY_FILES`]
/// names (`draft-table.tdt` among them) and its safetensors weights. A [`HubRef`] naming
/// one file gives that file alone (it lands in the same snapshot folder).
fn choose(files: &[String], hub: &HubRef) -> Result<(Vec<String>, String)> {
    if let Some(file) = &hub.file {
        if !files.contains(file) {
            return Err(Error::Hub(format!("{hub}: the repository has no file {file}")));
        }
        return Ok((vec![file.clone()], file.clone()));
    }
    let paths = files.iter().map(String::as_str);
    if hub.tag.is_some() || files.iter().any(|f| is_gguf_model(f)) {
        let Some(model) = best_model(paths, hub.tag.as_deref()) else {
            let ggufs: Vec<&str> = files.iter().map(String::as_str).filter(|f| is_gguf_model(f)).collect();
            return Err(Error::Hub(format!(
                "{hub}: no GGUF file has that tag; the repository has: {}",
                ggufs.join(", ")
            )));
        };
        let name = GgufName::parse(model).expect("a model file is a .gguf");
        let parts: Vec<String> = (1..=name.count).map(|i| name.part(i)).collect();
        if let Some(missing) = parts.iter().find(|p| !files.contains(p)) {
            return Err(Error::Hub(format!("{hub}: the split model lacks its part {missing}")));
        }
        let (folder, name) = model.rsplit_once('/').map_or(("", model), |(d, n)| (d, n));
        let in_folder = |n: &String| if folder.is_empty() { n.clone() } else { format!("{folder}/{n}") };
        let table = crate::draft_table::file_names(name).iter().map(in_folder).find(|t| files.contains(t));
        return Ok((parts.into_iter().chain(table).collect(), model.to_string()));
    }
    let digits = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    let module = |dir: &str| dir.split_once('_').is_some_and(|(n, name)| digits(n) && !name.is_empty());
    let wanted = |f: &str| match f.split('/').collect::<Vec<_>>()[..] {
        [f] => {
            DIRECTORY_FILES.contains(&f)
                || f.ends_with(".safetensors")
                || f.ends_with(".safetensors.index.json")
                || f.strip_prefix("tokenizer.model.v").is_some_and(digits)
        }
        ["additional_chat_templates", _] => true,
        [dir, file] => module(dir) && (file == "config.json" || file.ends_with(".safetensors")),
        _ => false,
    };
    let mut chosen: Vec<String> = files.iter().filter(|f| wanted(f)).cloned().collect();
    if !chosen.iter().any(|f| f.ends_with(".safetensors")) {
        let pytorch = |f: &String| {
            !f.contains('/')
                && f.starts_with("pytorch_model")
                && (f.ends_with(".bin") || f == "pytorch_model.bin.index.json")
        };
        chosen.extend(files.iter().filter(|f| pytorch(f)).cloned());
    }
    let weights = |f: &String| f.ends_with(".safetensors") || (f.starts_with("pytorch_model") && f.ends_with(".bin"));
    if !chosen.iter().any(|f| f == "config.json") || !chosen.iter().any(weights) {
        return Err(Error::Hub(format!(
            "{hub}: the repository has neither GGUF files nor a model directory (config.json and its weights)"
        )));
    }
    Ok((chosen, String::new()))
}

fn unreachable(url: &str, error: &ureq::Error) -> Error {
    Error::Hub(format!("{url}: {error}"))
}

/// `scheme://host[:port]` of a URL.
fn origin(url: &str) -> &str {
    let after = url.find("://").map_or(0, |i| i + 3);
    url[after..].find('/').map_or(url, |i| &url[..after + i])
}

/// A file path from the Hub that is safe to join to a directory: no empty, `.` or `..` part, not absolute, no
/// backslash.
fn safe_path(path: &str) -> bool {
    !path.is_empty() && !path.contains('\\') && path.split('/').all(|p| !p.is_empty() && p != "." && p != "..")
}

/// `text` with every byte outside `A-Za-z0-9-._~` (and `/`, when `keep_slash`) as `%XX`.
fn quote(text: &str, keep_slash: bool) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => (b as char).to_string(),
            b'/' if keep_slash => "/".to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn is_hex(text: &str, len: usize) -> bool {
    text.len() == len && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A commit hash: 40 hex digits.
fn is_commit(text: &str) -> bool {
    is_hex(text, 40)
}

/// The SHA-256 of a file worked out while it arrives, so that a large one need not be read again to check it (about a minute
/// for 13 GB on a processor without instructions for it).
#[derive(Default)]
struct Sum {
    hasher: Sha256,
    /// The bytes from the file's start it has taken in.
    done: u64,
}

impl Sum {
    /// Takes in the file's bytes from `at` on. A file started again starts the sum again; bytes that do not follow the
    /// ones before (the first part came in an earlier run) leave it short, and [`Sum::of`] says so.
    fn add(&mut self, at: u64, bytes: &[u8]) {
        if at == 0 {
            *self = Sum::default();
        }
        if at == self.done {
            self.hasher.update(bytes);
            self.done += bytes.len() as u64;
        }
    }

    /// The sum in hexadecimal, if it is of a file's whole `size` bytes.
    fn of(self, size: u64) -> Option<String> {
        (self.done == size).then(|| self.hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
    }
}

/// The identity of the file at `path` in the form of `etag`: its SHA-256 for 64 hex digits, git's blob id for 40,
/// `None` for any other form.
fn identity(path: &Path, etag: &str, progress: &mut dyn FnMut(u64, u64)) -> Result<Option<String>> {
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let mut file = File::open(path).map_err(|e| Error::io(path, e))?;
    if is_hex(etag, 64) {
        let size = file.metadata().map_err(|e| Error::io(path, e))?.len();
        let (mut hasher, mut buffer, mut done) = (Sha256::new(), vec![0u8; 1 << 20], 0);
        loop {
            let n = file.read(&mut buffer).map_err(|e| Error::io(path, e))?;
            if n == 0 {
                break;
            }
            hasher.update(&buffer[..n]);
            done += n as u64;
            progress(done, size);
        }
        Ok(Some(hex(&hasher.finalize())))
    } else if is_hex(etag, 40) {
        let size = file.metadata().map_err(|e| Error::io(path, e))?.len();
        let mut hasher = sha1::Sha1::new();
        hasher.update(format!("blob {size}\0").as_bytes());
        std::io::copy(&mut file, &mut hasher).map_err(|e| Error::io(path, e))?;
        Ok(Some(hex(&hasher.finalize())))
    } else {
        Ok(None)
    }
}

/// The address in a `Link` header's `rel="next"` part, if any.
fn next_link(header: &str) -> Option<String> {
    header.split(',').find(|part| part.contains("rel=\"next\"")).and_then(|part| {
        let start = part.find('<')? + 1;
        let end = part.find('>')?;
        Some(part[start..end].to_string())
    })
}

fn create_parent(path: &Path) -> Result<()> {
    let parent = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))
}

/// `pointer` as another name of `blob`'s bytes without a symlink: a hard link, which needs no privilege and takes no room, or
/// on a disk without those (exFAT) the blob itself moved there, as huggingface_hub does.
///
/// DECISION (2026-12-26): never a copy. Until then a download on a Windows without Developer Mode, most of them, was
/// copied whole: every model took its size twice, and minutes after the download.
#[cfg(any(not(unix), test))]
pub(super) fn same_bytes(blob: &Path, pointer: &Path) -> std::io::Result<()> {
    std::fs::hard_link(blob, pointer).or_else(|_| std::fs::rename(blob, pointer))
}

/// `pointer` made to point at `blob`: a relative symlink, as huggingface_hub makes it, `../../blobs/<blob>` with one more
/// `../` for each directory level of the path.
///
/// Where symlinks cannot be made or followed, a second name for the same bytes ([`same_bytes`]).
fn link(blob: &Path, pointer: &Path) -> Result<()> {
    create_parent(pointer)?;
    if std::fs::symlink_metadata(pointer).is_ok() {
        std::fs::remove_file(pointer).map_err(|e| Error::io(pointer, e))?;
    }
    // pointer = <folder>/snapshots/<commit>/<file>; blob = <folder>/blobs/<etag>.
    let folder = blob.parent().and_then(Path::parent).unwrap_or(Path::new("."));
    let depth = pointer.strip_prefix(folder).map_or(2, |p| p.components().count() - 1);
    // Built from components, so that the separators are the system's (`..\..\blobs\<blob>` on Windows, as
    // huggingface_hub's os.path.relpath writes it).
    let mut target: PathBuf = std::iter::repeat_n(Path::new(".."), depth).collect();
    target.push("blobs");
    target.push(blob.file_name().unwrap_or_default());
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(&target, pointer);
    // Windows lets a program make a symbolic link only with Developer Mode or the right privilege.
    #[cfg(windows)]
    let made = match std::os::windows::fs::symlink_file(&target, pointer) {
        // Made is not always readable: Windows follows no link that an ordinary user made for a program started by some of its
        // services, SSH among them ("the path cannot be traversed because it contains an untrusted mount point").
        Ok(()) if File::open(pointer).is_err() => {
            std::fs::remove_file(pointer).and_then(|()| same_bytes(blob, pointer))
        }
        made => made.or_else(|_| same_bytes(blob, pointer)),
    };
    #[cfg(not(any(unix, windows)))]
    let made = {
        let _ = target;
        same_bytes(blob, pointer)
    };
    made.map_err(|e| Error::io(pointer, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(name: &str) -> HubRef {
        HubRef::parse(name).unwrap()
    }

    #[test]
    fn the_files_are_chosen_as_llama_cpp_and_a_directory_need_them() {
        let files: Vec<String> =
            ["README.md", "m-Q8_0.gguf", "big/m-Q4_K_M-00001-of-00002.gguf", "big/m-Q4_K_M-00002-of-00002.gguf"]
                .map(String::from)
                .to_vec();
        assert_eq!(choose(&files, &r("o/m")).unwrap(), (files[2..].to_vec(), files[2].clone()));
        assert_eq!(choose(&files, &r("o/m:q8_0")).unwrap(), (vec![files[1].clone()], files[1].clone()));
        assert!(choose(&files[..3], &r("o/m")).is_err());
        // A draft table beside the file: its own first, else the folder's; never another file's.
        let with =
            |extra: &[&str]| files.iter().cloned().chain(extra.iter().map(|s| s.to_string())).collect::<Vec<_>>();
        let tables = with(&["m-Q8_0.tdt", "draft-table.tdt", "big/draft-table.tdt", "big/m-Q4_K_M.tdt"]);
        assert_eq!(choose(&tables, &r("o/m:q8_0")).unwrap().0, ["m-Q8_0.gguf", "m-Q8_0.tdt"]);
        assert_eq!(choose(&tables, &r("o/m")).unwrap().0.last().unwrap(), "big/m-Q4_K_M.tdt");
        let shared = with(&["draft-table.tdt", "big/draft-table.tdt"]);
        assert_eq!(choose(&shared, &r("o/m:q8_0")).unwrap().0, ["m-Q8_0.gguf", "draft-table.tdt"]);
        assert_eq!(choose(&shared, &r("o/m")).unwrap().0.last().unwrap(), "big/draft-table.tdt");
        assert_eq!(choose(&with(&["other-Q8_0.tdt"]), &r("o/m:q8_0")).unwrap().0, ["m-Q8_0.gguf"]);
        assert_eq!(choose(&files, &r("o/m:README.md")).unwrap(), (vec![files[0].clone()], files[0].clone()));
        assert!(choose(&files, &r("o/m:missing.safetensors")).is_err());
        // The files a model directory is read from, and nothing else (no training logs, no other weight formats).
        let dir: Vec<String> = [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "README.md",
            "additional_chat_templates/tool_use.jinja",
            "1_Pooling/config.json",
            "2_Dense/model.safetensors",
            "tokenizer.model.v3",
            "onnx/model.onnx",
            "pytorch_model.bin",
            "trainer_state.json",
            "1_Pooling/notes.txt",
            "draft-table.tdt",
        ]
        .map(String::from)
        .to_vec();
        let want: Vec<String> = dir[..8].iter().chain(&dir[12..]).cloned().collect();
        assert_eq!(choose(&dir, &r("o/m")).unwrap().0, want);
        assert!(choose(&dir[1..], &r("o/m")).is_err());
    }

    #[test]
    fn urls_and_paths_are_made_safe() {
        assert_eq!(quote("a b/c+d", true), "a%20b/c%2Bd");
        assert_eq!(quote("refs/pr/1", false), "refs%2Fpr%2F1");
        assert_eq!(origin("https://huggingface.co/api/x"), "https://huggingface.co");
        assert_eq!(origin("http://127.0.0.1:8080"), "http://127.0.0.1:8080");
        assert!(safe_path("a/b.gguf") && !safe_path("../x") && !safe_path("/x") && !safe_path("a//b"));
    }
}
