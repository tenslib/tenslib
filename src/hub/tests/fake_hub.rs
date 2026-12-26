//! A fake Hugging Face Hub on this machine, for the download tests: the model API, the resolve endpoint with the
//! headers the real Hub sends, and a separate "content network" (another port, so another host as far as tokens
//! go) serving large files with ranges. It can cut a file's first download short and serve a file's bytes
//! corrupted, and it records every request.
//!
//! The answers follow what the real Hub sends (below): X-Repo-Commit, X-Linked-Etag and X-Linked-Size on a large
//! (LFS) file's redirect; for a file kept in git a relative redirect to the resolve cache, which gives ETag (git's
//! blob id) and Content-Length.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

/// A file of a fake repository.
pub struct FakeFile {
    pub name: String,
    pub bytes: Vec<u8>,
    /// Large-file storage: served from the content network, its ETag the SHA-256.
    pub lfs: bool,
}

pub fn file(name: &str, bytes: &[u8], lfs: bool) -> FakeFile {
    FakeFile { name: name.to_string(), bytes: bytes.to_vec(), lfs }
}

struct FakeRepo {
    commit: String,
    files: Vec<FakeFile>,
    /// Needs the token "secret".
    gated: bool,
}

/// A request the fake Hub received.
#[derive(Clone, Debug)]
pub struct Seen {
    pub server: &'static str,
    #[allow(dead_code)]
    pub method: String,
    pub path: String,
    pub auth: bool,
    pub range: Option<String>,
}

#[derive(Default)]
struct State {
    repos: HashMap<String, FakeRepo>,
    /// Old name -> new name: the resolve endpoint redirects (a renamed repository).
    renamed: HashMap<String, String>,
    cut_once: HashSet<String>,
    corrupt: HashSet<String>,
    seen: Vec<Seen>,
}

pub struct FakeHub {
    pub endpoint: String,
    state: Arc<Mutex<State>>,
}

pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// git's blob id: SHA-1 of "blob <size>\0" and the bytes, the identity the Hub gives a file kept in git.
pub fn git_id(bytes: &[u8]) -> String {
    let mut h = sha1::Sha1::new();
    sha1::Digest::update(&mut h, format!("blob {}\0", bytes.len()).as_bytes());
    sha1::Digest::update(&mut h, bytes);
    sha1::Digest::finalize(h).iter().map(|b| format!("{b:02x}")).collect()
}

impl FakeHub {
    pub fn start() -> FakeHub {
        let state = Arc::new(Mutex::new(State::default()));
        let api = TcpListener::bind("127.0.0.1:0").unwrap();
        let cdn = TcpListener::bind("127.0.0.1:0").unwrap();
        let cdn_url = format!("http://{}", cdn.local_addr().unwrap());
        let hub = FakeHub { endpoint: format!("http://{}", api.local_addr().unwrap()), state };
        for (listener, server) in [(api, "api"), (cdn, "cdn")] {
            let (state, cdn_url) = (hub.state.clone(), cdn_url.clone());
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let (state, cdn_url) = (state.clone(), cdn_url.clone());
                    std::thread::spawn(move || serve(stream, server, &state, &cdn_url));
                }
            });
        }
        hub
    }

    /// Adds a repository; returns its commit.
    pub fn add(&self, repo: &str, files: Vec<FakeFile>, gated: bool) -> String {
        let commit = sha256(repo.as_bytes())[..40].to_string();
        self.state.lock().unwrap().repos.insert(repo.to_string(), FakeRepo { commit: commit.clone(), files, gated });
        commit
    }

    pub fn rename(&self, old: &str, new: &str) {
        self.state.lock().unwrap().renamed.insert(old.to_string(), new.to_string());
    }

    pub fn cut_once(&self, bytes: &[u8]) {
        self.state.lock().unwrap().cut_once.insert(sha256(bytes));
    }

    pub fn corrupt(&self, bytes: &[u8]) {
        self.state.lock().unwrap().corrupt.insert(sha256(bytes));
    }

    pub fn seen(&self) -> Vec<Seen> {
        self.state.lock().unwrap().seen.clone()
    }
}

fn respond(stream: &mut TcpStream, status: &str, headers: &[(String, String)], body: &[u8]) {
    let mut head = format!("HTTP/1.1 {status}\r\nConnection: close\r\n");
    for (k, v) in headers {
        head += &format!("{k}: {v}\r\n");
    }
    let _ = stream.write_all(format!("{head}\r\n").as_bytes());
    let _ = stream.write_all(body);
}

fn empty(stream: &mut TcpStream, status: &str) {
    respond(stream, status, &[("Content-Length".into(), "0".into())], b"");
}

/// `%XX` decoded.
fn decode(path: &str) -> String {
    let mut out = Vec::new();
    let mut bytes = path.bytes();
    while let Some(b) = bytes.next() {
        if b == b'%' {
            let hex: String = bytes.by_ref().take(2).map(char::from).collect();
            out.push(u8::from_str_radix(&hex, 16).unwrap());
        } else {
            out.push(b);
        }
    }
    String::from_utf8(out).unwrap()
}

fn serve(mut stream: TcpStream, server: &'static str, state: &Mutex<State>, cdn: &str) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or("").to_string(), parts.next().unwrap_or("").to_string());
    let mut headers = HashMap::new();
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let auth = headers.get("authorization").cloned();
    let range = headers.get("range").cloned();
    let mut st = state.lock().unwrap();
    st.seen.push(Seen {
        server,
        method: method.clone(),
        path: path.clone(),
        auth: auth.is_some(),
        range: range.clone(),
    });

    if server == "cdn" {
        let sha = path.trim_start_matches("/blob/").to_string();
        let found = st.repos.values().flat_map(|r| &r.files).find(|f| sha256(&f.bytes) == sha).map(|f| f.bytes.clone());
        let Some(mut bytes) = found else { return empty(&mut stream, "404 Not Found") };
        if st.corrupt.contains(&sha) {
            bytes[0] ^= 1;
        }
        let from: usize =
            range.as_deref().and_then(|r| r.strip_prefix("bytes=")?.strip_suffix('-')?.parse().ok()).unwrap_or(0);
        let cut = st.cut_once.remove(&sha);
        drop(st);
        let body = &bytes[from..];
        let mut h = vec![("Content-Length".to_string(), body.len().to_string())];
        let status = if from > 0 {
            h.push(("Content-Range".into(), format!("bytes {from}-{}/{}", bytes.len() - 1, bytes.len())));
            "206 Partial Content"
        } else {
            "200 OK"
        };
        respond(&mut stream, status, &h, if cut { &body[..body.len() / 2] } else { body });
        return;
    }

    // The Hub itself, as the real one answers: refs, a tree listing in
    // pages of two linked by `Link: <...>; rel="next"`, and resolve: a large file redirected to the content
    // network with its identity in X-Linked-Etag, a file kept in git redirected (relative 307, a small body of its
    // own) to the resolve cache, which answers with the file and its git blob id as ETag.
    let refused = |st: &State, repo: &str| {
        // An expired token is refused everywhere, as the real Hub does.
        auth.as_deref() == Some("Bearer expired")
            || st.repos.get(repo).is_some_and(|r| r.gated) && auth.as_deref() != Some("Bearer secret")
    };
    let (route, query) = path.split_once('?').unwrap_or((path.as_str(), ""));
    if let Some(rest) = route.strip_prefix("/api/models/") {
        let (repo, call) = match (rest.split_once("/refs"), rest.split_once("/tree/")) {
            (Some((repo, "")), _) => (repo.to_string(), "refs".to_string()),
            (_, Some((repo, commit))) => (repo.to_string(), commit.to_string()),
            _ => return empty(&mut stream, "404 Not Found"),
        };
        if refused(&st, &repo) {
            return empty(&mut stream, "401 Unauthorized");
        }
        let Some(r) = st.repos.get(&repo) else { return empty(&mut stream, "404 Not Found") };
        let (body, link) = if call == "refs" {
            let branch = serde_json::json!({ "name": "main", "ref": "refs/heads/main", "targetCommit": r.commit });
            let tag = serde_json::json!({ "name": "v1", "ref": "refs/tags/v1", "targetCommit": r.commit });
            (serde_json::json!({ "branches": [branch], "tags": [tag], "converts": [] }).to_string(), None)
        } else {
            // The Hub resolves a revision: a branch, a tag, a full or short commit.
            let resolves =
                call == r.commit || call == "main" || call == "v1" || (call.len() >= 7 && r.commit.starts_with(&call));
            if !resolves {
                return empty(&mut stream, "404 Not Found");
            }
            let cursor: usize = query.split('&').find_map(|q| q.strip_prefix("cursor=")?.parse().ok()).unwrap_or(0);
            let entries: Vec<_> = r
                .files
                .iter()
                .skip(cursor)
                .take(2)
                .map(|f| {
                    let mut e = serde_json::json!({ "type": "file", "oid": git_id(&f.bytes), "size": f.bytes.len(), "path": f.name });
                    if f.lfs {
                        e["lfs"] = serde_json::json!({ "oid": sha256(&f.bytes), "size": f.bytes.len() });
                    }
                    e
                })
                .collect();
            let mut entries = entries;
            if cursor == 0 {
                entries.insert(0, serde_json::json!({ "type": "directory", "oid": "0", "size": 0, "path": "big" }));
            }
            let next = (cursor + 2 < r.files.len()).then(|| {
                format!("</api/models/{repo}/tree/{}?recursive=true&cursor={}>; rel=\"next\"", r.commit, cursor + 2)
            });
            (serde_json::Value::from(entries).to_string(), next)
        };
        let mut h = vec![("Content-Length".to_string(), body.len().to_string())];
        h.extend(link.map(|l| ("Link".to_string(), l)));
        return respond(&mut stream, "200 OK", &h, body.as_bytes());
    }
    if let Some(rest) = route.strip_prefix("/api/resolve-cache/models/") {
        let parts: Vec<&str> = rest.splitn(4, '/').collect();
        let [org, name, _commit, file] = parts[..] else { return empty(&mut stream, "404 Not Found") };
        let file = decode(file);
        let Some(f) = st.repos.get(&format!("{org}/{name}")).and_then(|r| r.files.iter().find(|f| f.name == file))
        else {
            return empty(&mut stream, "404 Not Found");
        };
        let mut bytes = f.bytes.clone();
        if st.corrupt.contains(&sha256(&f.bytes)) {
            bytes[0] ^= 1;
        }
        let h = [
            ("ETag".to_string(), format!("\"{}\"", git_id(&f.bytes))),
            ("Content-Length".into(), bytes.len().to_string()),
        ];
        let body = if method == "HEAD" { Vec::new() } else { bytes };
        return respond(&mut stream, "200 OK", &h, &body);
    }
    let segments: Vec<&str> = route.trim_start_matches('/').splitn(5, '/').collect();
    let [org, name, "resolve", rev, file] = segments[..] else { return empty(&mut stream, "404 Not Found") };
    let repo = format!("{org}/{name}");
    if let Some(new) = st.renamed.get(&repo) {
        let h = [("Location".into(), format!("/{new}/resolve/{rev}/{file}")), ("Content-Length".into(), "0".into())];
        return respond(&mut stream, "307 Temporary Redirect", &h, b"");
    }
    if refused(&st, &repo) {
        return empty(&mut stream, "401 Unauthorized");
    }
    let file = decode(file);
    let Some(r) = st.repos.get(&repo) else { return empty(&mut stream, "404 Not Found") };
    let Some(f) = r.files.iter().find(|f| f.name == file) else { return empty(&mut stream, "404 Not Found") };
    let mut h = vec![("X-Repo-Commit".to_string(), r.commit.clone())];
    if f.lfs {
        let sha = sha256(&f.bytes);
        h.push(("X-Linked-Etag".into(), format!("\"{sha}\"")));
        h.push(("X-Linked-Size".into(), f.bytes.len().to_string()));
        h.push(("ETag".into(), format!("\"{}\"", git_id(&f.bytes))));
        h.push(("Location".into(), format!("{cdn}/blob/{sha}")));
        h.push(("Content-Length".into(), "0".into()));
        respond(&mut stream, "302 Found", &h, b"");
    } else {
        let body = b"Temporary Redirect. Redirecting to the resolve cache";
        h.push(("X-Linked-Etag".into(), format!("\"{}\"", git_id(&f.bytes))));
        h.push(("Location".into(), format!("/api/resolve-cache/models/{repo}/{}/{}?etag=x", r.commit, file)));
        h.push(("Content-Length".into(), body.len().to_string()));
        respond(&mut stream, "307 Temporary Redirect", &h, if method == "HEAD" { b"" } else { body });
    }
}
