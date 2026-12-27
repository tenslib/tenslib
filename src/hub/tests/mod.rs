//! Downloads from a fake Hub (fake_hub.rs) into a cache in a temporary directory: the files chosen, the cache's
//! layout as huggingface_hub writes it, resuming, checking, tokens, redirects, the offline switch, and locate's
//! choice between the Hub and the cache.

mod fake_hub;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::cache::cached;
use super::error::Error;
use super::{Environment, Hub, HubRef, Located, Progress, locate};
use fake_hub::{FakeHub, file, git_id, sha256};

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tenslib-hub-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn locations(dir: &Path, hub: &FakeHub, extra: &[(&str, &str)]) -> Environment {
    let mut vars: HashMap<String, String> = HashMap::new();
    // The home directory under both names: HOME's, and USERPROFILE's on Windows (Environment::home).
    vars.insert("HOME".into(), dir.join("home").to_string_lossy().into());
    vars.insert("USERPROFILE".into(), dir.join("home").to_string_lossy().into());
    vars.insert("HF_HUB_CACHE".into(), dir.join("hub").to_string_lossy().into());
    vars.insert("HF_ENDPOINT".into(), hub.endpoint.clone());
    for (k, v) in extra {
        vars.insert(k.to_string(), v.to_string());
    }
    Environment::from_map(vars)
}

fn download(env: &Environment, name: &str) -> Result<(PathBuf, Vec<String>), Error> {
    let mut events = Vec::new();
    let path = Hub::new(env).download(&HubRef::parse(name).unwrap(), &mut |p| match p {
        Progress::Have { file } => events.push(format!("have {file}")),
        Progress::Received { file } => events.push(format!("received {file}")),
        Progress::Receiving { .. } | Progress::Checking { .. } => {}
    })?;
    Ok((path, events))
}

#[test]
fn a_tag_downloads_its_file_into_the_hugging_face_layout_once() {
    let (dir, hub) = (temp("tag"), FakeHub::start());
    let q8 = vec![8u8; 3000];
    let commit = hub.add(
        "org/m-GGUF",
        vec![file("m-Q4_K_M.gguf", &[4; 100], true), file("m-Q8_0.gguf", &q8, true), file("README.md", b"hi", false)],
        false,
    );
    let l = locations(&dir, &hub, &[]);
    let (path, events) = download(&l, "org/m-GGUF:q8_0").unwrap();

    let repo = dir.join("hub/models--org--m-GGUF");
    assert_eq!(path, repo.join("snapshots").join(&commit).join("m-Q8_0.gguf"));
    assert_eq!(std::fs::read(&path).unwrap(), q8);
    assert_eq!(std::fs::read_link(&path).unwrap(), PathBuf::from(format!("../../blobs/{}", sha256(&q8))));
    assert_eq!(std::fs::read_to_string(repo.join("refs/main")).unwrap(), commit);
    assert!(dir.join("hub/.locks/models--org--m-GGUF").join(format!("{}.lock", sha256(&q8))).is_file());
    assert_eq!(events, ["received m-Q8_0.gguf"]);

    let before = hub.seen().iter().filter(|s| s.server == "cdn").count();
    let (_, events) = download(&l, "org/m-GGUF:Q8_0").unwrap();
    assert_eq!(events, ["have m-Q8_0.gguf"]);
    assert_eq!(hub.seen().iter().filter(|s| s.server == "cdn").count(), before);

    assert_eq!(locate(&HubRef::parse("org/m-GGUF:Q8_0").unwrap(), &l, false).unwrap(), Located::Here(path.clone()));
    // Asking the Hub first (pull), its listing decides (Q4_K_M with no tag), though only Q8_0 is cached; offline,
    // the cached snapshot.
    match locate(&HubRef::parse("org/m-GGUF").unwrap(), &l, false).unwrap() {
        Located::Fetch(plan) => assert_eq!(plan.files, ["m-Q4_K_M.gguf"]),
        other => panic!("{other:?}"),
    }
    let offline = locations(&dir, &hub, &[("HF_HUB_OFFLINE", "1")]);
    assert_eq!(locate(&HubRef::parse("org/m-GGUF").unwrap(), &offline, false).unwrap(), Located::Here(path.clone()));
    // Opening a model, the cached copy is used without asking the Hub at all.
    let asked = hub.seen().len();
    assert_eq!(locate(&HubRef::parse("org/m-GGUF").unwrap(), &l, true).unwrap(), Located::Here(path));
    assert_eq!(hub.seen().len(), asked);
}

#[test]
fn split_models_and_model_directories_bring_every_file_they_need() {
    let (dir, hub) = (temp("split"), FakeHub::start());
    let commit = hub.add(
        "org/s-GGUF",
        vec![
            file("s-Q4_K_M-00002-of-00002.gguf", &[2; 50], true),
            file("s-Q4_K_M-00001-of-00002.gguf", &[1; 50], true),
        ],
        false,
    );
    let l = locations(&dir, &hub, &[]);
    let (path, events) = download(&l, "org/s-GGUF").unwrap();
    assert!(path.ends_with(format!("{commit}/s-Q4_K_M-00001-of-00002.gguf")));
    assert_eq!(events.len(), 2);

    let dcommit = hub.add(
        "org/d",
        vec![
            file("config.json", b"{}", false),
            file("model.safetensors", &[7; 64], true),
            file("tokenizer.json", b"{\"t\":1}", false),
            file("README.md", b"x", false),
        ],
        false,
    );
    let (path, _) = download(&l, "org/d").unwrap();
    assert_eq!(path, dir.join("hub/models--org--d/snapshots").join(&dcommit));
    let mut names: Vec<String> =
        std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into()).collect();
    names.sort();
    assert_eq!(
        names,
        ["README.md", "config.json", "model.safetensors", "tokenizer.json"],
        "a model directory's files include the model card"
    );
    // A file kept in git is named by its git blob id, reached through the Hub's relative redirect.
    let target = std::fs::read_link(path.join("config.json")).unwrap();
    assert_eq!(target, PathBuf::from(format!("../../blobs/{}", git_id(b"{}"))));
    assert_eq!(locate(&HubRef::parse("org/d").unwrap(), &l, false).unwrap(), Located::Here(path));
}

#[test]
fn a_cut_download_resumes_and_a_corrupt_one_is_refused() {
    let (dir, hub) = (temp("resume"), FakeHub::start());
    let big: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8).collect();
    let bad = vec![9u8; 1000];
    hub.add("org/r-GGUF", vec![file("r-Q8_0.gguf", &big, true), file("r-F16.gguf", &bad, true)], false);
    hub.cut_once(&big);
    hub.corrupt(&bad);
    let l = locations(&dir, &hub, &[]);
    let (path, _) = download(&l, "org/r-GGUF:Q8_0").unwrap();
    assert_eq!(std::fs::read(path).unwrap(), big);
    let ranges: Vec<_> = hub.seen().into_iter().filter(|s| s.server == "cdn").map(|s| s.range).collect();
    assert_eq!(ranges, [None, Some("bytes=10000-".to_string())]);

    match download(&l, "org/r-GGUF:F16") {
        Err(Error::Checksum { expected, .. }) => assert_eq!(expected, sha256(&bad)),
        other => panic!("{other:?}"),
    }
    // A file kept in git is checked against its git blob id.
    let config = br#"{"a":1}"#;
    hub.add("org/rd", vec![file("config.json", config, false), file("model.safetensors", &[1; 8], true)], false);
    hub.corrupt(config);
    match download(&l, "org/rd") {
        Err(Error::Checksum { expected, .. }) => assert_eq!(expected, git_id(config)),
        other => panic!("{other:?}"),
    }
    let blobs: Vec<_> =
        std::fs::read_dir(dir.join("hub/models--org--r-GGUF/blobs")).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(blobs.len(), 1, "neither the corrupt blob nor its partial file is kept: {blobs:?}");
}

#[test]
fn the_token_goes_to_the_hub_only_and_a_gated_repository_says_what_to_do() {
    let (dir, hub) = (temp("gated"), FakeHub::start());
    hub.add("org/g-GGUF", vec![file("g-Q8_0.gguf", &[3; 10], true)], true);
    let refused = download(&locations(&dir, &hub, &[]), "org/g-GGUF").unwrap_err().to_string();
    assert!(refused.contains("access refused (401)") && refused.contains("HF_TOKEN"), "{refused}");

    std::fs::create_dir_all(dir.join("home/.cache/huggingface")).unwrap();
    std::fs::write(dir.join("home/.cache/huggingface/token"), "secret\n").unwrap();
    download(&locations(&dir, &hub, &[]), "org/g-GGUF").unwrap();
    let seen = hub.seen();
    assert!(seen.iter().filter(|s| s.server == "cdn").all(|s| !s.auth), "{seen:?}");
    assert!(seen.iter().rfind(|s| s.server == "api").unwrap().auth);
}

/// Where symlinks cannot be made, the file in the snapshot is the blob's own bytes, not a copy of them.
#[test]
fn without_symlinks_nothing_is_stored_twice() {
    let dir = temp("hard-link");
    let (blob, pointer) = (dir.join("blob"), dir.join("pointer"));
    std::fs::write(&blob, b"one").unwrap();
    super::download::same_bytes(&blob, &pointer).unwrap();
    // The same bytes under two names: written through one, read through the other.
    std::fs::write(&blob, b"two").unwrap();
    assert_eq!(std::fs::read(&pointer).unwrap(), b"two");
}

/// An expired token does not stand between a person and a repository that is open to everyone; one that is not still
/// says which token was refused.
#[test]
fn a_refused_token_is_left_out_where_the_repository_is_open() {
    let (dir, hub) = (temp("expired"), FakeHub::start());
    hub.add("org/open-GGUF", vec![file("o-Q8_0.gguf", &[4; 10], true), file("README.md", b"hello", false)], false);
    hub.add("org/g-GGUF", vec![file("g-Q8_0.gguf", &[3; 10], true)], true);
    let env = locations(&dir, &hub, &[("HF_TOKEN", "expired")]);
    download(&env, "org/open-GGUF").unwrap();
    let seen = hub.seen();
    assert_eq!(seen.iter().filter(|s| s.auth).count(), 1, "sent once, refused, and not sent again: {seen:?}");
    let refused = download(&env, "org/g-GGUF").unwrap_err().to_string();
    assert!(refused.contains("access refused (401)") && refused.contains("the token in HF_TOKEN"), "{refused}");
}

#[test]
fn a_renamed_repository_is_followed_and_offline_asks_nothing() {
    let (dir, hub) = (temp("renamed"), FakeHub::start());
    hub.add("org/new-GGUF", vec![file("n-Q8_0.gguf", &[5; 10], true)], false);
    let commit = hub.add("org/old-GGUF", vec![file("n-Q8_0.gguf", &[5; 10], true)], false);
    hub.rename("org/old-GGUF", "org/new-GGUF");
    // The model API answers for the old name (the fake keeps both); the file's resolve is redirected.
    let (path, _) = download(&locations(&dir, &hub, &[]), "org/old-GGUF").unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), [5; 10]);
    let resolved = format!("/org/new-GGUF/resolve/{commit}/n-Q8_0.gguf");
    assert!(hub.seen().iter().any(|s| s.path == resolved), "{:?}", hub.seen());

    let before = hub.seen().len();
    let offline = download(&locations(&dir, &hub, &[("HF_HUB_OFFLINE", "1")]), "org/x-GGUF").unwrap_err().to_string();
    assert!(offline.contains("network is off"), "{offline}");
    assert_eq!(hub.seen().len(), before);
}

/// The cache as huggingface_hub reads and writes it, both ways, through the fake Hub. Needs a Python with
/// huggingface_hub (0.36.2 is known to work): `TENSLIB_INTEROP_PYTHON=<python> cargo test --features hub huggingface_hub_reads --
/// --ignored`.
#[test]
#[ignore = "needs a Python with huggingface_hub (TENSLIB_INTEROP_PYTHON)"]
fn huggingface_hub_reads_our_cache_and_we_read_its() {
    let Ok(python) = std::env::var("TENSLIB_INTEROP_PYTHON") else {
        eprintln!("TENSLIB_INTEROP_PYTHON is not set: skipped");
        return;
    };
    let (dir, hub) = (temp("interop"), FakeHub::start());
    let gguf = vec![6u8; 5000];
    let commit =
        hub.add("org/i-GGUF", vec![file("i-Q8_0.gguf", &gguf, true), file("config.json", b"{}", false)], false);
    hub.add("org/j-GGUF", vec![file("j-Q4_K_M.gguf", &[7; 3000], true)], false);
    let l = locations(&dir, &hub, &[]);
    download(&l, "org/i-GGUF:Q8_0").unwrap();
    Hub::new(&l).download(&HubRef::parse("org/i-GGUF:Q8_0").unwrap(), &mut |_| {}).unwrap();

    // huggingface_hub, offline, finds the file we downloaded and lists the repository; then it downloads
    // another repository from the fake Hub into a second cache.
    let script = r#"
import sys
from huggingface_hub import hf_hub_download, scan_cache_dir
ours, theirs, endpoint_commit = sys.argv[1], sys.argv[2], sys.argv[3]
path = hf_hub_download("org/i-GGUF", "i-Q8_0.gguf", cache_dir=ours, local_files_only=True)
assert open(path, "rb").read() == bytes([6]) * 5000, path
info = scan_cache_dir(ours)
assert not info.warnings, info.warnings
repo = [r for r in info.repos if r.repo_id == "org/i-GGUF"][0]
revision = list(repo.revisions)[0]
assert revision.commit_hash == endpoint_commit and "main" in revision.refs, (revision.commit_hash, revision.refs)
assert [f.file_name for f in revision.files] == ["i-Q8_0.gguf"], revision.files
hf_hub_download("org/j-GGUF", "j-Q4_K_M.gguf", cache_dir=theirs)
print("ok")
"#;
    let theirs = dir.join("theirs");
    let out = std::process::Command::new(&python)
        .arg("-I")
        .arg("-c")
        .arg(script)
        .arg(dir.join("hub"))
        .arg(&theirs)
        .arg(&commit)
        .env("HF_ENDPOINT", &hub.endpoint)
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env_remove("HF_TOKEN")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));

    let theirs_env = locations(&dir, &hub, &[("HF_HUB_CACHE", theirs.to_str().unwrap()), ("HF_HUB_OFFLINE", "1")]);
    // Offline, the cache huggingface_hub wrote is chosen from.
    match locate(&HubRef::parse("org/j-GGUF").unwrap(), &theirs_env, false).unwrap() {
        Located::Here(path) => assert_eq!(std::fs::read(path).unwrap(), [7; 3000]),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_revision_is_resolved_by_the_hub_and_listings_of_many_pages_are_read_whole() {
    let (dir, hub) = (temp("revision"), FakeHub::start());
    let files: Vec<_> = (0..5).map(|i| file(&format!("m{i}-Q{i}_0.gguf"), &[i; 9], true)).collect();
    let commit = hub.add("org/v-GGUF", files, false);
    let l = locations(&dir, &hub, &[]);
    let repo = dir.join("hub/models--org--v-GGUF");
    // A tag: the last file is on the third page of the listing; refs/v1 records it.
    let (path, _) = download(&l, "org/v-GGUF:Q4_0@v1").unwrap();
    assert!(path.ends_with(format!("{commit}/m4-Q4_0.gguf")));
    assert_eq!(std::fs::read_to_string(repo.join("refs/v1")).unwrap(), commit);
    assert!(!repo.join("refs/main").exists());
    // A short commit is recorded as a ref too, as huggingface_hub records it; a full commit is not.
    download(&l, &format!("org/v-GGUF:Q2_0@{}", &commit[..7])).unwrap();
    assert_eq!(std::fs::read_to_string(repo.join("refs").join(&commit[..7])).unwrap(), commit);
    download(&l, &format!("org/v-GGUF:Q1_0@{commit}")).unwrap();
    assert!(!repo.join(format!("refs/{commit}")).exists(), "a full commit is not a ref");
    let unknown = download(&l, "org/v-GGUF@v9").unwrap_err().to_string();
    assert!(unknown.contains("not found (404)"), "{unknown}");
}

#[test]
fn one_file_is_fetched_into_the_snapshot_and_found_again_offline() {
    let (dir, hub) = (temp("files"), FakeHub::start());
    let commit = hub.add(
        "org/pipe",
        vec![
            file("model_index.json", b"{}", false),
            file("unet/config.json", b"{}", false),
            file("unet/diffusion_pytorch_model.safetensors", &[1; 64], true),
            file("unet/diffusion_pytorch_model.fp16.safetensors", &[2; 32], true),
            file("sd_xl_base_1.0.safetensors", &[3; 80], true),
        ],
        false,
    );
    let l = locations(&dir, &hub, &[]);
    let snapshot = dir.join("hub/models--org--pipe/snapshots").join(&commit);

    // One file, alone.
    let (path, events) = download(&l, "org/pipe:sd_xl_base_1.0.safetensors").unwrap();
    assert_eq!(
        (path.clone(), events),
        (snapshot.join("sd_xl_base_1.0.safetensors"), vec!["received sd_xl_base_1.0.safetensors".to_string()])
    );

    // A plan is checked like the Hub's listing: a path out of the snapshot is refused.
    let h = Hub::new(&l);
    let mut bad = h.plan(&HubRef::parse("org/pipe:sd_xl_base_1.0.safetensors").unwrap()).unwrap();
    bad.files.push("../escape.safetensors".into());
    assert!(matches!(h.fetch(&bad, &mut |_| {}), Err(Error::Hub(_))));

    // Offline, the cached file is found again.
    let offline = locations(&dir, &hub, &[("HF_HUB_OFFLINE", "1")]);
    let name = HubRef::parse("org/pipe:sd_xl_base_1.0.safetensors").unwrap();
    assert_eq!(locate(&name, &offline, false).unwrap(), Located::Here(path.clone()));
    assert_eq!(cached(&name, &offline), Some(path));
}

/// A download stopped by its flag ends with Error::Stopped, keeps what arrived, and a later download resumes it.
#[test]
fn a_stopped_download_keeps_what_arrived_and_resumes() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let (dir, hub) = (temp("stopped"), FakeHub::start());
    let bytes: Vec<u8> = (0..3u32 << 20).map(|i| (i % 251) as u8).collect();
    hub.add("org/big-GGUF", vec![file("big-Q8_0.gguf", &bytes, true)], false);
    let l = locations(&dir, &hub, &[]);
    let flag = Arc::new(AtomicBool::new(false));
    let stop = Arc::clone(&flag);
    let name = HubRef::parse("org/big-GGUF:Q8_0").unwrap();
    let stopped = Hub::new(&l).stop_when(Arc::clone(&flag)).download(&name, &mut |p| {
        if let Progress::Receiving { done, .. } = p
            && done > 0
        {
            stop.store(true, Ordering::Relaxed);
        }
    });
    assert!(matches!(stopped, Err(Error::Stopped)), "{stopped:?}");
    let blobs = dir.join("hub/models--org--big-GGUF/blobs");
    let partial: Vec<u64> = std::fs::read_dir(&blobs)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".incomplete"))
        .map(|e| e.metadata().unwrap().len())
        .collect();
    assert!(partial.len() == 1 && partial[0] > 0 && partial[0] < bytes.len() as u64, "{partial:?}");
    // The rest came in a second run, so the whole file is read through to check it; a file that comes in one run is not.
    let read_again = |name: &str| {
        let mut again = false;
        let hub = Hub::new(&l);
        let path =
            hub.download(&HubRef::parse(name).unwrap(), &mut |p| again |= matches!(p, Progress::Checking { .. }));
        assert_eq!(std::fs::read(path.unwrap()).unwrap(), bytes);
        again
    };
    assert!(read_again("org/big-GGUF:Q8_0"));
    hub.add("org/one-GGUF", vec![file("one-Q8_0.gguf", &bytes, true)], false);
    assert!(!read_again("org/one-GGUF:Q8_0"));
}
