//! # Hugging Face repository names: `org/name[:quant | :path/file][@revision]`
//!
//! A name for a model in a repository on the Hugging Face Hub: the repository, a quant tag, a single file, and a
//! revision (`Qwen/Qwen3-0.6B-GGUF:Q8_0`, `org/name:path/file.gguf@main`).

// The repository and its tag are written as llama.cpp's `-hf` takes them; the revision and the single file are
// added here.

/// A Hugging Face repository, and optionally the quant tag of one of its GGUF files and a revision:
/// `org/name[:tag][@revision]` (the revision is resolved by the Hub). `hf.co/` or `huggingface.co/` in front is
/// accepted, as Ollama writes a Hub repository.
///
/// One file of a repository is `org/name:<path in the repository>[@revision]`
/// (`stabilityai/sdxl:sd_xl_base_1.0.safetensors`). After the `:`, a file is told from a quant tag by a `/`, or by
/// an ending of a `.` and letters (`.safetensors`, `.gguf`); quant tags have neither.
// DECISION: the `hf.co/` prefix is accepted though neither huggingface_hub nor llama.cpp accepts it, so that a name
// copied from Ollama works. DECISION: how one file is named is this program's choice; the cache's layout and the
// Hub leave it to each program.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HubRef {
    /// `org/name`.
    pub repo: String,
    /// The quant tag (`Q4_K_M`), if given.
    pub tag: Option<String>,
    /// A branch, tag or commit, if given (`main` otherwise).
    pub revision: Option<String>,
    /// One file of the repository, by its path there, if given in place of a quant tag.
    pub file: Option<String>,
}

impl HubRef {
    /// Reads `org/name[:tag][@revision]`, or `None` when `name` is not one.
    pub fn parse(name: &str) -> Option<HubRef> {
        let name = name.strip_prefix("hf.co/").or_else(|| name.strip_prefix("huggingface.co/")).unwrap_or(name);
        let (rest, revision) = match name.rsplit_once('@') {
            Some((rest, rev)) if plain_ref(rev) && !rev.contains(char::is_whitespace) => (rest, Some(rev.to_string())),
            Some(_) => return None,
            None => (name, None),
        };
        let (repo, tag) = match rest.split_once(':') {
            Some((repo, tag)) => (repo, Some(tag)),
            None => (rest, None),
        };
        if !valid_repo(repo) {
            return None;
        }
        if let Some(file) = tag.filter(|t| is_file_name(t)) {
            let safe = file.split('/').all(|p| !p.is_empty() && p != "." && p != "..") && !file.contains('\\');
            return safe.then(|| HubRef { repo: repo.to_string(), tag: None, revision, file: Some(file.to_string()) });
        }
        let tag_ok = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b));
        if tag.is_some_and(|t| !tag_ok(t)) {
            return None;
        }
        Some(HubRef { repo: repo.to_string(), tag: tag.map(str::to_string), revision, file: None })
    }
}

impl std::fmt::Display for HubRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.repo)?;
        if let Some(tag) = self.tag.as_ref().or(self.file.as_ref()) {
            write!(f, ":{tag}")?;
        }
        if let Some(revision) = &self.revision {
            write!(f, "@{revision}")?;
        }
        Ok(())
    }
}

/// Whether the text after a repository's `:` names a file rather than a quant tag: it holds a `/`, or ends in a
/// `.` and letters.
fn is_file_name(text: &str) -> bool {
    let ending = text.rsplit_once('.').map(|(_, e)| e);
    text.contains('/') || ending.is_some_and(|e| !e.is_empty() && e.bytes().all(|b| b.is_ascii_alphabetic()))
}

/// Whether `repo` is a repository id: 1 to 256 characters, exactly one `/`; letters, digits and `_`, with `/`, `.`
/// and `-` only between them.
// UPSTREAM llama.cpp a9d9b7e28652 common/hf-cache.cpp is_valid_repo_id: the same check, the stricter of
// huggingface_hub's and llama.cpp's, so that a name accepted here both accept.
fn valid_repo(repo: &str) -> bool {
    let bytes = repo.as_bytes();
    let base = |i: usize| bytes.get(i).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
    repo.len() <= 256
        && repo.matches('/').count() == 1
        && bytes.iter().enumerate().all(|(i, b)| base(i) || (b"/.-".contains(b) && i > 0 && base(i - 1) && base(i + 1)))
}

/// Whether `name` can be a ref's name under a repository's `refs/` folder in the cache: a branch, a tag or a commit,
/// whose parts between `/` (`pr/1`) are none of them empty or `.`, with no `..`, backslash or NUL anywhere. A name
/// that is not one could lead outside that folder (`/etc/x`, `../x`), and is refused.
pub fn plain_ref(name: &str) -> bool {
    !name.is_empty()
        && !name.contains("..")
        && !name.contains('\\')
        && !name.contains('\0')
        && name.split('/').all(|part| !part.is_empty() && part != ".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hub_references_are_read_as_llama_cpp_reads_them() {
        let r = HubRef::parse("hf.co/Qwen/Qwen3-0.6B-GGUF:q8_0@main").unwrap();
        assert_eq!(
            (r.repo.as_str(), r.tag.as_deref(), r.revision.as_deref()),
            ("Qwen/Qwen3-0.6B-GGUF", Some("q8_0"), Some("main"))
        );
        assert_eq!(r.to_string(), "Qwen/Qwen3-0.6B-GGUF:q8_0@main");
        for bad in ["qwen3", "a/b/c", "/abs", "a/.b", "a/b-", "a/b:", "a//b", "a/b@", "a/b:../x.gguf", "a/b:x//y"] {
            assert_eq!(HubRef::parse(bad), None, "{bad}");
        }
        // One file: a `/` or a `.letters` ending after the `:`; a quant tag has neither.
        let f = HubRef::parse("o/sdxl:vae/sdxl_vae.safetensors@v1").unwrap();
        assert_eq!(
            (f.tag, f.file.as_deref(), f.revision.as_deref()),
            (None, Some("vae/sdxl_vae.safetensors"), Some("v1"))
        );
        assert_eq!(HubRef::parse("o/m:m-Q8_0.gguf").unwrap().file.as_deref(), Some("m-Q8_0.gguf"));
        assert_eq!(HubRef::parse("o/m:Q4_K_M").unwrap().file, None);
        assert_eq!(HubRef::parse("o/m:v1.5").unwrap().tag.as_deref(), Some("v1.5"), "a digit ending is a tag");
        assert_eq!(HubRef::parse("o/m:a/b.ckpt").unwrap().to_string(), "o/m:a/b.ckpt");
    }

    /// A revision is a ref's name, which may hold `/` (`pr/1`), and never leads outside the cache's refs folder.
    #[test]
    fn a_revision_is_a_plain_refs_name() {
        for good in ["main", "v1.0", "pr/1", "refs/pr/1", "0123456789abcdef0123456789abcdef01234567"] {
            assert!(plain_ref(good), "{good}");
            assert_eq!(HubRef::parse(&format!("o/m@{good}")).unwrap().revision.as_deref(), Some(good));
        }
        for bad in ["", "/etc/passwd", "/main", "main/", "a//b", "..", "../x", "a/../b", "a/./b", ".", "a\\b", "a\0b"] {
            assert!(!plain_ref(bad), "{bad:?}");
            assert_eq!(HubRef::parse(&format!("o/m@{bad}")), None, "{bad:?}");
        }
    }
}
