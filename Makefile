# Checks to run before every commit. `make check` runs them all, and any warning counts as an error.
#
#   fmt      the code is formatted with rustfmt
#   ascii    comments and Markdown hold ASCII characters only (COMMENTING.md)
#   clippy   clippy and the crate's lints (see [lints] in Cargo.toml) pass
#   doc      the API docs build, with no broken links and no missing docs
#   test     unit and doc tests pass

.PHONY: check fmt ascii clippy doc test

check: fmt ascii clippy doc test

fmt:
	cargo fmt --all -- --check

# A non-ASCII byte after a comment marker on a line of source, or anywhere in a Markdown file, is refused: the lines
# are printed. String literals and data files are not looked at (COMMENTING.md, "ASCII only").
ascii:
	@! git ls-files '*.rs' '*.cu' '*.cuh' | LC_ALL=C xargs grep -n '//.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.py' '*.sh' '*.yml' '*.toml' Makefile | LC_ALL=C xargs grep -n '#.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.md' | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

# clippy and test run twice: without the `cuda` feature (what a build without GPU support compiles)
# and with it. The GPU tests skip themselves, with a note, on a machine that has no NVIDIA GPU; the
# test that the compiled kernels match their source runs everywhere. clippy runs a third time with the `metal`
# feature alone (Apple GPUs, being built), which compiles everywhere.
clippy:
	cargo clippy --workspace --all-targets -- -D warnings
	cargo clippy --workspace --all-targets --all-features -- -D warnings
	cargo clippy --workspace --all-targets --features metal -- -D warnings

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features

test:
	cargo test --workspace
	cargo test --workspace --all-features
