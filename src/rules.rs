//! # What a model file must hold for tenslib to run it
//!
//! A model file can be read (tensformats checks its format) and still not be a model this library can run: a
//! hyperparameter its architecture needs may be missing, or a tensor may have another shape than the hyperparameters
//! give it. Such a file is refused with [`crate::Error::RuleViolation`], which carries one of these rules and says
//! what was found (the key or the tensor, and the architecture). Each is a [`Rule`], the type tensformats states its
//! formats' rules with.

pub use crate::formats::rules::{OnFail, Rule};

/// The hyperparameters a model's architecture reads (its `{arch}.*` metadata) are there, with values that fit
/// together: a sliding window where the architecture has one, RoPE sections that fit the rotated width, a group count
/// that divides the head count.
pub static MODEL_HYPERPARAMETERS: Rule = Rule {
    id: "model-hyperparameters",
    text: "the model file gives every hyperparameter its architecture needs, with values that fit together",
    on_fail: OnFail::Reject,
};

/// The tensors a model's architecture reads are there, each with the shape (and, where the architecture fixes it,
/// the number format) its hyperparameters give it.
pub static MODEL_TENSOR_SHAPES: Rule = Rule {
    id: "model-tensor-shapes",
    text: "each tensor the architecture reads is in the file, with the shape its hyperparameters give it",
    on_fail: OnFail::Reject,
};

/// Every rule a model is refused under.
pub static ALL: &[&Rule] = &[&MODEL_HYPERPARAMETERS, &MODEL_TENSOR_SHAPES];

#[cfg(test)]
mod tests {
    use super::*;

    /// The rules' names are their own: none is one of tensformats' format rules.
    #[test]
    fn the_names_are_this_librarys_own() {
        for rule in ALL {
            assert!(crate::formats::rules::by_id(rule.id).is_none(), "{} is a name of tensformats'", rule.id);
        }
    }
}
