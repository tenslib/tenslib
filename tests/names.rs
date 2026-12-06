//! The names this crate gives the libraries are theirs: a value of one is a value of the other.

#[test]
fn the_modules_are_the_libraries() {
    let from_formats: Option<tensformats::Detected> = tenslib::formats::detect_bytes(b"GGUF\x03\0\0\0", 64);
    assert_eq!(from_formats, Some(tenslib::formats::Detected::Gguf));
    let grammar: tensgrammar::Grammar = tenslib::grammar::Grammar::parse(r#"root ::= "a""#, None).unwrap();
    assert!(std::sync::Arc::new(grammar).check("a").is_ok());
    let decoder: tenstok::StreamDecoder = tenslib::tokenizer::StreamDecoder::new();
    drop(decoder);
    let template: tenschat::ChatTemplate = tenslib::chat::ChatTemplate::new("{{ messages[0].content }}").unwrap();
    let text = template.render(&[tenslib::chat::Message::new("user", "hi")], false, &Default::default()).unwrap();
    assert_eq!(text, "hi");
    let id: tensmath::DTypeId = tenslib::dtype::DTypeId::Float32;
    assert_eq!(id, tensmath::DTypeId::Float32);
}
