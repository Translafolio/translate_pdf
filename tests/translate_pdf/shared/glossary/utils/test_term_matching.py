from translate_pdf.shared.glossary.model.constant import GLOSSARY_MAX_PAGE_TERMS
from translate_pdf.shared.glossary.model.glossary_term import GlossaryTerm
from translate_pdf.shared.glossary.utils.term_matching import (
    is_spaced_script,
    normalize_term_text,
    select_page_terms,
)


def _term(source: str) -> GlossaryTerm:
    return GlossaryTerm(source, source.upper())


def test_select_page_terms_finds_terms_across_breaks_and_scripts() -> None:
    terms = [_term("エルバフ"), _term("ワノ国"), _term("원피스"), _term("أحمد"), _term("Ace")]
    texts = ["「エル\nバフ」は", "원피스에서", "قال أَحمد", "Ace!"]

    found = select_page_terms(terms, texts)

    assert [term.source_term for term in found] == ["أحمد", "エルバフ", "Ace", "원피스"]


def test_select_page_terms_matches_spaced_terms_as_whole_words() -> None:
    terms = [_term("Ace"), _term("Monkey D. Luffy"), _term(" ")]

    assert select_page_terms(terms, ["a place to rest"]) == ()
    assert select_page_terms(terms, ["MONKEY D.\nLUFFY"]) == (_term("Monkey D. Luffy"),)


def test_select_page_terms_is_capped() -> None:
    terms = [_term(f"Term{index:03}") for index in range(GLOSSARY_MAX_PAGE_TERMS + 5)]
    text = " ".join(term.source_term for term in terms)

    assert len(select_page_terms(terms, [text])) == GLOSSARY_MAX_PAGE_TERMS


def test_script_and_normalization_helpers() -> None:
    assert is_spaced_script("Zoro")
    assert is_spaced_script("Зоро")
    assert not is_spaced_script("ゾロ")
    assert normalize_term_text("ＡＣＥ أَحْمَد") == "ace أحمد"
