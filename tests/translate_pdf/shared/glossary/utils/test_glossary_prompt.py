from translate_pdf.shared.glossary.model.constant import GLOSSARY_PROMPT
from translate_pdf.shared.glossary.model.glossary_term import GlossaryTerm
from translate_pdf.shared.glossary.model.glossary_term_kind import GlossaryTermKind
from translate_pdf.shared.glossary.utils.glossary_prompt import (
    build_glossary_prompt,
    glossary_prompt_version,
    hash_glossary,
    hash_source_terms,
)

ELBAF = GlossaryTerm("エルバフ", "Elbaf", GlossaryTermKind.PLACE)
LUFFY = GlossaryTerm("ルフィ", "Luffy", GlossaryTermKind.CHARACTER)


def test_build_glossary_prompt() -> None:
    assert build_glossary_prompt([]) == ""
    assert build_glossary_prompt([ELBAF]) == (
        GLOSSARY_PROMPT + '{"glossary":{"エルバフ":"Elbaf"}}'
    )


def test_glossary_prompt_version_changes_only_with_terms() -> None:
    assert glossary_prompt_version("v12", []) == "v12"
    version = glossary_prompt_version("v12", [ELBAF])
    assert len(version) == 3
    assert version != "v12"
    assert glossary_prompt_version("v12", [LUFFY]) != version


def test_glossary_hashes_ignore_order_and_blank_terms() -> None:
    assert hash_glossary([ELBAF, LUFFY]) == hash_glossary([LUFFY, ELBAF])
    assert hash_glossary([ELBAF]) != hash_glossary(
        [GlossaryTerm("エルバフ", "Elbaph", GlossaryTermKind.PLACE)]
    )
    assert hash_source_terms(["ルフィ", " エルバフ ", " "]) == hash_source_terms(
        ["エルバフ", "ルフィ"]
    )
