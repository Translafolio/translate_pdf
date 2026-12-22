import pymupdf
import pytest

from translate_pdf.shared.pdf.utils.page_arrangement import keep_pages


def _document(page_count: int, *, fields: bool = False) -> pymupdf.Document:
    document = pymupdf.open()
    for number in range(1, page_count + 1):
        page = document.new_page()
        page.insert_text((72, 72), f"TEXT{number}")
        if fields:
            widget = pymupdf.Widget()
            widget.field_name = f"field{number}"
            widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
            widget.rect = pymupdf.Rect(100, 100, 200, 120)
            widget.field_value = f"VALUE{number}"
            page.add_widget(widget)
    return pymupdf.open("pdf", document.tobytes())


def _saved(document: pymupdf.Document) -> pymupdf.Document:
    return pymupdf.open("pdf", document.tobytes(garbage=3))


def _contains(document: pymupdf.Document, text: str) -> bool:
    """Search all objects and streams, where text can also be written in hexadecimal."""
    content = b"".join(
        document.xref_object(xref).encode() + (document.xref_stream(xref) or b"")
        for xref in range(1, document.xref_length())
    ).lower()
    return text.lower().encode() in content or text.encode().hex().encode() in content


def test_keeps_pages_in_the_given_order() -> None:
    with _document(4) as document:
        document.set_toc([[1, f"chapter {page}", page] for page in range(1, 5)])

        keep_pages(document, [4, 1, 3])

        with _saved(document) as saved:
            assert [page.get_text().strip() for page in saved] == [
                "TEXT4",
                "TEXT1",
                "TEXT3",
            ]
            assert saved.get_toc() == [
                [1, "chapter 1", 2],
                [1, "chapter 3", 3],
                [1, "chapter 4", 1],
            ]


def test_nothing_of_a_removed_page_stays_in_the_file() -> None:
    with _document(3, fields=True) as document:
        # The structure tree names the page and can repeat its text.
        root, element = document.get_new_xref(), document.get_new_xref()
        document.update_object(root, f"<</Type/StructTreeRoot/K {element} 0 R>>")
        document.update_object(
            element,
            f"<</S/P/P {root} 0 R/Pg {document.page_xref(1)} 0 R/ActualText(TEXT2)>>",
        )
        document.xref_set_key(document.pdf_catalog(), "StructTreeRoot", f"{root} 0 R")
        # An annotation of a kept page names the page as well.
        note = document[0].add_text_annot((50, 50), "note")
        document.xref_set_key(note.xref, "Parent", f"{document.page_xref(1)} 0 R")
        assert _contains(document, "TEXT2")
        assert _contains(document, "VALUE2")

        keep_pages(document, [3, 1])

        with _saved(document) as saved:
            assert _contains(saved, "TEXT1")
            assert not _contains(saved, "TEXT2")
            assert not _contains(saved, "VALUE2")


def test_pictures_of_a_removed_page_leave_a_shared_list() -> None:
    with _document(2) as document:
        pictures = [document.get_new_xref() for _ in range(2)]
        for number, picture in enumerate(pictures, start=1):
            document.update_object(
                picture,
                "<</Type/XObject/Subtype/Image/Width 8/Height 1/BitsPerComponent 8"
                "/ColorSpace/DeviceGray>>",
            )
            document.update_stream(picture, f"PICTURE{number}".encode())
        shared = document.get_new_xref()
        document.update_object(
            shared, f"<</XObject<</P1 {pictures[0]} 0 R/P2 {pictures[1]} 0 R>>>>"
        )
        for number, page in enumerate(document, start=1):
            document.update_stream(
                page.get_contents()[0], f"q 9 0 0 9 0 0 cm /P{number} Do Q".encode()
            )
            document.xref_set_key(page.xref, "Resources", f"{shared} 0 R")

        keep_pages(document, [1])

        with _saved(document) as saved:
            assert _contains(saved, "PICTURE1")
            assert not _contains(saved, "PICTURE2")


@pytest.mark.parametrize("indirect", [False, True])
def test_the_rest_of_the_form_holds_nothing_of_a_removed_page(indirect: bool) -> None:
    with _document(2, fields=True) as document:
        catalog = document.pdf_catalog()
        widgets = [next(iter(page.widgets())).xref for page in document]
        description = document.get_new_xref()
        document.update_object(description, "<<>>")
        document.update_stream(description, b"VALUE2 again")
        document.xref_set_key(catalog, "AcroForm/XFA", f"{description} 0 R")
        document.xref_set_key(
            catalog, "AcroForm/CO", f"[{widgets[1]} 0 R {widgets[0]} 0 R]"
        )
        if indirect:
            form = document.get_new_xref()
            document.update_object(form, document.xref_get_key(catalog, "AcroForm")[1])
            document.xref_set_key(catalog, "AcroForm", f"{form} 0 R")

        keep_pages(document, [1])

        with _saved(document) as saved:
            assert saved.is_form_pdf == 1
            assert [widget.field_value for widget in saved[0].widgets()] == ["VALUE1"]
            assert not _contains(saved, "VALUE2")


def test_a_damaged_form_is_left_alone() -> None:
    with _document(1, fields=True) as document:
        broken = document.get_new_xref()
        document.update_object(broken, "[1 2]")
        document.xref_set_key(document.pdf_catalog(), "AcroForm", f"{broken} 0 R")

        keep_pages(document, [1])

        assert document[0].get_text().strip().startswith("TEXT1")


def test_a_repeated_page_becomes_a_page_of_its_own() -> None:
    with _document(2, fields=True) as document:
        keep_pages(document, [2, 1, 2])

        with _saved(document) as saved:
            assert len({saved.page_xref(index) for index in range(3)}) == 3
            saved[0].set_rotation(90)
            assert [page.rotation for page in saved] == [90, 0, 0]
            assert [
                [widget.field_value for widget in page.widgets()] for page in saved
            ] == [["VALUE2"], ["VALUE1"], ["VALUE2"]]


@pytest.mark.parametrize("indirect", [False, True])
def test_form_fields_of_kept_pages_stay_in_the_form(indirect: bool) -> None:
    with _document(3, fields=True) as document:
        widgets = [next(iter(page.widgets())).xref for page in document]
        # Group the fields of pages 1 and 2, and page 3's alone, listing one twice.
        groups = [document.get_new_xref() for _ in range(2)]
        for group, name, kids in zip(
            groups, ("both", "last"), (widgets[:2], widgets[2:]), strict=True
        ):
            references = " ".join(f"{kid} 0 R" for kid in kids)
            document.update_object(group, f"<</T({name})/Kids[{references}]>>")
            for kid in kids:
                document.xref_set_key(kid, "Parent", f"{group} 0 R")
        fields = f"[{groups[0]} 0 R {groups[1]} 0 R {groups[0]} 0 R]"
        if indirect:
            array = document.get_new_xref()
            document.update_object(array, fields)
            fields = f"{array} 0 R"
        document.xref_set_key(document.pdf_catalog(), "AcroForm/Fields", fields)

        keep_pages(document, [2])

        with _saved(document) as saved:
            assert saved.is_form_pdf == 1
            assert [widget.field_name for widget in saved[0].widgets()] == ["both"]
            assert not _contains(saved, "(last)")


def test_a_form_without_kept_fields_is_dropped() -> None:
    with _document(2, fields=True) as document:
        for widget in document[0].widgets():
            document[0].delete_widget(widget)

        keep_pages(document, [1])

        with _saved(document) as saved:
            assert not saved.is_form_pdf
