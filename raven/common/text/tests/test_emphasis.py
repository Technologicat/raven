"""Unit tests for raven.common.text.emphasis: Markdown emphasis in otherwise plain text."""

from raven.common.text import emphasis


class TestParse:
    def test_the_three_styles(self):
        assert emphasis.parse("*a* **b** ***c***") == [("a", "italic"), (" ", None), ("b", "bold"), (" ", None),
                                                       ("c", "bold_italic")]

    def test_italic_inside_bold_is_bold_italic(self):
        assert emphasis.parse("**bold *both* bold**") == [("bold ", "bold"), ("both", "bold_italic"),
                                                          (" bold", "bold")]

    def test_a_lone_asterisk_stays_literal(self):
        """A footnote mark, and a ligand written Cp*."""
        assert emphasis.parse("H2 production*") == [("H2 production*", None)]
        assert emphasis.parse("a Cp*Ir(NHC) catalyst") == [("a Cp*Ir(NHC) catalyst", None)]

    def test_a_delimiter_must_hug_its_text(self):
        assert emphasis.parse("a * b * c") == [("a * b * c", None)]
        # control: hugging, the same asterisks are emphasis
        assert emphasis.parse("a *b* c") == [("a ", None), ("b", "italic"), (" c", None)]

    def test_an_escaped_asterisk_is_literal(self):
        assert emphasis.parse(r"Cp\*Ir and Cp\*Rh") == [("Cp*Ir and Cp*Rh", None)]
        # control: unescaped, the two pair up, as Markdown would have them
        assert ("Ir and Cp", "italic") in emphasis.parse("Cp*Ir and Cp*Rh")


class TestStripAndEscape:
    def test_strip_leaves_the_text_a_reader_sees(self):
        assert emphasis.strip(r"the *in vitro* case, **bold**, Cp\*Ir") == "the in vitro case, bold, Cp*Ir"

    def test_escaped_text_strips_back_to_itself(self):
        text = "*nix or SgR*, and Cp*Ir"
        assert emphasis.strip(emphasis.escape(text)) == text
        assert emphasis.strip(text) != text, "control: unescaped, the asterisks pair up as emphasis"
