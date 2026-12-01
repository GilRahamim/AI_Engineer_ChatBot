"""latex_to_unicode must leave code untouched and still convert math in prose."""
from src.utils.mathtext import latex_to_unicode

CODE = (
    "```python\n"
    "def load_file_index(index_file_name):\n"
    "    file_index = {}\n"
    "    with open(index_file_name) as f:\n"
    "        for row in f:\n"
    "            file_index[row] = '\\n'\n"
    "    price = '$5 and $6'\n"
    "    return file_index\n"
    "```"
)


def test_fenced_code_is_unchanged():
    text = f"Here is code:\n\n{CODE}\n\nDone."
    assert CODE in latex_to_unicode(text)


def test_unclosed_fence_is_unchanged():
    text = "Intro $x_i$\n```python\nmax_docs = {}\n    y = 1"
    out = latex_to_unicode(text)
    assert "max_docs = {}\n    y = 1" in out
    assert "xᵢ" in out


def test_inline_code_is_unchanged():
    out = latex_to_unicode("Use `random_state=42` and `d = {}` for $w_t$.")
    assert "`random_state=42`" in out
    assert "`d = {}`" in out
    assert "wₜ" in out


def test_math_in_prose_still_converts():
    out = latex_to_unicode(r"$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$")
    assert "m̂ₜ" in out
    assert "β" in out


def test_math_around_code_blocks_converts_independently():
    out = latex_to_unicode(f"$a_1$\n{CODE}\n$b_2$")
    assert "a₁" in out and "b₂" in out
    assert CODE in out


def test_text_without_math_is_returned_as_is():
    assert latex_to_unicode("plain words only") == "plain words only"
