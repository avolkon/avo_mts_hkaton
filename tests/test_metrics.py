from src.eval.metrics import macro_f1


def test_macro_f1_perfect():
    y = ["a", "b", "a"]
    assert macro_f1(y, y) == 1.0


def test_macro_f1_zero_on_empty_match():
    y = ["a", "a"]
    p = ["b", "b"]
    assert macro_f1(y, p) == 0.0