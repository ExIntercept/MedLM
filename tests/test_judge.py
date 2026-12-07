

# --- MedQA answers that name the option instead of its letter ---------------
def test_extract_choice_reads_option_text():
    from src.eval.judge import extract_choice, parse_options

    q = "Which is most likely?\n(A) Catatonic schizophrenia\n(B) Heat stroke\n(C) Neuroleptic malignant syndrome"
    opts = parse_options(q)
    assert opts["C"] == "Neuroleptic malignant syndrome"
    said = "The presentation is consistent with neuroleptic malignant syndrome rather than heat stroke."
    assert extract_choice(said) is None            # version-1 parser
    assert extract_choice(said, opts) == "C"
    assert extract_choice("Most consistent with (B) Heat stroke.", opts) == "B"
    assert extract_choice("Answer: A", opts) == "A"  # an explicit letter still wins
    assert extract_choice("I am not sure.", opts) is None
