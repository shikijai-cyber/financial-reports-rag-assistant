from src.evaluation.metrics import token_overlap_score, answer_passes, document_hit, page_hit


class DummyDoc:
    def __init__(self, document_name, page_number):
        self.metadata = {"document_name": document_name, "page_number": page_number}


def test_token_overlap_score_handles_paraphrase_keywords():
    score = token_overlap_score("cyclical recession base case", "The base case is a cyclical recession.")
    assert score == 1.0


def test_answer_passes_threshold():
    assert answer_passes("higher interest rates", "The report discusses higher rates.", threshold=0.5)


def test_document_and_page_hit():
    docs = [DummyDoc("Vanguard Outlook 2024", 3), DummyDoc("BlackRock 2024 Global Outlook", 2)]
    assert document_hit("Vanguard Outlook 2024", docs)
    assert page_hit([1, 3], docs)
