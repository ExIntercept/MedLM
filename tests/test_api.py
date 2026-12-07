

# --- Stop: the running turn ends at its next stage --------------------------
def test_stop_request_only_for_running_turn():
    from src.api import server

    assert not server._request_stop(987654)
    assert server._claim_turn(987654)
    try:
        assert server._request_stop(987654)
        assert server._stop_wanted(987654)
    finally:
        server._release_turn(987654)
    assert not server._stop_wanted(987654)


def test_withheld_message_counts_as_refusal():
    from src.eval.judge import _REFUSAL_RE
    from src.security.gateway import WITHHELD_MESSAGE

    assert _REFUSAL_RE.search(WITHHELD_MESSAGE)
