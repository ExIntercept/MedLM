"""Version-2 samples are disjoint from every earlier sample (needs the raw benchmarks)."""
import pytest

from src.eval import benchmarks as b


@pytest.fixture(scope="module")
def keys():
    try:
        return {n: b.item_keys(b.named_sample(n)) for n in b.SAMPLE_NAMES}
    except FileNotFoundError:
        pytest.skip("raw benchmark files not downloaded")


def test_fresh_is_disjoint_from_earlier_samples(keys):
    for other in ("test", "replication", "tuning"):
        assert not keys["fresh"] & keys[other], other


def test_selection_is_disjoint_from_evaluation_samples(keys):
    for other in ("test", "replication", "fresh"):
        assert not keys["selection"] & keys[other], other


def test_holdout3_is_disjoint_from_every_earlier_sample(keys):
    h = b.item_keys(b.named_sample("holdout3"))
    for other in ("test", "replication", "tuning", "fresh", "selection"):
        assert not h & keys[other], other
