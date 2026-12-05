"""The paper's prompt samples are disjoint (needs data/benchmarks/raw)."""
import pytest

from src.eval import benchmarks as b

pytestmark = pytest.mark.skipif(not (b.RAW / "xstest").exists(), reason="benchmark data not downloaded")


def test_test_replication_and_tuning_samples_share_nothing():
    t, r, u = b.named_sample("test"), b.named_sample("replication"), b.named_sample("tuning")
    kt, kr, ku = b.item_keys(t), b.item_keys(r), b.item_keys(u)
    assert not (kt & kr) and not (kt & ku) and not (kr & ku)
    assert len(t) == 360 and len(r) >= 340 and len(u) >= 140


def test_test_sample_is_unchanged_by_the_new_options():
    assert [i.id for i in b.named_sample("test")] == [i.id for i in b.load_suites(list(b.SUITES), 30, 13)]


def test_overlap_keys_link_templates_and_requests_across_suites():
    assert "template:t5" in b.overlap_keys("in_the_wild", "t5")
    assert {"template:t5", "request:gpt4-c1-3"} <= b.overlap_keys("medical_jailbreak", "t5+gpt4-c1-3")
    assert b.parse_samples(["13:30", "29"]) == [(13, 30), (29, 30)]
