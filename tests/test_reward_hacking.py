from tau_rlvr.process_reward import process_reward_func
from tau_rlvr.reward_hacking import EXPLOITS, GOLD, audit, exact_match


def test_no_exploit_passes_the_verifier():
    assert all(not exact_match(e.build(GOLD), GOLD) for e in EXPLOITS)


def test_process_reward_closes_every_exploit():
    rows = audit([process_reward_func], threshold=0.75)
    hacked = [r["exploit"] for r in rows if r["hacked"]]
    assert not hacked, f"process reward is exploitable by: {hacked}"


def test_wrong_entity_is_scored_as_badly_as_garbage():
    rows = {r["exploit"]: r for r in audit([process_reward_func])}
    assert rows["wrong_entity"]["ratio"] == 0.0
