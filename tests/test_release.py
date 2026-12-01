import unittest

from agrag_v2.contracts import ActionError
from budgeted_graphrag.app import release_profile, result_payload
from budgeted_graphrag.demo import demo
from budgeted_graphrag.workflow import SECOND_SEARCH_GUIDANCE, parse_decision


class FrozenReleaseTests(unittest.TestCase):
    def test_release_identity_and_strict_actions(self):
        profile = release_profile()
        self.assertEqual(profile["profile"], "sys-2wiki-clean-search-gap-followup-v1")
        self.assertEqual(profile["checkpoint"]["batch"], 165)
        self.assertEqual(profile["budget"]["searches"], 2)
        self.assertEqual(parse_decision("Known: Check the facts.\nSTOP", "active", evidence_check=True), {"action": "stop"})
        for invalid in ("Action: SEARCH: test", "STOP.", "STOP\nextra"):
            with self.subTest(invalid=invalid), self.assertRaises(ActionError):
                parse_decision(invalid, "active", evidence_check=True)

    def test_cpu_demo_runs_retrieval_and_verifies_both_citations(self):
        run = demo()
        result = result_payload(run, execution="synthetic_scripted")
        self.assertEqual(result["state"], "completed")
        self.assertEqual(result["answer"], "Lake Rowan")
        self.assertEqual(result["searches"], 1)
        self.assertEqual({item["title"] for item in result["citations"]}, {"Glass Signal", "Mira Vale"})
        rounds = [event["payload"] for event in run.trace.events if event["event_type"] == "generation_dispatch"]
        self.assertNotIn(SECOND_SEARCH_GUIDANCE, rounds[0]["trusted_control"])
        self.assertIn(SECOND_SEARCH_GUIDANCE, rounds[1]["trusted_control"])

    def test_exhausted_budget_hands_off_without_an_extra_model_turn(self):
        run = demo(("SEARCH: Mira Vale birthplace", "SEARCH: Glass Signal production note props"))
        result = result_payload(run, execution="synthetic_scripted")
        self.assertEqual(result["state"], "completed")
        self.assertEqual(result["searches"], 2)
        self.assertEqual(result["model_decisions"], 2)
        self.assertEqual(sum(event["event_type"] == "budget_stop" for event in run.trace.events), 1)
        self.assertEqual(sum(event["event_type"] == "reader_handoff" for event in run.trace.events), 1)
