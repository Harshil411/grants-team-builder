"""Grounded Q&A: out-of-scope questions point the user to what the chat can do."""
from __future__ import annotations

from grantteams.team.qa import QAAnswer, answer_question
from grantteams.team.router import HELP_HINT


class FakeLLM:
    available = True

    def __init__(self, reply: QAAnswer):
        self.reply = reply

    def structured(self, *args, **kwargs):
        return self.reply


def test_unanswerable_question_points_to_help(team_result, authors):
    llm = FakeLLM(QAAnswer(answer="The facts don't cover that.", answerable=False))
    answer, warnings = answer_question(llm, "can you dance?", team_result, None, "text",
                                       authors)
    assert answer.endswith(HELP_HINT) and not warnings


def test_answerable_question_has_no_hint(team_result, authors):
    llm = FakeLLM(QAAnswer(answer="Smith covers area a [E1].", cited_ids=["E1"]))
    answer, _ = answer_question(llm, "why Smith?", team_result, None, "text", authors)
    assert HELP_HINT not in answer


def test_role_question_has_the_role_rule_in_its_facts(team_result, authors):
    # "Why is X the PI?" is a suggested question: the facts must contain the answer.
    from grantteams.team.qa import _facts
    facts = _facts(team_result, None, "text", authors["name"].to_dict())
    assert "Alice Smith is PI because the PI is the PI-eligible member with the highest PI " \
           "score" in facts
    assert "Bob Jones is Co-PI: PI-eligible" in facts


def test_replacements_are_named_and_may_be_mentioned(team_result, authors):
    from grantteams.team.qa import _facts
    team_result.members[0].alternates = ["f3"]
    assert "possible replacements: Carol Garcia" in _facts(team_result, None, "text",
                                                           authors["name"].to_dict())
    llm = FakeLLM(QAAnswer(answer="Carol Garcia could replace Alice Smith [E1].",
                           cited_ids=["E1"]))
    _, warnings = answer_question(llm, "who could replace Smith?", team_result, None, "text",
                                  authors)
    assert not warnings


def test_size_and_gap_questions_have_their_facts(team_result, authors):
    # "Why only 3 people?" / "why is an area uncovered?" must be answerable from the facts.
    from grantteams.team.qa import _facts
    team_result.messages = ["Team size 2: covers 2 of 2 areas", "Gap: no evidence for area z"]
    facts = _facts(team_result, None, "text", authors["name"].to_dict())
    assert "Team size rule: unless the user fixes the size, the team is the smallest" in facts
    assert "About this team: Team size 2: covers 2 of 2 areas" in facts
    assert "About this team: Gap: no evidence for area z" in facts
