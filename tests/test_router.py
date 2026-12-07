"""Follow-up routing rules (no LLM) and their minimal-change semantics."""
from __future__ import annotations

import pytest

from grantteams.team.router import (HELP_HINT, generic_count, is_whole_college,
                                    match_department, match_departments, match_person,
                                    route, rules_route)

DEPTS = {"mathematics": "Mathematics", "chemistry": "Chemistry", "physics": "Physics",
         "statistics": "Statistics", "school_of_neuroscience": "School of Neuroscience",
         "biological_sciences": "Biological Sciences"}


def _r(msg, team_result, authors):
    return rules_route(msg, team_result.constraints, team_result, authors, DEPTS)


def test_remove_member(team_result, authors):
    act = _r("remove Bob Jones", team_result, authors)
    assert act.kind == "rebuild" and "f2" in act.constraints.excluded
    assert act.constraints.locked == ["f1"]  # everyone else is kept


def test_polite_command_is_not_a_question(team_result, authors):
    act = _r("Can you please remove Jones?", team_result, authors)
    assert act.kind == "rebuild" and "f2" in act.constraints.excluded


def test_swap_for_department(team_result, authors):
    act = _r("swap Jones for someone in physics", team_result, authors)
    c = act.constraints
    assert act.kind == "rebuild" and "f2" in c.excluded and c.require_departments == ["physics"]
    assert c.team_size == 2 and c.locked == ["f1"]


def test_swap_for_named_person(team_result, authors):
    act = _r("replace Jones with Carol Garcia", team_result, authors)
    assert "f3" in act.constraints.locked and "f2" in act.constraints.excluded


def test_only_departments(team_result, authors):
    act = _r("only physics and math", team_result, authors)
    assert act.constraints.include_departments == ["mathematics", "physics"]


def test_exclude_department(team_result, authors):
    act = _r("exclude chemistry", team_result, authors)
    assert act.constraints.exclude_departments == ["chemistry"]


def test_resize(team_result, authors):
    act = _r("make it a team of 4", team_result, authors)
    assert act.constraints.team_size == 4 and set(act.constraints.locked) == {"f1", "f2"}


def test_resize_out_of_bounds(team_result, authors):
    assert _r("team of 40", team_result, authors).kind == "clarify"


def test_add_area(team_result, authors):
    act = _r("add expertise in machine learning", team_result, authors)
    assert act.constraints.extra_areas == ["machine learning"]


def test_question(team_result, authors):
    assert _r("Why is Alice Smith the PI?", team_result, authors).kind == "answer"


def test_unknown_person_asks_for_clarification(team_result, authors):
    assert _r("remove Dr. Nobody", team_result, authors).kind == "clarify"


def test_ambiguous_surname(authors):
    fid, note = match_person("Zhu", authors)
    assert fid is None and "ambiguous" in note


def test_full_name_disambiguates(authors):
    assert match_person("Hongxiao Zhu", authors)[0] == "f4"


@pytest.mark.parametrize("text,code", [("math", "mathematics"), ("Neuroscience",
                         "school_of_neuroscience"), ("biology", "biological_sciences"),
                                        ("the chemistry department", "chemistry")])
def test_department_aliases(text, code):
    assert match_department(text, DEPTS) == code


def test_no_llm_unparseable_message_clarifies(team_result, authors):
    act = route("hmm make it better somehow", team_result.constraints, team_result, authors,
                DEPTS, llm=None)
    assert act.kind == "clarify"


def test_exclude_department_keeps_compliant_members(team_result, authors):
    act = _r("exclude chemistry", team_result, authors)
    # Bob (chemistry) is dropped, Alice (mathematics) is kept, size is refilled to 2
    assert act.constraints.locked == ["f1"] and act.constraints.team_size == 2


def test_only_departments_keeps_members_inside(team_result, authors):
    act = _r("only mathematics", team_result, authors)
    assert act.constraints.locked == ["f1"] and act.constraints.include_departments == [
        "mathematics"]


def test_make_member_pi(team_result, authors):
    act = _r("make Bob Jones the PI", team_result, authors)
    assert act.kind == "rebuild" and act.constraints.role_overrides == {"f2": "PI"}
    assert set(act.constraints.locked) == {"f1", "f2"}


def test_role_requires_eligibility(team_result, authors):
    act = _r("make Pat Postdoc the PI", team_result, authors)
    assert act.kind == "clarify" and "not eligible" in act.summary


def test_should_be_phrasing(team_result, authors):
    act = _r("Alice Smith should be a co-PI", team_result, authors)
    assert act.constraints.role_overrides == {"f1": "Co-PI"}


def test_department_cap(team_result, authors):
    act = _r("no more than 1 per department", team_result, authors)
    assert act.kind == "rebuild" and act.constraints.max_per_department == 1


def test_start_over(team_result, authors):
    act = _r("start over", team_result, authors)
    assert act.kind == "rebuild" and act.constraints == type(team_result.constraints)()


# ---- role references ("the second co-PI") and NSF experience (course Modules 8/14) ----
@pytest.fixture
def team3(team_result, authors):
    """PI f1, Co-PIs f2 and f3."""
    from grantteams.team.models import TeamMember
    from tests.conftest import make_candidate
    c3 = make_candidate("f3", {"area b": 0.7}, name="Garcia, Carol", dept="physics")
    team_result.members.append(TeamMember(faculty_id="f3", role="Co-PI", candidate=c3, reasons=[],
                                          evidence_ids=[], collaborators={}, alternates=[]))
    return team_result


def test_swap_second_co_pi_for_nsf_experience(team3, authors):
    act = _r("Swap the second co-PI for someone with NSF experience", team3, authors)
    c = act.constraints
    assert act.kind == "rebuild" and c.excluded == ["f3"] and c.require_nsf
    assert set(c.locked) == {"f1", "f2"} and c.team_size == 3
    assert "NSF" in act.summary


@pytest.mark.parametrize("ref,fid", [("the PI", "f1"), ("the first co-PI", "f2"),
                                     ("co-PI 2", "f3"), ("the last member", "f3")])
def test_role_references(team3, authors, ref, fid):
    act = _r(f"remove {ref}", team3, authors)
    assert act.kind == "rebuild" and act.constraints.excluded == [fid]


def test_ambiguous_role_reference_asks(team3, authors):
    act = _r("replace the co-PI", team3, authors)
    assert act.kind == "clarify" and "ambiguous" in act.summary


def test_add_someone_with_nsf_funding(team_result, authors):
    act = _r("add someone from physics with NSF funding", team_result, authors)
    c = act.constraints
    assert c.require_nsf and c.require_departments == ["physics"] and c.team_size == 3


def test_plain_swap_does_not_require_nsf(team_result, authors):
    assert not _r("swap Jones for someone in physics", team_result, authors).constraints.require_nsf


def test_request_shaped_as_question_with_instead_of(team3, authors):
    act = _r("Could we get someone with NSF experience instead of Garcia?", team3, authors)
    assert act.kind == "rebuild" and act.constraints.excluded == ["f3"]
    assert act.constraints.require_nsf


def test_could_we_request_is_not_answered_as_question(team3, authors):
    # no rule matches -> handed to the LLM router (None), not answered as a question
    assert _r("Could we use fewer chemists?", team3, authors) is None
    assert _r("Why is Smith the PI?", team3, authors).kind == "answer"


@pytest.mark.parametrize("msg", [
    "add one more person", "Add another member", "add someone",
    "Add someone from the College of Science who matches the area of expertise",
    "please add a new team member to the team"])
def test_add_generic_member_grows_by_one(team_result, authors, msg):
    act = _r(msg, team_result, authors)
    c = act.constraints
    assert act.kind == "rebuild" and c.team_size == 3 and set(c.locked) == {"f1", "f2"}
    assert not c.require_departments and act.summary == "Added someone"


def test_add_two_more_people(team_result, authors):
    act = _r("add two more people", team_result, authors)
    assert act.constraints.team_size == 4 and act.summary == "Added 2 people"


def test_add_someone_from_department_with_default_qualifier(team_result, authors):
    act = _r("add someone from physics who fits the solicitation", team_result, authors)
    assert act.constraints.require_departments == ["physics"]
    assert act.constraints.team_size == 3


def test_add_with_a_real_condition_is_not_treated_as_a_plain_add(team_result, authors):
    # The rules can't check this condition, so they must not drop it and add anyone.
    assert _r("add someone who has co-authored with the PI", team_result, authors) is None


def test_swap_for_someone_from_the_whole_college_is_a_plain_replace(team_result, authors):
    act = _r("swap Jones for someone from the College of Science", team_result, authors)
    c = act.constraints
    assert act.kind == "rebuild" and "f2" in c.excluded and not c.require_departments


def test_whole_college_is_not_a_department():
    assert is_whole_college("the College of Science") and not is_whole_college("physics")
    assert match_departments("College of Science, physics", DEPTS) == (["physics"], [])


@pytest.mark.parametrize("text,n", [("one more person", 1), ("another", 1), ("2 more", 2),
                                    ("three more researchers", 3), ("Jane Smith", None),
                                    ("someone who has worked with the PI", None)])
def test_generic_count(text, n):
    assert generic_count(text) == n


def test_out_of_scope_reply_points_to_help(team_result, authors):
    act = route("write the budget justification", team_result.constraints, team_result,
                authors, DEPTS, llm=None)
    assert act.kind == "clarify" and HELP_HINT in act.summary


# ---- questions never change the team; LLM-routed people changes compose ----------------
@pytest.mark.parametrize("msg", [
    "Why only 2 people?", "Is a 3-person team enough?",
    "Does anyone cover expertise in quantum sensing?",
    "Why is there a limit of 2 per department?", "Can you tell me who should be the PI?"])
def test_question_with_a_command_phrase_does_not_change_the_team(team_result, authors, msg):
    assert _r(msg, team_result, authors) is None      # the LLM router decides
    act = route(msg, team_result.constraints, team_result, authors, DEPTS, llm=None)
    assert act.kind == "answer" and act.constraints is None


def test_suggestion_phrased_as_question_is_still_a_request(team_result, authors):
    act = _r("How about a team of 4?", team_result, authors)
    assert act.kind == "rebuild" and act.constraints.team_size == 4


def test_area_request_drops_the_question_mark(team_result, authors):
    act = _r("Could we add expertise in quantum sensing?", team_result, authors)
    assert act.constraints.extra_areas == ["quantum sensing"]


class FakeRouterLLM:
    available = True

    def __init__(self, **decision):
        from grantteams.team.models import RouterDecision
        self.decision = RouterDecision(**decision)

    def structured(self, *args, **kwargs):
        return self.decision


def _llm(team, authors, **decision):
    return route("(free text)", team.constraints, team, authors, DEPTS,
                 llm=FakeRouterLLM(**decision))


def test_llm_swap_removes_the_person_and_adds_the_replacement(team_result, authors):
    act = _llm(team_result, authors, intent="swap_or_remove", remove_people=["Alice Smith"],
               replace=True, add_people=["Carol Garcia"])
    c = act.constraints
    assert act.kind == "rebuild" and c.excluded == ["f1"] and c.locked == ["f2", "f3"]
    assert c.team_size == 2


def test_llm_removing_two_people_removes_both(team3, authors):
    act = _llm(team3, authors, intent="swap_or_remove",
               remove_people=["Bob Jones", "Carol Garcia"])
    c = act.constraints
    assert c.excluded == ["f2", "f3"] and c.locked == ["f1"]
    assert c.team_size == 2                     # never below the minimum team size


def test_llm_removal_survives_a_department_change(team3, authors):
    # op_departments rebuilds `locked` from the current team; Smith must stay out.
    act = _llm(team3, authors, intent="swap_or_remove", remove_people=["Alice Smith"],
               exclude_departments=["chemistry"])
    c = act.constraints
    assert "f1" not in c.locked and "f1" in c.excluded and c.exclude_departments == [
        "chemistry"]


def test_llm_generic_replacement_does_not_grow_the_team(team3, authors):
    act = _llm(team3, authors, intent="swap_or_remove", remove_people=["Carol Garcia"],
               replace=True, add_people=["someone else"])
    assert act.constraints.team_size == 3 and act.constraints.excluded == ["f3"]


def test_demoting_the_only_pi_eligible_member_is_refused(team_result, authors):
    from grantteams.team.models import TeamMember
    from tests.conftest import make_candidate
    postdoc = make_candidate("f6", {"area b": 0.8}, name="Postdoc, Pat", pi=False)
    team_result.members[1] = TeamMember(faculty_id="f6", role="Senior Personnel",
                                        candidate=postdoc, reasons=[], evidence_ids=[],
                                        collaborators={}, alternates=[])
    act = _r("make Alice Smith senior personnel", team_result, authors)
    assert act.kind == "clarify" and "needs a PI" in act.summary
    # (with a second PI-eligible member the same change is allowed: test_should_be_phrasing)


def test_imperative_starting_with_do_is_still_a_command(team_result, authors):
    act = _r("do a team of 4", team_result, authors)
    assert act.kind == "rebuild" and act.constraints.team_size == 4
