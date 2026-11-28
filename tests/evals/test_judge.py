from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.core.strategies import TokenUsage
from kilnworks.evals.judge import LLMJudge, SubstringJudge, correctness_prompt


def test_llm_judge_correct_parses_yes_and_no():
    yes = LLMJudge(FakeLLM(reply="YES - same facts."), self_judged=True)
    no = LLMJudge(FakeLLM(reply="NO - different number."), self_judged=True)
    assert yes.correct("q", "cone 10", "cone 10").passed is True
    assert no.correct("q", "cone 10", "cone 6").passed is False


def test_correct_prompt_carries_question_reference_and_answer():
    llm = FakeLLM(reply="YES")
    LLMJudge(llm, self_judged=False).correct("What cone?", "Cone 10", "It is cone 10.")
    prompt = llm.calls[0][1]
    assert prompt == correctness_prompt("What cone?", "Cone 10", "It is cone 10.")
    assert "What cone?" in prompt and "Cone 10" in prompt and "It is cone 10." in prompt


def test_llm_judge_blank_answer_fails_without_a_call():
    llm = FakeLLM(reply="YES")
    verdict = LLMJudge(llm, self_judged=True).correct("q", "e", "   ")
    assert verdict.passed is False and verdict.usage is None and llm.calls == []


def test_llm_judge_faithful_blank_evidence_fails_without_a_call():
    llm = FakeLLM(reply="YES")
    judge = LLMJudge(llm, self_judged=True)
    assert judge.faithful("  ", "answer").passed is False
    assert judge.faithful("evidence", "").passed is False
    assert llm.calls == []


def test_llm_judge_faithful_parses_verdict():
    assert LLMJudge(FakeLLM(reply="YES"), self_judged=True).faithful("ev", "ans").passed is True
    assert LLMJudge(FakeLLM(reply="NO"), self_judged=True).faithful("ev", "ans").passed is False


def test_llm_judge_reports_usage():
    verdict = LLMJudge(FakeLLM(reply="YES"), self_judged=True).correct("q", "e", "a")
    assert isinstance(verdict.usage, TokenUsage)
    assert verdict.usage.kind == "chat" and verdict.usage.model == "fake"
    assert verdict.usage.input_tokens > 0 and verdict.usage.output_tokens > 0


def test_self_judged_flag_is_kept():
    assert LLMJudge(FakeLLM(), self_judged=True).self_judged is True
    assert LLMJudge(FakeLLM(), self_judged=False).self_judged is False


def test_substring_judge():
    j = SubstringJudge()
    assert j.correct("q", "Cone 10", "It fires at cone 10.").passed
    assert not j.correct("q", "cone 10", "cone 6").passed
    assert j.faithful("ev", "anything").passed
    assert j.correct("q", "a", "a").usage is None and j.self_judged is False
