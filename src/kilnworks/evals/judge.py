from typing import Protocol

from pydantic import BaseModel

from kilnworks.core.models import Completion
from kilnworks.core.ports import LLMProvider
from kilnworks.core.strategies import TokenUsage
from kilnworks.evals.runner import JUDGE_SYSTEM, judge_prompt, parse_verdict


class Verdict(BaseModel):
    passed: bool
    usage: TokenUsage | None = None


class Judge(Protocol):
    self_judged: bool

    def correct(self, question: str, expected: str, answer: str) -> Verdict: ...

    def faithful(self, evidence_text: str, answer: str) -> Verdict: ...


def correctness_prompt(question: str, expected: str, answer: str) -> str:
    return (
        "Does the answer convey the same facts as the reference answer for the question?\n"
        "Reply starting with YES if it does, otherwise reply starting with NO. Follow with "
        "one sentence of reasoning. Extra correct detail in the answer is fine. A different "
        "number, name or date is NO. An answer that says it does not know is NO.\n\n"
        f"Question:\n\n{question}\n\nReference answer:\n\n{expected}\n\nAnswer:\n\n{answer}"
    )


def _verdict(completion: Completion) -> Verdict:
    return Verdict(
        passed=parse_verdict(completion.text),
        usage=TokenUsage(
            kind="chat",
            model=completion.model,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
        ),
    )


class LLMJudge:
    def __init__(self, llm: LLMProvider, self_judged: bool):
        self._llm = llm
        self.self_judged = self_judged

    def correct(self, question: str, expected: str, answer: str) -> Verdict:
        if not answer.strip():
            return Verdict(passed=False)
        return _verdict(
            self._llm.complete(JUDGE_SYSTEM, correctness_prompt(question, expected, answer))
        )

    def faithful(self, evidence_text: str, answer: str) -> Verdict:
        if not evidence_text.strip() or not answer.strip():
            return Verdict(passed=False)
        return _verdict(self._llm.complete(JUDGE_SYSTEM, judge_prompt(evidence_text, answer)))


class SubstringJudge:
    """Offline judge: correct if the reference text appears in the answer."""

    self_judged = False

    def correct(self, question: str, expected: str, answer: str) -> Verdict:
        return Verdict(passed=expected.strip().lower() in answer.lower())

    def faithful(self, evidence_text: str, answer: str) -> Verdict:
        return Verdict(passed=True)
