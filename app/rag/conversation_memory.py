from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(slots=True)
class ConversationTurn:
    question: str
    answer: str


class InMemoryConversationStore:
    def __init__(self) -> None:
        self._data: dict[str, list[ConversationTurn]] = {}

    def append_turn(self, session_id: str, question: str, answer: str) -> None:
        if not session_id.strip():
            raise ValueError("session_id must not be empty")
        turns = self._data.setdefault(session_id, [])
        turns.append(ConversationTurn(question=question, answer=answer))

    def get_recent_turns(self, session_id: str, limit: int = 4) -> list[ConversationTurn]:
        if limit <= 0:
            raise ValueError("limit must be greater than 0")
        turns = self._data.get(session_id, [])
        return turns[-limit:]

    def to_dict(self) -> dict[str, list[dict[str, str]]]:
        return {
            session_id: [{"question": t.question, "answer": t.answer} for t in turns]
            for session_id, turns in self._data.items()
        }

    def load_dict(self, payload: dict[str, list[dict[str, str]]]) -> None:
        self._data = {}
        for session_id, rows in payload.items():
            for row in rows:
                self.append_turn(
                    session_id=session_id,
                    question=str(row.get("question", "")),
                    answer=str(row.get("answer", "")),
                )


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_standalone_query(question: str, history_turns: list[ConversationTurn], max_turns: int = 4) -> str:
    q = question.strip()
    if not q:
        raise ValueError("question must not be empty")
    if not history_turns:
        return q

    recent = history_turns[-max_turns:]
    recent_questions = [_clean_text(turn.question) for turn in recent if _clean_text(turn.question)]
    if not recent_questions:
        return q

    history_block = "；".join(recent_questions)
    return f"对话历史问题：{history_block}。当前问题：{q}"


def build_generation_history(
    history_turns: list[ConversationTurn],
    max_turns: int = 4,
    max_answer_chars: int = 180,
) -> str:
    if not history_turns:
        return ""

    recent = history_turns[-max_turns:]
    lines: list[str] = []
    for idx, turn in enumerate(recent, start=1):
        q = _clean_text(turn.question)
        a = _clean_text(turn.answer)
        if len(a) > max_answer_chars:
            a = f"{a[:max_answer_chars]}..."
        lines.append(f"第{idx}轮 用户: {q}")
        lines.append(f"第{idx}轮 助手: {a}")

    return "\n".join(lines)


def build_contextualized_query(question: str, history_turns: list[ConversationTurn], max_turns: int = 4) -> str:
    # Backward-compatible wrapper; standalone query is now retrieval-friendly one-line text.
    return build_standalone_query(question=question, history_turns=history_turns, max_turns=max_turns)
