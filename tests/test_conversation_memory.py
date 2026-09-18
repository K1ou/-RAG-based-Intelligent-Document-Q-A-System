from app.rag.conversation_memory import (
    ConversationTurn,
    InMemoryConversationStore,
    build_generation_history,
    build_standalone_query,
    build_contextualized_query,
)


def test_conversation_store_append_and_read_recent() -> None:
    store = InMemoryConversationStore()
    store.append_turn("s1", "Q1", "A1")
    store.append_turn("s1", "Q2", "A2")
    store.append_turn("s1", "Q3", "A3")

    recent = store.get_recent_turns("s1", limit=2)
    assert len(recent) == 2
    assert recent[0].question == "Q2"
    assert recent[1].answer == "A3"


def test_build_contextualized_query_includes_history() -> None:
    turns = [
        ConversationTurn(question="年假政策是什么", answer="每年10天"),
        ConversationTurn(question="试用期呢", answer="按比例折算"),
    ]

    query = build_contextualized_query("那它怎么计算", turns)
    assert "对话历史问题" in query
    assert "试用期呢" in query
    assert "当前问题" in query


def test_build_standalone_query_keeps_single_line_format() -> None:
    turns = [
        ConversationTurn(question="公司年假规则", answer="每年10天"),
        ConversationTurn(question="试用期年假", answer="按比例折算"),
    ]

    query = build_standalone_query("那它怎么计算", turns)

    assert "\n" not in query
    assert "对话历史问题" in query
    assert "当前问题" in query


def test_build_generation_history_formats_turns() -> None:
    turns = [
        ConversationTurn(question="Q1", answer="A1"),
        ConversationTurn(question="Q2", answer="A2"),
    ]

    history = build_generation_history(turns, max_turns=2)

    assert "第1轮 用户: Q1" in history
    assert "第2轮 助手: A2" in history


def test_build_contextualized_query_no_history_returns_original() -> None:
    query = build_contextualized_query("独立问题", [])
    assert query == "独立问题"


def test_conversation_store_roundtrip_dict() -> None:
    store = InMemoryConversationStore()
    store.append_turn("session-a", "Q1", "A1")
    store.append_turn("session-a", "Q2", "A2")

    payload = store.to_dict()

    reloaded = InMemoryConversationStore()
    reloaded.load_dict(payload)
    recent = reloaded.get_recent_turns("session-a", limit=2)
    assert len(recent) == 2
    assert recent[0].question == "Q1"
    assert recent[1].answer == "A2"
