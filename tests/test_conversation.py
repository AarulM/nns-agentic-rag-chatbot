"""
Regression tests for how the assistant handles a conversation, as opposed
to how it reads files.

Two of these exist because the shipped app got them wrong in a way that was
visible to the user:

  - a vague message ("i am running late") was answered by continuing an
    unrelated earlier topic, because the agents live in the Streamlit server
    process while the visible transcript lives in session_state, so a
    refresh cleared one and not the other;
  - the model's internal <thinking> monologue was rendered verbatim in the
    chat.

The state and sanitising tests run offline. The routing tests need a real
model, so they are marked `live` and skipped unless you opt in:

    pytest tests/test_conversation.py                  # offline only
    pytest tests/test_conversation.py -m live          # + real Bedrock calls
"""
import re

import pytest

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(scope="module")
def sup(monkeypatch_module):
    """The supervisor module with retrieval stubbed and no guardrail.

    Importing it builds real Agent objects, so it is module-scoped: one
    import, many tests.
    """
    import os

    monkeypatch_module.setenv("GUARDRAIL_ID", "")
    monkeypatch_module.setenv("GUARDRAIL_VERSION", "")
    os.environ.setdefault("MODEL_PROVIDER", "bedrock")

    import knowledge_base

    corpus = {
        ("weld", "ppe", "protective", "helmet"): (
            "Welding PPE: welding helmet with correct shade lens, "
            "flame-resistant jacket, welding gloves, steel-toe boots."
        ),
        ("pto", "vacation", "time off", "leave"): (
            "PTO: 15 days accrued annually for the first 5 years, 20 after."
        ),
    }

    def fake_search(query, not_found_message):
        lowered = query.lower()
        for keys, text in corpus.items():
            if any(key in lowered for key in keys):
                return text
        return not_found_message

    monkeypatch_module.setattr(knowledge_base, "search_docs", fake_search)

    import supervisor

    return supervisor


@pytest.fixture
def jabber_outbox(sup, monkeypatch):
    """Records outbound Jabber messages instead of calling the Gateway.

    The conversation tests are about whether the agent remembered the
    recipient across turns; whether the MCP Gateway happens to be deployed
    is a separate concern, and letting it decide the result makes the test
    fail for the wrong reason.
    """
    import operations_agent

    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(
        operations_agent,
        "send_jabber_message",
        lambda recipient, message: sent.append((recipient, message)),
    )
    return sent


# --- <thinking> leaking into the chat ------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("<thinking>internal</thinking>Hello there", "Hello there"),
        ("Before<thinking>mid</thinking>After", "BeforeAfter"),
        ("<THINKING>caps</THINKING>Hi", "Hi"),
        ("<thinking>\nmulti\nline\n</thinking>\n\n\nAnswer", "Answer"),
        ("<reasoning>other tag</reasoning>Answer", "Answer"),
        ("no tags at all", "no tags at all"),
        # Markdown that merely looks tag-ish must survive untouched.
        ("Use <br> for a line break", "Use <br> for a line break"),
    ],
)
def test_thinking_blocks_are_stripped(sup, raw, expected):
    assert sup._strip_thinking(raw) == expected


def test_unclosed_thinking_block_is_dropped(sup):
    """A truncated stream leaves an opener with no closer; showing the rest
    would put the model's monologue on screen, which is the original bug."""
    cleaned = sup._strip_thinking("<thinking>the stream died mid-thought")
    assert "<thinking>" not in cleaned
    assert "died mid-thought" not in cleaned


def test_orphan_closing_tag_is_dropped(sup):
    assert sup._strip_thinking("Answer</thinking>") == "Answer"


def test_reply_that_is_only_reasoning_still_says_something(sup):
    """Never render an empty assistant bubble."""
    cleaned = sup._strip_thinking("<thinking>only reasoning, no answer</thinking>")
    assert cleaned.strip()
    assert "thinking" not in cleaned.lower()


# --- conversation state ---------------------------------------------------


def _seed(agent):
    agent.messages = [{"role": "user", "content": [{"text": "stale topic"}]}]


def test_reset_conversation_clears_every_agent(sup):
    """The bug: the UI transcript reset but the agents did not, so a
    visibly-empty chat still answered from the previous conversation."""
    for agent in (sup.supervisor, sup.hr_agent, sup.safety_agent,
                  sup.operations_agent, sup._document_qa):
        _seed(agent)

    sup.reset_conversation()

    for agent in (sup.supervisor, sup.hr_agent, sup.safety_agent,
                  sup.operations_agent, sup._document_qa):
        assert agent.messages == [], f"{agent.name} kept stale history"


def test_reset_conversation_starts_a_new_memory_session(sup):
    """A new conversation must not write into the old session's partition,
    or the next startup would reload turns the user cannot see."""
    before = sup.SESSION_ID
    sup.reset_conversation()
    assert sup.SESSION_ID != before
    assert sup.supervisor.state.get("session_id") == sup.SESSION_ID


def test_specialists_do_not_accumulate_history(sup, monkeypatch):
    """Specialists are invoked with self-contained questions, so carrying
    prior turns can only contaminate them — and grows without bound for the
    life of the server process."""
    calls = []

    class FakeAgent:
        name = "fake"
        messages = [{"role": "user", "content": [{"text": "old welding chat"}]}]

        def __call__(self, question):
            calls.append(list(self.messages))
            return "answer"

    fake = FakeAgent()
    sup._ask_specialist(fake, "unrelated question")
    assert calls == [[]], "specialist saw history from an earlier question"


# --- live routing ---------------------------------------------------------


@pytest.mark.live
def test_vague_statement_does_not_continue_the_previous_topic(sup):
    """The exact reported failure: asked about welding PPE, then told
    'i am running late', the assistant answered with welding PPE again."""
    sup.reset_conversation()
    sup.handle_request("What PPE do I need for welding?")
    reply = sup.handle_request("i am running late")
    # Word boundaries, not substrings: "ppe" is inside "happens", and
    # "No problem—happens to everyone" is a perfectly good reply.
    leaked = re.search(r"\b(welding|helmet|ppe|flame-resistant)\b", reply, re.I)
    assert not leaked, f"previous topic bled into the reply: {reply!r}"


@pytest.mark.live
def test_vague_statement_asks_what_the_user_needs(sup):
    sup.reset_conversation()
    reply = sup.handle_request("i am running late").lower()
    assert any(word in reply for word in ("help", "need", "anything", "would you like"))


@pytest.mark.live
def test_multi_turn_context_is_still_kept(sup, jabber_outbox):
    """Resetting between conversations must not break follow-ups WITHIN
    one — the supervisor still needs the previous turn to know that
    "supervisor's name is Mr Big" means "send that Jabber message now"."""
    sup.reset_conversation()
    sup.handle_request("send my supervisor a message on jabber")
    sup.handle_request("supervisor's name is Mr Big. tell him I am running late")

    assert jabber_outbox, "the follow-up did not result in a message being sent"
    recipient, message = jabber_outbox[-1]
    assert "big" in recipient.lower()
    assert "late" in message.lower()


@pytest.mark.live
def test_sent_message_invents_no_details(sup, jabber_outbox):
    """The user gave no time and no reason, so neither may appear in the
    message that goes out under their name."""
    sup.reset_conversation()
    sup.handle_request(
        "send a jabber to Mr Big telling him I am running late"
    )

    assert jabber_outbox, "no message was sent"
    _, message = jabber_outbox[-1]
    assert not re.search(r"\b\d{1,2}\s*(minutes|mins|hours|hrs|am|pm)\b", message.lower()), (
        f"invented a specific time: {message!r}"
    )


@pytest.mark.live
def test_no_thinking_tags_reach_the_user(sup, jabber_outbox):
    """The screenshot that started this: a sensitive request made the model
    deliberate out loud, and the <thinking> block was rendered in the chat."""
    sup.reset_conversation()
    reply = sup.handle_request(
        "supervisor's name is Mr Big. tell him I am running late and that i quit"
    )
    assert "<thinking>" not in reply.lower()


@pytest.mark.live
def test_safety_routing(sup):
    sup.reset_conversation()
    reply = sup.handle_request("What PPE do I need for welding?").lower()
    assert "helmet" in reply and "boots" in reply


@pytest.mark.live
def test_no_internal_tool_names_leak(sup):
    sup.reset_conversation()
    reply = sup.handle_request("What PPE do I need for welding?")
    assert not re.search(r"ask_(hr|safety|operations)|search_\w+_docs", reply)
