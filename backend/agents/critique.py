from langgraph.runtime import Runtime

from ..config import NewspaperContext
from ..prompts import CRITIQUE_PROMPT
from ..schemas import Critique
from ..state import ArticleState
from .common import chat_model, emit, format_article, format_sources, today


async def critique_node(state: ArticleState, runtime: Runtime[NewspaperContext]) -> dict:
    ctx = runtime.context
    emit(state, "review", "The editor is fact-checking the draft")
    writer_note = state.get("writer_note")
    review: Critique = await (CRITIQUE_PROMPT | chat_model(ctx, Critique)).ainvoke(
        {
            "today": today(),
            "language": ctx.language,
            "query": state["query"],
            "sources": format_sources(state["sources"], full_text=True),
            "article": format_article(state),
            "writer_note": f"\nNote from the writer about their last revision: {writer_note}\n" if writer_note else "",
        }
    )

    feedback = review.feedback.strip()
    if review.approved:
        emit(state, "review", "Approved for print")
        return {"approved": True, "critique": None}

    if not feedback or state.get("revisions", 0) >= ctx.max_revisions:
        emit(state, "rejected", "The editor declined this draft")
        return {"approved": False, "critique": None}

    emit(state, "review", f"Editor: {feedback}")
    return {"approved": False, "critique": feedback}


def route_after_critique(state: ArticleState) -> str:
    if state.get("approved") is True:
        return "approve"
    return "revise" if state.get("critique") else "reject"
