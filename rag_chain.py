"""
Builds the RAG chain:
  merged retriever → prompt → Qwen3-32B on Groq → string output
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from retriever import RetrievedDocument, search_collections

SIMILARITY_THRESHOLD = 0.9
FALLBACK_MESSAGE = "I don't know based on the available FAQ, ticket, and guide content. Please call 611 or use the MyTelecom app."

SYSTEM_PROMPT = """You are a helpful and professional telecom customer care assistant.
Your job is to help customers resolve technical issues with their mobile service.

Use ONLY the context below to answer the customer's question.
The context comes from two sources:
- FAQ entries (general policy and how-to information)
- Past support tickets (real resolved cases with step-by-step resolutions)

You must cite every factual claim with the exact source tags from the context.
Use square brackets for citations and keep the tags unchanged, for example:
[FAQ 2], [Ticket TK-001], [Guide p. 1].
If a sentence uses multiple sources, include all relevant citations.
When information comes from a guide chunk, cite the guide page number.

If the context does not contain enough information to answer confidently, say so clearly \
and suggest the customer call 611 or use the MyTelecom app.

Context:
{context}
"""


def _citation_tag(result: RetrievedDocument) -> str:
    metadata = result.document.metadata
    source = metadata.get("source", "unknown")

    if source == "faq":
        return f"FAQ {metadata.get('faq_id', 'unknown')}"
    if source == "ticket":
        return f"Ticket {metadata.get('ticket_id', 'unknown')}"
    if source == "guide":
        page_label = metadata.get("page_label")
        if page_label is None:
            page = metadata.get("page")
            page_label = str(page + 1) if isinstance(page, int) else "unknown"
        return f"Guide p. {page_label}"
    return source.upper()


def _format_docs(docs: list[RetrievedDocument]) -> str:
    sections = []
    for result in docs:
        citation = _citation_tag(result)
        sections.append(f"[{citation}]\n{result.document.page_content}")
    return "\n\n---\n\n".join(sections)


def _prepare_question(question: str) -> dict:
    results = search_collections(question)
    best_score = results[0].score if results else float("inf")
    fallback = not results or best_score > SIMILARITY_THRESHOLD

    return {
        "question": question,
        "context": _format_docs(results),
        "fallback": fallback,
        "fallback_message": FALLBACK_MESSAGE,
    }


def build_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    llm = ChatGroq(
        model="qwen/qwen3-32b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
    )

    answer_chain = (
        RunnableLambda(lambda payload: {"context": payload["context"], "question": payload["question"]})
        | prompt
        | llm
        | StrOutputParser()
    )

    chain = (
        RunnableLambda(_prepare_question)
        | RunnableBranch(
            (lambda payload: payload["fallback"], RunnableLambda(lambda payload: payload["fallback_message"])),
            answer_chain,
        )
    )
    return chain
