"""Minimal Vectorless RAG CLI using PageIndex Cloud API + Google Gemini."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pageindex import PageIndexAPIError, PageIndexClient

DEFAULT_MODEL = "gemini/gemini-2.5-flash"


def configure_stdout() -> None:
    """Avoid Windows cp1252 UnicodeEncodeError on PDF text / LLM output."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_client(model: str | None = None, require_gemini: bool = True) -> tuple[PageIndexClient, str]:
    """Load env vars and initialize PageIndexClient in Cloud index + Gemini chat mode."""
    load_dotenv()

    pageindex_key = os.getenv("PAGEINDEX_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    chat_model = (model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()

    missing = []
    if not pageindex_key:
        missing.append("PAGEINDEX_API_KEY")
    if require_gemini and not gemini_key:
        missing.append("GEMINI_API_KEY")

    if missing:
        print(
            f"Error: Missing required environment variable(s): {', '.join(missing)}\n"
            "Copy .env.example to .env and add your API keys first.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = PageIndexClient(
        index="cloud",
        chat=chat_model,
    )
    return client, chat_model


def parse_citations(value: str) -> str | bool:
    if value == "none":
        return False
    return value


def print_tree_nodes(nodes: list[dict[str, Any]], indent: int = 0, show_summary: bool = False) -> None:
    """Recursively print PageIndex hierarchical tree nodes."""
    prefix = "  " * indent
    for node in nodes:
        node_id = node.get("node_id", "?")
        title = node.get("title", "(untitled)")
        start = node.get("start_index", "?")
        end = node.get("end_index", "?")
        print(f"{prefix}- [{node_id}] {title} (p. {start}-{end})")
        if show_summary and node.get("summary"):
            summary = " ".join(str(node["summary"]).split())
            if len(summary) > 180:
                summary = summary[:177] + "..."
            print(f"{prefix}    Summary: {summary}")
        children = node.get("nodes") or []
        if children:
            print_tree_nodes(children, indent + 1, show_summary=show_summary)


def stream_rag_answer(
    client: PageIndexClient,
    messages: str | list[dict[str, Any]],
    doc_id: str,
    *,
    show_process: bool = True,
    citations: str | bool = "markdown",
) -> str:
    """Stream typed events from PageIndex vectorless RAG and return the clean answer text."""
    stream = client.chat(
        messages,
        doc_id=doc_id,
        stream=True,
        show_process=False,  # Use .events so process logs stay separate from saved answer history
        citations=citations,
    )

    answer_parts: list[str] = []
    started_answer = False
    started_thinking = False

    for event in stream.events:
        etype = event.get("type")

        if etype == "thinking" and show_process:
            if not started_thinking:
                print("\n[thinking] ", end="", flush=True)
                started_thinking = True
            print(event.get("delta", ""), end="", flush=True)

        elif etype == "tool_call" and show_process:
            if started_thinking:
                print()
                started_thinking = False
            name = event.get("name", "tool")
            args = event.get("arguments", "")
            print(f"\n[tool_call] {name}({args})", flush=True)

        elif etype == "tool_result" and show_process:
            name = event.get("name", "tool")
            output = str(event.get("output", "")).replace("\n", " ")
            if len(output) > 200:
                output = output[:197] + "..."
            print(f"[tool_result] {name} -> {output}", flush=True)

        elif etype == "answer":
            if started_thinking:
                print()
                started_thinking = False
            if not started_answer:
                print("\nAnswer:\n", flush=True)
                started_answer = True
            delta = event.get("delta", "")
            answer_parts.append(delta)
            print(delta, end="", flush=True)

    print()
    return "".join(answer_parts).strip()


def cmd_upload(args: argparse.Namespace) -> None:
    pdf_path = Path(args.pdf_path).expanduser().resolve()
    if not pdf_path.is_file():
        print(f"Error: File not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    client, _ = load_client(require_gemini=False)
    print(f"Uploading and indexing '{pdf_path.name}' on PageIndex Cloud...")
    result = client.submit_document(str(pdf_path), wait=True)
    doc_id = result.get("doc_id")
    print(f"Done! doc_id: {doc_id}")
    if result.get("name"):
        print(f"Name:   {result['name']}")
    if result.get("status"):
        print(f"Status: {result['status']}")

    if args.show_tree and doc_id:
        print("\nDocument Tree:")
        tree = client.get_tree(doc_id, node_summary=True, include_text=False)
        nodes = tree.get("result") or []
        print_tree_nodes(nodes, show_summary=True)


def cmd_list(args: argparse.Namespace) -> None:
    client, _ = load_client(require_gemini=False)
    resp = client.list_documents(limit=args.limit)
    docs = resp.get("documents") or []
    if not docs:
        print("No documents found in PageIndex Cloud.")
        return

    print(f"Found {len(docs)} document(s) (total: {resp.get('total', len(docs))}):")
    for doc in docs:
        doc_id = doc.get("id") or doc.get("doc_id") or "?"
        name = doc.get("name") or doc.get("path") or "(unnamed)"
        status = doc.get("status") or "?"
        print(f"  - {doc_id} | {name} | status={status}")


def cmd_tree(args: argparse.Namespace) -> None:
    client, _ = load_client(require_gemini=False)
    tree = client.get_tree(args.doc_id, node_summary=args.summary, include_text=False)
    print(f"doc_id: {tree.get('doc_id', args.doc_id)} | status: {tree.get('status', '?')}")
    nodes = tree.get("result") or []
    if not nodes:
        print("No tree nodes available yet.")
        return
    print_tree_nodes(nodes, show_summary=args.summary)


def cmd_ask(args: argparse.Namespace) -> None:
    client, model_name = load_client(model=args.model, require_gemini=True)
    print(f"Model: {model_name} | doc_id: {args.doc_id}")
    stream_rag_answer(
        client,
        args.question,
        doc_id=args.doc_id,
        show_process=not args.no_process,
        citations=parse_citations(args.citations),
    )


def cmd_chat(args: argparse.Namespace) -> None:
    client, model_name = load_client(model=args.model, require_gemini=True)
    show_process = not args.no_process
    citations = parse_citations(args.citations)
    history: list[dict[str, Any]] = []

    print(f"Interactive Vectorless RAG Chat | Model: {model_name} | doc_id: {args.doc_id}")
    print("Commands: /tree (show document outline), /clear (reset chat), /exit (quit)\n")

    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not question:
            continue
        if question.lower() in {"/exit", "/quit", "exit", "quit"}:
            print("Bye!")
            break
        if question.lower() == "/clear":
            history.clear()
            print("Chat history cleared.\n")
            continue
        if question.lower() == "/tree":
            tree = client.get_tree(args.doc_id, node_summary=False, include_text=False)
            print_tree_nodes(tree.get("result") or [])
            print()
            continue

        history.append({"role": "user", "content": question})
        try:
            answer = stream_rag_answer(
                client,
                history,
                doc_id=args.doc_id,
                show_process=show_process,
                citations=citations,
            )
            history.append({"role": "assistant", "content": answer})
            print()
        except PageIndexAPIError as exc:
            history.pop()
            print(f"\nAPI Error: {exc}\n", file=sys.stderr)


def cmd_delete(args: argparse.Namespace) -> None:
    client, _ = load_client(require_gemini=False)
    client.delete_document(args.doc_id)
    print(f"Deleted document: {args.doc_id}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Vectorless RAG CLI powered by PageIndex Cloud API and Google Gemini."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_upload = sub.add_parser("upload", help="Upload and index a PDF on PageIndex Cloud")
    p_upload.add_argument("pdf_path", help="Path to local PDF file")
    p_upload.add_argument("--show-tree", action="store_true", help="Print tree after indexing")
    p_upload.set_defaults(func=cmd_upload)

    p_list = sub.add_parser("list", help="List indexed documents")
    p_list.add_argument("--limit", type=int, default=50, help="Max documents to list")
    p_list.set_defaults(func=cmd_list)

    p_tree = sub.add_parser("tree", help="Inspect a document's hierarchical tree index")
    p_tree.add_argument("doc_id", help="PageIndex document ID")
    p_tree.add_argument("--summary", action="store_true", help="Include node summaries")
    p_tree.set_defaults(func=cmd_tree)

    p_ask = sub.add_parser("ask", help="Ask a single question against a document")
    p_ask.add_argument("doc_id", help="PageIndex document ID")
    p_ask.add_argument("question", help="Question to ask")
    p_ask.add_argument("--model", default=None, help=f"Gemini model (default: {DEFAULT_MODEL})")
    p_ask.add_argument(
        "--citations",
        choices=["markdown", "page", "box", "none"],
        default="markdown",
        help="Citation style (default: markdown)",
    )
    p_ask.add_argument("--no-process", action="store_true", help="Hide thinking/tool call logs")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="Start an interactive multi-turn RAG chat")
    p_chat.add_argument("doc_id", help="PageIndex document ID")
    p_chat.add_argument("--model", default=None, help=f"Gemini model (default: {DEFAULT_MODEL})")
    p_chat.add_argument(
        "--citations",
        choices=["markdown", "page", "box", "none"],
        default="markdown",
        help="Citation style (default: markdown)",
    )
    p_chat.add_argument("--no-process", action="store_true", help="Hide thinking/tool call logs")
    p_chat.set_defaults(func=cmd_chat)

    p_del = sub.add_parser("delete", help="Delete a document from PageIndex Cloud")
    p_del.add_argument("doc_id", help="PageIndex document ID")
    p_del.set_defaults(func=cmd_delete)

    return parser


def main() -> None:
    configure_stdout()
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except PageIndexAPIError as exc:
        print(f"PageIndex API Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
