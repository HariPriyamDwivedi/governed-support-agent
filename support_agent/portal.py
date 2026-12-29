"""The routes behind the web app, and the app's own files.

    POST /login                   name and password -> token (demo sign-in only)
    GET  /demo-accounts           who can sign in            (demo sign-in only)
    GET  /me                      who this token belongs to
    GET  /orders                  the customer's own orders
    GET  /conversations           the customer's chats, newest first
    GET  /chat/{id}/messages      one chat, with files
    POST /files                   a photo, video or PDF; the body is the file
    GET  /files/{id}              its owner, or an approver if it belongs to a case
    GET  /cases                   refunds and tickets for a person   (approver)
    GET  /cases/{id}              one of them, with the whole chat   (approver)
    POST /cases/{id}/reply        answer a ticket                    (approver)

Approvers see placeholders where the customer's details were. Photos and
videos are the exception: they are shown as sent.
"""

import os
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from support_agent import accounts, files
from support_agent.agent import Reply, SupportAgent
from support_agent.auth import Identity, issue
from support_agent.desk import Desk
from support_agent.guardrails import without_sources
from support_agent.policy import get_policy
from support_agent.ratelimit import WINDOW_SECONDS, RateLimiter
from support_agent.store import get_store

# As in api.py, no `from __future__ import annotations`: FastAPI reads the types.

WEB = Path(__file__).resolve().parent.parent / "frontend" / "dist"
HIDDEN_MESSAGE = "This message had a card number in it, so it wasn't kept."
SIGN_INS_PER_MINUTE = 10
MB = 1024 * 1024
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


class SignIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(max_length=100)
    password: str = Field(max_length=200)


class Me(BaseModel):
    id: str
    name: str
    role: Literal["customer", "approver"]


class SignedIn(Me):
    token: str


class FileInfo(BaseModel):
    file_id: str
    kind: Literal["photo", "video", "document"]
    mime: str
    size: int


class Message(BaseModel):
    message_id: str
    role: Literal["customer", "agent", "staff"]
    body: str
    status: Optional[str]
    ticket_id: Optional[str]
    refund_request_id: Optional[str]
    author: Optional[str]
    at: float
    files: list[FileInfo]


class Conversation(BaseModel):
    thread_id: str
    title: str
    updated_at: float
    waiting: bool


class Case(BaseModel):
    case_id: str
    kind: Literal["refund", "ticket"]
    status: Literal["open", "approved", "rejected", "answered"]
    thread_id: str
    customer_id: str
    order_id: Optional[str]
    amount: Optional[int]
    question: str
    ref: Optional[str]
    opened_at: float
    closed_at: Optional[float]
    closed_by: Optional[str]


class CaseDetail(Case):
    order: Optional[dict]
    messages: list[Message]


class StaffReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=1000)


# ── keeping what happened ────────────────────────────────────────────────────

def unsent_files(desk: Desk, file_ids: list[str], customer_id: str) -> list[dict]:
    """The files for one message: the customer's own, each sent once. A PDF
    comes with its text, still to be redacted by the agent."""
    found = []
    for file_id in dict.fromkeys(file_ids):
        row = desk.file(file_id)
        if not row or row["customer_id"] != customer_id or row["thread_id"]:
            raise HTTPException(404, "no such file")
        text = files.document_text(files.path_of(file_id)) if row["kind"] == "document" else ""
        found.append({"kind": row["kind"], "text": text})
    return found


def keep_turn(desk: Desk, agent: SupportAgent, thread_id: str, customer_id: str, reply: Reply, file_ids: list[str]) -> None:
    kept = reply.asked is not None
    message_id = desk.add_message(thread_id, "customer", reply.asked if kept else HIDDEN_MESSAGE)
    if kept:
        desk.attach(file_ids, thread_id, message_id)
    desk.add_message(thread_id, "agent", without_sources(reply.redacted), reply.status, reply.ticket_id, reply.refund_request_id)
    _open_cases(desk, agent, thread_id, customer_id, reply)


def keep_decision(desk: Desk, agent: SupportAgent, thread_id: str, customer_id: str, by: str, reply: Reply) -> None:
    desk.add_message(thread_id, "agent", without_sources(reply.redacted), reply.status, reply.ticket_id, reply.refund_request_id)
    approved = agent.state(thread_id).get("approved")
    desk.close_refund(thread_id, "approved" if approved else "rejected", by, reply.refund_request_id)
    _open_cases(desk, agent, thread_id, customer_id, reply)


def _open_cases(desk: Desk, agent: SupportAgent, thread_id: str, customer_id: str, reply: Reply) -> None:
    state = agent.state(thread_id)
    order_id = state["order_id"] if state.get("order") else None
    question = state.get("question") or reply.asked or ""
    if reply.status == "needs_approval":
        desk.open_case("refund", thread_id, customer_id, question, order_id, state.get("refund_amount"))
    if reply.ticket_id:
        desk.open_case("ticket", thread_id, customer_id, question, order_id, ref=reply.ticket_id)


def forget_old_files(desk: Desk) -> None:
    for file_id in desk.forget_files(time.time() - get_policy().uploads.keep_days * 86400):
        files.path_of(file_id).unlink(missing_ok=True)


# ── routes ───────────────────────────────────────────────────────────────────

class WebApp(StaticFiles):
    """The built frontend, with headers that keep other sites' code out."""

    async def get_response(self, path: str, scope: Any):
        response = await super().get_response(path, scope)
        response.headers.update(PAGE_HEADERS)
        # File names under assets/ change with their contents; the page itself must be fresh.
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
        return response


def add_routes(app: FastAPI, agent: SupportAgent, desk: Desk, secret: str, caller: Callable, customer: Callable,
               approver: Callable, own_thread: Callable, guarded: Callable) -> None:
    Caller = Annotated[Identity, Depends(caller)]
    Customer = Annotated[str, Depends(customer)]
    Approver = Annotated[str, Depends(approver)]
    limits = get_policy().uploads
    sign_ins = RateLimiter(SIGN_INS_PER_MINUTE)
    uploads = RateLimiter(get_policy().api.rate_limit_per_minute)
    forget_old_files(desk)

    def slow_down() -> HTTPException:
        return HTTPException(429, "too many requests, try again in a minute", {"Retry-After": str(WINDOW_SECONDS)})

    # ── who ──────────────────────────────────────────────────────────────
    def demo_only() -> None:
        if not accounts.enabled():
            raise HTTPException(404, "Not Found")

    @app.get("/demo-accounts", dependencies=[Depends(demo_only)])
    def demo_accounts() -> list[accounts.Account]:
        return accounts.accounts()

    @app.post("/login", dependencies=[Depends(demo_only)])
    def login(body: SignIn) -> SignedIn:
        if not sign_ins.allow(body.username.strip().lower()):
            raise slow_down()
        who = accounts.sign_in(body.username, body.password)
        if not who:
            raise HTTPException(401, "wrong name or password")
        token = issue(who.id, who.role, secret, get_policy().api.token_ttl_hours)
        return SignedIn(id=who.id, name=who.name, role=who.role, token=token)

    @app.get("/me")
    def me(who: Caller) -> Me:
        return Me(id=who.subject, name=accounts.name_of(who.subject), role=who.role)  # type: ignore[arg-type]

    # ── the customer ─────────────────────────────────────────────────────
    @app.get("/orders")
    def orders(customer_id: Customer) -> list[dict]:
        return get_store().orders_of(customer_id)

    @app.get("/conversations")
    def conversations(customer_id: Customer) -> list[Conversation]:
        return [
            Conversation(
                thread_id=c["thread_id"], title=agent.restore(c["thread_id"], c["title"])[:80],
                updated_at=c["updated_at"], waiting=bool(c["open_cases"]),
            )
            for c in desk.conversations(customer_id)
        ]

    def messages_of(thread_id: str, restored: bool) -> list[Message]:
        rows = desk.messages(thread_id)
        for row in rows:
            row["author"] = accounts.name_of(row["author"]) if row["author"] else None
            if restored:
                row["body"] = agent.restore(thread_id, row["body"])
        return [Message.model_validate(row) for row in rows]

    @app.get("/chat/{thread_id}/messages")
    def messages(thread_id: str, customer_id: Customer) -> list[Message]:
        own_thread(thread_id, customer_id)
        return messages_of(thread_id, restored=True)

    # ── files ────────────────────────────────────────────────────────────
    @app.post("/files", status_code=201)
    async def upload(request: Request, customer_id: Customer) -> FileInfo:
        if not uploads.allow(customer_id):
            raise slow_down()
        most = {"photo": limits.photo_mb, "document": limits.document_mb, "video": limits.video_mb}
        file_id = uuid.uuid4().hex
        path = await run_in_threadpool(files.path_of, file_id)
        keep = False
        try:
            start, size, found = b"", 0, None
            with path.open("wb") as out:
                async for part in request.stream():
                    size += len(part)
                    if found is None:
                        start += part
                        if len(start) >= 12:
                            found = files.recognise(start)
                    if size > (most[found[0]] if found else 1) * MB:
                        name = found[0] if found else "file"
                        raise HTTPException(413, f"That {name} is too big. The most is {most.get(name, 1)} MB.")
                    out.write(part)
            if found is None:
                raise files.BadFile("That file is empty or damaged.")
            kind, mime = found
            if kind == "photo":
                mime = await run_in_threadpool(files.clean_photo, path)
            elif kind == "document":
                await run_in_threadpool(files.check_document, path)
            row = await run_in_threadpool(desk.add_file, file_id, customer_id, kind, mime, path.stat().st_size)
            keep = True
        except files.BadFile as err:
            raise HTTPException(415, str(err)) from None
        finally:
            if not keep:
                path.unlink(missing_ok=True)
        await run_in_threadpool(forget_old_files, desk)
        return FileInfo.model_validate(row)

    @app.get("/files/{file_id}")
    def download(file_id: str, who: Caller) -> FileResponse:
        row = desk.file(file_id)
        if who.role == "approver":
            allowed = bool(row and row["thread_id"] and get_policy().is_approver(who.subject) and desk.has_case(row["thread_id"]))
        else:
            allowed = bool(row and row["customer_id"] == who.subject)
        if not row or not allowed or not files.path_of(file_id).exists():
            raise HTTPException(404, "no such file")
        return FileResponse(files.path_of(file_id), media_type=row["mime"], headers={
            "X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store", "Content-Security-Policy": "sandbox",
        })

    # ── the approver ─────────────────────────────────────────────────────
    def named(case: dict) -> dict:
        return {**case, "closed_by": accounts.name_of(case["closed_by"]) if case["closed_by"] else None}

    @app.get("/cases")
    def cases(_: Approver, status: Literal["open", "closed"] = "open") -> list[Case]:
        return [Case.model_validate(named(c)) for c in desk.cases(open_only=status == "open")]

    def known_case(case_id: str) -> dict:
        found = desk.case(case_id)
        if not found:
            raise HTTPException(404, "no such case")
        return found

    @app.get("/cases/{case_id}")
    def case(case_id: str, _: Approver) -> CaseDetail:
        found = known_case(case_id)
        order = get_store().get_order(found["order_id"], found["customer_id"]) if found["order_id"] else None
        return CaseDetail.model_validate({**named(found), "order": order, "messages": messages_of(found["thread_id"], restored=False)})

    @app.post("/cases/{case_id}/reply")
    def reply_to(case_id: str, body: StaffReply, approver_id: Approver) -> CaseDetail:
        def run(_: str) -> CaseDetail:
            found = known_case(case_id)
            if found["kind"] != "ticket" or not desk.close_ticket(case_id, approver_id):
                raise HTTPException(409, "this ticket has already been answered")
            desk.add_message(found["thread_id"], "staff", body.message, author=approver_id)
            agent.audit.record("staff_reply", found["thread_id"], by=approver_id, ticket_id=found["ref"], chars=len(body.message))
            return case(case_id, approver_id)

        return guarded(run)

    web = Path(os.environ.get("SUPPORT_AGENT_WEB") or WEB)
    if web.is_dir():
        app.mount("/", WebApp(directory=web, html=True))  # last: it answers everything else
