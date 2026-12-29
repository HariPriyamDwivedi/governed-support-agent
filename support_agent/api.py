"""The agent as an HTTP service.

    uvicorn --factory support_agent.api:create_app

    POST /chat                    ask a question            (customer token)
    POST /chat/stream             the same, with progress messages while it works
    GET  /chat/{thread_id}        the latest reply          (customer token)
    GET  /approvals/{thread_id}   what is waiting           (approver token)
    POST /approvals/{thread_id}   approve or reject it      (approver token)
    GET  /health

portal.py adds what the web app needs: sign-in, orders, files and cases.

Who the caller is comes from the signed token, never from the message. Run
one worker: placeholders and rate limits live in this process's memory.
"""

import hashlib
import json
import logging
import queue
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Callable, Iterator, Literal, Optional, TypeVar

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from support_agent import portal, postgres, sessions
from support_agent.desk import Desk
from support_agent.agent import NotWaiting, Reply, SupportAgent
from support_agent.auth import Identity, InvalidToken, load_secret, verify
from support_agent.graph import vector_retriever
from support_agent.guardrails import without_sources
from support_agent.models import is_offline
from support_agent.policy import POLICY_PATH, get_policy
from support_agent.progress import Progress
from support_agent.ratelimit import WINDOW_SECONDS, RateLimiter
from support_agent.tracing import flush, langfuse_enabled

# No `from __future__ import annotations` here: FastAPI has to evaluate the
# Customer and Approver types, which are defined inside create_app.

log = logging.getLogger("support_agent.api")
T = TypeVar("T")
MAX_QUESTION = get_policy().api.max_question_chars


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    thread_id: Optional[str] = Field(default=None, max_length=64)
    files: list[str] = Field(default=[], max_length=get_policy().uploads.max_files)  # ids from POST /files


class ChatResponse(BaseModel):
    thread_id: str
    reply: str
    status: Literal["answered", "needs_approval", "blocked"]
    ticket_id: Optional[str]
    refund_request_id: Optional[str]
    trace_id: Optional[str]


class PendingApproval(BaseModel):
    thread_id: str
    customer_id: str
    order_id: Optional[str]
    refund_amount: int
    question: str  # as the agent saw it: personal data already replaced


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]


class DecisionResponse(BaseModel):
    """No reply text: that is the customer's, with their own details in it."""

    thread_id: str
    decision: str
    refund_request_id: Optional[str]
    trace_id: Optional[str]


class InternalError(Exception):
    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id


def _default_agent() -> SupportAgent:
    vector_retriever()  # build the index now, not during the first request
    return SupportAgent(checkpointer=sessions.open_checkpointer())


def create_app(agent: Optional[SupportAgent] = None, secret: Optional[str] = None) -> FastAPI:
    if agent is None:
        from dotenv import load_dotenv

        load_dotenv()
        agent = _default_agent()
    secret = secret or load_secret()
    desk = Desk()
    limiter = RateLimiter(get_policy().api.rate_limit_per_minute)
    policy_version = hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest()[:12]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        agent.close()  # finish summaries before the connections go
        flush()
        postgres.close()

    app = FastAPI(title="Governed support agent", lifespan=lifespan)
    bearer = HTTPBearer(auto_error=False)

    def caller(credentials: Annotated[Optional[HTTPAuthorizationCredentials], Depends(bearer)]) -> Identity:
        try:
            return verify(credentials.credentials if credentials else "", secret)
        except InvalidToken:
            raise HTTPException(401, "missing or invalid token", {"WWW-Authenticate": "Bearer"}) from None

    def customer(who: Annotated[Identity, Depends(caller)]) -> str:
        if who.role != "customer":
            raise HTTPException(403, "a customer token is needed")
        return who.subject

    def approver(who: Annotated[Identity, Depends(caller)]) -> str:
        # The token proves who they are; the policy says if they may approve today.
        if who.role != "approver" or not get_policy().is_approver(who.subject):
            raise HTTPException(403, "not allowed to approve refunds")
        return who.subject

    Customer = Annotated[str, Depends(customer)]
    Approver = Annotated[str, Depends(approver)]

    def guarded(call: Callable[[str], T]) -> T:
        """Run agent code. If it breaks, log the error's type and a trace id
        only: its message could hold what the customer wrote."""
        trace_id = uuid.uuid4().hex
        try:
            return call(trace_id)
        except (HTTPException, NotWaiting):
            raise
        except Exception as err:
            log.error("request failed: %s trace_id=%s", type(err).__name__, trace_id)
            raise InternalError(trace_id) from None

    def own_thread(thread_id: str, customer_id: str) -> None:
        """Someone else's conversation looks exactly like one that doesn't exist."""
        if sessions.open_threads().thread_owner(thread_id) != customer_id:
            raise HTTPException(404, "no such conversation")

    def answer(body: ChatRequest, customer_id: str, thread_id: str, trace_id: str, callbacks: list) -> ChatResponse:
        """Ask the agent, then keep the turn for the web app."""
        files = portal.unsent_files(desk, body.files, customer_id)
        reply = agent.ask(body.question, customer_id, thread_id, callbacks, trace_id, files)
        portal.keep_turn(desk, agent, thread_id, customer_id, reply, body.files)
        return respond(thread_id, reply)

    def respond(thread_id: str, reply: Reply) -> ChatResponse:
        return ChatResponse(
            thread_id=thread_id, reply=without_sources(reply.text), status=reply.status, ticket_id=reply.ticket_id,
            refund_request_id=reply.refund_request_id, trace_id=reply.trace_id,
        )

    @app.exception_handler(InternalError)
    async def on_internal_error(_: Request, err: InternalError) -> JSONResponse:
        return JSONResponse({"error": "internal error", "trace_id": err.trace_id}, 500)

    @app.exception_handler(NotWaiting)
    async def on_not_waiting(_: Request, __: NotWaiting) -> JSONResponse:
        return JSONResponse({"detail": "nothing is waiting for approval in this conversation"}, 409)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, err: RequestValidationError) -> JSONResponse:
        # FastAPI's default repeats the input back, which may be personal data.
        return JSONResponse({"detail": [{"loc": e["loc"], "msg": e["msg"]} for e in err.errors()]}, 422)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "mode": "offline" if is_offline() else "live",
            "policy_version": policy_version,
            "tracing": "langfuse" if langfuse_enabled() else "local",
        }

    def admit(customer_id: str) -> None:
        if not limiter.allow(customer_id):
            raise HTTPException(429, "too many requests, try again in a minute", {"Retry-After": str(WINDOW_SECONDS)})

    def open_thread(body: ChatRequest, customer_id: str) -> str:
        if body.thread_id:
            own_thread(body.thread_id, customer_id)
            return body.thread_id
        thread_id = uuid.uuid4().hex
        sessions.open_threads().add_thread(thread_id, customer_id)
        return thread_id

    @app.post("/chat")
    def chat(body: ChatRequest, customer_id: Customer) -> ChatResponse:
        admit(customer_id)

        def run(trace_id: str) -> ChatResponse:
            thread_id = open_thread(body, customer_id)
            return answer(body, customer_id, thread_id, trace_id, [])

        return guarded(run)

    @app.post("/chat/stream", response_class=StreamingResponse)
    def chat_stream(body: ChatRequest, customer_id: Customer) -> StreamingResponse:
        """Server-sent events: "progress" while it works, then one "reply" (the
        same as /chat) or one "error"."""
        admit(customer_id)

        def check(_: str) -> str:  # refuse before the stream starts
            portal.unsent_files(desk, body.files, customer_id)
            return open_thread(body, customer_id)

        thread_id = guarded(check)
        events: queue.Queue = queue.Queue()

        def work() -> None:
            def run(trace_id: str) -> ChatResponse:
                tell = Progress(lambda message: events.put(("progress", {"message": message})))
                return answer(body, customer_id, thread_id, trace_id, [tell])

            try:
                events.put(("reply", guarded(run).model_dump()))
            except InternalError as err:
                events.put(("error", {"error": "internal error", "trace_id": err.trace_id}))
            except HTTPException:  # the same file sent twice at once
                events.put(("error", {"error": "no such file"}))

        def send() -> Iterator[str]:
            event = "progress"
            while event == "progress":
                event, data = events.get()
                yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        # Its own thread, so the turn finishes and is saved even if the customer leaves.
        threading.Thread(target=work, daemon=True).start()
        return StreamingResponse(send(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/chat/{thread_id}")
    def latest(thread_id: str, customer_id: Customer) -> ChatResponse:
        def run(_: str) -> ChatResponse:
            own_thread(thread_id, customer_id)
            reply = agent.current(thread_id)
            if reply is None:
                raise HTTPException(404, "no such conversation")
            return respond(thread_id, reply)

        return guarded(run)

    def known_thread(thread_id: str) -> str:
        owner = sessions.open_threads().thread_owner(thread_id)
        if owner is None:
            raise HTTPException(404, "no such conversation")
        return owner

    @app.get("/approvals/{thread_id}")
    def pending(thread_id: str, _: Approver) -> PendingApproval:
        def run(_: str) -> PendingApproval:
            owner = known_thread(thread_id)
            if not agent.waiting(thread_id):
                raise NotWaiting(thread_id)
            state = agent.state(thread_id)
            return PendingApproval(
                thread_id=thread_id, customer_id=owner, order_id=state.get("order_id"),
                refund_amount=state["refund_amount"], question=state["question"],
            )

        return guarded(run)

    @app.post("/approvals/{thread_id}")
    def decide(thread_id: str, body: DecisionRequest, approver_id: Approver) -> DecisionResponse:
        def run(trace_id: str) -> DecisionResponse:
            owner = known_thread(thread_id)
            reply = agent.decide(thread_id, body.decision, approver_id, trace_id=trace_id)
            portal.keep_decision(desk, agent, thread_id, owner, approver_id, reply)
            return DecisionResponse(
                thread_id=thread_id, decision=body.decision,
                refund_request_id=reply.refund_request_id, trace_id=reply.trace_id,
            )

        return guarded(run)

    portal.add_routes(app, agent, desk, secret, caller, customer, approver, own_thread, guarded)
    return app
