/** Everything the page asks the service for. */

export type Role = "customer" | "approver";
export type Me = { id: string; name: string; role: Role; token: string };
export type DemoAccount = { username: string; password: string; name: string; role: Role; id: string; about: string };

export type Item = { name: string; category: string; price: number };
export type Order = {
  order_id: string;
  customer_tier: string;
  region: string;
  shipping_method: string;
  payment_method: string;
  placed_on: string;
  status: string;
  items: Item[];
};

export type FileInfo = { file_id: string; kind: "photo" | "video" | "document"; mime: string; size: number };
export type Message = {
  message_id: string;
  role: "customer" | "agent" | "staff";
  body: string;
  status: "answered" | "needs_approval" | "blocked" | null;
  ticket_id: string | null;
  refund_request_id: string | null;
  author: string | null;
  at: number;
  files: FileInfo[];
};
export type Conversation = { thread_id: string; title: string; updated_at: number; waiting: boolean };

export type Case = {
  case_id: string;
  kind: "refund" | "ticket";
  status: "open" | "approved" | "rejected" | "answered";
  thread_id: string;
  customer_id: string;
  order_id: string | null;
  amount: number | null;
  question: string;
  ref: string | null;
  opened_at: number;
  closed_at: number | null;
  closed_by: string | null;
};
export type CaseDetail = Case & { order: Order | null; messages: Message[] };

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

/** One event from /chat/stream. */
export type StreamEvent = { event: string; data: Record<string, unknown> };

/** Splits text into the complete events in it and whatever is left over. */
export function readEvents(text: string): { events: StreamEvent[]; rest: string } {
  const blocks = text.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events = blocks.map((block) => {
    const lines = block.split("\n");
    const field = (name: string) => lines.find((l) => l.startsWith(`${name}: `))?.slice(name.length + 2) ?? "";
    return { event: field("event"), data: JSON.parse(field("data")) as Record<string, unknown> };
  });
  return { events, rest };
}

const PLAIN: Record<number, string> = {
  413: "That file is too big.",
  429: "That's a lot of messages at once. Wait a minute, then try again.",
};

async function check(response: Response): Promise<Response> {
  if (response.ok) return response;
  const body: unknown = await response.json().catch(() => null);
  const detail = body && typeof body === "object" && "detail" in body ? body.detail : null;
  const plain = response.status === 413 && typeof detail === "string" ? detail : PLAIN[response.status];
  throw new ApiError(response.status, plain ?? (typeof detail === "string" ? detail : "Something went wrong. Try again."));
}

async function call(path: string, options: RequestInit = {}): Promise<Response> {
  try {
    return await check(await fetch(path, options));
  } catch (error) {
    if (error instanceof ApiError || (error instanceof DOMException && error.name === "AbortError")) throw error;
    throw new ApiError(0, "Can't reach Kirana Cart. Check your connection and try again.");
  }
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const demoAccounts = async (): Promise<DemoAccount[]> => (await call("/demo-accounts")).json();
export const signIn = async (username: string, password: string): Promise<Me> =>
  (await call("/login", json({ username, password }))).json();

/** The calls that need to know who is asking. */
export class Session {
  constructor(
    readonly me: Me,
    private readonly onExpired: () => void,
  ) {}

  private async ask(path: string, options: RequestInit = {}): Promise<Response> {
    try {
      return await call(path, { ...options, headers: { ...options.headers, Authorization: `Bearer ${this.me.token}` } });
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) this.onExpired();
      throw error;
    }
  }

  orders = async (): Promise<Order[]> => (await this.ask("/orders")).json();
  conversations = async (): Promise<Conversation[]> => (await this.ask("/conversations")).json();
  messages = async (thread: string): Promise<Message[]> => (await this.ask(`/chat/${thread}/messages`)).json();
  cases = async (status: "open" | "closed"): Promise<Case[]> => (await this.ask(`/cases?status=${status}`)).json();
  case = async (id: string): Promise<CaseDetail> => (await this.ask(`/cases/${id}`)).json();
  file = async (id: string, signal: AbortSignal): Promise<Blob> => (await this.ask(`/files/${id}`, { signal })).blob();
  upload = async (file: File): Promise<FileInfo> => (await this.ask("/files", { method: "POST", body: file })).json();
  decide = async (thread: string, decision: "approve" | "reject"): Promise<void> => {
    await this.ask(`/approvals/${thread}`, json({ decision }));
  };
  reply = async (id: string, message: string): Promise<CaseDetail> =>
    (await this.ask(`/cases/${id}/reply`, json({ message }))).json();

  /** Sends a message and reports each step. Resolves to the conversation's id. */
  async send(question: string, files: string[], thread: string | null, onStep: (step: string) => void): Promise<string> {
    const response = await this.ask("/chat/stream", json({ question, files, thread_id: thread }));
    const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
    let text = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) throw new ApiError(0, "The connection dropped. Your message may have arrived, so check before sending it again.");
      const { events, rest } = readEvents(text + value);
      text = rest;
      for (const { event, data } of events) {
        if (event === "progress") onStep(String(data.message));
        if (event === "reply") return String(data.thread_id);
        if (event === "error") throw new ApiError(500, "Something went wrong on our side. Try sending that again.");
      }
    }
  }
}
