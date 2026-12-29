/** Turning values into words. */
import type { Case, FileInfo, Message, Order } from "./api";

const rupee = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 0 });
export const money = (amount: number) => rupee.format(amount);
export const total = (order: Order) => order.items.reduce((sum, item) => sum + item.price, 0);

const day = new Intl.DateTimeFormat("en-IN", { day: "numeric", month: "short" });
const clock = new Intl.DateTimeFormat("en-IN", { hour: "numeric", minute: "2-digit" });
export const date = (iso: string) => day.format(new Date(`${iso}T00:00:00`));

export function when(seconds: number, now = Date.now()): string {
  const then = new Date(seconds * 1000);
  const minutes = Math.floor((now - then.getTime()) / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  return then.toDateString() === new Date(now).toDateString() ? clock.format(then) : `${day.format(then)}, ${clock.format(then)}`;
}

const words = (s: string) => s.replaceAll("_", " ");
export const sentence = (s: string) => words(s).replace(/^./, (c) => c.toUpperCase());
const PAID: Record<string, string> = { upi: "UPI", cod: "Cash on delivery", card: "Card" };
export const paidBy = (method: string) => PAID[method] ?? sentence(method);

const KINDS = { photo: "Photo", video: "Video", document: "PDF" } as const;
export const fileName = (file: Pick<FileInfo, "kind">) => KINDS[file.kind];

export const caseTitle = (c: Case) => (c.kind === "refund" ? `Refund of ${money(c.amount ?? 0)}` : `Ticket ${c.ref ?? ""}`.trim());

const HIDDEN: Record<string, string> = {
  PERSON: "name",
  LOCATION: "place",
  EMAIL_ADDRESS: "email",
  IN_AADHAAR: "Aadhaar number",
  IN_PAN: "PAN",
  UPI_ID: "UPI ID",
  IFSC_CODE: "IFSC code",
};
/** "PHONE_NUMBER" -> "phone number hidden" */
export const hiddenLabel = (type: string) => `${HIDDEN[type] ?? words(type.replace(/^IN_/, "")).toLowerCase()} hidden`;

/** The order a chat is about: the last one anybody named. */
export const orderIn = (messages: Message[]) => messages.flatMap((m) => m.body.match(/ORD-\d+/g) ?? []).at(-1) ?? null;

/** Where the newest refund request in a chat stands, and which message to show it under. */
export function refundState(messages: Message[]): { at: string; state: "waiting" | "approved" | "rejected" } | null {
  const asked = messages.findLastIndex((m) => m.status === "needs_approval");
  if (asked < 0) return null;
  const decision = messages.slice(asked + 1).find((m) => m.role === "agent" && m.status === "answered");
  const shown = decision ?? messages[asked]!;
  return { at: shown.message_id, state: !decision ? "waiting" : decision.refund_request_id ? "approved" : "rejected" };
}

/** Tickets nobody has replied to since. */
export const openTicket = (messages: Message[]) => {
  const at = messages.findLastIndex((m) => m.ticket_id);
  return at >= 0 && !messages.slice(at).some((m) => m.role === "staff");
};
