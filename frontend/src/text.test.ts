import { expect, test } from "vitest";
import { type Message, readEvents } from "./api";
import { hiddenLabel, money, openTicket, orderIn, refundState, when } from "./text";

const message = (id: string, more: Partial<Message> = {}): Message => ({
  message_id: id, role: "agent", body: "", status: "answered", ticket_id: null, refund_request_id: null, author: null, at: 0, files: [], ...more,
});
const waiting = (id: string) => message(id, { status: "needs_approval" });
const customer = (id: string, body = "") => message(id, { role: "customer", status: null, body });

test("a stream split in the middle of an event is put back together", () => {
  const whole = 'event: progress\ndata: {"message": "Reading"}\n\nevent: reply\ndata: {"thread_id": "t1"}\n\n';
  const first = readEvents(whole.slice(0, 60));
  expect(first.events).toEqual([{ event: "progress", data: { message: "Reading" } }]);
  expect(readEvents(first.rest + whole.slice(60)).events).toEqual([{ event: "reply", data: { thread_id: "t1" } }]);
});

test("a refund is waiting until the manager decides", () => {
  expect(refundState([customer("a"), message("b")])).toBeNull();
  expect(refundState([customer("a"), waiting("b")])).toEqual({ at: "b", state: "waiting" });
  // Asking again while it waits shows it once, under the newest reply.
  expect(refundState([waiting("b"), customer("c"), waiting("d")])).toEqual({ at: "d", state: "waiting" });
  expect(refundState([waiting("b"), message("c", { refund_request_id: "RFD-0001" })])).toEqual({ at: "c", state: "approved" });
  expect(refundState([waiting("b"), message("c"), customer("d"), message("e")])).toEqual({ at: "c", state: "rejected" });
});

test("a ticket is open until staff reply", () => {
  const asked = [message("a", { ticket_id: "TKT-0001" })];
  expect(openTicket(asked)).toBe(true);
  expect(openTicket([...asked, message("b", { role: "staff" })])).toBe(false);
  expect(openTicket([])).toBe(false);
});

test("words for values", () => {
  expect(money(38990)).toBe("₹38,990");
  expect(hiddenLabel("PHONE_NUMBER")).toBe("phone number hidden");
  expect(orderIn([customer("a", "About ORD-10004"), customer("b", "and ORD-10008")])).toBe("ORD-10008");
  expect(when(1000, 1_000_000 + 5 * 60_000)).toBe("5 min ago");
});
