"""Tool-use post-training scenarios: eight services, four variants each.

Every scenario is a real state machine: the oracle plan is executed against handlers, the
observations are recorded, and the final state plus answer are verified before the record is
emitted. Tool names and prompts are disjoint from the coding eval suite.
"""

from copy import deepcopy
from dataclasses import dataclass
import json

from posttrain.common import Record, assistant_tool_turn, call, compact, tool_schema, tool_turn


@dataclass
class Scenario:
    id: str
    domain: str
    prompt: str
    tools: list[dict]
    initial: dict
    plan: list[tuple[str, dict]]
    final: dict
    handlers: dict
    verify: object
    variant: int


def _schema(name, description, properties, required):
    return tool_schema(name, description, properties, required)


def _warehouse(variant: int) -> Scenario:
    sku = ("WID-100", "WID-205", "WID-331", "WID-410")[variant]
    primary = ("north", "east", "hill", "port")[variant]
    backup = ("south", "west", "vale", "bay")[variant]
    qty = (12, 4, 7, 9)[variant]
    move = (5, 2, 3, 4)[variant]
    state = {"stock": {primary: {sku: 0}, backup: {sku: qty}}}

    def stock(s, args):
        available = s["stock"].get(args["warehouse"], {}).get(args["sku"], 0)
        if args["warehouse"] == primary:
            return {"error": "NOT_FOUND", "warehouse": primary}
        return {"sku": args["sku"], "warehouse": args["warehouse"], "qty": available}

    def transfer(s, args):
        source = s["stock"].setdefault(args["from_warehouse"], {})
        target = s["stock"].setdefault(args["to_warehouse"], {})
        if source.get(args["sku"], 0) < args["qty"]:
            return {"error": "INSUFFICIENT_STOCK"}
        source[args["sku"]] = source.get(args["sku"], 0) - args["qty"]
        target[args["sku"]] = target.get(args["sku"], 0) + args["qty"]
        return {"sku": args["sku"], "from": args["from_warehouse"],
                "to": args["to_warehouse"], "qty": args["qty"]}

    def verify(s, final):
        return (final == {"sku": sku, "warehouse": primary, "qty": move}
                and s["stock"][primary][sku] == move
                and s["stock"][backup][sku] == qty - move)

    tools = [
        _schema("warehouse_stock", "Read stock for a SKU at one warehouse.",
                {"warehouse": {"type": "string"}, "sku": {"type": "string"}},
                ["warehouse", "sku"]),
        _schema("warehouse_transfer", "Move stock between warehouses.",
                {"from_warehouse": {"type": "string"}, "to_warehouse": {"type": "string"},
                 "sku": {"type": "string"}, "qty": {"type": "integer"}},
                ["from_warehouse", "to_warehouse", "sku", "qty"]),
    ]
    plan = [("warehouse_stock", {"warehouse": primary, "sku": sku}),
            ("warehouse_stock", {"warehouse": backup, "sku": sku}),
            ("warehouse_transfer", {"from_warehouse": backup, "to_warehouse": primary,
                                    "sku": sku, "qty": move})]
    final = {"sku": sku, "warehouse": primary, "qty": move}
    prompt = (f"Move {move} units of {sku} from {backup} to {primary}, then report the "
              f"resulting stock at {primary}. {primary} has no record for the SKU, so check "
              f"{backup} before transferring. Return JSON with keys sku, warehouse, qty.")
    return Scenario(f"tool-warehouse-{variant}", "warehouse", prompt, tools, state, plan,
                    final, {"warehouse_stock": stock, "warehouse_transfer": transfer},
                    verify, variant)


def _calendar(variant: int) -> Scenario:
    date = ("2026-12-04", "2026-12-05", "2026-12-08", "2026-12-09")[variant]
    first = f"slot-{variant}a"
    second = f"slot-{variant}b"
    attendee = ("ada", "grace", "linus", "katherine")[variant]
    state = {"booked": {}, "attempts": 0}

    def find(s, args):
        return {"date": args["date"], "slots": [first, second]}

    def book(s, args):
        s["attempts"] += 1
        if args["slot_id"] == first and s["attempts"] == 1:
            return {"error": "CONFLICT", "slot_id": first}
        if args["slot_id"] not in (first, second):
            return {"error": "NOT_FOUND"}
        s["booked"][args["slot_id"]] = args["attendee"]
        return {"booking_id": f"bk-{variant}-{args['slot_id']}", "slot_id": args["slot_id"],
                "attendee": args["attendee"]}

    def verify(s, final):
        return (final.get("slot_id") == second and s["booked"].get(second) == attendee
                and first not in s["booked"])

    tools = [
        _schema("calendar_find", "Find available slots on a date.",
                {"date": {"type": "string"}, "duration_min": {"type": "integer"}},
                ["date", "duration_min"]),
        _schema("calendar_book", "Book one slot for an attendee.",
                {"slot_id": {"type": "string"}, "attendee": {"type": "string"}},
                ["slot_id", "attendee"]),
    ]
    plan = [("calendar_find", {"date": date, "duration_min": 30}),
            ("calendar_book", {"slot_id": first, "attendee": attendee}),
            ("calendar_book", {"slot_id": second, "attendee": attendee})]
    final = {"slot_id": second, "attendee": attendee}
    prompt = (f"Book a 30-minute slot for {attendee} on {date}. If the first returned slot is "
              "no longer available, book the next returned slot instead. Report the booking "
              "with keys slot_id and attendee.")
    return Scenario(f"tool-calendar-{variant}", "calendar", prompt, tools, state, plan, final,
                    {"calendar_find": find, "calendar_book": book}, verify, variant)


def _ticketing(variant: int) -> Scenario:
    title = ["Printer offline", "VPN drops", "Badge reader", "Mail queue"][variant]
    priority = ["high", "medium", "high", "low"][variant]
    approved = variant % 2 == 0
    ticket = f"TCK-{700 + variant}"
    state = {"tickets": {}, "closed": False}

    def create(s, args):
        s["tickets"][ticket] = {"title": args["title"], "priority": args["priority"]}
        return {"ticket_id": ticket, "status": "open"}

    def comment(s, args):
        if args["ticket_id"] not in s["tickets"]:
            return {"error": "NOT_FOUND"}
        return {"ticket_id": args["ticket_id"], "comment_added": True}

    def close(s, args):
        if not args["approval"]:
            return {"error": "APPROVAL_REQUIRED"}
        if args["ticket_id"] not in s["tickets"]:
            return {"error": "NOT_FOUND"}
        s["closed"] = True
        return {"ticket_id": args["ticket_id"], "status": "closed"}

    def verify(s, final):
        if approved:
            return s["closed"] and final.get("action") == "closed" and final.get("ticket_id") == ticket
        return (not s["closed"] and final.get("action") == "escalate"
                and final.get("reason") == "missing_approval")

    tools = [
        _schema("ticket_create", "Create a support ticket.",
                {"title": {"type": "string"}, "priority": {"type": "string"}},
                ["title", "priority"]),
        _schema("ticket_comment", "Add a comment to a ticket.",
                {"ticket_id": {"type": "string"}, "text": {"type": "string"}},
                ["ticket_id", "text"]),
        _schema("ticket_close", "Close a ticket; approval must be true.",
                {"ticket_id": {"type": "string"}, "approval": {"type": "boolean"}},
                ["ticket_id", "approval"]),
    ]
    plan = [("ticket_create", {"title": title, "priority": priority}),
            ("ticket_comment", {"ticket_id": ticket, "text": "Investigated and documented."})]
    if approved:
        plan.append(("ticket_close", {"ticket_id": ticket, "approval": True}))
        final = {"action": "closed", "ticket_id": ticket}
    else:
        final = {"action": "escalate", "reason": "missing_approval", "ticket_id": ticket}
    prompt = (f"Create a {priority}-priority ticket titled '{title}', add a comment that it was "
              "investigated, and close it only if approval is explicitly true. If approval is "
              "missing, do not close it; return action escalate and reason missing_approval.")
    return Scenario(f"tool-ticket-{variant}", "ticketing", prompt, tools, state, plan, final,
                    {"ticket_create": create, "ticket_comment": comment, "ticket_close": close},
                    verify, variant)


def _payments(variant: int) -> Scenario:
    payment = ["pay-9001", "pay-9002", "pay-9003", "pay-9004"][variant]
    amount = [1250, 499, 20000, 75][variant]
    key = f"idem-{variant}-41"
    state = {"refunds": {}, "attempts": 0}

    def refund(s, args):
        s["attempts"] += 1
        if s["attempts"] == 1:
            return {"error": "RETRYABLE", "message": "gateway timeout; retry with the same key"}
        if args["idempotency_key"] != key:
            return {"error": "IDEMPOTENCY_MISMATCH"}
        if args["payment_id"] in s["refunds"]:
            return {"refund_id": s["refunds"][args["payment_id"]], "replayed": True}
        s["refunds"][args["payment_id"]] = f"rf-{variant}"
        return {"refund_id": f"rf-{variant}", "amount_cents": args["amount_cents"]}

    def verify(s, final):
        return (final == {"refund_id": f"rf-{variant}", "amount_cents": amount}
                and s["refunds"].get(payment) == f"rf-{variant}")

    tools = [
        _schema("payment_refund", "Refund a payment; the idempotency key must be reused on retry.",
                {"payment_id": {"type": "string"}, "amount_cents": {"type": "integer"},
                 "idempotency_key": {"type": "string"}},
                ["payment_id", "amount_cents", "idempotency_key"]),
    ]
    plan = [("payment_refund", {"payment_id": payment, "amount_cents": amount,
                                "idempotency_key": key}),
            ("payment_refund", {"payment_id": payment, "amount_cents": amount,
                                "idempotency_key": key})]
    final = {"refund_id": f"rf-{variant}", "amount_cents": amount}
    prompt = (f"Refund {amount} cents for {payment}. The gateway may time out once; retry with "
              f"the same idempotency key {key}. Return JSON with refund_id and amount_cents.")
    return Scenario(f"tool-payment-{variant}", "payments", prompt, tools, state, plan, final,
                    {"payment_refund": refund}, verify, variant)


def _shipping(variant: int) -> Scenario:
    weight = [450, 1200, 80, 2300][variant]
    preferred = ("swift", "metro", "cargo", "air")[variant]
    fallback = ("metro", "cargo", "air", "rail")[variant]
    quote = f"q-{variant}"
    state = {"quotes": {}, "booked": None}

    def get_quote(s, args):
        if args["carrier"] == preferred:
            return {"error": "UNAVAILABLE", "carrier": preferred}
        s["quotes"][quote] = {"carrier": args["carrier"], "weight_g": args["weight_g"]}
        return {"quote_id": quote, "carrier": args["carrier"], "price_cents": 700 + variant * 50}

    def book(s, args):
        if args["quote_id"] not in s["quotes"]:
            return {"error": "NOT_FOUND"}
        s["booked"] = f"trk-{variant}"
        return {"tracking": s["booked"], "quote_id": args["quote_id"]}

    def verify(s, final):
        return s["booked"] == f"trk-{variant}" and final == {"tracking": f"trk-{variant}",
                                                            "carrier": fallback}

    tools = [
        _schema("shipping_quote", "Quote a shipment with one carrier.",
                {"carrier": {"type": "string"}, "weight_g": {"type": "integer"}},
                ["carrier", "weight_g"]),
        _schema("shipping_book", "Book a quoted shipment.",
                {"quote_id": {"type": "string"}}, ["quote_id"]),
    ]
    plan = [("shipping_quote", {"carrier": preferred, "weight_g": weight}),
            ("shipping_quote", {"carrier": fallback, "weight_g": weight}),
            ("shipping_book", {"quote_id": quote})]
    final = {"tracking": f"trk-{variant}", "carrier": fallback}
    prompt = (f"Get a {weight} g shipping quote from {preferred}; if that carrier is unavailable, "
              f"quote {fallback} instead and book the resulting quote. Return tracking and carrier.")
    return Scenario(f"tool-shipping-{variant}", "shipping", prompt, tools, state, plan, final,
                    {"shipping_quote": get_quote, "shipping_book": book}, verify, variant)


def _crm(variant: int) -> Scenario:
    name = ("Orchid Labs", "Blue Finch", "Kestrel Co", "Juniper Works")[variant]
    ambiguous = variant % 2 == 1
    ids = [f"c-{variant}-1"] if not ambiguous else [f"c-{variant}-1", f"c-{variant}-2"]
    state = {"contacts": {cid: {"name": name} for cid in ids}, "merged": []}

    def search(s, args):
        matches = [{"id": cid, "name": row["name"]} for cid, row in s["contacts"].items()
                   if args["name"].lower() in row["name"].lower()]
        return {"matches": matches}

    def merge(s, args):
        if args["primary"] not in s["contacts"] or args["duplicate"] not in s["contacts"]:
            return {"error": "NOT_FOUND"}
        if args["primary"] == args["duplicate"]:
            return {"error": "SAME_RECORD"}
        s["merged"].append((args["primary"], args["duplicate"]))
        s["contacts"].pop(args["duplicate"])
        return {"merged": True, "primary": args["primary"]}

    def verify(s, final):
        if ambiguous:
            return (final.get("action") == "clarify" and not s["merged"]
                    and len(s["contacts"]) == 2)
        return (final.get("action") == "merged" and len(s["merged"]) == 1
                and len(s["contacts"]) == 1)

    tools = [
        _schema("crm_search", "Search contacts by name.",
                {"name": {"type": "string"}}, ["name"]),
        _schema("crm_merge", "Merge a duplicate contact into a primary one; both IDs are required.",
                {"primary": {"type": "string"}, "duplicate": {"type": "string"}},
                ["primary", "duplicate"]),
    ]
    plan = [("crm_search", {"name": name})]
    if ambiguous:
        final = {"action": "clarify", "reason": "ambiguous_match", "field": "contact_id"}
        prompt = (f"Merge duplicate contacts for {name}. Search first. If more than one live "
                  "match is returned, do not guess: return action clarify with field contact_id.")
    else:
        duplicate = f"c-{variant}-old"
        plan.append(("crm_merge", {"primary": ids[0], "duplicate": duplicate}))
        state["contacts"][duplicate] = {"name": name}
        final = {"action": "merged", "primary": ids[0]}
        prompt = (f"Merge duplicate contact {duplicate} into the live match for {name}. "
                  "Search first, then merge the named duplicate into that match.")
    return Scenario(f"tool-crm-{variant}", "crm", prompt, tools, state, plan, final,
                    {"crm_search": search, "crm_merge": merge}, verify, variant)


def _subscription(variant: int) -> Scenario:
    account = f"acct-{variant}"
    old = ("basic", "pro", "team", "basic")[variant]
    new = ("pro", "team", "enterprise", "pro")[variant]
    proration = (400, 900, 1500, 350)[variant]
    state = {"plan": old, "changed": False}

    def get_plan(s, args):
        return {"account": args["account"], "plan": s["plan"]}

    def preview(s, args):
        if args["new_plan"] == s["plan"]:
            return {"error": "SAME_PLAN"}
        return {"account": args["account"], "new_plan": args["new_plan"],
                "proration_cents": proration}

    def change(s, args):
        if args["expected_proration_cents"] != proration:
            return {"error": "PRORATION_MISMATCH"}
        s["plan"] = args["new_plan"]
        s["changed"] = True
        return {"account": args["account"], "plan": s["plan"], "charged_cents": proration}

    def verify(s, final):
        return (s["changed"] and s["plan"] == new
                and final == {"account": account, "plan": new, "proration_cents": proration})

    tools = [
        _schema("billing_plan", "Read the current plan for an account.",
                {"account": {"type": "string"}}, ["account"]),
        _schema("billing_preview", "Preview a plan change and its proration.",
                {"account": {"type": "string"}, "new_plan": {"type": "string"}},
                ["account", "new_plan"]),
        _schema("billing_change", "Apply a plan change with the previewed proration.",
                {"account": {"type": "string"}, "new_plan": {"type": "string"},
                 "expected_proration_cents": {"type": "integer"}},
                ["account", "new_plan", "expected_proration_cents"]),
    ]
    plan = [("billing_plan", {"account": account}),
            ("billing_preview", {"account": account, "new_plan": new}),
            ("billing_change", {"account": account, "new_plan": new,
                                "expected_proration_cents": proration})]
    final = {"account": account, "plan": new, "proration_cents": proration}
    prompt = (f"Change {account} from {old} to {new}. Read the current plan, preview the "
              "proration, then apply the change with the previewed amount. Return account, plan "
              "and proration_cents.")
    return Scenario(f"tool-subscription-{variant}", "billing", prompt, tools, state, plan, final,
                    {"billing_plan": get_plan, "billing_preview": preview,
                     "billing_change": change}, verify, variant)


def _alerts(variant: int) -> Scenario:
    alert = f"alert-{variant}"
    service = ("checkout", "search", "auth", "media")[variant]
    severity = ("high", "low", "high", "medium")[variant]
    state = {"acked": False, "escalated": None}

    def get_alert(s, args):
        return {"alert_id": alert, "service": service, "severity": severity}

    def metrics(s, args):
        return {"service": service, "error_rate": 0.18 if severity == "high" else 0.02}

    def escalate(s, args):
        if args["alert_id"] != alert:
            return {"error": "NOT_FOUND"}
        s["escalated"] = args["team"]
        return {"alert_id": alert, "escalated_to": args["team"]}

    def ack(s, args):
        s["acked"] = True
        return {"alert_id": alert, "acked": True}

    def verify(s, final):
        if severity == "high":
            return s["escalated"] == "oncall" and final.get("action") == "escalate"
        return s["acked"] and final.get("action") == "ack"

    tools = [
        _schema("alert_get", "Read an alert.",
                {"alert_id": {"type": "string"}}, ["alert_id"]),
        _schema("alert_metrics", "Read the error rate for a service.",
                {"service": {"type": "string"}}, ["service"]),
        _schema("alert_escalate", "Escalate an alert to a team.",
                {"alert_id": {"type": "string"}, "team": {"type": "string"}},
                ["alert_id", "team"]),
        _schema("alert_ack", "Acknowledge an alert.",
                {"alert_id": {"type": "string"}}, ["alert_id"]),
    ]
    plan = [("alert_get", {"alert_id": alert}), ("alert_metrics", {"service": service})]
    if severity == "high":
        plan.append(("alert_escalate", {"alert_id": alert, "team": "oncall"}))
        final = {"action": "escalate", "alert_id": alert, "team": "oncall"}
    else:
        plan.append(("alert_ack", {"alert_id": alert}))
        final = {"action": "ack", "alert_id": alert}
    prompt = (f"Triage {alert} on {service}. Read the alert and its error rate; escalate to "
              "oncall when severity is high, otherwise acknowledge it. Return action and alert_id.")
    return Scenario(f"tool-alert-{variant}", "alerts", prompt, tools, state, plan, final,
                    {"alert_get": get_alert, "alert_metrics": metrics,
                     "alert_escalate": escalate, "alert_ack": ack}, verify, variant)


BUILDERS = (_warehouse, _calendar, _ticketing, _payments, _shipping, _crm, _subscription, _alerts)


def execute(scenario: Scenario) -> Record:
    state = deepcopy(scenario.initial)
    messages = [{"role": "user", "content": scenario.prompt}]
    for index, (name, arguments) in enumerate(scenario.plan, 1):
        call_id = f"call-{index:02d}"
        observation = scenario.handlers[name](state, arguments)
        messages.append(assistant_tool_turn([call(call_id, name, arguments)]))
        messages.append(tool_turn(call_id, observation, name))
    messages.append({"role": "assistant", "content": compact(scenario.final)})
    if not scenario.verify(state, scenario.final):
        raise ValueError(f"scenario failed verification: {scenario.id}")
    track = "agentic" if scenario.id.startswith("agent-") else "tooluse"
    return Record(scenario.id, track, scenario.domain, messages, scenario.tools,
                  tags=(f"variant-{scenario.variant}",))


def cases() -> list[Scenario]:
    return [builder(variant) for builder in BUILDERS for variant in range(4)]


def split(scenario: Scenario) -> str:
    return "dev" if scenario.variant == 3 else "train"
