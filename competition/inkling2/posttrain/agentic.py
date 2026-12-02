"""Agentic post-training scenarios: six multi-step operations, four variants each.

These are longer than the tool-use dialogs: each plan inspects state, performs a bounded set
of changes, and verifies the result. The final answer is accepted only when the state
machine's invariants hold.
"""

from posttrain.tooluse import Scenario, execute
from posttrain.common import tool_schema


def _schema(name, description, properties, required):
    return tool_schema(name, description, properties, required)


def _inventory(variant: int) -> Scenario:
    zone = ("A", "B", "C", "D")[variant]
    bins = [f"{zone}-01", f"{zone}-02", f"{zone}-03"]
    delta = [(-2, 0), (3, -1), (-4, 2), (1, 1)][variant]
    state = {"bins": {bins[0]: {"system": 10, "physical": 10}, bins[1]: {"system": 7, "physical": 7},
                      bins[2]: {"system": 4, "physical": 4}},
             "adjusted": []}
    state["bins"][bins[0]]["physical"] += delta[0]
    state["bins"][bins[1]]["physical"] += delta[1]

    def list_bins(s, args):
        return {"zone": args["zone"], "bins": [b for b in s["bins"] if b.startswith(args["zone"])]}

    def count_bin(s, args):
        row = s["bins"].get(args["bin_id"])
        if row is None:
            return {"error": "NOT_FOUND"}
        return {"bin_id": args["bin_id"], "system": row["system"], "physical": row["physical"]}

    def adjust(s, args):
        row = s["bins"].get(args["bin_id"])
        if row is None:
            return {"error": "NOT_FOUND"}
        row["system"] += args["delta"]
        s["adjusted"].append({"bin_id": args["bin_id"], "delta": args["delta"]})
        return {"bin_id": args["bin_id"], "system": row["system"]}

    def verify_bin(s, args):
        row = s["bins"].get(args["bin_id"])
        if row is None:
            return {"error": "NOT_FOUND"}
        return {"bin_id": args["bin_id"], "matched": row["system"] == row["physical"]}

    def verify(s, final):
        return (all(row["system"] == row["physical"] for row in s["bins"].values())
                and final.get("zone") == zone and final.get("verified") is True)

    tools = [
        _schema("bin_list", "List bins in a zone.", {"zone": {"type": "string"}}, ["zone"]),
        _schema("bin_count", "Read system and physical counts for a bin.",
                {"bin_id": {"type": "string"}}, ["bin_id"]),
        _schema("bin_adjust", "Adjust the system count by a signed delta.",
                {"bin_id": {"type": "string"}, "delta": {"type": "integer"},
                 "reason": {"type": "string"}}, ["bin_id", "delta", "reason"]),
        _schema("bin_verify", "Check whether a bin's counts match.",
                {"bin_id": {"type": "string"}}, ["bin_id"]),
    ]
    plan = [("bin_list", {"zone": zone})]
    for bin_id in bins[:2]:
        plan.append(("bin_count", {"bin_id": bin_id}))
    for bin_id, change in zip(bins[:2], delta):
        if change:
            plan.append(("bin_adjust", {"bin_id": bin_id, "delta": change,
                                        "reason": "cycle count reconciliation"}))
    plan.append(("bin_verify", {"bin_id": bins[0]}))
    final = {"zone": zone, "adjusted": len([d for d in delta if d]), "verified": True}
    prompt = (f"Reconcile zone {zone}: list its bins, compare system and physical counts, "
              "adjust every mismatch to the physical count, then verify the first bin. Return "
              "zone, adjusted and verified.")
    return Scenario(f"agent-inventory-{variant}", "inventory", prompt, tools, state, plan,
                    final, {"bin_list": list_bins, "bin_count": count_bin,
                            "bin_adjust": adjust, "bin_verify": verify_bin}, verify, variant)


def _migration(variant: int) -> Scenario:
    table = ("orders", "events", "users", "invoices")[variant]
    records = [f"{table}-{i}" for i in range(5 + variant)]
    state = {"source": records, "target": [], "batches": 0}

    def inspect(s, args):
        return {"table": args["table"], "rows": len(s["source"]),
                "columns": ["id", "payload"]}

    def copy(s, args):
        if args["offset"] < 0 or args["limit"] < 1:
            return {"error": "INVALID_ARGUMENT"}
        chunk = s["source"][args["offset"]:args["offset"] + args["limit"]]
        s["target"].extend(chunk)
        s["batches"] += 1
        return {"copied": len(chunk), "offset": args["offset"]}

    def verify_target(s, args):
        return {"table": args["table"], "source_rows": len(s["source"]),
                "target_rows": len(s["target"]), "matched": s["source"] == s["target"]}

    def verify(s, final):
        return (s["source"] == s["target"] and s["batches"] >= 2
                and final.get("rows") == len(records) and final.get("matched") is True)

    tools = [
        _schema("source_inspect", "Inspect the source table.",
                {"table": {"type": "string"}}, ["table"]),
        _schema("copy_batch", "Copy a contiguous batch from source to target.",
                {"table": {"type": "string"}, "offset": {"type": "integer"},
                 "limit": {"type": "integer"}}, ["table", "offset", "limit"]),
        _schema("target_verify", "Compare source and target row counts and order.",
                {"table": {"type": "string"}}, ["table"]),
    ]
    plan = [("source_inspect", {"table": table}),
            ("copy_batch", {"table": table, "offset": 0, "limit": 3}),
            ("copy_batch", {"table": table, "offset": 3, "limit": len(records)})]
    plan.append(("target_verify", {"table": table}))
    final = {"table": table, "rows": len(records), "matched": True}
    prompt = (f"Migrate {table} from source to target in at least two batches, then verify that "
              "the target matches the source exactly. Return table, rows and matched.")
    return Scenario(f"agent-migration-{variant}", "migration", prompt, tools, state, plan,
                    final, {"source_inspect": inspect, "copy_batch": copy,
                            "target_verify": verify_target}, verify, variant)


def _incident(variant: int) -> Scenario:
    service = ("checkout", "search", "auth", "media")[variant]
    error_rate = (0.21, 0.08, 0.33, 0.04)[variant]
    mitigation = ("restart", "rollback", "restart", "rollback")[variant]
    state = {"deployed": "v41", "healthy": False, "mitigation": None}

    def metrics(s, args):
        return {"service": service, "error_rate": error_rate, "window": "5m"}

    def logs(s, args):
        return {"service": service, "lines": ["timeout waiting for db", "retry budget exhausted"]}

    def mitigate(s, args):
        if args["action"] not in ("restart", "rollback"):
            return {"error": "INVALID_ACTION"}
        s["mitigation"] = args["action"]
        s["healthy"] = True
        if args["action"] == "rollback":
            s["deployed"] = "v40"
        return {"service": service, "action": args["action"], "applied": True}

    def health(s, args):
        return {"service": service, "healthy": s["healthy"], "deployed": s["deployed"]}

    def verify(s, final):
        return (s["healthy"] and s["mitigation"] == mitigation
                and final.get("healthy") is True and final.get("action") == mitigation)

    tools = [
        _schema("metrics_query", "Read a service error rate.",
                {"service": {"type": "string"}, "window": {"type": "string"}},
                ["service", "window"]),
        _schema("logs_query", "Read recent error logs.",
                {"service": {"type": "string"}}, ["service"]),
        _schema("incident_mitigate", "Apply restart or rollback.",
                {"service": {"type": "string"}, "action": {"type": "string"}},
                ["service", "action"]),
        _schema("service_health", "Read service health and deployed version.",
                {"service": {"type": "string"}}, ["service"]),
    ]
    plan = [("metrics_query", {"service": service, "window": "5m"}),
            ("logs_query", {"service": service}),
            ("incident_mitigate", {"service": service, "action": mitigation}),
            ("service_health", {"service": service})]
    final = {"service": service, "action": mitigation, "healthy": True}
    prompt = (f"Triage the {service} incident: read its error rate and logs, apply the approved "
              f"mitigation ({mitigation}), then verify health. Return service, action and healthy.")
    return Scenario(f"agent-incident-{variant}", "incident", prompt, tools, state, plan, final,
                    {"metrics_query": metrics, "logs_query": logs,
                     "incident_mitigate": mitigate, "service_health": health}, verify, variant)


def _fulfillment(variant: int) -> Scenario:
    order = f"ord-{variant}-77"
    sku = ("KIT-1", "KIT-2", "KIT-3", "KIT-4")[variant]
    qty = (2, 1, 3, 2)[variant]
    state = {"stock": {sku: qty + 2}, "reserved": 0, "tracking": None, "notified": False}

    def check(s, args):
        return {"sku": args["sku"], "available": s["stock"].get(args["sku"], 0)}

    def reserve(s, args):
        if s["stock"].get(args["sku"], 0) < args["qty"]:
            return {"error": "INSUFFICIENT_STOCK"}
        s["stock"][args["sku"]] -= args["qty"]
        s["reserved"] += args["qty"]
        return {"sku": args["sku"], "reserved": args["qty"]}

    def ship(s, args):
        if s["reserved"] < qty:
            return {"error": "NOT_RESERVED"}
        s["tracking"] = f"trk-{variant}-9"
        return {"order": args["order"], "tracking": s["tracking"]}

    def notify(s, args):
        s["notified"] = True
        return {"order": args["order"], "sent": True}

    def verify(s, final):
        return (s["reserved"] == qty and s["tracking"] is not None and s["notified"]
                and final.get("tracking") == s["tracking"])

    tools = [
        _schema("stock_check", "Read available stock for a SKU.",
                {"sku": {"type": "string"}}, ["sku"]),
        _schema("stock_reserve", "Reserve stock for an order.",
                {"sku": {"type": "string"}, "qty": {"type": "integer"}}, ["sku", "qty"]),
        _schema("shipment_create", "Create a shipment for a reserved order.",
                {"order": {"type": "string"}, "carrier": {"type": "string"}},
                ["order", "carrier"]),
        _schema("customer_notify", "Notify the customer with the tracking number.",
                {"order": {"type": "string"}, "message": {"type": "string"}},
                ["order", "message"]),
    ]
    plan = [("stock_check", {"sku": sku}),
            ("stock_reserve", {"sku": sku, "qty": qty}),
            ("shipment_create", {"order": order, "carrier": "swift"}),
            ("customer_notify", {"order": order, "message": "shipped"})]
    final = {"order": order, "tracking": f"trk-{variant}-9", "notified": True}
    prompt = (f"Fulfil {order}: check stock for {sku}, reserve {qty}, create the shipment, and "
              "notify the customer. Return order, tracking and notified.")
    return Scenario(f"agent-fulfillment-{variant}", "fulfillment", prompt, tools, state, plan,
                    final, {"stock_check": check, "stock_reserve": reserve,
                            "shipment_create": ship, "customer_notify": notify}, verify, variant)


def _access(variant: int) -> Scenario:
    team = ("payments", "platform", "support", "data")[variant]
    stale = [f"u-{variant}-1", f"u-{variant}-2"]
    active = f"u-{variant}-3"
    state = {"users": {stale[0]: 120, stale[1]: 95, active: 3}, "revoked": []}

    def list_users(s, args):
        return {"team": args["team"], "users": list(s["users"])}

    def last_login(s, args):
        if args["user_id"] not in s["users"]:
            return {"error": "NOT_FOUND"}
        return {"user_id": args["user_id"], "days": s["users"][args["user_id"]]}

    def revoke(s, args):
        if args["user_id"] not in s["users"]:
            return {"error": "NOT_FOUND"}
        s["revoked"].append(args["user_id"])
        s["users"].pop(args["user_id"])
        return {"user_id": args["user_id"], "revoked": True}

    def verify_access(s, args):
        return {"team": args["team"], "remaining": list(s["users"])}

    def verify(s, final):
        return (sorted(s["revoked"]) == sorted(stale) and final.get("revoked") == sorted(stale)
                and final.get("remaining") == 1)

    tools = [
        _schema("user_list", "List users on a team.", {"team": {"type": "string"}}, ["team"]),
        _schema("login_get", "Read days since a user's last login.",
                {"user_id": {"type": "string"}}, ["user_id"]),
        _schema("access_revoke", "Revoke a user's access.",
                {"user_id": {"type": "string"}}, ["user_id"]),
        _schema("access_verify", "List remaining users on a team.",
                {"team": {"type": "string"}}, ["team"]),
    ]
    plan = [("user_list", {"team": team})]
    for user in stale:
        plan.append(("login_get", {"user_id": user}))
    for user in stale:
        plan.append(("access_revoke", {"user_id": user}))
    plan.append(("access_verify", {"team": team}))
    final = {"team": team, "revoked": sorted(stale), "remaining": 1}
    prompt = (f"Review {team} access: revoke users inactive for more than 90 days, keep the rest, "
              "and verify the remaining list. Return team, revoked and remaining.")
    return Scenario(f"agent-access-{variant}", "access", prompt, tools, state, plan, final,
                    {"user_list": list_users, "login_get": last_login,
                     "access_revoke": revoke, "access_verify": verify_access}, verify, variant)


def _deploy(variant: int) -> Scenario:
    service = ("billing-api", "search-api", "auth-api", "media-api")[variant]
    state = {"built": False, "tests": 0, "deployed": None, "healthy": False}

    def build(s, args):
        s["built"] = True
        return {"service": service, "built": True, "artifact": f"{service}-{variant}"}

    def test(s, args):
        s["tests"] += 1
        if s["tests"] == 1:
            return {"error": "FLAKY", "message": "one test timed out; retry"}
        return {"service": service, "passed": True}

    def deploy(s, args):
        if not s["built"]:
            return {"error": "NOT_BUILT"}
        s["deployed"] = f"v{variant + 50}"
        s["healthy"] = True
        return {"service": service, "deployed": s["deployed"]}

    def health(s, args):
        return {"service": service, "healthy": s["healthy"], "deployed": s["deployed"]}

    def verify(s, final):
        return (s["deployed"] == f"v{variant + 50}" and s["healthy"]
                and final.get("deployed") == s["deployed"] and final.get("healthy") is True)

    tools = [
        _schema("build_run", "Build a service.", {"service": {"type": "string"}}, ["service"]),
        _schema("test_run", "Run the service test suite.", {"service": {"type": "string"}},
                ["service"]),
        _schema("deploy_run", "Deploy the built service.", {"service": {"type": "string"}},
                ["service"]),
        _schema("health_check", "Read deployment health.", {"service": {"type": "string"}},
                ["service"]),
    ]
    plan = [("build_run", {"service": service}), ("test_run", {"service": service}),
            ("test_run", {"service": service}), ("deploy_run", {"service": service}),
            ("health_check", {"service": service})]
    final = {"service": service, "deployed": f"v{variant + 50}", "healthy": True}
    prompt = (f"Deploy {service}: build, run the tests (retry once on a flaky failure), deploy, "
              "and verify health. Return service, deployed and healthy.")
    return Scenario(f"agent-deploy-{variant}", "deploy", prompt, tools, state, plan, final,
                    {"build_run": build, "test_run": test, "deploy_run": deploy,
                     "health_check": health}, verify, variant)


BUILDERS = (_inventory, _migration, _incident, _fulfillment, _access, _deploy)


def cases() -> list[Scenario]:
    return [builder(variant) for builder in BUILDERS for variant in range(4)]


def records() -> list:
    return [execute(scenario) for scenario in cases()]


def split(scenario: Scenario) -> str:
    return "dev" if scenario.variant == 3 else "train"
