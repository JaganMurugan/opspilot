import json
from langchain_core.tools import tool

# Simulated enterprise databases (replaced by real DB/MCP adapters in later modules)
ORDERS_DB: dict[str, dict] = {
    "ORD-101": {
        "order_id": "ORD-101",
        "customer_id": "CUST-42",
        "status": "delivered",
        "amount_usd": 149.00,
        "days_since_delivery": 4,
        "refund_status": "none",
    },
    "ORD-102": {
        "order_id": "ORD-102",
        "customer_id": "CUST-42",
        "status": "delivered",
        "amount_usd": 1250.00,
        "days_since_delivery": 18,
        "refund_status": "pending_review",
    },
    "ORD-103": {
        "order_id": "ORD-103",
        "customer_id": "CUST-99",
        "status": "in_transit",
        "amount_usd": 89.50,
        "days_since_delivery": 0,
        "refund_status": "none",
    },
}

CUSTOMERS_DB: dict[str, dict] = {
    "CUST-42": {
        "customer_id": "CUST-42",
        "tier": "enterprise",
        "tenure_months": 26,
        "prior_refunds_90d": 0,
        "chargeback_history": False,
        "account_health": "good_standing",
    },
    "CUST-99": {
        "customer_id": "CUST-99",
        "tier": "standard",
        "tenure_months": 2,
        "prior_refunds_90d": 3,
        "chargeback_history": True,
        "account_health": "flagged_high_risk",
    },
}


@tool
def lookup_order(order_id: str) -> str:
    """Look up order details including customer_id, delivery status, amount_usd,
    days_since_delivery, and current refund_status by order_id (e.g., 'ORD-102')."""
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if not order:
        return json.dumps(
            {
                "found": False,
                "error": f"No order found with ID '{normalized_id}'.",
            }
        )
    return json.dumps({"found": True, "order": order})


@tool
def get_customer_history(customer_id: str) -> str:
    """Fetch a customer's account tier, tenure, 90-day refund count, chargeback history,
    and account health by customer_id (e.g., 'CUST-42')."""
    normalized_id = customer_id.strip().upper()
    customer = CUSTOMERS_DB.get(normalized_id)
    if not customer:
        return json.dumps(
            {
                "found": False,
                "error": f"No customer found with ID '{normalized_id}'.",
            }
        )
    return json.dumps({"found": True, "customer": customer})


INVESTIGATION_TOOLS = [lookup_order, get_customer_history]
