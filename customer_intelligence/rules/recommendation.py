import pandas as pd

PERSONA_STRATEGIES = {
    "Dormant Customers": dict(
        objective="Win back customers who stopped transacting months ago, before they leave with their balance",
        strategy="Outbound win-back: find out why they stopped, resolve past complaints, then offer a reason to use the account again; only for customers with a balance",
        offer="Reactivation bonus on first transactions, fee waiver, better savings rate if the balance stays",
        channel="Phone call for P1; email + SMS for the rest (app logins are too rare for in-app messages)",
        kpi="Re-activation rate (a transaction within 60 days), balance retained",
    ),
    "Declining Customers": dict(
        objective="Stop the decline while the customer still uses the account",
        strategy="Early-warning call or message when activity falls: fix open complaints and failed payments first, then make an offer; no cross-selling until the complaint is closed",
        offer="Fee refund after a service failure, salary-switch bonus, savings rate bonus for customers with a balance",
        channel="RM call for P1; in-app message and email for the rest",
        kpi="Transactions vs. previous quarter, complaint resolution time, churn rate",
    ),
    "Mainstream Active Customers": dict(
        objective="Find and keep the at-risk customers inside a large, mostly healthy base",
        strategy="Target by churn score, not by segment: early-warning trigger on falling transactions, fast complaint resolution, second product for single-product customers, life-stage offers for ages 41-60",
        offer="Savings rate bonus, salary-switch bonus, bundled second product",
        channel="In-app personalised offers; RM call for P1",
        kpi="Churn rate, products per customer, CSAT, transactions vs. previous quarter",
    ),
    "Engaged Core Customers": dict(
        objective="Protect the most active customers, who have the highest average lifetime value",
        strategy="Loyalty benefits that grow with balance and products; fast complaint resolution; personal contact as soon as risk rises",
        offer="Loyalty tier, preferential savings rate, fee-free premium features",
        channel="In-app personalised offers; RM call for P1",
        kpi="Churn rate, balance retained, CSAT",
    ),
    "Light-use Customers": dict(
        objective="Deepen the relationship of customers with low but steady usage",
        strategy="Second-product journey (savings account or card) for single-product customers, salary transfer, usage nudges; service recovery for complainers",
        offer="Bundled second product, salary-transfer bonus, cashback on card spend",
        channel="In-app and email; RM call only for P1",
        kpi="Products per customer, transactions per month, churn rate",
    ),
    "App-only Browsers": dict(
        objective="Convert app visits into transactions",
        strategy="In-app nudges at login, card and payments activation",
        offer="Cashback on first payments made in-app",
        channel="Push notifications, in-app cards",
        kpi="Transactions per month, card take-up",
    ),
    "Offline Transactors": dict(
        objective="Move branch/ATM-heavy customers to digital channels",
        strategy="Assisted digital onboarding, app tutorials at branch",
        offer="Fee waiver for digital transactions",
        channel="Branch staff + SMS",
        kpi="Mobile transaction share, logins per month",
    ),
}

PRIORITY_ACTIONS = {
    "P1 - Save now": "Personal outreach within 7 days by relationship manager + tailored incentive",
    "P2 - Save efficiently": "Targeted digital retention offer; escalate to call if no response",
    "P3 - Nurture": "Include in loyalty/engagement journeys; monitor risk monthly",
    "P4 - Low touch": "Standard communications only",
}

OFFERS_WITHOUT_NEW_PRODUCT = {
    "Mainstream Active Customers": "Savings rate bonus, salary-switch bonus",
    "Light-use Customers": "Salary-transfer bonus, cashback on card spend",
}
PRODUCT_REVIEW = "Review of current products, no new product"
COMPLAINT_FIRST = "Resolve the open complaint first"


def _strategy(persona: str) -> dict:
    base = persona.rstrip("0123456789 ")
    return PERSONA_STRATEGIES.get(base, {})


def _offer(persona: str, products: int, open_complaint: bool) -> str:
    offer = _strategy(persona).get("offer", "")
    if products >= 2:
        offer = OFFERS_WITHOUT_NEW_PRODUCT.get(persona.rstrip("0123456789 "), offer)
    if products >= 3:
        offer = f"{PRODUCT_REVIEW}; {offer}"
    return f"After the complaint is closed: {offer}" if open_complaint else offer


def add_recommended_action(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    open_complaint = out["unresolved_complaints_12m"] > 0
    action = out["priority"].map(PRIORITY_ACTIONS)
    out["recommended_action"] = action.mask(open_complaint, COMPLAINT_FIRST + ". " + action)
    out["recommended_offer"] = [_offer(*row) for row in zip(out["persona"], out["products_number"], open_complaint)]
    out["recommended_channel"] = out["persona"].map(lambda p: _strategy(p).get("channel", ""))
    return out


def segment_recommendations(profiles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, p in profiles.iterrows():
        s = _strategy(p["persona"])
        rows.append({
            "segment_id": p["segment_id"],
            "persona": p["persona"],
            "customers": p["customers"],
            "predicted_churn_rate": p["predicted_churn_rate"],
            "avg_clv": p["avg_clv"],
            "share_of_value_loss": p["share_of_value_loss"],
            "high_priority_customers": p["high_priority_customers"],
            **s,
        })
    return pd.DataFrame(rows)
