import pandas as pd

PERSONA_STRATEGIES = {
    "Affluent Savers": dict(
        objective="Protect deposit base (largest balances, highest NII)",
        strategy="Dedicated relationship manager, rate-review on savings, wealth/investment products",
        offer="Loyalty savings rate bonus, premium card upgrade, free financial-planning session",
        channel="Relationship manager call + secure in-app message",
        kpi="Balance retained, net cashflow, products per customer",
    ),
    "Prosperous Professionals": dict(
        objective="Capture salary flows and deepen share of wallet",
        strategy="Salary-domiciliation incentives, investment & insurance cross-sell, premium tier",
        offer="Cash bonus for salary switch, fee-free FX, premium account trial",
        channel="Personalised in-app offer + RM follow-up for top CLV",
        kpi="Salary inflow captured, products per customer, CLV",
    ),
    "Loyal Card-holding Veterans": dict(
        objective="Reward loyalty; keep a low-churn, high-tenure base engaged",
        strategy="Tenure-based loyalty programme, recognition, referral programme",
        offer="Card cashback boost, anniversary rewards, member-get-member bonus",
        channel="In-app / email loyalty communications",
        kpi="Active rate, referral count, NPS/CSAT",
    ),
    "Loyal Debit-only Veterans": dict(
        objective="Increase switching cost by adding a credit card",
        strategy="Pre-approved credit card cross-sell using long history and good credit",
        offer="First-year fee-free credit card, welcome cashback",
        channel="In-app pre-approved offer + email",
        kpi="Card take-up rate, products per customer",
    ),
    "Engaged Card Starters": dict(
        objective="Convert active newcomers into multi-product customers",
        strategy="Onboarding journeys, savings goals, second-product bundle",
        offer="Savings pot with bonus rate, bundle discount for 2nd product",
        channel="In-app nudges, push notifications",
        kpi="Products per customer, balance growth",
    ),
    "Active Basic Users": dict(
        objective="Monetise active but shallow, lower-income users",
        strategy="Low-cost digital engagement, budgeting tools, entry credit card",
        offer="No-fee starter card, round-up savings, fee waivers",
        channel="Push notifications, in-app cards (low cost)",
        kpi="Card take-up, monthly transactions, churn rate",
    ),
    "Dormant Card-holders": dict(
        objective="Re-activate inactive members before they become dormant churners",
        strategy="Win-back campaign on card usage, fix pain points, re-engagement journey",
        offer="Time-limited cashback on next card spend, fee refund",
        channel="Email + SMS, outbound call for high CLV",
        kpi="Re-activation rate, logins, transactions per month",
    ),
    "Disengaged Single-product Users": dict(
        objective="Stop silent attrition in the highest-churn group",
        strategy="Automated re-engagement, service-recovery for complainers, survey on exit reasons",
        offer="Small reactivation bonus, fee waiver, simplified app onboarding",
        channel="Automated email/SMS (low cost), call only for high CLV",
        kpi="Re-activation rate, churn rate, cost per saved customer",
    ),
    # ---- personas found in the Kaggle "Bank Customer Churn" data ----
    "Affluent Active Savers": dict(
        objective="Protect high balances of high-income, engaged customers",
        strategy="Premium / private-banking tier, wealth & investment cross-sell",
        offer="Loyalty savings rate bonus, premium card upgrade, free financial-planning session",
        channel="Relationship manager call + secure in-app message",
        kpi="Balance retained, products per customer",
    ),
    "Thrifty Savers": dict(
        objective="Keep loyal savers who hold large balances relative to income",
        strategy="Competitive savings rates, goal-based saving tools, fee transparency",
        offer="Fixed-term deposit bonus, fee-free account guarantee",
        channel="In-app / email savings offers",
        kpi="Balance retained, churn rate",
    ),
    "Engaged Savers": dict(
        objective="Deepen relationship with engaged depositors",
        strategy="Second-product bundle and loyalty programme",
        offer="Bundle discount, savings rate bonus",
        channel="In-app offers",
        kpi="Products per customer, balance growth",
    ),
    "New Inactive Depositors": dict(
        objective="Activate new customers who parked money but do not use the bank",
        strategy="Early-life onboarding, welcome call, first-90-days activation journey",
        offer="Activation cashback, savings rate bonus for staying 12 months",
        channel="Welcome call for high balances + onboarding email/app journey",
        kpi="Activation rate, balance retained in year 1",
    ),
    "Dormant Long-tenure Depositors": dict(
        objective="Re-engage long-standing depositors who stopped being active",
        strategy="Loyalty recognition, rate review, relationship review meeting",
        offer="Anniversary rate bonus, fee refund, premium upgrade",
        channel="Relationship manager call, letter/email",
        kpi="Re-activation rate, balance retained",
    ),
    "Card-less Depositors": dict(
        objective="Raise switching cost of depositors with no card",
        strategy="Pre-approved credit card cross-sell, engagement through card spend",
        offer="First-year fee-free credit card, welcome cashback",
        channel="In-app pre-approved offer + email",
        kpi="Card take-up, active rate",
    ),
    "Engaged Everyday Spenders": dict(
        objective="Turn active zero-balance spenders into depositors",
        strategy="Salary-domiciliation and savings products for transactional customers",
        offer="Round-up savings, bonus for salary switch",
        channel="Push notifications, in-app cards",
        kpi="Balance growth, salary inflow captured",
    ),
    "Inactive Transactional Users": dict(
        objective="Re-activate low-balance, inactive card holders at low cost",
        strategy="Automated win-back journey on card usage",
        offer="Time-limited cashback on next card spend",
        channel="Automated email/SMS",
        kpi="Re-activation rate, cost per saved customer",
    ),
    "Debit-only Transactional Users": dict(
        objective="Add a second product to low-balance customers without a card",
        strategy="Low-cost digital cross-sell of entry credit card",
        offer="No-fee starter card",
        channel="Push notifications, email",
        kpi="Card take-up, churn rate",
    ),
}

PRIORITY_ACTIONS = {
    "P1 - Save now": "Personal outreach within 7 days by relationship manager + tailored incentive",
    "P2 - Save efficiently": "Targeted digital retention offer; escalate to call if no response",
    "P3 - Nurture": "Include in loyalty/engagement journeys; monitor risk monthly",
    "P4 - Low touch": "Standard communications only",
}


def _strategy(persona: str) -> dict:
    base = persona.rstrip("0123456789 ")  # duplicate names get a numeric suffix
    return PERSONA_STRATEGIES.get(base, {})


def add_recommended_action(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["recommended_action"] = out["priority"].map(PRIORITY_ACTIONS)
    out["recommended_offer"] = out["persona"].map(lambda p: _strategy(p).get("offer", ""))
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
            "actual_churn_rate": p["actual_churn_rate"],
            "avg_clv": p["avg_clv"],
            "share_of_value_loss": p["share_of_value_loss"],
            "high_priority_customers": p["high_priority_customers"],
            **s,
        })
    return pd.DataFrame(rows)
