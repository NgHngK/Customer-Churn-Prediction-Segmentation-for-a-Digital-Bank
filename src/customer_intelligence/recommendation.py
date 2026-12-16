import pandas as pd

PERSONA_STRATEGIES = {
    "Dormant Customers": dict(
        objective="Win back customers who stopped transacting months ago, before they leave with their balance",
        strategy="Outbound win-back: find out why they stopped, resolve past complaints, then offer a reason to use the account again; only for customers with a balance",
        offer="Reactivation bonus on first transactions, fee waiver, better savings rate if the balance stays",
        channel="Phone call for P1; email + SMS for the rest (app logins are too rare for in-app messages)",
        kpi="Re-activation rate (a transaction within 60 days), balance retained",
    ),
    "Mainstream Active Customers": dict(
        objective="Find and keep the at-risk customers inside a large, mostly healthy base",
        strategy="Target by churn score, not by segment: early-warning trigger on falling transactions, fast complaint resolution, second product for single-product customers, life-stage offers for ages 41-60",
        offer="Savings rate bonus, salary-switch bonus, bundled second product",
        channel="In-app personalised offers; RM call for P1",
        kpi="Churn rate, products per customer, CSAT, transactions vs. previous quarter",
    ),
    "Engaged Digital Users": dict(
        objective="Keep active app users and turn engagement into deposits and products",
        strategy="Deepen relationship: savings goals, salary switch, second product; fix risk drivers (age 41-60, Germany) with life-stage offers",
        offer="Savings rate bonus, salary-switch bonus, premium tier trial for high balances",
        channel="In-app personalised offers; RM call for high-CLV P1",
        kpi="Balance growth, products per customer, churn rate",
    ),
    "Disengaged Low-activity Users": dict(
        objective="Re-activate customers whose app use and transactions have dropped",
        strategy="Re-engagement journey triggered by falling logins/transactions, service recovery for complainers, exit survey",
        offer="Time-limited cashback on next card spend, fee refund, reactivation bonus",
        channel="Email + SMS + push; outbound call for high-CLV P1",
        kpi="Re-activation rate, logins and transactions per month, churn rate",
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
            "predicted_churn_rate": p["predicted_churn_rate"],
            "avg_clv": p["avg_clv"],
            "share_of_value_loss": p["share_of_value_loss"],
            "high_priority_customers": p["high_priority_customers"],
            **s,
        })
    return pd.DataFrame(rows)
