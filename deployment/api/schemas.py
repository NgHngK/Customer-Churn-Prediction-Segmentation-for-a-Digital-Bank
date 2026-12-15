"""Request and response models. Ranges follow the data dictionary with some headroom."""
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CustomerInput(BaseModel):
    model_config = ConfigDict(json_schema_extra={'example': {
        'customer_id': 15634602, 'credit_score': 619, 'country': 'France', 'gender': 'Female', 'age': 42,
        'tenure': 2, 'balance': 0.0, 'products_number': 1, 'credit_card': 1, 'active_member': 1,
        'estimated_salary': 101348.88, 'preferred_channel': 'Mobile App', 'recency_days': 3,
        'active_months_2025': 12, 'tx_count_12m': 138, 'successful_tx_12m': 138, 'tx_amount_12m': 24952.84,
        'avg_monthly_tx_2025': 11.5, 'avg_monthly_logins_2025': 16.17, 'mobile_tx_12m': 104,
        'atm_tx_12m': 25, 'branch_tx_12m': 9, 'failed_tx_12m': 0, 'net_cashflow_12m': 0.0,
        'has_sufficient_trend_history': 1, 'tx_trend_slope_12m': -0.0353, 'login_trend_slope_12m': -0.0394,
        'tx_cv_12m': 0.2115, 'tx_q4_vs_q3_ratio': 0.789, 'complaints_12m': 1, 'unresolved_complaints_12m': 0,
        'avg_resolution_days': 52.0, 'avg_pending_days': None, 'avg_csat_score': 2.0}})

    customer_id: Optional[int] = Field(None, description='Optional, stored in the prediction log')
    # Kaggle profile
    credit_score: int = Field(..., ge=300, le=900)
    country: Literal['France', 'Germany', 'Spain']
    gender: Literal['Female', 'Male']
    age: int = Field(..., ge=18, le=100)
    tenure: int = Field(..., ge=0, le=50, description='Completed years with the bank')
    balance: float = Field(..., ge=0, description='EUR')
    products_number: int = Field(..., ge=1, le=4)
    credit_card: Literal[0, 1]
    active_member: Literal[0, 1]
    estimated_salary: float = Field(..., ge=0, description='EUR per year')
    # 2025 behavior
    preferred_channel: Literal['Mobile App', 'ATM', 'Branch']
    recency_days: int = Field(..., ge=0, le=366, description='Days since the last successful transaction')
    active_months_2025: int = Field(..., ge=1, le=12)
    tx_count_12m: int = Field(..., ge=0)
    successful_tx_12m: int = Field(..., ge=0)
    tx_amount_12m: float = Field(..., ge=0, description='EUR, successful transactions')
    avg_monthly_tx_2025: float = Field(..., ge=0)
    avg_monthly_logins_2025: float = Field(..., ge=0)
    mobile_tx_12m: int = Field(..., ge=0)
    atm_tx_12m: int = Field(..., ge=0)
    branch_tx_12m: int = Field(..., ge=0)
    failed_tx_12m: int = Field(..., ge=0)
    net_cashflow_12m: float = Field(..., description='EUR, inflow minus outflow')
    has_sufficient_trend_history: Literal[0, 1]
    tx_trend_slope_12m: Optional[float] = Field(None, ge=-5, le=5)
    login_trend_slope_12m: Optional[float] = Field(None, ge=-5, le=5)
    tx_cv_12m: Optional[float] = Field(None, ge=0)
    tx_q4_vs_q3_ratio: Optional[float] = Field(None, ge=0)
    complaints_12m: int = Field(..., ge=0)
    unresolved_complaints_12m: int = Field(..., ge=0)
    avg_resolution_days: Optional[float] = Field(None, ge=0)
    avg_pending_days: Optional[float] = Field(None, ge=0)
    avg_csat_score: Optional[float] = Field(None, ge=1, le=5)

    @model_validator(mode='after')
    def consistent_totals(self):
        if self.successful_tx_12m > self.tx_count_12m:
            raise ValueError('successful_tx_12m cannot exceed tx_count_12m')
        if self.failed_tx_12m > self.tx_count_12m:
            raise ValueError('failed_tx_12m cannot exceed tx_count_12m')
        if self.mobile_tx_12m + self.atm_tx_12m + self.branch_tx_12m != self.tx_count_12m:
            raise ValueError('mobile, ATM and branch transactions must add up to tx_count_12m')
        if self.unresolved_complaints_12m > self.complaints_12m:
            raise ValueError('unresolved_complaints_12m cannot exceed complaints_12m')
        return self


class BatchInput(BaseModel):
    customers: List[CustomerInput] = Field(..., min_length=1, max_length=1000)


class Factor(BaseModel):
    feature: str
    value: Optional[Any] = None
    impact: float
    direction: str


class Prediction(BaseModel):
    customer_id: Optional[int] = None
    churn_score: float = Field(..., description='Model score from 0 to 1, not a calibrated probability')
    churn_prediction: int
    risk_tier: str
    risk_percentile: float = Field(..., description='Share of the customer base with a lower or equal score')
    segment_id: int
    segment_name: str
    top_factors: Optional[List[Factor]] = None
    model_version: str


class BatchPrediction(BaseModel):
    predictions: List[Prediction]
    summary: dict
