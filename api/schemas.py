from pydantic import BaseModel, Field
from typing import Dict, List

class PredictionRequest(BaseModel):
    features: Dict[str, float] = Field(
        ...,
        description="Key-value mapping of company financial ratio features to their numerical values.",
        example={
            "ROA(C) before interest and depreciation before interest": 0.463974,
            "ROA(A) before interest and % after tax": 0.512686,
            "ROA(B) before interest and depreciation after tax": 0.512686,
            "Operating Gross Margin": 0.601453,
            "Realized Sales Gross Margin": 0.601416,
            "Operating Profit Rate": 0.998969,
            "Pre-tax net Interest Rate": 0.797406,
            "After-tax net Interest Rate": 0.809322,
            "Non-industry income and expenditure/revenue": 0.303523
        }
    )

class BatchPredictionRequest(BaseModel):
    instances: List[PredictionRequest]

class PredictionResponse(BaseModel):
    is_bankrupt: int
    bankruptcy_probability: float
    model_type: str

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
