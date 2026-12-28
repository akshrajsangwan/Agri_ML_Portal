from pydantic import BaseModel, Field


class CropRecommendationRequest(BaseModel):
    Ph: float = Field(..., ge=0.0, le=14.0)
    OC: float = Field(..., ge=0.0)
    N: float = Field(..., ge=0.0)
    P: float = Field(..., ge=0.0)
    K: float = Field(..., ge=0.0)
    S: float = Field(..., ge=0.0)
    Zn: float = Field(..., ge=0.0)
    B: float = Field(..., ge=0.0)
    Fe: float = Field(..., ge=0.0)
    Mn: float = Field(..., ge=0.0)
    Cu: float = Field(..., ge=0.0)
    top_k: int = Field(default=3, ge=1, le=10)


class CropOption(BaseModel):
    crop: str
    probability: float


class CropRecommendationResponse(BaseModel):
    top_k: list[CropOption]


class DistrictYieldRequest(BaseModel):
    state: str = Field(..., min_length=2)
    area_ha: float = Field(..., gt=0.0)
    area_ha_lag1: float = Field(..., gt=0.0)
    yield_t_ha_lag1: float = Field(..., ge=0.0)
    has_lag1: int = Field(default=1, ge=0, le=1)
    rain_annual_mm_lag1: float = Field(..., ge=0.0)
    rain_winter_mm_lag1: float = Field(..., ge=0.0)
    rain_premonsoon_mm_lag1: float = Field(..., ge=0.0)
    rain_monsoon_mm_lag1: float = Field(..., ge=0.0)
    rain_postmonsoon_mm_lag1: float = Field(..., ge=0.0)
    n_kg_ha_lag1: float = Field(..., ge=0.0)
    p2o5_kg_ha_lag1: float = Field(..., ge=0.0)
    k2o_kg_ha_lag1: float = Field(..., ge=0.0)


class DistrictYieldResponse(BaseModel):
    predicted_yield_t_ha: float


class MonthlyRainfallRequest(BaseModel):
    month: int = Field(..., ge=1, le=12)
    rain_lag1: float = Field(..., ge=0.0)
    rain_lag2: float = Field(..., ge=0.0)
    rain_lag3: float = Field(..., ge=0.0)
    rain_lag12: float = Field(..., ge=0.0)
    rain_roll3_mean: float = Field(..., ge=0.0)
    rain_roll12_mean: float = Field(..., ge=0.0)


class MonthlyRainfallResponse(BaseModel):
    predicted_rain_mm: float


class FertilizerBalanceRequest(BaseModel):
    n_kg_ha: float = Field(..., ge=0.0)
    p2o5_kg_ha: float = Field(..., ge=0.0)
    k2o_kg_ha: float = Field(..., gt=0.0)


class FertilizerBalanceResponse(BaseModel):
    ratio_n_p_k: str
    icar_benchmark: str
    status: str
    advisory: list[str]


class MacroCropYieldRequest(BaseModel):
    crop_item: str = Field(..., min_length=2)
    area_ha: float = Field(..., gt=0.0)
    area_ha_lag1: float = Field(..., gt=0.0)
    yield_t_ha_lag1: float = Field(..., ge=0.0)
    n_kg_ha_lag1: float = Field(..., ge=0.0)
    p2o5_kg_ha_lag1: float = Field(..., ge=0.0)
    k2o_kg_ha_lag1: float = Field(..., gt=0.0)
    rain_annual_mm_lag1: float = Field(..., ge=0.0)
    rain_monsoon_mm_lag1: float = Field(..., ge=0.0)


class MacroCropYieldResponse(BaseModel):
    predicted_yield_t_ha: float


class FarmerRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    phone: str = Field(..., pattern=r"^\d{10}$", description="10-digit mobile number")
    state: str = Field(..., min_length=2, max_length=80)
    district: str = Field(..., min_length=2, max_length=80)
    land_area_ha: float | None = Field(default=None, ge=0.0)


class FarmerLoginOTPRequest(BaseModel):
    phone: str = Field(..., pattern=r"^\d{10}$", description="10-digit registered mobile number")


class OTPRequestResponse(BaseModel):
    message: str
    phone: str
    expires_in_minutes: int
    demo_otp: str | None = None


class OTPVerifyRequest(BaseModel):
    phone: str = Field(..., pattern=r"^\d{10}$")
    otp: str = Field(..., pattern=r"^\d{6}$", description="6-digit OTP code")


class FarmerProfile(BaseModel):
    id: int
    full_name: str
    phone: str
    state: str
    district: str
    land_area_ha: float | None = None
    is_verified: bool
    created_at: str


class OTPVerifyResponse(BaseModel):
    message: str
    farmer: FarmerProfile


class PredictionRecord(BaseModel):
    id: int
    farmer_id: int
    prediction_type: str
    input_data: dict
    output_data: dict
    created_at: str


class FarmerHistoryResponse(BaseModel):
    farmer: FarmerProfile
    history: list[PredictionRecord]
