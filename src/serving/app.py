import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.serving.database import (
    OTP_TTL_MINUTES,
    create_or_update_pending_farmer,
    create_otp,
    get_farmer_by_id,
    get_farmer_by_phone,
    get_farmer_history,
    init_db,
    save_prediction,
    verify_otp,
)
from src.serving.schemas import (
    CropOption,
    CropRecommendationRequest,
    CropRecommendationResponse,
    DistrictYieldRequest,
    DistrictYieldResponse,
    FarmerHistoryResponse,
    FarmerLoginOTPRequest,
    FarmerProfile,
    FarmerRegisterRequest,
    FertilizerBalanceRequest,
    FertilizerBalanceResponse,
    MacroCropYieldRequest,
    MacroCropYieldResponse,
    MonthlyRainfallRequest,
    MonthlyRainfallResponse,
    OTPRequestResponse,
    OTPVerifyRequest,
    OTPVerifyResponse,
)

project_dir = Path(__file__).resolve().parents[2]
artifacts_dir = project_dir / "artifacts"

MODEL_FILES = {
    "crop_rec": "crop_rec_logreg_tuned.joblib",
    "district_yield": "yield_pred_ridge_tuned.joblib",
    "rainfall": "rainfall_model_tuned.joblib",
    "macro_yield": "fertilizer_yield_model_tuned.joblib",
}

loaded_models = {}
for key, filename in MODEL_FILES.items():
    model_path = artifacts_dir / filename
    if model_path.exists():
        loaded_models[key] = joblib.load(model_path)

init_db()

app = FastAPI(
    title="Agri-ML Portal API",
    version="1.1.0",
    description="REST API serving the trained scikit-learn pipelines from notebooks 01-05, farmer profiles, OTP auth, and prediction history.",
)


def is_otp_demo_mode() -> bool:
    return os.getenv("OTP_DEMO_MODE", "true").strip().lower() in {"1", "true", "yes"}


def get_model_or_503(key: str):
    model = loaded_models.get(key)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{MODEL_FILES[key]}' is not available. Run the corresponding notebook first.",
        )
    return model


def record_prediction_if_farmer(
    farmer_id: int | None,
    prediction_type: str,
    input_data: dict,
    output_data: dict,
) -> None:
    if farmer_id is None:
        return
    farmer = get_farmer_by_id(farmer_id)
    if farmer is None:
        raise HTTPException(status_code=404, detail=f"Farmer with id {farmer_id} not found.")
    save_prediction(farmer_id, prediction_type, input_data, output_data)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "models_loaded": {key: (key in loaded_models) for key in MODEL_FILES},
    }


# --- Farmer Registration, OTP Verification & History ---

@app.post("/farmers/register", response_model=OTPRequestResponse)
def register_farmer(payload: FarmerRegisterRequest):
    existing = get_farmer_by_phone(payload.phone)
    if existing is not None and existing["is_verified"]:
        raise HTTPException(
            status_code=409,
            detail="A verified farmer with this phone number already exists. Please log in with OTP.",
        )

    create_or_update_pending_farmer(
        full_name=payload.full_name.strip(),
        phone=payload.phone,
        state=payload.state.strip(),
        district=payload.district.strip(),
        land_area_ha=payload.land_area_ha,
    )
    otp_code = create_otp(phone=payload.phone, purpose="register")
    print(f"[OTP][REGISTER] Phone: {payload.phone} | Code: {otp_code}")

    return OTPRequestResponse(
        message="OTP sent for farmer registration verification.",
        phone=payload.phone,
        expires_in_minutes=OTP_TTL_MINUTES,
        demo_otp=otp_code if is_otp_demo_mode() else None,
    )


@app.post("/farmers/login/request-otp", response_model=OTPRequestResponse)
def request_login_otp(payload: FarmerLoginOTPRequest):
    farmer = get_farmer_by_phone(payload.phone)
    if farmer is None or not farmer["is_verified"]:
        raise HTTPException(
            status_code=404,
            detail="No verified farmer found with this phone number. Please register first.",
        )

    otp_code = create_otp(phone=payload.phone, purpose="login")
    print(f"[OTP][LOGIN] Phone: {payload.phone} | Code: {otp_code}")

    return OTPRequestResponse(
        message="Login OTP sent successfully.",
        phone=payload.phone,
        expires_in_minutes=OTP_TTL_MINUTES,
        demo_otp=otp_code if is_otp_demo_mode() else None,
    )


@app.post("/farmers/verify-otp", response_model=OTPVerifyResponse)
def verify_farmer_otp(payload: OTPVerifyRequest):
    is_valid, message, farmer = verify_otp(phone=payload.phone, otp_code=payload.otp)
    if not is_valid or farmer is None:
        raise HTTPException(status_code=400, detail=message)
    return OTPVerifyResponse(message=message, farmer=FarmerProfile(**farmer))


@app.get("/farmers/{farmer_id}", response_model=FarmerProfile)
def get_farmer_profile(farmer_id: int):
    farmer = get_farmer_by_id(farmer_id)
    if farmer is None:
        raise HTTPException(status_code=404, detail=f"Farmer with id {farmer_id} not found.")
    return FarmerProfile(**farmer)


@app.get("/farmers/{farmer_id}/history", response_model=FarmerHistoryResponse)
def get_farmer_prediction_history(farmer_id: int, limit: int = 50):
    farmer = get_farmer_by_id(farmer_id)
    if farmer is None:
        raise HTTPException(status_code=404, detail=f"Farmer with id {farmer_id} not found.")
    records = get_farmer_history(farmer_id=farmer_id, limit=min(max(limit, 1), 200))
    return FarmerHistoryResponse(farmer=FarmerProfile(**farmer), history=records)


# --- ML Prediction & Advisory Endpoints ---

@app.post("/predict/crop", response_model=CropRecommendationResponse)
def predict_crop(payload: CropRecommendationRequest, farmer_id: int | None = None):
    model = get_model_or_503("crop_rec")
    soil_row = pd.DataFrame([{
        "Ph": payload.Ph,
        "OC": payload.OC,
        "N": payload.N,
        "P": payload.P,
        "K": payload.K,
        "S": payload.S,
        "Zn": payload.Zn,
        "B": payload.B,
        "Fe": payload.Fe,
        "Mn": payload.Mn,
        "Cu": payload.Cu,
    }])
    probs = model.predict_proba(soil_row)[0]
    top_idx = np.argsort(probs)[::-1][: payload.top_k]
    options = [
        CropOption(crop=str(model.classes_[i]), probability=round(float(probs[i]), 4))
        for i in top_idx
    ]
    response = CropRecommendationResponse(top_k=options)
    record_prediction_if_farmer(
        farmer_id=farmer_id,
        prediction_type="crop_recommendation",
        input_data=payload.model_dump(),
        output_data=response.model_dump(),
    )
    return response


@app.post("/predict/yield", response_model=DistrictYieldResponse)
def predict_district_yield(payload: DistrictYieldRequest, farmer_id: int | None = None):
    model = get_model_or_503("district_yield")
    row = pd.DataFrame([payload.model_dump()])
    pred_log = float(model.predict(row)[0])
    pred_t_ha = float(np.expm1(max(pred_log, 0.0)))
    response = DistrictYieldResponse(predicted_yield_t_ha=round(pred_t_ha, 4))
    record_prediction_if_farmer(
        farmer_id=farmer_id,
        prediction_type="district_yield",
        input_data=payload.model_dump(),
        output_data=response.model_dump(),
    )
    return response


@app.post("/predict/rainfall", response_model=MonthlyRainfallResponse)
def predict_monthly_rainfall(payload: MonthlyRainfallRequest, farmer_id: int | None = None):
    model = get_model_or_503("rainfall")
    row = pd.DataFrame([{
        "rain_lag1": payload.rain_lag1,
        "rain_lag2": payload.rain_lag2,
        "rain_lag3": payload.rain_lag3,
        "rain_lag12": payload.rain_lag12,
        "rain_roll3_mean": payload.rain_roll3_mean,
        "rain_roll12_mean": payload.rain_roll12_mean,
        "month_sin": np.sin(2 * np.pi * payload.month / 12.0),
        "month_cos": np.cos(2 * np.pi * payload.month / 12.0),
        "month": payload.month,
    }])
    pred_mm = float(max(model.predict(row)[0], 0.0))
    response = MonthlyRainfallResponse(predicted_rain_mm=round(pred_mm, 2))
    record_prediction_if_farmer(
        farmer_id=farmer_id,
        prediction_type="monthly_rainfall",
        input_data=payload.model_dump(),
        output_data=response.model_dump(),
    )
    return response


@app.post("/advisory/fertilizer-balance", response_model=FertilizerBalanceResponse)
def fertilizer_balance(payload: FertilizerBalanceRequest, farmer_id: int | None = None):
    n_ratio = payload.n_kg_ha / payload.k2o_kg_ha
    p_ratio = payload.p2o5_kg_ha / payload.k2o_kg_ha
    flags = []
    if n_ratio > 5.0:
        flags.append("High Nitrogen relative to Potash (reduce urea or boost K2O).")
    elif n_ratio < 3.0:
        flags.append("Low Nitrogen relative to Potash.")
    if p_ratio > 2.5:
        flags.append("High Phosphate relative to Potash.")
    elif p_ratio < 1.5:
        flags.append("Low Phosphate relative to Potash.")

    response = FertilizerBalanceResponse(
        ratio_n_p_k=f"{n_ratio:.2f} : {p_ratio:.2f} : 1.00",
        icar_benchmark="4.00 : 2.00 : 1.00",
        status="Balanced" if not flags else "Imbalanced",
        advisory=flags if flags else ["Close to the ICAR 4:2:1 national balance benchmark."],
    )
    record_prediction_if_farmer(
        farmer_id=farmer_id,
        prediction_type="fertilizer_balance",
        input_data=payload.model_dump(),
        output_data=response.model_dump(),
    )
    return response


@app.post("/predict/macro-yield", response_model=MacroCropYieldResponse)
def predict_macro_crop_yield(payload: MacroCropYieldRequest, farmer_id: int | None = None):
    model = get_model_or_503("macro_yield")
    total_npk = payload.n_kg_ha_lag1 + payload.p2o5_kg_ha_lag1 + payload.k2o_kg_ha_lag1
    n_to_k = payload.n_kg_ha_lag1 / payload.k2o_kg_ha_lag1
    row = pd.DataFrame([{
        "area_ha": payload.area_ha,
        "area_ha_lag1": payload.area_ha_lag1,
        "yield_t_ha_lag1": payload.yield_t_ha_lag1,
        "n_kg_ha_lag1": payload.n_kg_ha_lag1,
        "p2o5_kg_ha_lag1": payload.p2o5_kg_ha_lag1,
        "k2o_kg_ha_lag1": payload.k2o_kg_ha_lag1,
        "total_npk_kg_ha_lag1": total_npk,
        "n_to_k_ratio_lag1": n_to_k,
        "rain_annual_mm_lag1": payload.rain_annual_mm_lag1,
        "rain_monsoon_mm_lag1": payload.rain_monsoon_mm_lag1,
        "crop_item": payload.crop_item,
    }])
    pred_log = float(model.predict(row)[0])
    pred_t_ha = float(np.expm1(max(pred_log, 0.0)))
    response = MacroCropYieldResponse(predicted_yield_t_ha=round(pred_t_ha, 4))
    record_prediction_if_farmer(
        farmer_id=farmer_id,
        prediction_type="macro_crop_yield",
        input_data=payload.model_dump(),
        output_data=response.model_dump(),
    )
    return response
