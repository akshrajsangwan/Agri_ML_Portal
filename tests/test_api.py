import os
from fastapi.testclient import TestClient
from src.serving.app import app
from src.serving.database import init_db

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert all(data["models_loaded"].values())


def test_predict_crop():
    payload = {
        "Ph": 7.2, "OC": 0.65, "N": 210.0, "P": 18.0, "K": 320.0,
        "S": 15.0, "Zn": 0.8, "B": 0.6, "Fe": 4.5, "Mn": 6.0, "Cu": 1.2,
        "top_k": 3,
    }
    resp = client.post("/predict/crop", json=payload)
    assert resp.status_code == 200
    items = resp.json()["top_k"]
    assert len(items) == 3
    assert items[0]["probability"] >= items[1]["probability"]


def test_predict_district_yield():
    payload = {
        "state": "Uttar Pradesh",
        "area_ha": 250000.0,
        "area_ha_lag1": 245000.0,
        "yield_t_ha_lag1": 3.2,
        "has_lag1": 1,
        "rain_annual_mm_lag1": 1150.0,
        "rain_winter_mm_lag1": 40.0,
        "rain_premonsoon_mm_lag1": 130.0,
        "rain_monsoon_mm_lag1": 860.0,
        "rain_postmonsoon_mm_lag1": 120.0,
        "n_kg_ha_lag1": 120.0,
        "p2o5_kg_ha_lag1": 48.0,
        "k2o_kg_ha_lag1": 15.0,
    }
    resp = client.post("/predict/yield", json=payload)
    assert resp.status_code == 200
    assert resp.json()["predicted_yield_t_ha"] > 0


def test_predict_rainfall():
    payload = {
        "month": 7,
        "rain_lag1": 170.0,
        "rain_lag2": 55.0,
        "rain_lag3": 40.0,
        "rain_lag12": 275.0,
        "rain_roll3_mean": 88.0,
        "rain_roll12_mean": 96.0,
    }
    resp = client.post("/predict/rainfall", json=payload)
    assert resp.status_code == 200
    assert resp.json()["predicted_rain_mm"] > 0


def test_fertilizer_balance_and_macro_yield():
    bal = client.post(
        "/advisory/fertilizer-balance",
        json={"n_kg_ha": 120.0, "p2o5_kg_ha": 60.0, "k2o_kg_ha": 30.0},
    )
    assert bal.status_code == 200
    assert bal.json()["status"] == "Balanced"

    macro = client.post(
        "/predict/macro-yield",
        json={
            "crop_item": "Rice",
            "area_ha": 45000000.0,
            "area_ha_lag1": 44500000.0,
            "yield_t_ha_lag1": 4.2,
            "n_kg_ha_lag1": 121.5,
            "p2o5_kg_ha_lag1": 49.3,
            "k2o_kg_ha_lag1": 11.2,
            "rain_annual_mm_lag1": 1100.0,
            "rain_monsoon_mm_lag1": 820.0,
        },
    )
    assert macro.status_code == 200
    assert macro.json()["predicted_yield_t_ha"] > 0


def test_farmer_registration_otp_login_and_history(tmp_path, monkeypatch):
    test_db = tmp_path / "test_agri_portal.db"
    monkeypatch.setenv("AGRI_DB_PATH", str(test_db))
    monkeypatch.setenv("OTP_DEMO_MODE", "true")
    init_db()

    # 1. Register new farmer -> receives 6-digit demo OTP
    reg = client.post(
        "/farmers/register",
        json={
            "full_name": "Rajesh Kumar",
            "phone": "9876543210",
            "state": "Uttar Pradesh",
            "district": "Meerut",
            "land_area_ha": 3.5,
        },
    )
    assert reg.status_code == 200
    otp = reg.json()["demo_otp"]
    assert otp is not None and len(otp) == 6

    # 2. Wrong OTP must be rejected
    wrong_otp = "000000" if otp != "000000" else "999999"
    bad_verify = client.post(
        "/farmers/verify-otp",
        json={"phone": "9876543210", "otp": wrong_otp},
    )
    assert bad_verify.status_code == 400

    # 3. Valid OTP verifies farmer and returns profile
    good_verify = client.post(
        "/farmers/verify-otp",
        json={"phone": "9876543210", "otp": otp},
    )
    assert good_verify.status_code == 200
    farmer = good_verify.json()["farmer"]
    farmer_id = farmer["id"]
    assert farmer["is_verified"] is True
    assert farmer["full_name"] == "Rajesh Kumar"

    # 4. Duplicate registration for already-verified phone -> 409 Conflict
    dup = client.post(
        "/farmers/register",
        json={
            "full_name": "Rajesh Kumar",
            "phone": "9876543210",
            "state": "Uttar Pradesh",
            "district": "Meerut",
        },
    )
    assert dup.status_code == 409

    # 5. Returning farmer OTP login works
    login_req = client.post("/farmers/login/request-otp", json={"phone": "9876543210"})
    assert login_req.status_code == 200
    login_otp = login_req.json()["demo_otp"]
    login_verify = client.post(
        "/farmers/verify-otp",
        json={"phone": "9876543210", "otp": login_otp},
    )
    assert login_verify.status_code == 200

    # 6. Predictions with farmer_id are saved to prediction_history
    crop_resp = client.post(
        "/predict/crop",
        params={"farmer_id": farmer_id},
        json={
            "Ph": 7.2, "OC": 0.65, "N": 210.0, "P": 18.0, "K": 320.0,
            "S": 15.0, "Zn": 0.8, "B": 0.6, "Fe": 4.5, "Mn": 6.0, "Cu": 1.2,
            "top_k": 3,
        },
    )
    assert crop_resp.status_code == 200

    fert_resp = client.post(
        "/advisory/fertilizer-balance",
        params={"farmer_id": farmer_id},
        json={"n_kg_ha": 120.0, "p2o5_kg_ha": 60.0, "k2o_kg_ha": 30.0},
    )
    assert fert_resp.status_code == 200

    # 7. Fetch profile + history
    hist_resp = client.get(f"/farmers/{farmer_id}/history")
    assert hist_resp.status_code == 200
    hist_data = hist_resp.json()
    assert hist_data["farmer"]["id"] == farmer_id
    assert len(hist_data["history"]) == 2
    assert hist_data["history"][0]["prediction_type"] == "fertilizer_balance"
    assert hist_data["history"][1]["prediction_type"] == "crop_recommendation"
