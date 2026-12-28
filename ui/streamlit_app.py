import os
import httpx
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Agri-ML Portal", layout="wide")

API_HOST = os.getenv("AGRI_API_HOST", "127.0.0.1")
API_PORT = os.getenv("AGRI_API_PORT", "8000")
API_BASE_URL = (os.getenv("AGRI_API_URL") or f"http://{API_HOST}:{API_PORT}").rstrip("/")


def call_api(method: str, endpoint: str, json_data: dict | None = None, params: dict | None = None):
    try:
        with httpx.Client(base_url=API_BASE_URL, timeout=10.0) as client:
            resp = client.request(method=method, url=endpoint, json=json_data, params=params)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return None, f"API error ({resp.status_code}): {detail}"
        return resp.json(), None
    except httpx.ConnectError:
        return None, (
            f"Cannot reach FastAPI backend at `{API_BASE_URL}`. "
            "Start it first with: `python -m uvicorn src.serving.app:app --reload`"
        )
    except Exception as exc:
        return None, f"Request failed: {exc}"


def format_history_summary(record: dict) -> str:
    ptype = record["prediction_type"]
    output = record["output_data"]
    if ptype == "crop_recommendation":
        top_items = output.get("top_k", [])
        return ", ".join(f"{item['crop']} ({item['probability']:.2f})" for item in top_items)
    if ptype == "district_yield":
        return f"{output.get('predicted_yield_t_ha')} t/ha"
    if ptype == "monthly_rainfall":
        return f"{output.get('predicted_rain_mm')} mm"
    if ptype == "fertilizer_balance":
        return f"{output.get('ratio_n_p_k')} ({output.get('status')})"
    if ptype == "macro_crop_yield":
        return f"{output.get('predicted_yield_t_ha')} t/ha"
    return str(output)


# --- Session State Initialization ---
if "farmer" not in st.session_state:
    st.session_state["farmer"] = None
if "pending_otp_phone" not in st.session_state:
    st.session_state["pending_otp_phone"] = ""
if "demo_otp" not in st.session_state:
    st.session_state["demo_otp"] = None


# --- Sidebar: API Health + Farmer Registration / OTP Login ---
with st.sidebar:
    st.header("Backend & Farmer Account")
    health_data, health_err = call_api("GET", "/health")
    if health_err:
        st.error("API Offline")
        st.caption(health_err)
    else:
        st.success(f"FastAPI Connected (`{API_BASE_URL}`)")

    farmer = st.session_state["farmer"]
    if farmer is not None:
        st.subheader(f"Welcome, {farmer['full_name']}")
        st.caption(f"Phone: {farmer['phone']} | {farmer['district']}, {farmer['state']}")
        st.info("Predictions are automatically saved to your Farmer History.")
        if st.button("Logout", use_container_width=True):
            st.session_state["farmer"] = None
            st.session_state["pending_otp_phone"] = ""
            st.session_state["demo_otp"] = None
            st.rerun()
    else:
        auth_mode = st.radio("Account Action", ["New Farmer Registration", "Farmer OTP Login"], horizontal=False)

        if auth_mode == "New Farmer Registration":
            reg_name = st.text_input("Full Name", placeholder="e.g., Rajesh Kumar")
            reg_phone = st.text_input("Mobile Number (10 digits)", max_chars=10, placeholder="9876543210")
            reg_state = st.text_input("State", value="Uttar Pradesh")
            reg_district = st.text_input("District", value="Meerut")
            reg_land = st.number_input("Land Area (ha, optional)", min_value=0.0, max_value=500.0, value=2.0, step=0.5)

            if st.button("Send Registration OTP", use_container_width=True):
                payload = {
                    "full_name": reg_name,
                    "phone": reg_phone.strip(),
                    "state": reg_state,
                    "district": reg_district,
                    "land_area_ha": reg_land,
                }
                data, err = call_api("POST", "/farmers/register", json_data=payload)
                if err:
                    st.error(err)
                else:
                    st.session_state["pending_otp_phone"] = data["phone"]
                    st.session_state["demo_otp"] = data.get("demo_otp")
                    st.success(f"OTP sent (valid {data['expires_in_minutes']} min).")

        else:
            login_phone = st.text_input("Registered Mobile (10 digits)", max_chars=10, placeholder="9876543210")
            if st.button("Send Login OTP", use_container_width=True):
                data, err = call_api("POST", "/farmers/login/request-otp", json_data={"phone": login_phone.strip()})
                if err:
                    st.error(err)
                else:
                    st.session_state["pending_otp_phone"] = data["phone"]
                    st.session_state["demo_otp"] = data.get("demo_otp")
                    st.success(f"Login OTP sent (valid {data['expires_in_minutes']} min).")

        if st.session_state["pending_otp_phone"]:
            st.divider()
            st.caption(f"Verify OTP for: `{st.session_state['pending_otp_phone']}`")
            if st.session_state["demo_otp"]:
                st.info(f"Demo OTP (local testing): **{st.session_state['demo_otp']}**")
            otp_input = st.text_input("Enter 6-digit OTP", max_chars=6)
            if st.button("Verify OTP", use_container_width=True):
                data, err = call_api(
                    "POST",
                    "/farmers/verify-otp",
                    json_data={"phone": st.session_state["pending_otp_phone"], "otp": otp_input.strip()},
                )
                if err:
                    st.error(err)
                else:
                    st.session_state["farmer"] = data["farmer"]
                    st.session_state["pending_otp_phone"] = ""
                    st.session_state["demo_otp"] = None
                    st.success("Verified! Logged in.")
                    st.rerun()


# --- Main App ---
st.title("Agri-ML Portal")
st.caption("Soil crop recommendation, district yield prediction, rainfall forecast, NPK balance advisory, and farmer history.")

active_farmer = st.session_state["farmer"]
farmer_params = {"farmer_id": active_farmer["id"]} if active_farmer else None

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Crop Recommendation",
    "District Yield Prediction",
    "Monthly Rainfall Forecast",
    "Fertilizer NPK Balance",
    "Farmer Profile & History",
])

# --- Tab 1: Crop Recommendation ---
with tab1:
    st.subheader("Top-K Soil Crop Recommendation")
    c1, c2, c3 = st.columns(3)
    ph = c1.number_input("Soil pH", 3.5, 10.0, 7.2, 0.1)
    oc = c1.number_input("Organic Carbon (OC %)", 0.0, 5.0, 0.65, 0.05)
    n_val = c1.number_input("Nitrogen (N)", 0.0, 1000.0, 210.0, 5.0)
    p_val = c1.number_input("Phosphorus (P)", 0.0, 200.0, 18.0, 1.0)

    k_val = c2.number_input("Potassium (K)", 0.0, 1500.0, 320.0, 10.0)
    s_val = c2.number_input("Sulphur (S)", 0.0, 100.0, 15.0, 1.0)
    zn_val = c2.number_input("Zinc (Zn)", 0.0, 20.0, 0.8, 0.1)
    b_val = c2.number_input("Boron (B)", 0.0, 10.0, 0.6, 0.1)

    fe_val = c3.number_input("Iron (Fe)", 0.0, 50.0, 4.5, 0.2)
    mn_val = c3.number_input("Manganese (Mn)", 0.0, 50.0, 6.0, 0.2)
    cu_val = c3.number_input("Copper (Cu)", 0.0, 20.0, 1.2, 0.1)
    top_k = c3.slider("Top-K crops", 1, 5, 3)

    if st.button("Recommend Crops"):
        payload = {
            "Ph": ph, "OC": oc, "N": n_val, "P": p_val, "K": k_val,
            "S": s_val, "Zn": zn_val, "B": b_val, "Fe": fe_val, "Mn": mn_val, "Cu": cu_val,
            "top_k": top_k,
        }
        data, err = call_api("POST", "/predict/crop", json_data=payload, params=farmer_params)
        if err:
            st.error(err)
        else:
            options = data["top_k"]
            res_df = pd.DataFrame({
                "Rank": range(1, len(options) + 1),
                "Crop": [item["crop"] for item in options],
                "Probability": [item["probability"] for item in options],
            })
            st.dataframe(res_df, use_container_width=True, hide_index=True)

# --- Tab 2: District Yield Prediction ---
with tab2:
    st.subheader("District Crop Yield Prediction")
    default_state = active_farmer["state"] if active_farmer else "Uttar Pradesh"
    c1, c2, c3 = st.columns(3)
    state = c1.text_input("State", default_state)
    area_ha = c1.number_input("Current Area (ha)", 1.0, 5000000.0, 250000.0, 1000.0)
    area_lag1 = c1.number_input("Previous Year Area (ha)", 1.0, 5000000.0, 245000.0, 1000.0)
    yield_lag1 = c1.number_input("Previous Year Yield (t/ha)", 0.0, 5000.0, 3.2, 0.1)

    rain_ann = c2.number_input("Prev Year Annual Rain (mm)", 100.0, 3000.0, 1150.0, 10.0)
    rain_win = c2.number_input("Prev Year Winter Rain (mm)", 0.0, 500.0, 40.0, 5.0)
    rain_pre = c2.number_input("Prev Year Pre-Monsoon Rain (mm)", 0.0, 800.0, 130.0, 5.0)
    rain_mon = c2.number_input("Prev Year Monsoon Rain (mm)", 100.0, 2000.0, 860.0, 10.0)

    rain_post = c3.number_input("Prev Year Post-Monsoon Rain (mm)", 0.0, 800.0, 120.0, 5.0)
    n_lag1 = c3.number_input("Prev Year N Intensity (kg/ha)", 0.0, 300.0, 120.0, 1.0)
    p_lag1 = c3.number_input("Prev Year P2O5 Intensity (kg/ha)", 0.0, 150.0, 48.0, 1.0)
    k_lag1 = c3.number_input("Prev Year K2O Intensity (kg/ha)", 0.0, 100.0, 15.0, 1.0)

    if st.button("Predict District Yield"):
        payload = {
            "state": state,
            "area_ha": area_ha,
            "area_ha_lag1": area_lag1,
            "yield_t_ha_lag1": yield_lag1,
            "has_lag1": 1,
            "rain_annual_mm_lag1": rain_ann,
            "rain_winter_mm_lag1": rain_win,
            "rain_premonsoon_mm_lag1": rain_pre,
            "rain_monsoon_mm_lag1": rain_mon,
            "rain_postmonsoon_mm_lag1": rain_post,
            "n_kg_ha_lag1": n_lag1,
            "p2o5_kg_ha_lag1": p_lag1,
            "k2o_kg_ha_lag1": k_lag1,
        }
        data, err = call_api("POST", "/predict/yield", json_data=payload, params=farmer_params)
        if err:
            st.error(err)
        else:
            st.metric("Predicted District Yield", f"{data['predicted_yield_t_ha']:.2f} t/ha")

# --- Tab 3: Monthly Rainfall Forecast ---
with tab3:
    st.subheader("All-India Monthly Rainfall Forecast")
    c1, c2 = st.columns(2)
    month = c1.selectbox("Target Month (1=Jan ... 12=Dec)", list(range(1, 13)), index=6)
    r_lag1 = c1.number_input("Rainfall t-1 (mm)", 0.0, 600.0, 170.0, 5.0)
    r_lag2 = c1.number_input("Rainfall t-2 (mm)", 0.0, 600.0, 55.0, 5.0)
    r_lag3 = c1.number_input("Rainfall t-3 (mm)", 0.0, 600.0, 40.0, 5.0)

    r_lag12 = c2.number_input("Same Month Last Year t-12 (mm)", 0.0, 600.0, 275.0, 5.0)
    r_roll3 = c2.number_input("Past 3-Month Avg Rainfall (mm)", 0.0, 600.0, 88.0, 5.0)
    r_roll12 = c2.number_input("Past 12-Month Avg Rainfall (mm)", 0.0, 300.0, 96.0, 2.0)

    if st.button("Forecast Monthly Rainfall"):
        payload = {
            "month": month,
            "rain_lag1": r_lag1,
            "rain_lag2": r_lag2,
            "rain_lag3": r_lag3,
            "rain_lag12": r_lag12,
            "rain_roll3_mean": r_roll3,
            "rain_roll12_mean": r_roll12,
        }
        data, err = call_api("POST", "/predict/rainfall", json_data=payload, params=farmer_params)
        if err:
            st.error(err)
        else:
            st.metric("Predicted Monthly Rainfall", f"{data['predicted_rain_mm']:.1f} mm")

# --- Tab 4: Fertilizer NPK Balance ---
with tab4:
    st.subheader("NPK Fertilizer Balance Check (ICAR 4 : 2 : 1 Benchmark)")
    c1, c2, c3 = st.columns(3)
    n_dose = c1.number_input("Nitrogen N (kg/ha)", 0.0, 400.0, 131.8, 1.0)
    p_dose = c2.number_input("Phosphate P2O5 (kg/ha)", 0.0, 200.0, 50.0, 1.0)
    k_dose = c3.number_input("Potash K2O (kg/ha)", 0.1, 200.0, 14.2, 1.0)

    if st.button("Check NPK Balance"):
        payload = {"n_kg_ha": n_dose, "p2o5_kg_ha": p_dose, "k2o_kg_ha": k_dose}
        data, err = call_api("POST", "/advisory/fertilizer-balance", json_data=payload, params=farmer_params)
        if err:
            st.error(err)
        else:
            st.metric("Observed N : P2O5 : K2O Ratio", data["ratio_n_p_k"], delta=f"Status: {data['status']}")
            for note in data["advisory"]:
                st.write(f"- {note}")

# --- Tab 5: Farmer Profile & History ---
with tab5:
    st.subheader("Farmer Profile & Prediction History")
    if active_farmer is None:
        st.info("Register or log in with OTP from the left sidebar to save and view your prediction history.")
    else:
        data, err = call_api("GET", f"/farmers/{active_farmer['id']}/history")
        if err:
            st.error(err)
        else:
            profile = data["farmer"]
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Farmer Name", profile["full_name"])
            p2.metric("Mobile", profile["phone"])
            p3.metric("Location", f"{profile['district']}, {profile['state']}")
            land_label = f"{profile['land_area_ha']} ha" if profile["land_area_ha"] is not None else "Not set"
            p4.metric("Land Area", land_label)

            history = data["history"]
            if not history:
                st.caption("No predictions saved yet. Run any prediction in Tabs 1-4 to record it here.")
            else:
                history_rows = [
                    {
                        "ID": rec["id"],
                        "Timestamp (UTC)": rec["created_at"][:19].replace("T", " "),
                        "Module": rec["prediction_type"],
                        "Result Summary": format_history_summary(rec),
                    }
                    for rec in history
                ]
                st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
