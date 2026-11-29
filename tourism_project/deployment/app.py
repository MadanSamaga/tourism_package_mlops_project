import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "tourism_package_prediction_model.joblib")
model = joblib.load(model_path)

st.title("Tourism Package Prediction App")
st.write("""
This application predicts the likelihood of a customer taking a tourism package pithced by the business salesman based on the input customer details.
Enter the customer details to get a prediction.
""")

age                         = st.number_input("Age")
type_of_contact             = st.selectbox("Type of Contact", options=["Company Invited", "Self Enquiry"])
city_tier                   = st.number_input("City Tier", min_value=1, max_value=3, value=1, step=1)
duration_of_pitch           = st.number_input("Duration of Pitch")
occupation                  = st.selectbox("Occupation", options=["Free Lancer", "Large Business", "Salaried", "Small Business"])
gender                      = st.selectbox("Gender", options=["Male", "Female"])
number_of_person_visiting   = st.number_input("Number of Person Visiting", min_value=1, max_value=5, value=1, step=1)
number_of_followups         = st.number_input("Number of Followups", min_value=1.0, max_value=6.0, value=1.0, step=1.0, format="%.1f")
product_pitched             = st.selectbox("Product Pitched", options=["Basic", "Deluxe", "King", "Standard", "Super Deluxe"])
preferred_property_star     = st.number_input("Preferred Property Star", min_value=3.0, max_value=5.0, value=3.0, step=1.0, format="%.1f")
marital_status              = st.selectbox("Marital Status", options=["Divorced", "Married", "Single"])
number_of_trips             = st.number_input("Number of Trips", min_value=1.0, value=1.0, format="%.1f")
passport                    = st.selectbox("Passport", options=["0", "1"])
pitch_satisfaction_score    = st.selectbox("Pitch Satisfaction Score", options=[1, 2, 3, 4, 5])
own_car                     = st.selectbox("Own Car", options=["0", "1"])
number_of_children_visiting = st.number_input("Number of Children Visiting", min_value=0.0, max_value=3.0, value=0.0, step=1.0, format="%.1f")
designation                 = st.selectbox("Designation", options=["AVP", "Executive", "Manager", "Senior Manager", "VIP"])
monthly_income              = st.number_input("Monthly Income")

input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": number_of_person_visiting,
    "NumberOfFollowups": number_of_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": number_of_trips,
    "Passport": passport,
    "PitchSatisfactionScore": pitch_satisfaction_score,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": number_of_children_visiting,
    "Designation": designation,
    "MonthlyIncome": monthly_income
}])

if st.button("Predict Tourism Package Product Taken"):
    prediction = model.predict(input_data)[0]
    result = "Tourism Package taken" if prediction == 1 else "Tourism Package not taken"
    st.subheader("Prediction Result of the customer taking the tourism package:")
    st.success(f"The model predicts: **{result}**")
