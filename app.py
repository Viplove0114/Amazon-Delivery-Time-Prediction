import streamlit as st
from src.pipeline.predict_pipeline import CustomData, PredictPipeline
import os

st.set_page_config(page_title="Amazon Delivery Time Prediction", layout="wide")

st.title("Amazon Delivery Time Prediction")

# Display static image if exists
# static_image_path = os.path.join("static", "logo.png")  # Example image
# if os.path.exists(static_image_path):
#     st.image(static_image_path, caption="Amazon Delivery", use_column_width=True)

st.header("Enter Delivery Details")

with st.form("prediction_form"):
    Agent_Age = st.number_input("Agent Age", min_value=18, max_value=80, value=30)
    Agent_Rating = st.number_input("Agent Rating", min_value=0.0, max_value=5.0, value=4.5)
    Store_Latitude = st.number_input("Store Latitude", value=28.0)
    Store_Longitude = st.number_input("Store Longitude", value=77.0)
    Drop_Latitude = st.number_input("Drop Latitude", value=28.5)
    Drop_Longitude = st.number_input("Drop Longitude", value=77.5)
    Order_Date = st.date_input("Order Date")
    Order_Time = st.text_input("Order Time", value="12:00")
    Pickup_Time = st.text_input("Pickup Time", value="12:30")
    Weather = st.selectbox("Weather", ["Sunny", "Rainy", "Cloudy"])
    Traffic = st.selectbox("Traffic", ["Low", "Medium", "High"])
    Category = st.selectbox("Category", ["Electronics", "Clothing", "Groceries"])
    Vehicle = st.selectbox("Vehicle", ["Bike", "Car", "Van"])
    Area = st.selectbox("Area", ["Urban", "Suburban", "Rural"])
    submit = st.form_submit_button("Predict")

if submit:
    data = CustomData(
        Agent_Age=Agent_Age,
        Agent_Rating=Agent_Rating,
        Store_Latitude=Store_Latitude,
        Store_Longitude=Store_Longitude,
        Drop_Latitude=Drop_Latitude,
        Drop_Longitude=Drop_Longitude,
        Order_Date=str(Order_Date),
        Order_Time=Order_Time,
        Pickup_Time=Pickup_Time,
        Weather=Weather,
        Traffic=Traffic,
        Category=Category,
        Vehicle=Vehicle,
        Area=Area
    )
    pred_df = data.get_data_as_data_frame()
    st.write("Input Data:", pred_df)
    predict_pipeline = PredictPipeline()
    results = predict_pipeline.predict(pred_df)
    st.success(f"Predicted Delivery Time: {results[0]}")