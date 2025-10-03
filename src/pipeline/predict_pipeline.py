import sys
import pandas as pd
from src.exception import CustomException
from src.logger import logging
from src.utils import load_object
from math import radians, cos, sin, asin, sqrt

def haversine(lon1, lat1, lon2, lat2):
    """
    Calculate the great circle distance in kilometers between two points 
    on the earth (specified in decimal degrees)
    """
    # convert decimal degrees to radians 
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])

    # haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a)) 
    r = 6371 # Radius of earth in kilometers.
    return c * r

class PredictPipeline:
    def __init__(self):
        pass

    def predict(self,features):
        try:
            model_path='artifacts/model.pkl'
            preprocessor_path='artifacts/preprocessor.pkl'
            model=load_object(file_path=model_path)
            preprocessor=load_object(file_path=preprocessor_path)
            data_scaled=preprocessor.transform(features)
            preds=model.predict(data_scaled)
            return preds
        
        except Exception as e:
            raise CustomException(e,sys)

class CustomData:
    def __init__(self,
        Agent_Age: float,
        Agent_Rating: float,
        Store_Latitude:float,
        Store_Longitude:float,
        Drop_Latitude:float,
        Drop_Longitude:float,
        Order_Date:str,
        Order_Time:str,
        Pickup_Time: str,
        Weather: str,
        Traffic: str,
        Category: str,
        Vehicle: str,
        Area: str):

        self.Agent_Age = Agent_Age
        self.Agent_Rating = Agent_Rating
        self.Store_Latitude = Store_Latitude
        self.Store_Longitude = Store_Longitude
        self.Drop_Latitude = Drop_Latitude
        self.Drop_Longitude = Drop_Longitude
        self.Order_Date = Order_Date
        self.Order_Time = Order_Time
        self.Pickup_Time = Pickup_Time
        self.Weather = Weather
        self.Traffic = Traffic
        self.Category = Category
        self.Vehicle = Vehicle
        self.Area = Area

    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "Agent_Age": [self.Agent_Age],
                "Agent_Rating": [self.Agent_Rating],
                "Store_Latitude": [self.Store_Latitude],
                "Store_Longitude": [self.Store_Longitude],
                "Drop_Latitude": [self.Drop_Latitude],
                "Drop_Longitude": [self.Drop_Longitude],
                "Order_Date": [self.Order_Date],
                "Order_Time": [self.Order_Time],
                "Pickup_Time": [self.Pickup_Time],
                "Weather": [self.Weather],
                "Traffic": [self.Traffic],
                "Category": [self.Category],
                "Vehicle": [self.Vehicle],
                "Area": [self.Area],
            }

            df = pd.DataFrame(custom_data_input_dict)
            
            # --- Replicating Feature Engineering from Training ---
            logging.info("Starting feature engineering for prediction")
            
            # Convert to datetime objects, handling potential errors from user input
            df['Order_Date'] = pd.to_datetime(df['Order_Date'], errors='coerce')
            # The format %H:%M matches the input from the Streamlit app (e.g., "12:30")
            df['Order_Time'] = pd.to_datetime(df['Order_Time'], format='%H:%M', errors='coerce').dt.time
            df['Pickup_Time'] = pd.to_datetime(df['Pickup_Time'], format='%H:%M', errors='coerce').dt.time

            # Combine date and time for calculation
            order_datetime = df.apply(lambda row: pd.Timestamp.combine(row['Order_Date'].date(), row['Order_Time']), axis=1)
            pickup_datetime = df.apply(lambda row: pd.Timestamp.combine(row['Order_Date'].date(), row['Pickup_Time']), axis=1)

            # Calculate preparation time in minutes
            df['preparation_time_minutes'] = (pickup_datetime - order_datetime).dt.total_seconds() / 60

            # Extract day and month from Order_Date
            df['order_day'] = df['Order_Date'].dt.day
            df['order_month'] = df['Order_Date'].dt.month
            
            # Calculate distance using the haversine function
            df['distance_km'] = df.apply(lambda row: haversine(row['Store_Longitude'], row['Store_Latitude'], row['Drop_Longitude'], row['Drop_Latitude']), axis=1)

            # Drop only the date and time columns as they are no longer needed
            df.drop(['Order_Date', 'Order_Time', 'Pickup_Time'], axis=1, inplace=True)
            
            logging.info("Feature engineering for prediction completed")
            # --------------------------------------------------------
            
            return df

        except Exception as e:
            raise CustomException(e, sys)

