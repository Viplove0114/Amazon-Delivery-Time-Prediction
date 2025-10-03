import sys
from dataclasses import dataclass

import numpy as np 
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler

from src.exception import CustomException
from src.logger import logging
import os

from src.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path=os.path.join('artifacts',"preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config=DataTransformationConfig()

    def get_data_transformer_object(self):
        '''
        This function is responsible for data transformation
        
        '''
        try:
            # Updated numerical columns to include new features
            numerical_columns = [
                'Agent_Age',
                'Agent_Rating',
                'preparation_time_minutes',
                'order_day',
                'order_month'
                ]
            
            categorical_columns=['Weather','Traffic', 'Category','Vehicle','Area']


            num_pipeline= Pipeline(
                steps=[
                ("imputer",SimpleImputer(strategy="mean")),
                ("scaler",StandardScaler())
                ]
            )

            cat_pipeline=Pipeline(
                steps=[
                ("imputer",SimpleImputer(strategy="most_frequent")),
                ("onehot",OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
                ("scaler",StandardScaler(with_mean=False))
                ]
            )

            logging.info(f"Numerical columns: {numerical_columns}")
            logging.info(f"Categorical columns: {categorical_columns}")

            preprocessor=ColumnTransformer(
                [
                ("num_pipeline",num_pipeline,numerical_columns),
                ("cat_pipelines",cat_pipeline,categorical_columns)
                ],
                remainder='passthrough',
                n_jobs=-1 # Use all available CPU cores
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e,sys)

    def initiate_data_transformation(self,train_path,test_path):

        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)

            logging.info("Read train and test data completed")
            
            # --- Feature Engineering Step ---
            logging.info("Starting feature engineering")
            for df in [train_df, test_df]:
                # Convert to datetime objects, handling potential errors
                df['Order_Date'] = pd.to_datetime(df['Order_Date'], errors='coerce')
                df['Order_Time'] = pd.to_datetime(df['Order_Time'], format='%H:%M:%S', errors='coerce').dt.time
                df['Pickup_Time'] = pd.to_datetime(df['Pickup_Time'], format='%H:%M:%S', errors='coerce').dt.time

                # FIX: Drop rows where the conversion to datetime resulted in NaT
                initial_rows = len(df)
                df.dropna(subset=['Order_Date', 'Order_Time', 'Pickup_Time'], inplace=True)
                rows_dropped = initial_rows - len(df)
                if rows_dropped > 0:
                    logging.warning(f"Dropped {rows_dropped} rows with invalid date/time values.")


                # Combine date and time for calculation
                # Using .date() on the datetime object is a safe way to ensure combination
                order_datetime = df.apply(lambda row: pd.Timestamp.combine(row['Order_Date'].date(), row['Order_Time']), axis=1)
                pickup_datetime = df.apply(lambda row: pd.Timestamp.combine(row['Order_Date'].date(), row['Pickup_Time']), axis=1)

                # Calculate preparation time in minutes
                df['preparation_time_minutes'] = (pickup_datetime - order_datetime).dt.total_seconds() / 60

                # Extract day and month from Order_Date
                df['order_day'] = df['Order_Date'].dt.day
                df['order_month'] = df['Order_Date'].dt.month

                # Drop original date/time columns
                df.drop(['Order_Date', 'Order_Time', 'Pickup_Time'], axis=1, inplace=True)
            
            logging.info("Feature engineering completed")
            # ---------------------------------

            logging.info("Obtaining preprocessing object")

            preprocessing_obj=self.get_data_transformer_object()

            target_column_name="Delivery_Time"

            input_feature_train_df=train_df.drop(columns=[target_column_name],axis=1)
            target_feature_train_df=train_df[target_column_name]

            input_feature_test_df=test_df.drop(columns=[target_column_name],axis=1)
            target_feature_test_df=test_df[target_column_name]

            logging.info(
                f"Applying preprocessing object on training dataframe and testing dataframe."
            )

            # TargetEncoder is no longer needed, so we remove the second argument
            input_feature_train_arr=preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr=preprocessing_obj.transform(input_feature_test_df)

            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            logging.info(f"Saved preprocessing object.")

            save_object(

                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj

            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
        except Exception as e:
            raise CustomException(e,sys)

