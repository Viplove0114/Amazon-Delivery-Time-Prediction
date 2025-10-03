import sys
import os

# This is a common practice to make sure the script can find the 'src' directory
# especially when running the script from the root of the project.
# It adds the project's root directory to Python's path.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exception import CustomException
from src.logger import logging

class TrainPipeline:
    def __init__(self):
        self.data_ingestion = DataIngestion()
        self.data_transformation = DataTransformation()
        self.model_trainer = ModelTrainer()

    def run_pipeline(self):
        """
        Runs the complete training pipeline.
        """
        try:
            logging.info("Starting the training pipeline.")
            
            # Step 1: Data Ingestion
            logging.info("Executing Data Ingestion.")
            train_data_path, test_data_path = self.data_ingestion.initiate_data_ingestion()
            logging.info(f"Data Ingestion completed. Train data at: {train_data_path}, Test data at: {test_data_path}")

            # Step 2: Data Transformation
            logging.info("Executing Data Transformation.")
            train_arr, test_arr, _ = self.data_transformation.initiate_data_transformation(train_data_path, test_data_path)
            logging.info("Data Transformation completed.")

            # Step 3: Model Training
            logging.info("Executing Model Training.")
            r2_score = self.model_trainer.initiate_model_trainer(train_array=train_arr, test_array=test_arr)
            logging.info(f"Model Training completed. Best model R2 Score: {r2_score}")

            logging.info("Training pipeline finished successfully.")

        except Exception as e:
            logging.error("An error occurred in the training pipeline.")
            raise CustomException(e, sys)

if __name__ == '__main__':
    pipeline = TrainPipeline()
    pipeline.run_pipeline()
