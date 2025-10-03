# Amazon Delivery Time Prediction
- This project aims to solve a business problem for Amazon by predicting the delivery time for an order. It follows a structured machine learning workflow, from data analysis and feature engineering to model training and deployment as an interactive web application using Streamlit.

## Research Environment
- In the research environment, I collected and cleaned data from Kaggle, performed exploratory data analysis, feature engineering, feature selection, and model building using regression algorithms with hyperparameter optimization for maximum accuracy.

#### To better understand the data, I created a useful dashboard using one of my favorite tools, Tableau.
<img src="dv.png" alt="Dashboard that I have created while dealing with research environment to understand the data">


## Project Workflow
- The project is broken down into a modular pipeline, making it scalable and easy to maintain. Here's how it works:

- Data Ingestion: The first step reads the raw data (amazon_delivery.csv), cleans it, and splits it into training and testing sets, which are then saved as artifacts.

- Data Transformation: This is a crucial feature engineering step. It takes the raw training and testing data and creates meaningful new features:

- Preparation Time: Calculates the time difference between when an order is placed and when it's picked up.

- Date Features: Extracts the day and month from the order date.

- Haversine Distance: Calculates the real-world distance (in km) between the store and the drop-off location using their latitudes and longitudes.

- The component then applies preprocessing steps (like imputation for missing values, standard scaling for numerical features, and one-hot encoding for categorical features) and saves a preprocessor object (preprocessor.pkl) for later use.

- Model Training: Multiple regression models (including RandomForest, XGBoost, and CatBoost) are trained on the transformed data. The models are evaluated, and the one with the best performance is saved as model.pkl.

- Prediction Pipeline: This script is the backbone of the prediction service. It loads the saved preprocessor.pkl and model.pkl files. When new data comes in from the user, it applies the exact same feature engineering and transformation steps as the training process before feeding the data to the model for a prediction.

- Streamlit Web Application: An interactive and user-friendly web interface built with Streamlit (app.py). Users can input all the necessary details for a delivery (agent's age, location coordinates, order time, weather, etc.). The app sends this data to the prediction pipeline and displays the estimated delivery time in minutes.



## Predicting On New Dataset

<img src="sample.mp4" alt="sampleApplication">

## How to Run the Project
### Set up the environment and install dependencies.

pip install -r requirements.txt

### Run the training pipeline to generate the model and preprocessor artifacts.

python src/pipeline/train_pipeline.py

### Launch the Streamlit application.

streamlit run app.py

You can now open your browser and interact with the prediction interface.

## Business Value
- This machine learning model provides significant business value to Amazon in several ways:

- Improve customer satisfaction: Accurate delivery time predictions lead to a better customer experience, which in turn increases loyalty and revenue.

- Reduce costs: By optimizing delivery times and reducing delays, Amazon can save costs associated with late deliveries, rerouting, and customer complaints.

- Increase operational efficiency: The model can be used to improve the efficiency of the delivery process by optimizing routes and predicting demand.

- Enhance customer experience: Providing accurate delivery time estimates improves the overall customer journey and builds trust.

- Overall, this machine learning model has the potential to bring significant business value to Amazon by improving operational efficiency, reducing costs, and enhancing the customer experience.

### Enjoy Coding!