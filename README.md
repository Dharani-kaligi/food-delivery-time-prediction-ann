# food-delivery-time-prediction-ann

# Food Delivery Time Prediction Using Artificial Neural Networks (ANN)

## Project Overview

This project focuses on predicting food delivery time using an Artificial Neural Network (ANN) regression model.

The model estimates delivery duration based on multiple factors, including delivery distance, weather conditions, traffic levels, time of day, vehicle type, food preparation time, and courier experience.

The goal is to demonstrate how deep learning can support delivery time estimation and help improve customer experience and delivery operations.

## Business Problem

Accurate delivery time estimation is important in food delivery platforms.

Unreliable estimates can affect customer satisfaction and delivery planning. This project explores how historical delivery data and environmental factors can be used to estimate delivery duration through a deep learning regression model.

## Tech Stack

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib
- **Model Development:** Jupyter Notebook
- **Deployment:** Streamlit
- **Version Control:** Git, GitHub

## Dataset Description

The dataset contains food delivery records with the following features:

| Feature | Description |
|---|---|
| Order_ID | Unique order identifier |
| Distance_km | Delivery distance in kilometers |
| Weather | Weather conditions |
| Traffic_Level | Traffic intensity |
| Time_of_Day | Time of order |
| Vehicle_Type | Delivery vehicle |
| Preparation_Time_min | Food preparation time |
| Courier_Experience_yrs | Courier experience in years |
| Delivery_Time_min | Target variable |

**Target Variable:** `Delivery_Time_min`

`Order_ID` was excluded from model training because it is an identifier rather than a meaningful predictive feature.

## Data Preprocessing

The following preprocessing steps were performed:

1. Handled missing values using mode imputation.
2. Dropped the `Order_ID` column.
3. Applied One-Hot Encoding to:
   - Weather
   - Time_of_Day
   - Vehicle_Type
4. Applied Ordinal Encoding to `Traffic_Level`:
   - Low
   - Medium
   - High
5. Split the dataset into training and testing sets (80:20).
6. Applied StandardScaler to scale numerical input features.

The fitted preprocessing objects were saved using Pickle and reused during prediction.

## ANN Model Architecture

A Sequential Artificial Neural Network was developed for regression.

**Architecture:**

| Layer | Configuration |
|---|---|
| Input Layer | 16 input features |
| Hidden Layer 1 | 64 neurons, ReLU |
| Hidden Layer 2 | 32 neurons, ReLU |
| Output Layer | 1 neuron, Linear |

**Model Configuration:**

- Optimizer: Adam
- Loss Function: Mean Squared Error (MSE)
- Metrics: Mean Absolute Error (MAE), Mean Squared Error (MSE)
- Batch Size: 32
- Maximum Epochs: 100
- Early Stopping: Patience of 10 epochs
- Restore Best Weights: Enabled

## Model Training

The model was trained using the training dataset with a validation split of 20%.

Early Stopping was implemented to monitor validation loss and stop training when further improvements were not observed.

TensorBoard was used to monitor training and validation performance.

## Prediction Workflow

The prediction pipeline follows these steps:

1. Accept delivery details as input.
2. Apply the saved One-Hot Encoder.
3. Apply the saved Ordinal Encoder.
4. Arrange features in the same order used during training.
5. Apply the saved StandardScaler.
6. Generate delivery time predictions using the trained ANN model.

## Streamlit Application

An interactive Streamlit application was developed to allow users to enter delivery details and obtain estimated delivery time.

**Application Inputs:**

- Delivery distance
- Weather conditions
- Traffic level
- Time of day
- Vehicle type
- Food preparation time
- Courier experience

The application uses the trained ANN model and saved preprocessing objects to generate predictions.

## Project Structure

```text
ANN Regression/
│
├── app.py
├── code.ipynb
├── Prediciton.ipynb
├── delivery_time_model.h5
├── ohe.pkl
├── traffic_mapping.pkl
├── scaler.pkl
├── Food_Delivery_Times.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Dharani-kaligi/food-delivery-time-prediction-ann.git
```

### 2. Navigate to the Project Folder

```bash
cd food-delivery-time-prediction-ann
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

## Future Enhancements

- Evaluate model performance using MAE, RMSE, and R².
- Experiment with different ANN architectures.
- Compare ANN performance with traditional regression algorithms.
- Improve prediction performance through feature engineering.
- Explore integration with real-time delivery data.

## Author

**Dharani Kaligi**

Data Engineer | Machine Learning & AI Enthusiast

- GitHub: [Dharani-kaligi](https://github.com/Dharani-kaligi)
- Project Repository: [Food Delivery Time Prediction using ANN](https://github.com/Dharani-kaligi/food-delivery-time-prediction-ann)

---

*An end-to-end deep learning regression project demonstrating data preprocessing, ANN model development, prediction, and interactive application development.*

