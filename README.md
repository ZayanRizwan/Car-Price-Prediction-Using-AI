# 🚗 Car Price Prediction Using AI

An AI-powered car price prediction system that estimates the market value of used cars by combining **Machine Learning** and **Deep Learning** techniques. The project uses **Random Forest Regression** for price prediction and **ResNet18** for vehicle condition classification, improving prediction accuracy through both structured data and image analysis.

---

# 📖 About the Project

The automotive market lacks reliable pricing for used vehicles due to varying specifications and vehicle conditions. This project addresses this challenge by integrating machine learning with computer vision to provide more accurate car price predictions.

The system predicts a vehicle's price based on its specifications such as manufacturer, model, year, mileage, engine capacity, fuel type, transmission, and other attributes. Additionally, it analyzes vehicle images using a deep learning model to classify the car's condition (Better, OK, or Worst), allowing the predicted price to better reflect the vehicle's physical state.

---

# ✨ Features

- 🚗 Used Car Price Prediction
- 🤖 Machine Learning-based Regression Model
- 🧠 Deep Learning Image Classification
- 📷 Vehicle Condition Detection
- 💰 Accurate Price Estimation
- 📊 Data Cleaning & Preprocessing
- 📈 Exploratory Data Analysis (EDA)
- 🔄 Feature Scaling & Encoding
- 🌐 User-Friendly Web Interface
- 📉 Model Performance Evaluation

---

# 🛠 Technologies Used

### Programming Language

- Python

### Machine Learning

- Scikit-learn
- Random Forest Regression
- Linear Regression

### Deep Learning

- PyTorch
- ResNet18
- TorchVision

### Data Analysis

- Pandas
- NumPy
- Matplotlib
- Seaborn

### Web Application

- Flask
- HTML
- CSS

### Model Storage

- Pickle (.pkl)

---

# 📂 Project Structure

```
Car-Price-Prediction-Using-AI
│
├── Dataset/
│
├── Datacleaning/
│
├── Exploratory Data Analysis/
│
├── Scaling_Encoding/
│
├── Predictive Models/
│   ├── Linear Regression
│   ├── Random Forest
│   ├── Trained Models (.pkl)
│
├── UI/
│   ├── Flask Application
│   ├── Templates
│   ├── Static Files
│
├── car_condition_dataset/
│
├── train_condition_model.py
│
└── README.md
```

---

# ⚙️ Workflow

1. Collect used car dataset.
2. Perform data cleaning and preprocessing.
3. Conduct exploratory data analysis.
4. Encode categorical variables.
5. Scale numerical features.
6. Train regression models.
7. Train ResNet18 model for condition classification.
8. Save trained models.
9. Build Flask-based web interface.
10. Predict car price based on specifications and image.

---

# 🧠 Machine Learning Models

### Price Prediction

- Random Forest Regression
- Linear Regression

### Image Classification

- ResNet18 (Transfer Learning)

Vehicle conditions classified into:

- ✅ Better
- ⚠️ OK
- ❌ Worst

---

# 📊 Dataset

The project utilizes used car listings containing attributes such as:

- Manufacturer
- Model
- Year
- Mileage
- Engine Capacity
- Transmission
- Fuel Type
- Color
- Registration City
- Assembly
- Vehicle Features

Additionally, a custom image dataset is used for car condition classification.

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/ZayanRizwan/Car-Price-Prediction-Using-AI.git
```

## Navigate to Project

```bash
cd Car-Price-Prediction-Using-AI
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run Application

```bash
python app.py
```

---

# 💻 User Interface

The web application allows users to:

- Enter vehicle specifications.
- Upload a vehicle image.
- Predict the vehicle condition.
- Generate an estimated market price.

---

# 📈 Future Improvements

- Support for multiple ML algorithms
- Real-time market data integration
- VIN-based vehicle lookup
- Cloud deployment
- Mobile application
- Dealer dashboard
- Price trend visualization
- User authentication
- API integration

---

# 🎯 Learning Outcomes

This project demonstrates practical experience in:

- Data Preprocessing
- Feature Engineering
- Machine Learning
- Regression Models
- Deep Learning
- Computer Vision
- Transfer Learning
- Flask Web Development
- Model Deployment
- Data Visualization

---

# 👨‍💻 Developed By

**Muhammad Zayan**

---

# 📄 License

This project is intended for educational and research purposes.

---

## ⭐ If you found this project useful, consider giving it a star!
