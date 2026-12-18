# Apple-Quality-Prediction
# 🍎 Apple Quality Prediction Using Machine Learning

## 📌 Project Overview

Apple Quality Prediction is a Machine Learning-based web application developed using Python and Streamlit. The project predicts the quality of apples based on their input characteristics using a trained Machine Learning model.

The application provides a simple and interactive interface where users can enter apple-related parameters and obtain a predicted quality result.

## 🎯 Objectives

- Predict apple quality using Machine Learning.
- Analyze apple characteristics using a trained ML model.
- Provide an easy-to-use web interface.
- Demonstrate the practical application of Machine Learning in agriculture.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Web Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Model Storage:** Pickle
- **Dataset:** CSV

## 📂 Project Structure

```text
Apple-Quality-Prediction/
│
├── app.py
├── apple_quality.csv
├── model.pkl
├── scaler.pkl
├── train_model.py
├── architecture_diagram.html
├── config.toml
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/payalzurange23/Apple-Quality-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Apple-Quality-Prediction
```

### 3. Install Required Libraries

```bash
python -m pip install streamlit pandas numpy scikit-learn
```

### 4. Run the Application

```bash
python -m streamlit run app.py
```

### 5. Open in Browser

Open the following URL:

```text
http://localhost:8501
```

## 📊 Project Files Description

| File | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `apple_quality.csv` | Dataset used for the project |
| `train_model.py` | Model training script |
| `model.pkl` | Saved trained ML model |
| `scaler.pkl` | Saved feature scaler |
| `architecture_diagram.html` | Project architecture diagram |
| `config.toml` | Streamlit configuration |

## 🤖 Machine Learning Workflow

1. Dataset Collection
2. Data Preprocessing
3. Feature Scaling
4. Model Training
5. Model Saving
6. User Input through Streamlit
7. Quality Prediction
8. Display Prediction Results

## ✨ Key Features

- Interactive web-based interface.
- Machine Learning-based apple quality prediction.
- Pre-trained model integration.
- Data preprocessing and feature scaling.
- Simple and user-friendly application.

## 🚀 Future Enhancements

- Improve prediction accuracy using advanced ML algorithms.
- Add graphical data visualization.
- Integrate image-based apple quality detection.
- Deploy the application on a cloud platform.
- Add more agricultural datasets.

## 👩‍💻 Author

**Payal Zurange**

GitHub: [@payalzurange23](https://github.com/payalzurange23)

## 📄 License

This project is developed for educational and learning purposes.
