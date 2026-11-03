# Employee Salary Prediction Using Machine Learning

<p align="center">
  <strong>Income Classification Using Supervised Machine Learning</strong>
</p>

<p align="center">
  Python · Pandas · Scikit-learn · Jupyter Notebook · Classification
</p>

---

## Project Overview

**Employee Salary Prediction** is a supervised machine learning project that classifies whether an individual's annual income is above $50,000 or at most $50,000 based on demographic and employment-related attributes.

The project uses the Adult Census Income dataset to explore data preprocessing, feature engineering, classification algorithms, and model performance evaluation.

Three machine learning models are compared: K-Nearest Neighbors (KNN), Logistic Regression, and Multi-Layer Perceptron (MLP).

## Project Objectives

- Explore and preprocess census income data.
- Handle missing or unknown categorical values.
- Encode categorical features for machine learning.
- Apply feature scaling and split the dataset.
- Train multiple classification models.
- Compare predictive performance using accuracy.
- Identify the best-performing model among those evaluated.

## Dataset Information

**Dataset:** Adult Census Income

The dataset contains 48,842 records and 15 columns, including the target variable.

### Input Features

| Category | Features |
|---|---|
| Personal information | Age, education, marital status |
| Employment information | Workclass, occupation, hours per week |
| Financial information | Capital gain, capital loss |
| Other attributes | Relationship, race, gender, native country |

Additional dataset columns include `fnlwgt` and `educational-num`.

### Target Variable

The model predicts one of two income categories:

- `<=50K` — Annual income at or below $50,000
- `>50K` — Annual income above $50,000

**Note:** This is a binary income classification task, not a system that predicts an exact salary amount.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning models and evaluation |
| Matplotlib | Data visualization |
| Jupyter Notebook | Development and experimentation |

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Adult Census Income Dataset] --> B[Data Exploration]
    B --> C[Data Cleaning]
    C --> D[Categorical Feature Encoding]
    D --> E[Feature Scaling]
    E --> F[Train-Test Split]
    F --> G[Model Training]
    G --> H[KNN]
    G --> I[Logistic Regression]
    G --> J[MLP]
    H --> K[Model Evaluation]
    I --> K
    J --> K
    K --> L[Accuracy Comparison]
```

## Data Preprocessing

The project follows these preprocessing steps:

1. Load the dataset using Pandas.
2. Inspect the dataset structure and attributes.
3. Handle missing or unknown categorical values.
4. Encode categorical variables using label encoding.
5. Separate input features from the target variable.
6. Apply Min-Max scaling.
7. Split the dataset into training and testing subsets.

The processed data is then used to train and evaluate classification models.

## Machine Learning Models

### K-Nearest Neighbors (KNN)

KNN is a distance-based classification algorithm that predicts a sample's class using nearby training examples.

**Reported accuracy: 82.69%**

### Logistic Regression

Logistic Regression is a statistical classification algorithm that estimates the probability of belonging to a particular class.

**Reported accuracy: 82.73%**

### Multi-Layer Perceptron (MLP)

MLP is a feedforward neural network capable of learning nonlinear relationships between input features and the target variable.

**Reported accuracy: 85.18%**

## Model Performance Comparison

| Model | Reported Accuracy |
|---|---:|
| K-Nearest Neighbors | 82.69% |
| Logistic Regression | 82.73% |
| **Multi-Layer Perceptron** | **85.18%** |

The Multi-Layer Perceptron achieved the highest reported accuracy among the three evaluated models.

These results reflect the project's recorded experiment and should not be interpreted as a guarantee of performance on new datasets.

## Installation and Execution

### Prerequisites

- Python 3
- Jupyter Notebook
- pip

### Step 1: Clone the repository

```bash
git clone https://github.com/sivakumar9867/Employee-Salary-Prediction.git
cd Employee-Salary-Prediction
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Start Jupyter Notebook

```bash
jupyter notebook
```

### Step 4: Run the notebook

Open `Employee_salary_Prediction.ipynb` and execute the cells in order.

Keep `adult.csv` in the repository's root directory so the notebook can load the dataset using its existing relative path.

## Project Structure

```text
Employee-Salary-Prediction/
│
├── Employee_salary_Prediction.ipynb
├── adult.csv
├── requirements.txt
└── README.md
```

## Learning Outcomes

Through this project, I practiced:

- Exploratory data analysis.
- Cleaning and preparing structured datasets.
- Encoding categorical features.
- Feature scaling and dataset splitting.
- Training supervised classification algorithms.
- Comparing machine learning models using accuracy.
- Working with Python and Scikit-learn in Jupyter Notebook.

## Limitations and Future Improvements

- Evaluate precision, recall, F1-score, and confusion matrices in addition to accuracy.
- Review potential data leakage in preprocessing and validation.
- Use cross-validation and hyperparameter tuning.
- Investigate class imbalance and fairness across demographic groups.
- Explore feature importance and model explainability.
- Consider a simple prediction interface after validating the model.

Because the dataset contains demographic attributes, model outputs may reflect historical biases. This project is intended for educational experimentation and should not be used to make real-world employment or compensation decisions.

---

<p align="center">
  <strong>Exploring Machine Learning, Data Science, and Predictive Analytics.</strong>
</p>
