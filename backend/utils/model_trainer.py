"""
Model Training Script - Based on your notebooks
Combines logic from algorithmselection.ipynb, advancedModelTraining.ipynb, and modeltesting.ipynb
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class InsuranceFraudTrainer:
    def __init__(self, data_path: str):
        """Initialize trainer with dataset path"""
        self.data_path = data_path
        self.models = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.model_performance = {}
        
    def load_and_preprocess_data(self):
        """Load and preprocess the insurance fraud dataset"""
        print("Loading dataset...")
        
        # Load data (assuming it's the cleaned version from your notebooks)
        try:
            self.data = pd.read_csv(self.data_path)
            print(f"Dataset loaded: {self.data.shape}")
        except FileNotFoundError:
            print(f"Dataset not found at {self.data_path}")
            # Create dummy data for demonstration (you can replace with actual loading)
            print("Creating demo dataset structure...")
            self._create_demo_data()
            
        # Prepare features and target
        X = self.data.iloc[:, :-1]  # All columns except last
        y = self.data.iloc[:, -1]   # Last column (fraud_reported)
        
        # Convert target to binary if it's categorical
        if y.dtype == 'object':
            y = (y == 'Y').astype(int)
        
        return X, y
    
    def _create_demo_data(self):
        """Create demo data with similar structure to your dataset (for testing purposes)"""
        np.random.seed(42)
        n_samples = 1000
        
        # Create features similar to your insurance dataset
        data = {
            'age_of_driver': np.random.randint(18, 80, n_samples),
            'safety_rating': np.random.randint(50, 100, n_samples),
            'annual_income': np.random.normal(50000, 20000, n_samples),
            'high_education': np.random.choice([0, 1], n_samples),
            'address_change': np.random.choice([0, 1], n_samples),
            'past_num_of_claims': np.random.poisson(1, n_samples),
            'witness_present': np.random.choice([0, 1], n_samples),
            'liab_prct': np.random.uniform(0, 100, n_samples),
            'police_report': np.random.choice([0, 1], n_samples),
            'age_of_vehicle': np.random.randint(0, 20, n_samples),
            'vehicle_price': np.random.normal(25000, 10000, n_samples),
            'total_claim': np.random.normal(15000, 8000, n_samples),
            'injury_claim': np.random.normal(3000, 2000, n_samples),
            'policy_deductible': np.random.choice([500, 1000, 2000], n_samples),
            'annual_premium': np.random.normal(1200, 400, n_samples),
            'days_open': np.random.uniform(5, 15, n_samples),
            'form_defects': np.random.randint(0, 10, n_samples)
        }
        
        # Create target variable with some correlation to features\n        fraud_prob = (\n            0.1 +\n            0.3 * (data['past_num_of_claims'] > 2) +\n            0.2 * (data['total_claim'] > 20000) +\n            0.2 * (data['form_defects'] > 5) +\n            0.1 * (data['age_of_driver'] < 25)\n        )\n        \n        data['fraud_reported'] = np.random.binomial(1, fraud_prob, n_samples)\n        \n        self.data = pd.DataFrame(data)\n    \n    def split_and_scale_data(self, X, y, test_size=0.2, random_state=42):\n        """Split data and apply scaling"""\n        # Train-test split with stratification\n        X_train, X_test, y_train, y_test = train_test_split(\n            X, y, test_size=test_size, random_state=random_state, stratify=y\n        )\n        \n        # Feature scaling\n        X_train_scaled = self.scaler.fit_transform(X_train)\n        X_test_scaled = self.scaler.transform(X_test)\n        \n        return X_train_scaled, X_test_scaled, y_train, y_test\n    \n    def initialize_models(self):\n        """Initialize ML models based on your notebooks"""\n        self.models = {\n            'Logistic_Regression': LogisticRegression(max_iter=1000, random_state=42),\n            'Decision_Tree': DecisionTreeClassifier(random_state=42),\n            'Random_Forest': RandomForestClassifier(random_state=42)\n        }\n        return self.models\n    \n    def train_models(self, X_train, y_train):\n        \"\"\"Train all models\"\"\"\n        trained_models = {}\n        \n        print(\"Training models...\")\n        for name, model in self.models.items():\n            print(f\"  Training {name}...\")\n            model.fit(X_train, y_train)\n            trained_models[name] = model\n            \n        return trained_models\n    \n    def evaluate_models(self, trained_models, X_test, y_test):\n        \"\"\"Evaluate all models and store performance metrics\"\"\"\n        print(\"\\nEvaluating models...\")\n        \n        for name, model in trained_models.items():\n            y_pred = model.predict(X_test)\n            \n            # Calculate metrics\n            metrics = {\n                'accuracy': accuracy_score(y_test, y_pred),\n                'precision': precision_score(y_test, y_pred),\n                'recall': recall_score(y_test, y_pred),\n                'f1_score': f1_score(y_test, y_pred),\n                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()\n            }\n            \n            self.model_performance[name] = metrics\n            \n            # Print results\n            print(f\"\\n{name} Performance:\")\n            print(f\"  Accuracy:  {metrics['accuracy']:.4f}\")\n            print(f\"  Precision: {metrics['precision']:.4f}\")\n            print(f\"  Recall:    {metrics['recall']:.4f}\")\n            print(f\"  F1-Score:  {metrics['f1_score']:.4f}\")\n    \n    def hyperparameter_tuning(self, X_train, y_train):\n        \"\"\"Perform hyperparameter tuning for Random Forest (from advancedModelTraining.ipynb)\"\"\"\n        print(\"\\nPerforming hyperparameter tuning for Random Forest...\")\n        \n        # Parameter grid from your notebook\n        param_grid = {\n            \"n_estimators\": [100, 200],\n            \"max_depth\": [None, 10, 20],\n            \"min_samples_split\": [2, 5]\n        }\n        \n        # Cross-validation\n        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n        \n        # GridSearchCV\n        grid = GridSearchCV(\n            RandomForestClassifier(random_state=42),\n            param_grid,\n            cv=cv,\n            scoring=\"f1\",\n            n_jobs=-1\n        )\n        \n        grid.fit(X_train, y_train)\n        \n        print(f\"Best parameters: {grid.best_params_}\")\n        self.best_model = grid.best_estimator_\n        \n        return self.best_model\n    \n    def save_models(self, trained_models, save_dir=\"../models\"):\n        \"\"\"Save trained models and scaler\"\"\"\n        os.makedirs(save_dir, exist_ok=True)\n        \n        # Save all models\n        for name, model in trained_models.items():\n            model_path = os.path.join(save_dir, f\"{name.lower()}_model.joblib\")\n            joblib.dump(model, model_path)\n            print(f\"Saved {name} to {model_path}\")\n        \n        # Save best model\n        if self.best_model is not None:\n            best_path = os.path.join(save_dir, \"best_model.joblib\")\n            joblib.dump(self.best_model, best_path)\n            print(f\"Saved best model to {best_path}\")\n        \n        # Save scaler\n        scaler_path = os.path.join(save_dir, \"scaler.joblib\")\n        joblib.dump(self.scaler, scaler_path)\n        print(f\"Saved scaler to {scaler_path}\")\n        \n        # Save performance metrics\n        metrics_path = os.path.join(save_dir, \"model_performance.json\")\n        import json\n        with open(metrics_path, 'w') as f:\n            json.dump(self.model_performance, f, indent=2)\n        print(f\"Saved performance metrics to {metrics_path}\")\n    \n    def full_training_pipeline(self):\n        \"\"\"Execute the complete training pipeline\"\"\"\n        print(\"=== Insurance Fraud Detection Model Training ===\")\n        \n        # 1. Load and preprocess data\n        X, y = self.load_and_preprocess_data()\n        \n        # 2. Split and scale data  \n        X_train, X_test, y_train, y_test = self.split_and_scale_data(X, y)\n        \n        # 3. Initialize models\n        self.initialize_models()\n        \n        # 4. Train models\n        trained_models = self.train_models(X_train, y_train)\n        \n        # 5. Evaluate models\n        self.evaluate_models(trained_models, X_test, y_test)\n        \n        # 6. Hyperparameter tuning\n        self.hyperparameter_tuning(X_train, y_train)\n        \n        # 7. Save models\n        self.save_models(trained_models)\n        \n        print(\"\\n=== Training Complete ===\")\n        return trained_models\n\ndef main():\n    \"\"\"Main function to run model training\"\"\"\n    # Try to use your actual dataset, fallback to demo data\n    data_path = \"../insurance_fraud_data_cleaned.csv\"\n    \n    trainer = InsuranceFraudTrainer(data_path)\n    models = trainer.full_training_pipeline()\n    \n    return trainer\n\nif __name__ == \"__main__\":\n    trainer = main()\n