"""
Simple model loader for demo purposes
"""

class ModelLoader:
    def __init__(self):
        self.models = {"demo_model": "placeholder"}
        self.is_loaded = True
        
    def load_models(self):
        print("Demo models loaded")
        return True
        
    def get_available_models(self):
        return ["demo_model"]
        
    def get_model_performance(self, model_name):
        return {
            'accuracy': 0.85,
            'precision': 0.80,
            'recall': 0.75,
            'f1_score': 0.77
        }
        
    def get_feature_importance(self, model_name):
        return {
            'total_claim': 0.15,
            'vehicle_price': 0.12,
            'age_of_driver': 0.10
        }
        
    def predict_single(self, model_name, data):
        import random
        prediction = random.choice([0, 1])
        confidence = random.uniform(0.6, 0.9)
        
        return {
            'model': model_name,
            'prediction': prediction,
            'prediction_label': 'Fraud' if prediction == 1 else 'Not Fraud',
            'probabilities': {
                'not_fraud': 1 - confidence if prediction == 1 else confidence,
                'fraud': confidence if prediction == 1 else 1 - confidence
            },
            'confidence': confidence
        }
        
    def predict_all_models(self, data):
        results = {}
        for model in self.get_available_models():
            results[model] = self.predict_single(model, data)
        return results
        
    def predict_batch(self, model_name, data_list):
        return [self.predict_single(model_name, data) for data in data_list]

def get_model_loader():
    return ModelLoader()