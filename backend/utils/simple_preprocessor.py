"""
Simple preprocessor for demo purposes
"""

from typing import Dict, List, Any, Tuple

class InsuranceDataPreprocessor:
    def __init__(self):
        pass
        
    def validate_raw_input(self, data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        # Basic validation
        required_fields = [
            'age_of_driver', 'safety_rating', 'annual_income', 'high_education',
            'address_change', 'past_num_of_claims', 'witness_present', 
            'liab_prct', 'police_report', 'age_of_vehicle', 'vehicle_price',
            'total_claim', 'injury_claim', 'policy_deductible', 'annual_premium',
            'days_open', 'form_defects'
        ]
        
        errors = []
        for field in required_fields:
            if field not in data:
                errors.append(f"Missing field: {field}")
        
        return len(errors) == 0, errors
        
    def clean_and_process_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        # Return data as-is for demo
        return data
        
    def create_sample_data(self) -> Dict[str, Any]:
        return {
            'age_of_driver': 35,
            'safety_rating': 75,
            'annual_income': 55000,
            'high_education': 1,
            'address_change': 0,
            'past_num_of_claims': 1,
            'witness_present': 1,
            'liab_prct': 50,
            'police_report': 1,
            'age_of_vehicle': 5,
            'vehicle_price': 28000,
            'total_claim': 15000,
            'injury_claim': 3000,
            'policy_deductible': 1000,
            'annual_premium': 1200,
            'days_open': 8,
            'form_defects': 2
        }
        
    def get_feature_descriptions(self) -> Dict[str, str]:
        return {
            'age_of_driver': 'Age of the driver',
            'total_claim': 'Total claim amount',
            'vehicle_price': 'Vehicle price'
        }

class BatchPreprocessor:
    def __init__(self):
        self.preprocessor = InsuranceDataPreprocessor()
        
    def process_csv_file(self, file_content: str) -> Tuple[List[Dict], List[str]]:
        return [], ["CSV processing not implemented in demo mode"]