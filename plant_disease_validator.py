import json
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional, Any
import logging
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

class PlantDiseaseValidator:
    def __init__(self, database_path: str = "plant_disease_database.json", 
                 db_store_path: str = "plant_disease_sql.db"):
        self.database_path = database_path
        self.db_store_path = db_store_path
        self.disease_data = self._load_database()
        self.logger = self._setup_logger()
        self._init_sql_database()
    
    def _setup_logger(self) -> logging.Logger:
        """Setup logging configuration"""
        logger = logging.getLogger('PlantDiseaseValidator')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            # Create console handler
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            
            # Create file handler
            file_handler = logging.FileHandler('plant_diagnosis.log')
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        
        return logger
    
    def _load_database(self) -> Dict[str, Any]:
        """Load the plant disease database from JSON file"""
        try:
            with open(self.database_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
            self.logger.info(f"Successfully loaded database with {len(data['plant_diseases'])} diseases")
            return data
        except FileNotFoundError:
            self.logger.error(f"Database file not found: {self.database_path}")
            raise
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON format: {e}")
            raise
    
    def _init_sql_database(self):
        """Initialize SQLite database for additional functionality"""
        try:
            conn = sqlite3.connect(self.db_store_path)
            cursor = conn.cursor()
            
            # Create diagnosis history table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS diagnosis_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    image_path TEXT,
                    treatment_applied TEXT,
                    results TEXT,
                    notes TEXT
                )
            ''')
            
            # Create treatment tracking table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS treatment_tracking (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    disease_class TEXT NOT NULL,
                    treatment_type TEXT NOT NULL,
                    application_date TIMESTAMP,
                    dosage TEXT,
                    frequency TEXT,
                    results TEXT,
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
            conn.close()
            self.logger.info("SQL database initialized successfully")
            
        except sqlite3.Error as e:
            self.logger.error(f"SQL database initialization failed: {e}")
    
    def validate_disease(self, predicted_class: str, confidence: float, 
                        image_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Validate predicted disease class and return comprehensive information
        
        Args:
            predicted_class: The predicted disease class from model
            confidence: Model confidence score (0.0-1.0)
            image_path: Optional path to the diagnosed image
        
        Returns:
            Dictionary containing validation results and treatment information
        """
        try:
            # Check if class exists in database
            if predicted_class not in self.disease_data['plant_diseases']:
                return self._create_error_response(
                    f"Disease class '{predicted_class}' not found in database"
                )
            
            disease_info = self.disease_data['plant_diseases'][predicted_class]
            
            # Validate confidence score
            confidence_validation = self._validate_confidence(confidence, disease_info['severity'])
            
            # Generate treatment recommendations based on severity and confidence
            treatment_plan = self._generate_treatment_plan(disease_info, confidence)
            
            # Create comprehensive response
            response = {
                'validation_result': {
                    'is_valid': True,
                    'predicted_class': predicted_class,
                    'confidence': confidence,
                    'confidence_validation': confidence_validation,
                    'disease_name': disease_info['disease_name'],
                    'plant_type': disease_info['plant_type'],
                    'severity': disease_info['severity'],
                    'risk_assessment': self._assess_risk(disease_info, confidence),
                    'timestamp': datetime.now().isoformat()
                },
                'disease_information': {
                    'description': disease_info['description'],
                    'symptoms': disease_info['symptoms'],
                    'causes': disease_info['causes'],
                    'risk_factors': disease_info['risk_factors'],
                    'seasonality': disease_info['seasonality']
                },
                'treatment_recommendations': {
                    'immediate_actions': self._get_immediate_actions(disease_info['severity']),
                    'care_recommendations': disease_info['care_recommendations'],
                    'treatment_plan': treatment_plan,
                    'organic_treatments': disease_info['organic_treatments'],
                    'chemical_treatments': disease_info['chemical_treatments'],
                    'supplements': disease_info['supplements'],
                    'prevention_tips': disease_info['prevention_tips']
                },
                'recovery_information': {
                    'recovery_time': disease_info['recovery_time'],
                    'success_rate': disease_info['success_rate'],
                    'monitoring_schedule': self._generate_monitoring_schedule(disease_info['severity'])
                },
                'additional_data': {
                    'image_analysis': self._analyze_image_metadata(image_path) if image_path else None,
                    'environmental_factors': self._get_environmental_recommendations(disease_info),
                    'emergency_contacts': self._get_emergency_contacts(disease_info['severity'])
                }
            }
            
            # Log the diagnosis
            self._log_diagnosis(predicted_class, confidence, image_path, response)
            
            # Store in SQL database
            self._store_diagnosis_history(predicted_class, confidence, image_path)
            
            self.logger.info(f"Successfully validated disease: {predicted_class} with confidence {confidence:.2f}")
            
            return response
            
        except Exception as e:
            self.logger.error(f"Error validating disease: {e}")
            return self._create_error_response(str(e))
    
    def _validate_confidence(self, confidence: float, severity: str) -> Dict[str, Any]:
        """Validate confidence score based on disease severity"""
        confidence_thresholds = {
            'Very High': 0.85,
            'High': 0.75,
            'Medium': 0.65,
            'None': 0.50  # For healthy plants
        }
        
        threshold = confidence_thresholds.get(severity, 0.65)
        is_confident = confidence >= threshold
        
        return {
            'is_confident': is_confident,
            'threshold': threshold,
            'actual_confidence': confidence,
            'recommendation': 'Proceed with treatment' if is_confident else 'Consider second opinion'
        }
    
    def _generate_treatment_plan(self, disease_info: Dict[str, Any], confidence: float) -> List[str]:
        """Generate customized treatment plan based on disease severity and confidence"""
        base_plan = disease_info['treatment_plan'].copy()
        severity = disease_info['severity']
        
        # Add confidence-based modifications
        if confidence < 0.7:
            base_plan.insert(0, "Confirm diagnosis with additional testing if possible")
        
        # Add severity-based intensification
        if severity in ['High', 'Very High']:
            base_plan.extend([
                "Implement quarantine measures for affected plants",
                "Increase monitoring frequency to daily",
                "Prepare backup treatment options"
            ])
        
        return base_plan
    
    def _assess_risk(self, disease_info: Dict[str, Any], confidence: float) -> Dict[str, Any]:
        """Assess overall risk based on disease severity and confidence"""
        severity_scores = {
            'Very High': 4,
            'High': 3,
            'Medium': 2,
            'None': 0
        }
        
        severity_score = severity_scores.get(disease_info['severity'], 2)
        confidence_weight = min(confidence, 1.0)
        
        # Calculate overall risk score (0-10)
        risk_score = severity_score * 2.5 * confidence_weight
        
        risk_levels = {
            (0, 3): 'Low',
            (3, 6): 'Medium',
            (6, 8): 'High',
            (8, 11): 'Very High'
        }
        
        risk_level = 'Medium'
        for range_tuple, level in risk_levels.items():
            if range_tuple[0] <= risk_score < range_tuple[1]:
                risk_level = level
                break
        
        return {
            'risk_score': round(risk_score, 2),
            'risk_level': risk_level,
            'factors_considered': ['severity', 'confidence', 'disease_type'],
            'recommendations': self._get_risk_based_recommendations(risk_level)
        }
    
    def _get_risk_based_recommendations(self, risk_level: str) -> List[str]:
        """Get recommendations based on risk level"""
        recommendations = {
            'Very High': [
                "Immediate action required - high probability of plant loss",
                "Implement aggressive treatment protocol",
                "Isolate affected plants immediately",
                "Monitor nearby plants multiple times daily"
            ],
            'High': [
                "Begin treatment within 24 hours",
                "Increase monitoring frequency",
                "Prepare contingency plans",
                "Document treatment progress carefully"
            ],
            'Medium': [
                "Begin treatment within 48 hours",
                "Monitor progress weekly",
                "Implement preventive measures for surrounding plants",
                "Consider organic treatment options first"
            ],
            'Low': [
                "Monitor plant development",
                "Implement preventive care",
                "Regular health checks",
                "Maintain optimal growing conditions"
            ]
        }
        
        return recommendations.get(risk_level, [])
    
    def _get_immediate_actions(self, severity: str) -> List[str]:
        """Get immediate actions based on disease severity"""
        actions = {
            'Very High': [
                "🚨 ISOLATE plant immediately to prevent spread",
                "Remove and destroy severely affected parts",
                "Begin emergency treatment protocol",
                "Alert nearby plant owners if applicable"
            ],
            'High': [
                "Quarantine affected plant",
                "Remove infected leaves/parts carefully",
                "Begin treatment protocol within 24 hours",
                "Increase monitoring frequency"
            ],
            'Medium': [
                "Mark affected plant for monitoring",
                "Remove visibly infected parts",
                "Begin treatment within 48 hours",
                "Adjust environmental conditions if possible"
            ],
            'None': [
                "Continue regular monitoring",
                "Maintain optimal growing conditions",
                "Document plant health status",
                "Implement preventive measures"
            ]
        }
        
        return actions.get(severity, [])
    
    def _generate_monitoring_schedule(self, severity: str) -> Dict[str, str]:
        """Generate monitoring schedule based on disease severity"""
        schedules = {
            'Very High': {
                'frequency': 'Daily',
                'duration': 'Until resolved + 2 weeks',
                'checkpoints': ['Leaf health', 'New growth', 'Disease spread', 'Treatment effectiveness']
            },
            'High': {
                'frequency': 'Every 2-3 days',
                'duration': 'Until resolved + 1 week',
                'checkpoints': ['Symptom progression', 'New infections', 'Plant vigor', 'Treatment response']
            },
            'Medium': {
                'frequency': 'Weekly',
                'duration': '4 weeks minimum',
                'checkpoints': ['Overall plant health', 'Disease symptoms', 'Growth patterns', 'Environmental factors']
            },
            'None': {
                'frequency': 'Bi-weekly',
                'duration': 'Ongoing',
                'checkpoints': ['General health', 'Pest presence', 'Growth rate', 'Environmental conditions']
            }
        }
        
        return schedules.get(severity, schedules['Medium'])
    
    def _analyze_image_metadata(self, image_path: str) -> Optional[Dict[str, Any]]:
        """Analyze image metadata for additional context"""
        try:
            with Image.open(image_path) as img:
                return {
                    'image_size': img.size,
                    'format': img.format,
                    'mode': img.mode,
                    'file_size': Path(image_path).stat().st_size if Path(image_path).exists() else None
                }
        except Exception as e:
            self.logger.warning(f"Could not analyze image metadata: {e}")
            return None
    
    def _get_environmental_recommendations(self, disease_info: Dict[str, Any]) -> Dict[str, Any]:
        """Get environmental recommendations based on disease type"""
        recommendations = {
            'watering': "Use drip irrigation to avoid leaf wetness",
            'temperature': "Maintain optimal temperature range for plant type",
            'humidity': "Ensure proper ventilation to reduce humidity",
            'light': "Provide adequate sunlight for plant health",
            'spacing': "Maintain proper plant spacing for air circulation"
        }
        
        # Customize based on specific disease
        if 'bacterial' in disease_info['disease_name'].lower():
            recommendations['watering'] = "Avoid overhead watering completely"
            recommendations['humidity'] = "Reduce humidity below 70% if possible"
        
        elif 'fungal' in disease_info['description'].lower():
            recommendations['spacing'] = "Increase spacing by 20% for better air flow"
            recommendations['watering'] = "Water in morning to allow leaves to dry"
        
        return recommendations
    
    def _get_emergency_contacts(self, severity: str) -> List[str]:
        """Get emergency contact recommendations based on severity"""
        if severity in ['Very High', 'High']:
            return [
                "Local agricultural extension office",
                "Certified plant pathologist",
                "Commercial crop consultant",
                "University plant disease clinic"
            ]
        return []
    
    def _log_diagnosis(self, predicted_class: str, confidence: float, 
                      image_path: Optional[str], response: Dict[str, Any]):
        """Log diagnosis details"""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'predicted_class': predicted_class,
            'confidence': confidence,
            'image_path': image_path,
            'severity': response['validation_result']['severity'],
            'risk_level': response['validation_result']['risk_assessment']['risk_level']
        }
        
        self.logger.info(f"Diagnosis logged: {log_entry}")
    
    def _store_diagnosis_history(self, predicted_class: str, confidence: float, 
                               image_path: Optional[str]):
        """Store diagnosis in SQL database"""
        try:
            conn = sqlite3.connect(self.db_store_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO diagnosis_history 
                (predicted_class, confidence, image_path)
                VALUES (?, ?, ?)
            ''', (predicted_class, confidence, image_path))
            
            conn.commit()
            conn.close()
            
        except sqlite3.Error as e:
            self.logger.error(f"Failed to store diagnosis history: {e}")
    
    def _create_error_response(self, error_message: str) -> Dict[str, Any]:
        """Create standardized error response"""
        return {
            'validation_result': {
                'is_valid': False,
                'error': error_message,
                'timestamp': datetime.now().isoformat()
            },
            'disease_information': None,
            'treatment_recommendations': None,
            'recovery_information': None,
            'additional_data': None
        }
    
    def get_all_classes(self) -> List[str]:
        """Get list of all available disease classes"""
        return list(self.disease_data['plant_diseases'].keys())
    
    def get_plant_types(self) -> List[str]:
        """Get list of all plant types in database"""
        return list(set([disease['plant_type'] for disease in self.disease_data['plant_diseases'].values()]))
    
    def search_diseases(self, query: str) -> List[Dict[str, Any]]:
        """Search diseases by name, symptoms, or description"""
        query = query.lower()
        results = []
        
        for class_name, disease_info in self.disease_data['plant_diseases'].items():
            # Search in multiple fields
            search_fields = [
                disease_info['disease_name'],
                disease_info['description'],
                ' '.join(disease_info['symptoms']),
                ' '.join(disease_info['causes'])
            ]
            
            search_text = ' '.join(search_fields).lower()
            
            if query in search_text:
                results.append({
                    'class_name': class_name,
                    'disease_name': disease_info['disease_name'],
                    'plant_type': disease_info['plant_type'],
                    'severity': disease_info['severity'],
                    'match_reason': self._explain_match(query, disease_info)
                })
        
        return results
    
    def _explain_match(self, query: str, disease_info: Dict[str, Any]) -> str:
        """Explain why a disease matched the search query"""
        query = query.lower()
        
        if query in disease_info['disease_name'].lower():
            return "Disease name match"
        elif query in disease_info['description'].lower():
            return "Description match"
        elif any(query in symptom.lower() for symptom in disease_info['symptoms']):
            return "Symptom match"
        elif any(query in cause.lower() for cause in disease_info['causes']):
            return "Cause match"
        
        return "Partial match in text"
    
    def get_disease_statistics(self) -> Dict[str, Any]:
        """Get statistics about the disease database"""
        diseases = self.disease_data['plant_diseases']
        
        # Count by plant type
        plant_type_count = {}
        severity_count = {}
        
        for disease in diseases.values():
            plant_type = disease['plant_type']
            severity = disease['severity']
            
            plant_type_count[plant_type] = plant_type_count.get(plant_type, 0) + 1
            severity_count[severity] = severity_count.get(severity, 0) + 1
        
        return {
            'total_diseases': len(diseases),
            'plant_type_distribution': plant_type_count,
            'severity_distribution': severity_count,
            'success_rate_average': np.mean([float(disease['success_rate'].strip('%')) for disease in diseases.values() if disease['success_rate'] != 'N/A']),
            'recovery_times': list(set([disease['recovery_time'] for disease in diseases.values()]))
        }
    
    def export_treatment_plan(self, predicted_class: str, output_format: str = 'text') -> str:
        """Export treatment plan in various formats"""
        if predicted_class not in self.disease_data['plant_diseases']:
            return f"Error: Disease class '{predicted_class}' not found"
        
        disease_info = self.disease_data['plant_diseases'][predicted_class]
        
        if output_format == 'text':
            return self._generate_text_report(disease_info)
        elif output_format == 'markdown':
            return self._generate_markdown_report(disease_info)
        else:
            return "Unsupported format. Use 'text' or 'markdown'"
    
    def _generate_text_report(self, disease_info: Dict[str, Any]) -> str:
        """Generate text format treatment report"""
        report = f"""
        PLANT DISEASE TREATMENT PLAN
        ============================
        
        Disease: {disease_info['disease_name']}
        Plant Type: {disease_info['plant_type']}
        Severity: {disease_info['severity']}
        
        DESCRIPTION:
        {disease_info['description']}
        
        SYMPTOMS:
        {chr(10).join(['• ' + symptom for symptom in disease_info['symptoms']])}
        
        IMMEDIATE ACTIONS:
        {chr(10).join(['• ' + action for action in disease_info['care_recommendations'][:3]])}
        
        TREATMENT PLAN:
        {chr(10).join(['• ' + step for step in disease_info['treatment_plan']])}
        
        ORGANIC TREATMENTS:
        {chr(10).join(['• ' + treatment for treatment in disease_info['organic_treatments']])}
        
        CHEMICAL TREATMENTS:
        {chr(10).join(['• ' + treatment for treatment in disease_info['chemical_treatments']])}
        
        SUPPLEMENTS:
        Organic: {', '.join(disease_info['supplements']['organic'])}
        Chemical: {', '.join(disease_info['supplements']['chemical'])}
        Micronutrients: {', '.join(disease_info['supplements']['micronutrients'])}
        
        PREVENTION:
        {chr(10).join(['• ' + tip for tip in disease_info['prevention_tips']])}
        
        RECOVERY: {disease_info['recovery_time']}
        SUCCESS RATE: {disease_info['success_rate']}
        
        Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """
        
        return report
    
    def _generate_markdown_report(self, disease_info: Dict[str, Any]) -> str:
        """Generate markdown format treatment report"""
        report = f"""# Plant Disease Treatment Plan

## {disease_info['disease_name']} - {disease_info['plant_type']}

**Severity:** {disease_info['severity']}  
**Success Rate:** {disease_info['success_rate']}  
**Recovery Time:** {disease_info['recovery_time']}

### Description
{disease_info['description']}

### Symptoms
{chr(10).join(['- ' + symptom for symptom in disease_info['symptoms']])}

### Immediate Actions
{chr(10).join(['- ' + action for action in disease_info['care_recommendations'][:3]])}

### Treatment Plan
{chr(10).join(['- ' + step for step in disease_info['treatment_plan']])}

### Organic Treatments
{chr(10).join(['- ' + treatment for treatment in disease_info['organic_treatments']])}

### Chemical Treatments
{chr(10).join(['- ' + treatment for treatment in disease_info['chemical_treatments']])}

### Supplements
- **Organic:** {', '.join(disease_info['supplements']['organic'])}
- **Chemical:** {', '.join(disease_info['supplements']['chemical'])}
- **Micronutrients:** {', '.join(disease_info['supplements']['micronutrients'])}

### Prevention Tips
{chr(10).join(['- ' + tip for tip in disease_info['prevention_tips']])}

*Generated on {datetime.now().strftime('%Y-%m-%d at %H:%M:%S')}*
"""
        return report


# Example usage and testing
if __name__ == "__main__":
    # Initialize the validator
    validator = PlantDiseaseValidator()
    
    # Test with a sample disease prediction
    result = validator.validate_disease(
        predicted_class="Tomato_Early_blight",
        confidence=0.92,
        image_path="sample_tomato.jpg"
    )
    
    print("Available classes:", validator.get_all_classes())
    print("Plant types:", validator.get_plant_types())
    
    # Print validation result
    if result['validation_result']['is_valid']:
        print(f"\n✅ Validated: {result['validation_result']['disease_name']}")
        print(f"Confidence: {result['validation_result']['confidence']:.2f}")
        print(f"Risk Level: {result['validation_result']['risk_assessment']['risk_level']}")
        
        # Export treatment plan
        treatment_plan = validator.export_treatment_plan("Tomato_Early_blight", "markdown")
        print("\n" + treatment_plan)
        
        # Get statistics
        stats = validator.get_disease_statistics()
        print(f"\nDatabase Statistics:")
        print(f"Total diseases: {stats['total_diseases']}")
        print(f"Plant type distribution: {stats['plant_type_distribution']}")
    
    else:
        print("❌ Validation failed:", result['validation_result']['error'])
    
    # Test search functionality
    search_results = validator.search_diseases("bacterial")
    print(f"\nSearch results for 'bacterial': {len(search_results)} diseases found")
    
    for result in search_results[:3]:  # Show first 3 results
        print(f" - {result['disease_name']} ({result['plant_type']})")