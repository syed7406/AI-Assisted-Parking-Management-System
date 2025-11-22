from flask import Flask, request, jsonify
from flask_cors import CORS
import mysql.connector
from datetime import datetime, timedelta
import math
import os
from ml_models import ParkingDurationPredictor, SlotRecommenderML, OccupancyPredictor
from sklearn.ensemble import GradientBoostingClassifier
from joblib import dump
import joblib
# 'data_loader' is optional and will be imported later with a fallback if unavailable
import pandas as pd
from sklearn.datasets import make_classification
import sys
try:
    # Try to import a user-provided data loader module (if available)
    try:
        from data_loader import load_training_data
    except ImportError:
        print("Warning: data_loader module not found. Using fallback synthetic data generator.")
        from sklearn.datasets import make_classification

        def load_training_data(n_samples=1000, n_features=10, n_informative=5, random_state=42):
            """
            Generate a synthetic classification dataset for training fallback ML models.
            Returns X_train, y_train compatible with scikit-learn.
            """
            X, y = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=n_informative,
                n_redundant=0,
                n_clusters_per_class=1,
                random_state=random_state
            )
            return X, y
except Exception as e:
    # Fallback: create a synthetic training-data generator so the app can run without the external module
    print(f"Warning: data_loader not found ({e}), falling back to synthetic training data generator.")
    from sklearn.datasets import make_classification

    def load_training_data(n_samples=1000, n_features=10, n_informative=5, random_state=42):
        """
        Generate a synthetic classification dataset for training fallback ML models.
        Returns X_train, y_train compatible with scikit-learn.
        """
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=0,
            n_clusters_per_class=1,
            random_state=random_state
        )
        return X, y

app = Flask(__name__)
CORS(app)

# Database configuration
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'syed7406',  # Change this
    'database': 'parkingManagement'
}

# ===== INITIALIZE ML MODELS =====
print("=" * 70)
print("🤖 Initializing ML Models...")
print("=" * 70)

# Create model instances
duration_predictor = ParkingDurationPredictor()
slot_recommender = SlotRecommenderML()
occupancy_predictor = OccupancyPredictor()

# Try loading enhanced models (v2) first, fallback to v1, then fallback to no model
print("\n🔍 Loading trained models...")

# Duration Predictor
try:
    ml_enabled_duration = duration_predictor.load('models/duration_model_v2.pkl')
except Exception as e:
    print(f"Error loading model: {e}")
    ml_enabled_duration = False

if ml_enabled_duration:
    print("   ✅ Loaded enhanced Duration Model v2")
elif os.path.exists('models/duration_model.pkl'):
    ml_enabled_duration = duration_predictor.load('models/duration_model.pkl')
    if ml_enabled_duration:
        print("   ✅ Loaded Duration Model v1")
else:
    ml_enabled_duration = False
    print("   ⚠️  Duration model not found - using rule-based fallback")

# Slot Recommender
if os.path.exists('models/slot_recommender_v2.pkl'):
    ml_enabled_slot = slot_recommender.load('models/slot_recommender_v2.pkl')
    if ml_enabled_slot:
        print("   ✅ Loaded enhanced Slot Recommender v2")
elif os.path.exists('models/slot_recommender.pkl'):
    ml_enabled_slot = slot_recommender.load('models/slot_recommender.pkl')
    if ml_enabled_slot:
        print("   ✅ Loaded Slot Recommender v1")
else:
    ml_enabled_slot = False
    print("   ⚠️  Slot recommender not found - using rule-based fallback")

# Occupancy Predictor
if os.path.exists('models/occupancy_model_v2.pkl'):
    ml_enabled_occupancy = occupancy_predictor.load('models/occupancy_model_v2.pkl')
    if ml_enabled_occupancy:
        print("   ✅ Loaded enhanced Occupancy Model v2")
elif os.path.exists('models/occupancy_model.pkl'):
    ml_enabled_occupancy = occupancy_predictor.load('models/occupancy_model.pkl')
    if ml_enabled_occupancy:
        print("   ✅ Loaded Occupancy Model v1")
else:
    ml_enabled_occupancy = False
    print("   ⚠️  Occupancy model not found - using rule-based fallback")

# Consolidate ML status
ml_enabled = {
    'duration': ml_enabled_duration,
    'slot': ml_enabled_slot,
    'occupancy': ml_enabled_occupancy
}

print("\n" + "=" * 70)
if all(ml_enabled.values()):
    print("✅ ALL ML MODELS LOADED SUCCESSFULLY!")
    print("🧠 AI Mode: FULL MACHINE LEARNING")
elif any(ml_enabled.values()):
    print("⚠️  HYBRID MODE: ML + Rule-based")
    print(f"   Duration: {'✅ ML' if ml_enabled['duration'] else '❌ Rules'}")
    print(f"   Slot Recommendation: {'✅ ML' if ml_enabled['slot'] else '❌ Rules'}")
    print(f"   Occupancy: {'✅ ML' if ml_enabled['occupancy'] else '❌ Rules'}")
    print("\n💡 To enable full ML mode: Run 'python train_models.py'")
else:
    print("⚠️  NO ML MODELS FOUND - Using rule-based algorithms")
    print("💡 To enable ML: Run 'python train_models.py'")
print("=" * 70)

def get_db_connection():
    """Create and return a database connection"""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except mysql.connector.Error as e:
        print(f"Database connection error: {e}")
        return None

# ===== NEW: DYNAMIC CAR REGISTRATION =====

@app.route('/register-car', methods=['POST'])
def register_car():
    """Register a new car (Guest or Full Registration)"""
    data = request.get_json()
    
    number_plate = data.get('number_plate', '').strip().upper()
    vehicle_type = data.get('vehicle_type', 'Sedan')
    brand = data.get('brand', 'Unknown')
    model = data.get('model', 'Unknown')
    colour = data.get('colour', 'Unknown')
    
    # Owner details (optional for guest)
    owner_name = data.get('owner_name', 'Guest User')
    contact = data.get('contact', '0000000000')
    email = data.get('email', 'guest@parking.com')
    is_guest = data.get('is_guest', True)
    
    if not number_plate:
        return jsonify({'error': 'Number plate is required'}), 400
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        
        # Check if car already exists
        cursor.execute("SELECT CarID, NumberPlate FROM Car WHERE NumberPlate = %s", (number_plate,))
        existing_car = cursor.fetchone()
        
        if existing_car:
            cursor.close()
            conn.close()
            return jsonify({
                'success': True,
                'message': 'Car already registered',
                'car_id': existing_car['CarID'],
                'number_plate': existing_car['NumberPlate'],
                'already_exists': True
            })
        
        # Create or get owner
        if is_guest:
            # Use default guest owner or create new
            cursor.execute("""
                SELECT OwnerID FROM Owner 
                WHERE ContactNo = %s OR (IsGuest = TRUE AND Name = 'Guest User')
                LIMIT 1
            """, (contact,))
            owner = cursor.fetchone()
            
            if not owner:
                cursor.execute("""
                    INSERT INTO Owner (Name, ContactNo, Email, Identity, MembershipType, IsGuest)
                    VALUES (%s, %s, %s, %s, 'Guest', TRUE)
                """, (owner_name, contact, email, f'GUEST-{contact}'))
                owner_id = cursor.lastrowid
            else:
                owner_id = owner['OwnerID']
        else:
            # Full registration
            cursor.execute("""
                INSERT INTO Owner (Name, ContactNo, Email, Identity, MembershipType, IsGuest)
                VALUES (%s, %s, %s, %s, 'Regular', FALSE)
            """, (owner_name, contact, email, f'REG-{contact}'))
            owner_id = cursor.lastrowid
        
        # Register car
        cursor.execute("""
            INSERT INTO Car (NumberPlate, Brand, Model, Colour, VehicleType, OwnerID, IsGuest)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (number_plate, brand, model, colour, vehicle_type, owner_id, is_guest))
        
        car_id = cursor.lastrowid
        conn.commit()
        cursor.close()
        conn.close()
        
        return jsonify({
            'success': True,
            'message': f'Car {number_plate} registered successfully',
            'car_id': car_id,
            'number_plate': number_plate,
            'owner_id': owner_id,
            'is_guest': is_guest
        })
        
    except Exception as e:
        conn.rollback()
        print(f"Registration error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/quick-register-and-park', methods=['POST'])
def quick_register_and_park():
    """Quick registration + AI recommendation + check-in in one go"""
    data = request.get_json()
    
    number_plate = data.get('number_plate', '').strip().upper()
    vehicle_type = data.get('vehicle_type', 'Sedan')
    contact = data.get('contact', '0000000000')
    owner_name = data.get('owner_name', 'Guest User')
    
    if not number_plate:
        return jsonify({'error': 'Number plate is required'}), 400
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        
        # Check if car exists
        cursor.execute("SELECT CarID FROM Car WHERE NumberPlate = %s", (number_plate,))
        car = cursor.fetchone()
        
        if car:
            car_id = car['CarID']
        else:
            # Register new car
            cursor.execute("""
                SELECT OwnerID FROM Owner WHERE ContactNo = %s LIMIT 1
            """, (contact,))
            owner = cursor.fetchone()
            
            if not owner:
                cursor.execute("""
                    INSERT INTO Owner (Name, ContactNo, Email, Identity, MembershipType, IsGuest)
                    VALUES (%s, %s, %s, %s, 'Guest', TRUE)
                """, (owner_name, contact, f'{contact}@guest.com', f'GUEST-{contact}'))
                owner_id = cursor.lastrowid
            else:
                owner_id = owner['OwnerID']
            
            cursor.execute("""
                INSERT INTO Car (NumberPlate, Brand, Model, VehicleType, OwnerID, IsGuest)
                VALUES (%s, 'Unknown', 'Unknown', %s, %s, TRUE)
            """, (number_plate, vehicle_type, owner_id))
            car_id = cursor.lastrowid
        
        conn.commit()
        cursor.close()
        conn.close()
        
        # Get AI recommendation
        recommendation = recommend_slot_ml(car_id)
        
        if 'error' in recommendation:
            return jsonify(recommendation), 400
        
        return jsonify({
            'success': True,
            'car_id': car_id,
            'number_plate': number_plate,
            'recommendation': recommendation
        })
        
    except Exception as e:
        conn.rollback()
        print(f"Quick register error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/check-car-exists', methods=['GET'])
def check_car_exists():
    """Check if a car with given number plate exists"""
    plate = request.args.get('plate', '').strip().upper()
    
    if not plate:
        return jsonify({'exists': False})
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT c.CarID, c.NumberPlate, c.Brand, c.Model, c.VehicleType, c.Colour,
                   o.Name as OwnerName, o.ContactNo, c.IsGuest
            FROM Car c
            LEFT JOIN Owner o ON c.OwnerID = o.OwnerID
            WHERE c.NumberPlate = %s
        """, (plate,))
        car = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if car:
            return jsonify({
                'exists': True,
                'car': car
            })
        else:
            return jsonify({'exists': False})
            
    except Exception as e:
        print(f"Check car error: {e}")
        return jsonify({'error': str(e)}), 500

# ===== IMPROVED SEARCH FUNCTIONALITY =====

@app.route('/search', methods=['GET'])
def search():
    """Search cars, owners, slots, and records"""
    query = request.args.get('q', '').strip()
    
    if not query or len(query) < 2:
        return jsonify({'success': False, 'error': 'Query too short'}), 400
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        results = {
            'cars': [],
            'owners': [],
            'slots': [],
            'active_parking': []
        }
        
        # Search cars
        cursor.execute("""
            SELECT c.*, o.Name as OwnerName, o.ContactNo
            FROM Car c
            LEFT JOIN Owner o ON c.OwnerID = o.OwnerID
            WHERE c.NumberPlate LIKE %s 
               OR c.Brand LIKE %s 
               OR c.Model LIKE %s
            LIMIT 20
        """, (f'%{query}%', f'%{query}%', f'%{query}%'))
        results['cars'] = cursor.fetchall()
        
        # Search owners
        cursor.execute("""
            SELECT * FROM Owner
            WHERE Name LIKE %s 
               OR ContactNo LIKE %s 
               OR Email LIKE %s
            LIMIT 20
        """, (f'%{query}%', f'%{query}%', f'%{query}%'))
        results['owners'] = cursor.fetchall()
        
        # Search slots
        cursor.execute("""
            SELECT * FROM Parking_Slot
            WHERE SlotNo LIKE %s 
               OR SlotType LIKE %s
            LIMIT 20
        """, (f'%{query}%', f'%{query}%'))
        results['slots'] = cursor.fetchall()
        
        # Search active parking
        cursor.execute("""
            SELECT pr.*, c.NumberPlate, c.Brand, c.Model, 
                   ps.SlotNo, o.Name as OwnerName
            FROM Parking_Record pr
            JOIN Car c ON pr.CarID = c.CarID
            JOIN Parking_Slot ps ON pr.SlotID = ps.SlotID
            JOIN Owner o ON c.OwnerID = o.OwnerID
            WHERE pr.Status = 'Active' 
              AND (c.NumberPlate LIKE %s 
                   OR c.Brand LIKE %s 
                   OR o.Name LIKE %s
                   OR ps.SlotNo LIKE %s)
            LIMIT 20
        """, (f'%{query}%', f'%{query}%', f'%{query}%', f'%{query}%'))
        results['active_parking'] = cursor.fetchall()
        
        cursor.close()
        conn.close()
        
        return jsonify({
            'success': True,
            'query': query,
            'results': results
        })
        
    except Exception as e:
        print(f"Search error: {e}")
        return jsonify({'error': str(e)}), 500

# ===== ML-POWERED DURATION PREDICTION =====

def predict_parking_duration_ml(car_id):
    """ML-powered parking duration prediction"""
    conn = get_db_connection()
    if not conn:
        return {'error': 'Database connection failed'}
    
    try:
        cursor = conn.cursor(dictionary=True)
        
        cursor.execute("""
            SELECT c.*, o.MembershipType
            FROM Car c
            LEFT JOIN Owner o ON c.OwnerID = o.OwnerID
            WHERE c.CarID = %s
        """, (car_id,))
        car = cursor.fetchone()
        
        if not car:
            return {'error': 'Car not found'}
        
        cursor.execute("""
            SELECT AVG(TIME_TO_SEC(Duration)/60) as avg_minutes
            FROM Parking_Record
            WHERE CarID = %s AND Status = 'Completed' AND Duration IS NOT NULL
        """, (car_id,))
        history = cursor.fetchone()
        avg_history = history['avg_minutes'] or 120
        
        cursor.close()
        conn.close()
        
        now = datetime.now()
        features = {
            'hour': now.hour,
            'day_of_week': now.isoweekday(),
            'vehicle_type': car['VehicleType'] or 'Sedan',
            'slot_type': 'Compact',
            'floor': 1,
            'membership': car['MembershipType'] or 'Regular',
            'avg_duration_history': avg_history
        }
        
        if ml_enabled['duration']:
            ml_prediction = duration_predictor.predict(features)
            
            return {
                'success': True,
                'method': 'Machine Learning',
                'model': 'Random Forest Regressor',
                'predicted_duration': {
                    'hours': ml_prediction['predicted_hours'],
                    'minutes': ml_prediction['remaining_minutes'],
                    'total_minutes': ml_prediction['predicted_minutes'],
                    'formatted': f"{ml_prediction['predicted_hours']}h {ml_prediction['remaining_minutes']}m"
                },
                'expected_checkout': (now + timedelta(minutes=ml_prediction['predicted_minutes'])).strftime('%Y-%m-%d %H:%M:%S'),
                'confidence': f"{ml_prediction['confidence']}% (ML Model)",
                'ml_powered': True
            }
        else:
            total_minutes = int(avg_history)
            hours = total_minutes // 60
            minutes = total_minutes % 60
            
            return {
                'success': True,
                'method': 'Rule-based (Historical Average)',
                'predicted_duration': {
                    'hours': hours,
                    'minutes': minutes,
                    'total_minutes': total_minutes,
                    'formatted': f"{hours}h {minutes}m"
                },
                'expected_checkout': (now + timedelta(minutes=total_minutes)).strftime('%Y-%m-%d %H:%M:%S'),
                'confidence': '70% (Historical Data)',
                'ml_powered': False
            }
        
    except Exception as e:
        print(f"Duration prediction error: {e}")
        return {'error': str(e)}

# ===== ML-POWERED SLOT RECOMMENDATION =====

def recommend_slot_ml(car_id):
    """ML-powered slot recommendation"""
    conn = get_db_connection()
    if not conn:
        return {'error': 'Database connection failed'}
    
    try:
        cursor = conn.cursor(dictionary=True)
        
        cursor.execute("""
            SELECT c.*, o.MembershipType, o.Name as OwnerName
            FROM Car c
            LEFT JOIN Owner o ON c.OwnerID = o.OwnerID
            WHERE c.CarID = %s
        """, (car_id,))
        car = cursor.fetchone()
        
        if not car:
            return {'error': 'Car not found'}
        
        cursor.execute("""
            SELECT SlotID, SlotNo, SlotType, Floor, Zone, PricePerHour
            FROM Parking_Slot
            WHERE Status = 'Available'
        """)
        available_slots = cursor.fetchall()
        
        if not available_slots:
            return {'error': 'No available slots'}
        
        cursor.execute("""
            SELECT SlotID, COUNT(*) as usage_count
            FROM Parking_Record
            WHERE Status = 'Completed'
            GROUP BY SlotID
        """)
        usage_stats = {row['SlotID']: row['usage_count'] for row in cursor.fetchall()}
        
        cursor.execute("""
            SELECT ps.SlotType, COUNT(*) as count
            FROM Parking_Record pr
            JOIN Parking_Slot ps ON pr.SlotID = ps.SlotID
            WHERE pr.CarID = %s AND pr.Status = 'Completed'
            GROUP BY ps.SlotType
            ORDER BY count DESC
            LIMIT 1
        """, (car_id,))
        pref = cursor.fetchone()
        preferred_type = pref['SlotType'] if pref else None
        
        cursor.close()
        conn.close()
        
        now = datetime.now()
        scored_slots = []
        
        for slot in available_slots:
            features = {
                'vehicle_type': car['VehicleType'] or 'Sedan',
                'slot_type': slot['SlotType'],
                'floor': slot['Floor'],
                'zone': slot['Zone'],
                'price_per_hour': float(slot['PricePerHour']),
                'hour': now.hour,
                'slot_usage_count': usage_stats.get(slot['SlotID'], 0),
                'avg_occupancy_rate': 0.5,
                'user_preference_score': 1.0 if slot['SlotType'] == preferred_type else 0.5,
                'membership': car['MembershipType'] or 'Regular'
            }
            
            if ml_enabled['slot']:
                ml_score = slot_recommender.predict_score(features)
                base_score = ml_score * 100
                method = 'ML'
            else:
                base_score = calculate_rule_based_score(slot, car, usage_stats, now)
                method = 'Rules'
            
            reasons = generate_reasons(slot, car, features, preferred_type)
            
            scored_slots.append({
                'slot_id': slot['SlotID'],
                'slot_no': slot['SlotNo'],
                'slot_type': slot['SlotType'],
                'floor': slot['Floor'],
                'zone': slot['Zone'],
                'price_per_hour': float(slot['PricePerHour']),
                'score': base_score,
                'confidence': min(99, int(base_score)),
                'reasons': reasons[:4],
                'method': method
            })
        
        scored_slots.sort(key=lambda x: x['score'], reverse=True)
        
        return {
            'success': True,
            'ml_powered': ml_enabled['slot'],
            'model_type': 'Random Forest Classifier' if ml_enabled['slot'] else 'Rule-based',
            'car_info': {
                'car_id': car['CarID'],
                'brand': car['Brand'],
                'model': car['Model'],
                'plate': car['NumberPlate'],
                'owner': car['OwnerName'],
                'membership': car['MembershipType']
            },
            'recommendations': scored_slots[:5],
            'best_slot': scored_slots[0] if scored_slots else None,
            'total_available': len(available_slots),
            'timestamp': now.strftime('%Y-%m-%d %H:%M:%S')
        }
        
    except Exception as e:
        print(f"Recommendation error: {e}")
        return {'error': str(e)}

def calculate_rule_based_score(slot, car, usage_stats, now):
    """Fallback rule-based scoring"""
    score = 50
    
    vehicle_type = car['VehicleType'] or 'Sedan'
    if (slot['SlotType'] == 'EV' and vehicle_type == 'EV') or \
       (slot['SlotType'] == 'Large' and vehicle_type == 'SUV') or \
       (slot['SlotType'] == 'Compact' and vehicle_type in ['Sedan', 'Hatchback']):
        score += 30
    else:
        score += 15
    
    if slot['Floor'] == 1:
        score += 15
    elif slot['Floor'] == 2:
        score += 10
    
    usage = usage_stats.get(slot['SlotID'], 0)
    if usage < 5:
        score += 10
    
    return min(100, score)

def generate_reasons(slot, car, features, preferred_type):
    """Generate human-readable reasons"""
    reasons = []
    
    if features['vehicle_type'] == 'EV' and slot['SlotType'] == 'EV':
        reasons.append("🔋 Perfect EV match with charging")
    elif features['vehicle_type'] == 'SUV' and slot['SlotType'] == 'Large':
        reasons.append("🚙 Ideal for your SUV")
    elif features['vehicle_type'] in ['Sedan', 'Hatchback'] and slot['SlotType'] == 'Compact':
        reasons.append("🚗 Perfect compact fit")
    else:
        reasons.append("✓ Compatible parking space")
    
    if slot['Floor'] == 1:
        reasons.append("🏢 Ground floor - easy access")
    elif slot['Floor'] == 2:
        reasons.append("🏢 First floor parking")
    
    if slot['SlotType'] == preferred_type:
        reasons.append("💡 Matches your usual preference")
    
    if float(slot['PricePerHour']) < 60:
        reasons.append("💰 Economical pricing")
    
    if slot['Zone'] == 'A':
        reasons.append("📍 Prime location - Zone A")
    
    if features['hour'] in [9, 10, 11, 18, 19, 20]:
        reasons.append("⏰ Optimized for peak hours")
    
    return reasons

# ===== ML-POWERED OCCUPANCY PREDICTION =====

@app.route('/predict-occupancy', methods=['GET'])
def predict_occupancy():
    """Predict future occupancy"""
    hour = request.args.get('hour', datetime.now().hour, type=int)
    day = request.args.get('day', datetime.now().isoweekday(), type=int)
    
    if ml_enabled['occupancy']:
        occupancy_rate = occupancy_predictor.predict(hour, day)
        method = 'Machine Learning (Gradient Boosting)'
    else:
        occupancy_rate = 0.5
        if hour in [9, 10, 11, 18, 19, 20]:
            occupancy_rate = 0.7
        if day in [6, 7]:
            occupancy_rate += 0.1
        method = 'Rule-based estimation'
    
    return jsonify({
        'success': True,
        'hour': hour,
        'day_of_week': day,
        'predicted_occupancy_rate': round(occupancy_rate, 3),
        'predicted_percentage': f"{round(occupancy_rate * 100, 1)}%",
        'method': method,
        'ml_powered': ml_enabled['occupancy']
    })

# ===== MAIN ROUTES =====

@app.route('/')
def home():
    return jsonify({
        'message': '🤖 AI-Assisted Smart Parking Management System v5.0',
        'version': '5.0 - Dynamic Registration Edition',
        'status': 'running',
        'developers': 'SAURABH R & SYED ABDUL HAMEED',
        'ml_status': {
            'duration_prediction': '✅ ML' if ml_enabled['duration'] else '⚠️ Rules',
            'slot_recommendation': '✅ ML' if ml_enabled['slot'] else '⚠️ Rules',
            'occupancy_prediction': '✅ ML' if ml_enabled['occupancy'] else '⚠️ Rules'
        },
        'new_features': [
            '🆕 Dynamic Car Registration',
            '🆕 Guest Parking Mode',
            '🆕 Quick Register & Park',
            '🆕 Advanced Search',
            '🆕 Check Car Exists API'
        ],
        'endpoints': {
            'register_car': '/register-car',
            'quick_register_and_park': '/quick-register-and-park',
            'check_car_exists': '/check-car-exists?plate=KA01AB1234',
            'search': '/search?q=query',
            'recommend': '/recommend/<car_id>',
            'predict_duration': '/predict-duration/<car_id>',
            'predict_occupancy': '/predict-occupancy',
            'slots': '/slots',
            'checkin': '/checkin',
            'checkout': '/checkout',
            'checkout_by_plate': '/checkout-by-plate',
            'current_parking': '/current-parking',
            'analytics': '/analytics',
            'stats': '/stats'
        }
    })

@app.route('/recommend/<int:car_id>', methods=['GET'])
def get_recommendation(car_id):
    """ML-powered slot recommendation"""
    result = recommend_slot_ml(car_id)
    if 'error' in result:
        return jsonify(result), 400
    return jsonify(result)

@app.route('/recommend-by-plate/<plate>', methods=['GET'])
def get_recommendation_by_plate(plate):
    """Get recommendation by number plate"""
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT CarID FROM Car WHERE NumberPlate = %s", (plate.upper(),))
        car = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if not car:
            return jsonify({'error': f'Car {plate} not found'}), 404
        
        result = recommend_slot_ml(car['CarID'])
        if 'error' in result:
            return jsonify(result), 400
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict-duration/<int:car_id>', methods=['GET'])
def get_duration_prediction(car_id):
    """ML-powered duration prediction"""
    result = predict_parking_duration_ml(car_id)
    if 'error' in result:
        return jsonify(result), 400
    return jsonify(result)

@app.route('/slots', methods=['GET'])
def get_slots():
    """Get all parking slots"""
    floor = request.args.get('floor', type=int)
    zone = request.args.get('zone')
    slot_type = request.args.get('type')
    status = request.args.get('status')
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        
        query = """
            SELECT 
                ps.SlotID, ps.SlotNo, ps.SlotType, ps.Floor, ps.Zone, ps.Status, ps.PricePerHour,
                pr.RecordID, pr.CarID, c.NumberPlate, c.Brand, c.Model, pr.CheckInTime, o.Name as OwnerName
            FROM Parking_Slot ps
            LEFT JOIN Parking_Record pr ON ps.SlotID = pr.SlotID AND pr.Status = 'Active'
            LEFT JOIN Car c ON pr.CarID = c.CarID
            LEFT JOIN Owner o ON c.OwnerID = o.OwnerID
            WHERE 1=1
        """
        
        params = []
        if floor: 
            query += " AND ps.Floor = %s"
            params.append(floor)
        if zone: 
            query += " AND ps.Zone = %s"
            params.append(zone)
        if slot_type: 
            query += " AND ps.SlotType = %s"
            params.append(slot_type)
        if status: 
            query += " AND ps.Status = %s"
            params.append(status)
        
        query += " ORDER BY ps.Floor, ps.Zone, ps.SlotNo"
        
        cursor.execute(query, params)
        slots = cursor.fetchall()
        
        for slot in slots:
            if slot['CheckInTime']:
                slot['CheckInTime'] = slot['CheckInTime'].strftime('%Y-%m-%d %H:%M:%S')
                check_in = datetime.strptime(slot['CheckInTime'], '%Y-%m-%d %H:%M:%S')
                duration = datetime.now() - check_in
                hours = int(duration.total_seconds() // 3600)
                minutes = int((duration.total_seconds() % 3600) // 60)
                slot['CurrentDuration'] = f"{hours}h {minutes}m"
                slot['CurrentAmount'] = math.ceil(duration.total_seconds() / 3600) * float(slot['PricePerHour'])
        
        cursor.close()
        conn.close()
        return jsonify({'success': True, 'slots': slots, 'count': len(slots)})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/checkin', methods=['POST'])
def check_in():
    """Check-in with ML duration prediction"""
    data = request.get_json()
    car_id = data.get('car_id')
    slot_id = data.get('slot_id')
    
    if not car_id or not slot_id:
        return jsonify({'error': 'Car ID and Slot ID required'}), 400
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        
        cursor.execute("SELECT CarID, NumberPlate FROM Car WHERE CarID = %s", (car_id,))
        car = cursor.fetchone()
        if not car:
            return jsonify({'error': f'Car ID {car_id} not found'}), 404
        
        cursor.execute("SELECT SlotID, SlotNo, Status FROM Parking_Slot WHERE SlotID = %s", (slot_id,))
        slot = cursor.fetchone()
        if not slot:
            return jsonify({'error': f'Slot ID {slot_id} not found'}), 404
        if slot['Status'] != 'Available':
            return jsonify({'error': f'Slot {slot["SlotNo"]} not available'}), 400
        
        cursor.execute("SELECT RecordID FROM Parking_Record WHERE CarID = %s AND Status = 'Active'", (car_id,))
        if cursor.fetchone():
            return jsonify({'error': f'Car {car["NumberPlate"]} already parked'}), 400
        
        check_in_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute(
            "INSERT INTO Parking_Record (CarID, SlotID, CheckInTime, Status) VALUES (%s, %s, %s, 'Active')",
            (car_id, slot_id, check_in_time)
        )
        record_id = cursor.lastrowid
        
        cursor.execute("UPDATE Parking_Slot SET Status = 'Occupied' WHERE SlotID = %s", (slot_id,))
        cursor.execute("UPDATE Car SET LastParked = %s WHERE CarID = %s", (check_in_time, car_id))
        
        conn.commit()
        
        prediction = predict_parking_duration_ml(car_id)
        
        cursor.close()
        conn.close()
        
        response = {
            'success': True,
            'message': f'Car {car["NumberPlate"]} checked in to slot {slot["SlotNo"]}',
            'record_id': record_id,
            'check_in_time': check_in_time,
            'car': car['NumberPlate']
        }
        
        if 'predicted_duration' in prediction:
            response['predicted_duration'] = prediction['predicted_duration']
            response['expected_checkout'] = prediction['expected_checkout']
            response['ml_powered'] = prediction.get('ml_powered', False)
            response['prediction_method'] = prediction.get('method', 'Unknown')
        
        return jsonify(response)
        
    except Exception as e:
        conn.rollback()
        print(f"Check-in error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/checkout', methods=['POST'])
def check_out():
    """Checkout vehicle"""
    data = request.get_json()
    record_id = data.get('record_id')
    
    if not record_id:
        return jsonify({'error': 'Record ID required'}), 400
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        
        cursor.execute("""
            SELECT pr.*, ps.PricePerHour, c.NumberPlate, c.Brand, c.Model
            FROM Parking_Record pr
            JOIN Parking_Slot ps ON pr.SlotID = ps.SlotID
            JOIN Car c ON pr.CarID = c.CarID
            WHERE pr.RecordID = %s AND pr.Status = 'Active'
        """, (record_id,))
        
        record = cursor.fetchone()
        if not record:
            return jsonify({'error': f'Active record {record_id} not found'}), 404
        
        check_out_time = datetime.now()
        check_in_time = record['CheckInTime']
        duration = check_out_time - check_in_time
        duration_str = str(duration).split('.')[0]
        
        total_hours = math.ceil(duration.total_seconds() / 3600)
        total_amount = total_hours * float(record['PricePerHour'])
        
        cursor.execute("""
            UPDATE Parking_Record 
            SET CheckOutTime = %s, Duration = %s, TotalAmount = %s, Status = 'Completed', PaymentStatus = 'Paid'
            WHERE RecordID = %s
        """, (check_out_time.strftime('%Y-%m-%d %H:%M:%S'), duration_str, total_amount, record_id))
        
        cursor.execute("UPDATE Parking_Slot SET Status = 'Available' WHERE SlotID = %s", (record['SlotID'],))
        
        conn.commit()
        cursor.close()
        conn.close()
        
        return jsonify({
            'success': True,
            'message': f'{record["NumberPlate"]} checked out successfully',
            'record_id': record_id,
            'car': f"{record['Brand']} {record['Model']}",
            'number_plate': record['NumberPlate'],
            'duration': duration_str,
            'total_hours': total_hours,
            'amount': total_amount,
            'check_out_time': check_out_time.strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        conn.rollback()
        print(f"Checkout error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/checkout-by-plate', methods=['POST'])
def checkout_by_plate():
    """Checkout using number plate"""
    data = request.get_json()
    number_plate = data.get('number_plate', '').strip().upper()
    
    if not number_plate:
        return jsonify({'error': 'Number plate required'}), 400
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        
        cursor.execute("""
            SELECT pr.*, ps.PricePerHour, c.NumberPlate, c.Brand, c.Model
            FROM Parking_Record pr
            JOIN Car c ON pr.CarID = c.CarID
            JOIN Parking_Slot ps ON pr.SlotID = ps.SlotID
            WHERE c.NumberPlate = %s AND pr.Status = 'Active'
            LIMIT 1
        """, (number_plate,))
        
        record = cursor.fetchone()
        if not record:
            return jsonify({'error': f'No active parking found for {number_plate}'}), 404
        
        check_out_time = datetime.now()
        check_in_time = record['CheckInTime']
        duration = check_out_time - check_in_time
        duration_str = str(duration).split('.')[0]
        
        total_hours = math.ceil(duration.total_seconds() / 3600)
        total_amount = total_hours * float(record['PricePerHour'])
        
        cursor.execute("""
            UPDATE Parking_Record 
            SET CheckOutTime = %s, Duration = %s, TotalAmount = %s, Status = 'Completed', PaymentStatus = 'Paid'
            WHERE RecordID = %s
        """, (check_out_time.strftime('%Y-%m-%d %H:%M:%S'), duration_str, total_amount, record['RecordID']))
        
        cursor.execute("UPDATE Parking_Slot SET Status = 'Available' WHERE SlotID = %s", (record['SlotID'],))
        
        conn.commit()
        cursor.close()
        conn.close()
        
        return jsonify({
            'success': True,
            'message': f'{number_plate} checked out successfully',
            'record_id': record['RecordID'],
            'car': f"{record['Brand']} {record['Model']}",
            'duration': duration_str,
            'total_hours': total_hours,
            'amount': total_amount,
            'check_out_time': check_out_time.strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        conn.rollback()
        print(f"Checkout error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/current-parking', methods=['GET'])
def get_current_parking():
    """Get currently parked vehicles"""
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT 
                pr.RecordID, ps.SlotNo, ps.SlotType, ps.Floor, ps.Zone,
                c.NumberPlate, c.Brand, c.Model, c.Colour, c.IsGuest,
                o.Name AS OwnerName, o.ContactNo, pr.CheckInTime,
                TIMESTAMPDIFF(HOUR, pr.CheckInTime, NOW()) AS HoursParked,
                ps.PricePerHour * CEIL(TIMESTAMPDIFF(MINUTE, pr.CheckInTime, NOW()) / 60.0) AS CurrentAmount
            FROM Parking_Record pr
            JOIN Parking_Slot ps ON pr.SlotID = ps.SlotID
            JOIN Car c ON pr.CarID = c.CarID
            JOIN Owner o ON c.OwnerID = o.OwnerID
            WHERE pr.Status = 'Active'
            ORDER BY pr.CheckInTime DESC
        """)
        parked = cursor.fetchall()
        
        for p in parked:
            if p['CheckInTime']:
                p['CheckInTime'] = p['CheckInTime'].strftime('%Y-%m-%d %H:%M:%S')
                check_in = datetime.strptime(p['CheckInTime'], '%Y-%m-%d %H:%M:%S')
                duration = datetime.now() - check_in
                hours = int(duration.total_seconds() // 3600)
                minutes = int((duration.total_seconds() % 3600) // 60)
                p['DurationFormatted'] = f"{hours}h {minutes}m"
        
        cursor.close()
        conn.close()
        
        return jsonify({'success': True, 'parked_vehicles': parked, 'count': len(parked)})
        
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Quick statistics"""
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        
        cursor.execute("SELECT COUNT(*) as total FROM Parking_Slot")
        total = cursor.fetchone()['total']
        
        cursor.execute("SELECT COUNT(*) as available FROM Parking_Slot WHERE Status = 'Available'")
        available = cursor.fetchone()['available']
        
        cursor.execute("SELECT COUNT(*) as active FROM Parking_Record WHERE Status = 'Active'")
        active = cursor.fetchone()['active']
        
        cursor.execute("SELECT COUNT(*) as total_records FROM Parking_Record")
        total_records = cursor.fetchone()['total_records']
        
        cursor.execute("""
            SELECT SUM(TotalAmount) as total_revenue 
            FROM Parking_Record 
            WHERE Status = 'Completed' AND PaymentStatus = 'Paid'
        """)
        revenue = cursor.fetchone()['total_revenue'] or 0
        
        cursor.execute("""
            SELECT SUM(TotalAmount) as today_revenue 
            FROM Parking_Record 
            WHERE DATE(CheckOutTime) = CURDATE() AND Status = 'Completed' AND PaymentStatus = 'Paid'
        """)
        today_revenue = cursor.fetchone()['today_revenue'] or 0
        
        cursor.close()
        conn.close()
        
        return jsonify({
            'total_slots': total,
            'available_slots': available,
            'occupied_slots': total - available,
            'active_parking': active,
            'total_records': total_records,
            'occupancy_rate': round(((total - available) / total * 100), 1) if total > 0 else 0,
            'total_revenue': float(revenue),
            'today_revenue': float(today_revenue)
        })
        
    except Exception as e:
        print(f"Stats error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/analytics', methods=['GET'])
def get_analytics():
    """Analytics dashboard"""
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        analytics = {}
        
        cursor.execute("SELECT COUNT(*) as total FROM Parking_Slot")
        analytics['total_slots'] = cursor.fetchone()['total']
        
        cursor.execute("SELECT COUNT(*) as available FROM Parking_Slot WHERE Status = 'Available'")
        analytics['available_slots'] = cursor.fetchone()['available']
        
        analytics['occupied_slots'] = analytics['total_slots'] - analytics['available_slots']
        analytics['occupancy_rate'] = round((analytics['occupied_slots'] / analytics['total_slots']) * 100, 1) if analytics['total_slots'] > 0 else 0
        
        cursor.execute("""
            SELECT Floor, 
                   COUNT(*) as total,
                   SUM(CASE WHEN Status = 'Occupied' THEN 1 ELSE 0 END) as occupied,
                   SUM(CASE WHEN Status = 'Available' THEN 1 ELSE 0 END) as available
            FROM Parking_Slot
            GROUP BY Floor
            ORDER BY Floor
        """)
        analytics['floor_distribution'] = cursor.fetchall()
        
        cursor.execute("""
            SELECT SlotType, COUNT(*) as count,
                   SUM(CASE WHEN Status = 'Occupied' THEN 1 ELSE 0 END) as occupied
            FROM Parking_Slot
            GROUP BY SlotType
        """)
        analytics['slot_types'] = cursor.fetchall()
        
        cursor.execute("""
            SELECT AVG(TIME_TO_SEC(Duration)) as avg_duration_sec
            FROM Parking_Record
            WHERE Status = 'Completed' AND Duration IS NOT NULL
        """)
        avg = cursor.fetchone()
        if avg and avg['avg_duration_sec']:
            avg_sec = avg['avg_duration_sec']
            analytics['avg_duration'] = {
                'hours': int(avg_sec // 3600),
                'minutes': int((avg_sec % 3600) // 60),
                'formatted': f"{int(avg_sec // 3600)}h {int((avg_sec % 3600) // 60)}m"
            }
        else:
            analytics['avg_duration'] = {'hours': 0, 'minutes': 0, 'formatted': '0h 0m'}
        
        cursor.execute("""
            SELECT COUNT(*) as total,
                   SUM(CASE WHEN Status = 'Completed' THEN 1 ELSE 0 END) as completed,
                   SUM(CASE WHEN Status = 'Active' THEN 1 ELSE 0 END) as active,
                   SUM(CASE WHEN Status = 'Completed' THEN TotalAmount ELSE 0 END) as revenue
            FROM Parking_Record
            WHERE DATE(CheckInTime) = CURDATE()
        """)
        analytics['today'] = cursor.fetchone()
        
        cursor.execute("""
            SELECT ps.SlotNo, ps.SlotType, ps.Floor, ps.Zone, COUNT(*) as usage_count
            FROM Parking_Record pr
            JOIN Parking_Slot ps ON pr.SlotID = ps.SlotID
            WHERE pr.Status = 'Completed'
            GROUP BY pr.SlotID
            ORDER BY usage_count DESC
            LIMIT 10
        """)
        analytics['most_used_slots'] = cursor.fetchall()
        
        cursor.close()
        conn.close()
        
        return jsonify({'success': True, 'analytics': analytics})
        
    except Exception as e:
        print(f"Analytics error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/cars', methods=['GET'])
def get_cars():
    """Get all registered cars"""
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT c.*, o.Name as OwnerName, o.ContactNo, o.MembershipType
            FROM Car c
            LEFT JOIN Owner o ON c.OwnerID = o.OwnerID
            ORDER BY c.LastParked DESC, c.CreatedAt DESC
            LIMIT 100
        """)
        cars = cursor.fetchall()
        
        for car in cars:
            if car['LastParked']:
                car['LastParked'] = car['LastParked'].strftime('%Y-%m-%d %H:%M:%S')
            if car['CreatedAt']:
                car['CreatedAt'] = car['CreatedAt'].strftime('%Y-%m-%d %H:%M:%S')
        
        cursor.close()
        conn.close()
        
        return jsonify({'success': True, 'cars': cars, 'count': len(cars)})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/owners', methods=['GET'])
def get_owners():
    """Get all owners"""
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM Owner ORDER BY CreatedAt DESC")
        owners = cursor.fetchall()
        
        for owner in owners:
            if owner['CreatedAt']:
                owner['CreatedAt'] = owner['CreatedAt'].strftime('%Y-%m-%d %H:%M:%S')
        
        cursor.close()
        conn.close()
        
        return jsonify({'success': True, 'owners': owners})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/parking-history', methods=['GET'])
def get_parking_history():
    """Get parking history"""
    days = request.args.get('days', 7, type=int)
    
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT pr.*, c.NumberPlate, c.Brand, c.Model, 
                   ps.SlotNo, o.Name as OwnerName
            FROM Parking_Record pr
            JOIN Car c ON pr.CarID = c.CarID
            JOIN Parking_Slot ps ON pr.SlotID = ps.SlotID
            JOIN Owner o ON c.OwnerID = o.OwnerID
            WHERE pr.Status = 'Completed' 
              AND pr.CheckOutTime >= DATE_SUB(NOW(), INTERVAL %s DAY)
            ORDER BY pr.CheckOutTime DESC
            LIMIT 100
        """, (days,))
        history = cursor.fetchall()
        
        for h in history:
            if h['CheckInTime']:
                h['CheckInTime'] = h['CheckInTime'].strftime('%Y-%m-%d %H:%M:%S')
            if h['CheckOutTime']:
                h['CheckOutTime'] = h['CheckOutTime'].strftime('%Y-%m-%d %H:%M:%S')
        
        cursor.close()
        conn.close()
        
        return jsonify({'success': True, 'history': history})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Train your model
X_train, y_train = load_training_data()

model = GradientBoostingClassifier()
model.fit(X_train, y_train)

# Save the model
dump(model, 'models/duration_model_v2.pkl')

model_path = 'models/duration_model_v2.pkl'
try:
    metadata = joblib.load(model_path)
    print(metadata)
except Exception as e:
    print(f"Error loading model: {e}")

if __name__ == '__main__':
    print("=" * 70)
    print("🤖 AI-ASSISTED SMART PARKING MANAGEMENT SYSTEM v5.0")
    print("=" * 70)
    print("👨‍💻 Developed by: SAURABH R & SYED ABDUL HAMEED")
    print("=" * 70)
    print("🧠 Machine Learning Status:")
    print(f"   Duration Prediction: {'✅ ML Active' if ml_enabled['duration'] else '⚠️  Using Rules'}")
    print(f"   Slot Recommendation: {'✅ ML Active' if ml_enabled['slot'] else '⚠️  Using Rules'}")
    print(f"   Occupancy Prediction: {'✅ ML Active' if ml_enabled['occupancy'] else '⚠️  Using Rules'}")
    print("=" * 70)
    print("🆕 New Features:")
    print("   ✓ Dynamic Car Registration")
    print("   ✓ Guest Parking Mode")
    print("   ✓ Quick Register & Park")
    print("   ✓ Advanced Search Functionality")
    print("=" * 70)
    if not all(ml_enabled.values()):
        print("💡 To enable ML: Run 'python train_models.py'")
        print("=" * 70)
    print("🌐 Server running on: http://127.0.0.1:5000")
    print("=" * 70)
    app.run(debug=True, port=5000, host='0.0.0.0')