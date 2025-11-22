"""
Enhanced AI/ML Models for Smart Parking System - HIGH PRECISION VERSION
Features: Advanced feature engineering, hyperparameter tuning, ensemble methods
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier, 
    GradientBoostingRegressor, GradientBoostingClassifier,
    VotingClassifier, VotingRegressor
)
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_absolute_error, accuracy_score, mean_squared_error, r2_score, f1_score
from sklearn.impute import SimpleImputer
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class ParkingDurationPredictor:
    """Enhanced ML Model to predict parking duration with high accuracy"""
    
    def __init__(self):
        # Ensemble of models for better predictions
        self.rf_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=3,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        
        self.gb_model = GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=7,
            min_samples_split=3,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42
        )
        
        # Voting ensemble
        self.model = VotingRegressor(
            estimators=[
                ('rf', self.rf_model),
                ('gb', self.gb_model)
            ],
            weights=[0.6, 0.4]
        )
        
        self.scaler = RobustScaler()  # More robust to outliers
        self.imputer = SimpleImputer(strategy='median')
        self.vehicle_encoder = LabelEncoder()
        self.slot_encoder = LabelEncoder()
        self.membership_encoder = LabelEncoder()
        self.is_trained = False
        self.feature_importance = None
        
    def prepare_features(self, df):
        """Advanced feature engineering"""
        features = pd.DataFrame()
        
        # Fill NaN with intelligent defaults
        df = df.fillna({
            'hour': 12,
            'day_of_week': 1,
            'vehicle_type': 'Sedan',
            'slot_type': 'Compact',
            'floor': 1,
            'membership': 'Regular',
            'avg_duration_history': 120
        })
        
        # === TEMPORAL FEATURES ===
        features['hour'] = df['hour'].astype(int)
        features['day_of_week'] = df['day_of_week'].astype(int)
        
        # Hour categories (more granular)
        features['is_early_morning'] = df['hour'].isin([6, 7, 8]).astype(int)  # 6-8 AM
        features['is_morning'] = df['hour'].isin([9, 10, 11]).astype(int)      # 9-11 AM
        features['is_afternoon'] = df['hour'].isin([12, 13, 14, 15]).astype(int)  # 12-3 PM
        features['is_evening'] = df['hour'].isin([16, 17, 18, 19]).astype(int)    # 4-7 PM
        features['is_night'] = df['hour'].isin([20, 21, 22, 23]).astype(int)      # 8-11 PM
        
        # Peak hour (more precise)
        features['is_peak_hour'] = df['hour'].isin([9, 10, 11, 18, 19, 20]).astype(int)
        features['is_super_peak'] = df['hour'].isin([10, 11, 18, 19]).astype(int)
        
        # Weekend/Weekday
        features['is_weekend'] = df['day_of_week'].isin([6, 7]).astype(int)
        features['is_friday'] = (df['day_of_week'] == 5).astype(int)
        features['is_monday'] = (df['day_of_week'] == 1).astype(int)
        
        # Cyclical encoding for hour (preserves circular nature)
        features['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Cyclical encoding for day of week
        features['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        features['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # === CATEGORICAL FEATURES (Enhanced encoding) ===
        try:
            features['vehicle_type_encoded'] = self.vehicle_encoder.fit_transform(df['vehicle_type'].astype(str))
        except:
            features['vehicle_type_encoded'] = 0
            
        try:
            features['slot_type_encoded'] = self.slot_encoder.fit_transform(df['slot_type'].astype(str))
        except:
            features['slot_type_encoded'] = 0
        
        try:
            features['membership_encoded'] = self.membership_encoder.fit_transform(df['membership'].astype(str))
        except:
            features['membership_encoded'] = 0
        
        # Vehicle-slot compatibility score
        features['vehicle_slot_match'] = self._calculate_vehicle_slot_compatibility(
            df['vehicle_type'], df['slot_type']
        )
        
        # === NUMERICAL FEATURES ===
        features['floor'] = df['floor'].astype(float)
        features['floor_squared'] = features['floor'] ** 2  # Non-linear relationship
        
        # Historical patterns
        features['avg_duration_history'] = df['avg_duration_history'].astype(float)
        features['avg_duration_log'] = np.log1p(features['avg_duration_history'])  # Log transform
        
        # Membership scoring (more detailed)
        membership_scores = {
            'VIP': 5,
            'Premium': 3,
            'Regular': 1,
            'Guest': 0
        }
        features['membership_score'] = df['membership'].map(membership_scores).fillna(1).astype(float)
        
        # === INTERACTION FEATURES ===
        features['peak_weekend'] = features['is_peak_hour'] * features['is_weekend']
        features['floor_peak'] = features['floor'] * features['is_peak_hour']
        features['membership_floor'] = features['membership_score'] * features['floor']
        features['history_peak'] = features['avg_duration_history'] * features['is_peak_hour'] / 100
        
        # === BUSINESS LOGIC FEATURES ===
        # Expected duration based on time of day
        features['expected_short_stay'] = df['hour'].isin([12, 13, 14, 18, 19]).astype(int)  # Lunch/dinner rush
        features['expected_long_stay'] = df['hour'].isin([9, 10, 11, 15, 16, 17]).astype(int)  # Work hours
        
        # Final NaN handling
        features = features.fillna(0)
        
        return features
    
    def _calculate_vehicle_slot_compatibility(self, vehicle_types, slot_types):
        """Calculate compatibility score between vehicle and slot"""
        compatibility = []
        for v, s in zip(vehicle_types, slot_types):
            score = 0.5  # Default
            if v == 'EV' and s == 'EV':
                score = 1.0
            elif v == 'SUV' and s == 'Large':
                score = 0.9
            elif v in ['Sedan', 'Hatchback'] and s == 'Compact':
                score = 0.85
            elif v == 'Truck' and s == 'Large':
                score = 0.95
            elif v == s:
                score = 0.8
            compatibility.append(score)
        return pd.Series(compatibility)
    
    def train(self, training_data, use_cv=True):
        """Train with cross-validation and hyperparameter tuning"""
        print("🤖 Training Enhanced Duration Prediction Model...")
        
        # Ensure minimum data
        if len(training_data) < 20:
            print(f"⚠️  Only {len(training_data)} records. Generating synthetic data...")
            from train_models import generate_synthetic_duration_data
            training_data = generate_synthetic_duration_data(1000)
        
        # Prepare features
        X = self.prepare_features(training_data)
        y = training_data['duration_minutes'].fillna(120).astype(float)
        
        # Remove outliers (duration > 12 hours is unusual)
        mask = (y <= 720) & (y >= 15)  # 15 min to 12 hours
        X = X[mask]
        y = y[mask]
        
        # Remove any remaining NaN
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        print(f"   Training samples: {len(X)}")
        print(f"   Features: {X.shape[1]}")
        
        if len(X) < 10:
            print("❌ Not enough valid data after cleaning")
            return {'mae': 0, 'rmse': 0, 'r2': 0}
        
        # Split data
        test_size = min(0.25, max(0.15, 10 / len(X)))
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Impute and scale
        X_train = pd.DataFrame(
            self.imputer.fit_transform(X_train),
            columns=X_train.columns
        )
        X_test = pd.DataFrame(
            self.imputer.transform(X_test),
            columns=X_test.columns
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train ensemble model
        print("   Training ensemble (RF + GradientBoosting)...")
        self.model.fit(X_train_scaled, y_train)
        
        # Cross-validation
        if use_cv and len(X_train) > 20:
            cv_scores = cross_val_score(
                self.model, X_train_scaled, y_train,
                cv=min(5, len(X_train) // 10),
                scoring='neg_mean_absolute_error',
                n_jobs=-1
            )
            cv_mae = -cv_scores.mean()
            print(f"   Cross-Validation MAE: {cv_mae:.2f} minutes")
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_train_pred = self.model.predict(X_train_scaled)
        
        mae_test = mean_absolute_error(y_test, y_pred)
        mae_train = mean_absolute_error(y_train, y_train_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        print(f"\n✅ Model Trained Successfully!")
        print(f"   Training MAE: {mae_train:.2f} minutes")
        print(f"   Test MAE: {mae_test:.2f} minutes")
        print(f"   RMSE: {rmse:.2f} minutes")
        print(f"   R² Score: {r2:.3f}")
        print(f"   MAPE: {mape:.2f}%")
        print(f"   Accuracy within ±15 min: {np.mean(np.abs(y_test - y_pred) <= 15) * 100:.1f}%")
        
        # Feature importance (from Random Forest)
        if hasattr(self.rf_model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': self.rf_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\n📊 Top 5 Important Features:")
            for idx, row in self.feature_importance.head(5).iterrows():
                print(f"   {row['feature']}: {row['importance']:.4f}")
        
        self.is_trained = True
        return {
            'mae': mae_test,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'accuracy_15min': np.mean(np.abs(y_test - y_pred) <= 15) * 100
        }
    
    def predict(self, features_dict):
        """Predict with confidence intervals"""
        if not self.is_trained:
            return None
        
        # Convert dict to DataFrame
        df = pd.DataFrame([features_dict])
        
        # Prepare features
        X = self.prepare_features(df)
        
        # Impute and scale
        X = pd.DataFrame(
            self.imputer.transform(X),
            columns=X.columns
        )
        X_scaled = self.scaler.transform(X)
        
        # Predict using ensemble
        duration_minutes = self.model.predict(X_scaled)[0]
        
        # Get predictions from individual models for confidence
        rf_pred = self.rf_model.predict(X_scaled)[0]
        gb_pred = self.gb_model.predict(X_scaled)[0]
        
        # Calculate confidence based on agreement between models
        prediction_variance = abs(rf_pred - gb_pred)
        confidence = max(65, min(95, 90 - (prediction_variance / duration_minutes * 100)))
        
        # Ensure reasonable bounds
        duration_minutes = max(15, min(720, duration_minutes))  # 15 min to 12 hours
        
        return {
            'predicted_minutes': int(duration_minutes),
            'predicted_hours': int(duration_minutes // 60),
            'remaining_minutes': int(duration_minutes % 60),
            'confidence': round(confidence, 1),
            'confidence_interval': {
                'lower': max(15, int(duration_minutes * 0.85)),
                'upper': min(720, int(duration_minutes * 1.15))
            }
        }
    
    def save(self, filepath='models/duration_model_v2.pkl'):
        """Save enhanced model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'rf_model': self.rf_model,
            'gb_model': self.gb_model,
            'scaler': self.scaler,
            'imputer': self.imputer,
            'vehicle_encoder': self.vehicle_encoder,
            'slot_encoder': self.slot_encoder,
            'membership_encoder': self.membership_encoder,
            'feature_importance': self.feature_importance,
            'is_trained': self.is_trained
        }, filepath)
        print(f"💾 Enhanced duration model saved to {filepath}")
    
    def load(self, filepath='models/duration_model_v2.pkl'):
        """Load enhanced model"""
        # Try v2 first, fallback to v1
        if not os.path.exists(filepath):
            filepath = 'models/duration_model.pkl'
        
        if os.path.exists(filepath):
            data = joblib.load(filepath)
            self.model = data.get('model')
            self.rf_model = data.get('rf_model', self.rf_model)
            self.gb_model = data.get('gb_model', self.gb_model)
            self.scaler = data['scaler']
            self.imputer = data.get('imputer', SimpleImputer(strategy='median'))
            self.vehicle_encoder = data.get('vehicle_encoder', LabelEncoder())
            self.slot_encoder = data.get('slot_encoder', LabelEncoder())
            self.membership_encoder = data.get('membership_encoder', LabelEncoder())
            self.feature_importance = data.get('feature_importance')
            self.is_trained = data['is_trained']
            print(f"✅ Enhanced duration model loaded from {filepath}")
            return True
        return False


class SlotRecommenderML:
    """Enhanced ML Model for slot recommendation with high precision"""
    
    def __init__(self):
        # Ensemble of classifiers
        self.rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=3,
            min_samples_leaf=2,
            max_features='sqrt',
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        
        self.gb_model = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=8,
            min_samples_split=3,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42
        )
        
        self.model = VotingClassifier(
            estimators=[
                ('rf', self.rf_model),
                ('gb', self.gb_model)
            ],
            voting='soft',
            weights=[0.6, 0.4]
        )
        
        self.scaler = RobustScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.vehicle_encoder = LabelEncoder()
        self.slot_encoder = LabelEncoder()
        self.zone_encoder = LabelEncoder()
        self.membership_encoder = LabelEncoder()
        self.is_trained = False
        self.feature_importance = None
    
    def prepare_features(self, df):
        """Advanced feature engineering for slot recommendation"""
        features = pd.DataFrame()
        
        # Fill NaN
        df = df.fillna({
            'vehicle_type': 'Sedan',
            'slot_type': 'Compact',
            'floor': 1,
            'zone': 'A',
            'price_per_hour': 50,
            'hour': 12,
            'slot_usage_count': 0,
            'avg_occupancy_rate': 0.5,
            'user_preference_score': 0.5,
            'membership': 'Regular'
        })
        
        # === VEHICLE-SLOT MATCHING ===
        try:
            features['vehicle_type_encoded'] = self.vehicle_encoder.fit_transform(df['vehicle_type'].astype(str))
        except:
            features['vehicle_type_encoded'] = 0
            
        try:
            features['slot_type_encoded'] = self.slot_encoder.fit_transform(df['slot_type'].astype(str))
        except:
            features['slot_type_encoded'] = 0
        
        # Perfect match indicators
        features['ev_match'] = ((df['vehicle_type'] == 'EV') & (df['slot_type'] == 'EV')).astype(int)
        features['suv_large_match'] = ((df['vehicle_type'] == 'SUV') & (df['slot_type'] == 'Large')).astype(int)
        features['compact_match'] = ((df['vehicle_type'].isin(['Sedan', 'Hatchback'])) & 
                                     (df['slot_type'] == 'Compact')).astype(int)
        
        # Size compatibility score
        features['size_compatibility'] = self._calculate_size_compatibility(
            df['vehicle_type'], df['slot_type']
        )
        
        # === LOCATION FEATURES ===
        features['floor'] = df['floor'].astype(float)
        features['floor_squared'] = features['floor'] ** 2
        features['is_ground_floor'] = (df['floor'] == 1).astype(int)
        features['is_top_floor'] = (df['floor'] >= 3).astype(int)
        
        try:
            features['zone_encoded'] = self.zone_encoder.fit_transform(df['zone'].astype(str))
        except:
            features['zone_encoded'] = 0
        
        features['is_zone_a'] = (df['zone'] == 'A').astype(int)  # Premium zone
        
        # === PRICING FEATURES ===
        features['price_per_hour'] = df['price_per_hour'].astype(float)
        features['price_log'] = np.log1p(features['price_per_hour'])
        features['is_expensive'] = (df['price_per_hour'] > 70).astype(int)
        features['is_economical'] = (df['price_per_hour'] < 50).astype(int)
        
        # === TEMPORAL FEATURES ===
        features['hour'] = df['hour'].astype(int)
        features['is_peak'] = df['hour'].isin([9, 10, 11, 18, 19, 20]).astype(int)
        features['is_morning'] = df['hour'].isin([6, 7, 8, 9, 10, 11]).astype(int)
        features['is_evening'] = df['hour'].isin([17, 18, 19, 20, 21]).astype(int)
        
        # Cyclical hour encoding
        features['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # === USAGE STATISTICS ===
        features['slot_usage_count'] = df['slot_usage_count'].astype(float)
        features['slot_usage_log'] = np.log1p(features['slot_usage_count'])
        features['is_popular_slot'] = (df['slot_usage_count'] > 20).astype(int)
        features['is_new_slot'] = (df['slot_usage_count'] < 5).astype(int)
        
        features['avg_occupancy_rate'] = df['avg_occupancy_rate'].astype(float)
        features['occupancy_squared'] = features['avg_occupancy_rate'] ** 2
        features['is_high_occupancy'] = (df['avg_occupancy_rate'] > 0.7).astype(int)
        
        # === USER PREFERENCES ===
        features['user_preference_score'] = df['user_preference_score'].astype(float)
        features['preference_squared'] = features['user_preference_score'] ** 2
        
        try:
            features['membership_encoded'] = self.membership_encoder.fit_transform(df['membership'].astype(str))
        except:
            features['membership_encoded'] = 0
        
        membership_scores = {'VIP': 5, 'Premium': 3, 'Regular': 1, 'Guest': 0}
        features['membership_level'] = df['membership'].map(membership_scores).fillna(1).astype(float)
        
        # === INTERACTION FEATURES ===
        features['price_floor'] = features['price_per_hour'] * features['floor']
        features['usage_floor'] = features['slot_usage_count'] * features['floor']
        features['occupancy_peak'] = features['avg_occupancy_rate'] * features['is_peak']
        features['membership_floor'] = features['membership_level'] * features['floor']
        features['preference_occupancy'] = features['user_preference_score'] * features['avg_occupancy_rate']
        features['vip_ground'] = features['membership_level'] * features['is_ground_floor']
        
        # === CONVENIENCE SCORES ===
        # Lower floor + Zone A = high convenience
        features['convenience_score'] = (5 - features['floor']) * features['is_zone_a'] + 1
        
        # Value for money (inverse of price with floor adjustment)
        features['value_score'] = (100 - features['price_per_hour']) / (features['floor'] + 1)
        
        # Final NaN handling
        features = features.fillna(0)
        
        return features
    
    def _calculate_size_compatibility(self, vehicle_types, slot_types):
        """Calculate size compatibility score"""
        compatibility = []
        for v, s in zip(vehicle_types, slot_types):
            score = 0.5
            if v == 'EV' and s == 'EV':
                score = 1.0
            elif v == 'SUV' and s == 'Large':
                score = 0.95
            elif v == 'Truck' and s == 'Large':
                score = 0.98
            elif v in ['Sedan', 'Hatchback'] and s == 'Compact':
                score = 0.9
            elif v == 'Sedan' and s == 'Large':
                score = 0.7
            elif v == 'SUV' and s == 'Compact':
                score = 0.3  # Poor fit
            compatibility.append(score)
        return pd.Series(compatibility)
    
    def train(self, training_data, use_cv=True):
        """Train with advanced techniques"""
        print("\n🤖 Training Enhanced Slot Recommendation Model...")
        
        # Ensure minimum data
        if len(training_data) < 50:
            print(f"⚠️  Only {len(training_data)} records. Generating synthetic data...")
            from train_models import generate_synthetic_slot_data
            training_data = generate_synthetic_slot_data(500)
        
        # Prepare features and target
        X = self.prepare_features(training_data)
        y = training_data['chosen'].fillna(0).astype(int)
        
        # Remove NaN
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        print(f"   Training samples: {len(X)} ({y.sum()} positive, {len(y)-y.sum()} negative)")
        print(f"   Features: {X.shape[1]}")
        print(f"   Class balance: {y.sum()/len(y)*100:.1f}% positive")
        
        if len(X) < 10:
            print("❌ Not enough valid data")
            return {'accuracy': 0}
        
        # Split with stratification
        test_size = min(0.25, max(0.15, 20 / len(X)))
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
        except:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
        
        # Impute and scale
        X_train = pd.DataFrame(
            self.imputer.fit_transform(X_train),
            columns=X_train.columns
        )
        X_test = pd.DataFrame(
            self.imputer.transform(X_test),
            columns=X_test.columns
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train ensemble
        print("   Training ensemble (RF + GradientBoosting)...")
        self.model.fit(X_train_scaled, y_train)
        
        # Cross-validation
        if use_cv and len(X_train) > 20:
            cv_scores = cross_val_score(
                self.model, X_train_scaled, y_train,
                cv=min(5, len(X_train) // 20),
                scoring='f1',
                n_jobs=-1
            )
            cv_f1 = cv_scores.mean()
            print(f"   Cross-Validation F1: {cv_f1:.3f}")
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_train_pred = self.model.predict(X_train_scaled)
        
        accuracy_train = accuracy_score(y_train, y_train_pred)
        accuracy_test = accuracy_score(y_test, y_pred)
        f1_test = f1_score(y_test, y_pred)
        
        print(f"\n✅ Slot Recommender Trained!")
        print(f"   Training Accuracy: {accuracy_train:.2%}")
        print(f"   Test Accuracy: {accuracy_test:.2%}")
        print(f"   F1 Score: {f1_test:.3f}")
        
        # Feature importance
        if hasattr(self.rf_model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': self.rf_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\n📊 Top 5 Important Features:")
            for idx, row in self.feature_importance.head(5).iterrows():
                print(f"   {row['feature']}: {row['importance']:.4f}")
        
        self.is_trained = True
        return {
            'accuracy': accuracy_test,
            'f1_score': f1_test
        }
    
    def predict_score(self, features_dict):
        """Predict with calibrated probability"""
        if not self.is_trained:
            return 0.5
        
        df = pd.DataFrame([features_dict])
        X = self.prepare_features(df)
        
        X = pd.DataFrame(
            self.imputer.transform(X),
            columns=X.columns
        )
        X_scaled = self.scaler.transform(X)
        
        # Get probability from ensemble
        probability = self.model.predict_proba(X_scaled)[0][1]
        
        # Calibrate probability (more realistic scores)
        calibrated_prob = (probability ** 0.8)  # Slight adjustment
        
        return calibrated_prob
    
    def save(self, filepath='models/slot_recommender_v2.pkl'):
        """Save enhanced model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'rf_model': self.rf_model,
            'gb_model': self.gb_model,
            'scaler': self.scaler,
            'imputer': self.imputer,
            'vehicle_encoder': self.vehicle_encoder,
            'slot_encoder': self.slot_encoder,
            'zone_encoder': self.zone_encoder,
            'membership_encoder': self.membership_encoder,
            'feature_importance': self.feature_importance,
            'is_trained': self.is_trained
        }, filepath)
        print(f"💾 Enhanced slot recommender saved to {filepath}")
    
    def load(self, filepath='models/slot_recommender_v2.pkl'):
        """Load enhanced model"""
        if not os.path.exists(filepath):
            filepath = 'models/slot_recommender.pkl'
        
        if os.path.exists(filepath):
            data = joblib.load(filepath)
            self.model = data.get('model')
            self.rf_model = data.get('rf_model', self.rf_model)
            self.gb_model = data.get('gb_model', self.gb_model)
            self.scaler = data['scaler']
            self.imputer = data.get('imputer', SimpleImputer(strategy='median'))
            self.vehicle_encoder = data.get('vehicle_encoder', LabelEncoder())
            self.slot_encoder = data.get('slot_encoder', LabelEncoder())
            self.zone_encoder = data.get('zone_encoder', LabelEncoder())
            self.membership_encoder = data.get('membership_encoder', LabelEncoder())
            self.feature_importance = data.get('feature_importance')
            self.is_trained = data['is_trained']
            print(f"✅ Enhanced slot recommender loaded from {filepath}")
            return True
        return False


class OccupancyPredictor:
    """Enhanced occupancy prediction with temporal patterns"""
    
    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            min_samples_split=3,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42
        )
        self.scaler = RobustScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.is_trained = False
    
    def prepare_features(self, df):
        """Enhanced temporal features"""
        features = pd.DataFrame()
        
        df = df.fillna({'hour': 12, 'day_of_week': 1})
        
        features['hour'] = df['hour'].astype(int)
        features['day_of_week'] = df['day_of_week'].astype(int)
        
        # More granular time periods
        features['is_weekend'] = df['day_of_week'].isin([6, 7]).astype(int)
        features['is_friday'] = (df['day_of_week'] == 5).astype(int)
        features['is_monday'] = (df['day_of_week'] == 1).astype(int)
        
        features['is_morning_rush'] = df['hour'].isin([8, 9, 10]).astype(int)
        features['is_lunch_time'] = df['hour'].isin([12, 13, 14]).astype(int)
        features['is_evening_rush'] = df['hour'].isin([17, 18, 19]).astype(int)
        features['is_night'] = df['hour'].isin([20, 21, 22, 23]).astype(int)
        
        # Cyclical encoding
        features['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        features['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        features['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Interactions
        features['weekend_evening'] = features['is_weekend'] * features['is_evening_rush']
        features['weekday_morning'] = (1 - features['is_weekend']) * features['is_morning_rush']
        
        features = features.fillna(0)
        return features
    
    def train(self, training_data):
        """Train occupancy model"""
        print("\n🤖 Training Enhanced Occupancy Prediction Model...")
        
        X = self.prepare_features(training_data)
        y = training_data['occupancy_rate'].fillna(0.5).clip(0, 1).astype(float)
        
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        print(f"   Training samples: {len(X)}")
        print(f"   Features: {X.shape[1]}")
        
        test_size = min(0.25, max(0.15, 20 / len(X)))
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        X_train = pd.DataFrame(self.imputer.fit_transform(X_train), columns=X_train.columns)
        X_test = pd.DataFrame(self.imputer.transform(X_test), columns=X_test.columns)
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        print(f"\n✅ Occupancy Predictor Trained!")
        print(f"   MAE: {mae:.3f}")
        print(f"   RMSE: {rmse:.3f}")
        print(f"   R² Score: {r2:.3f}")
        
        self.is_trained = True
        return {'mae': mae, 'rmse': rmse, 'r2': r2}
    
    def predict(self, hour, day_of_week):
        """Predict with bounds"""
        if not self.is_trained:
            return 0.5
        
        df = pd.DataFrame([{'hour': hour, 'day_of_week': day_of_week}])
        X = self.prepare_features(df)
        X = pd.DataFrame(self.imputer.transform(X), columns=X.columns)
        X_scaled = self.scaler.transform(X)
        
        occupancy = self.model.predict(X_scaled)[0]
        return max(0, min(1, occupancy))
    
    def save(self, filepath='models/occupancy_model_v2.pkl'):
        """Save model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'imputer': self.imputer,
            'is_trained': self.is_trained
        }, filepath)
        print(f"💾 Enhanced occupancy model saved to {filepath}")
    
    def load(self, filepath='models/occupancy_model_v2.pkl'):
        """Load model"""
        if not os.path.exists(filepath):
            filepath = 'models/occupancy_model.pkl'
        
        if os.path.exists(filepath):
            data = joblib.load(filepath)
            self.model = data['model']
            self.scaler = data['scaler']
            self.imputer = data.get('imputer', SimpleImputer(strategy='median'))
            self.is_trained = data['is_trained']
            print(f"✅ Enhanced occupancy model loaded from {filepath}")
            return True
        return False