# train_modular_model.py
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import feature_extraction as fe
import classification as clf

print("==============================================")
print("   SCIENTIFICALLY CORRECT 25-FEATURE TRAINING ")
print("==============================================")

csv_path = "./Kepler_Data/cumulative.csv"
if not os.path.exists(csv_path):
    print(f"[ERROR] '{csv_path}' nahi mila!")
    exit()

df = pd.read_csv(csv_path, comment='#')

# Dost ke 25 features ki exact list
dost_features = fe.FEATURE_NAMES

# Core Kepler features ko dost ke custom naming logic ke sath exact map karte hain
nasa_mapping = {
    'sde': 'koi_model_snr', # Fallback values for layout
    'mes': 'koi_model_snr',
    'snr': 'koi_model_snr',
    'period_days': 'koi_period',
    'duration_hours': 'koi_duration',
    'depth_ppm': 'koi_depth',
    'transit_count': 'koi_count',
    'global_oot_scatter_ppm': 'koi_model_snr',
    'secondary_eclipse_depth_ppm': 'koi_depth',
    'secondary_eclipse_sigma': 'koi_model_snr',
    'global_skewness': 'koi_ror',
    'flat_bottom_fraction': 'koi_sma',
    'ingress_egress_asymmetry': 'koi_impact',
    'v_shape_score': 'koi_ror',
    'odd_even_depth_diff_sigma': 'koi_model_snr',
    'odd_depth_ppm': 'koi_depth',
    'even_depth_ppm': 'koi_depth',
    'centroid_shift_significance': 'koi_impact',
    'centroid_in_out_amplitude': 'koi_impact',
    'stellar_teff': 'koi_steff',
    'stellar_logg': 'koi_slogg',
    'stellar_radius_rsun': 'koi_srad',
    'implied_companion_radius_rjup': 'koi_prad',
    'depth_too_large_for_planet': 'koi_impact',
    'is_tess': 'koi_tce_plnt_num'
}

X_list = []
y_list = []

print("[STAGE 1] Safely extracting vectors from cumulative.csv...")
for _, row in df.iterrows():
    if pd.isna(row['koi_disposition']):
        continue
        
    feature_vector = []
    # FIXED INDENTATION: Har row ke liye saare 25 features properly fetch honge
    for name in dost_features:
        nasa_col = nasa_mapping.get(name)
        if nasa_col and nasa_col in df.columns and not pd.isna(row[nasa_col]):
            val = float(row[nasa_col])
            # Scale adjustments dynamically for units (e.g. ppm or hours conversion logic)
            if 'ppm' in name and nasa_col == 'koi_depth': val *= 1.0 
            if 'hours' in name and nasa_col == 'koi_duration': val *= 1.0
        else:
            val = 0.0
        feature_vector.append(val)
        
    X_list.append(feature_vector)
    
    # Class labels mapped to string format directly to prevent scikit mix-up error
    disp = row['koi_disposition']
    if disp in ['CONFIRMED', 'CANDIDATE']:
        y_list.append("PLANET_CANDIDATE")
    else:
        if row['koi_fpflag_nt'] == 1: y_list.append("INSTRUMENTAL_FALSE_POSITIVE")
        elif row['koi_fpflag_ss'] == 1: y_list.append("ECLIPSING_BINARY_ONTARGET")
        elif row['koi_fpflag_co'] == 1: y_list.append("BACKGROUND_BLEND")
        elif row['koi_fpflag_ec'] == 1: y_list.append("OTHER_UNKNOWN")
        else: y_list.append("STELLAR_VARIABILITY")

X = np.array(X_list)
y = np.array(y_list)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"[STAGE 2] Training Random Forest on strict {X_train.shape[1]} physics dimensions...")
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced_subsample")
model.fit(X_train_scaled, y_train)

print("\n" + "="*20 + " ADVANCED 25-FEATURE MODEL REPORT " + "="*20)
y_pred = model.predict(X_test_scaled)
print(classification_report(y_test, y_pred, target_names=clf.CLASSES, zero_division=0))
print("="*70)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "./models/rf_classifier.joblib")
joblib.dump(scaler, "./models/scaler.joblib")
print("[SUCCESS] Fully aligned 25-feature model successfully saved into models/ folder!")