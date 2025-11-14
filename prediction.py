# Copyright (c) 2024 Umang Bansal
# 
# This software is the property of Umang Bansal. All rights reserved.
# Unauthorized copying of this file, via any medium, is strictly prohibited.
# Licensed under the MIT License. See the LICENSE file for details.

import serial
import numpy as np
from scipy import signal
import pandas as pd
import time
import pickle
import pyautogui
import re

from collections import deque 

# Suppress sklearn warnings
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def setup_filters(sampling_rate):
    b_notch, a_notch = signal.iirnotch(50.0 / (0.5 * sampling_rate), 30.0)
    b_bandpass, a_bandpass = signal.butter(4, [0.5 / (0.5 * sampling_rate), 30.0 / (0.5 * sampling_rate)], 'band')
    return b_notch, a_notch, b_bandpass, a_bandpass

def process_eeg_data(data, b_notch, a_notch, b_bandpass, a_bandpass):
    data = signal.filtfilt(b_notch, a_notch, data)
    data = signal.filtfilt(b_bandpass, a_bandpass, data)
    return data

def calculate_psd_features(segment, sampling_rate):
    f, psd_values = signal.welch(segment, fs=sampling_rate, nperseg=len(segment))
    bands = {'alpha': (8, 13), 'beta': (14, 30), 'theta': (4, 7), 'delta': (0.5, 3)}
    features = {}
    for band, (low, high) in bands.items():
        idx = np.where((f >= low) & (f <= high))
        features[f'E_{band}'] = np.sum(psd_values[idx])
    features['alpha_beta_ratio'] = features['E_alpha'] / features['E_beta'] if features['E_beta'] > 0 else 0
    return features

def calculate_additional_features(segment, sampling_rate):
    f, psd = signal.welch(segment, fs=sampling_rate, nperseg=len(segment))
    peak_frequency = f[np.argmax(psd)]
    spectral_centroid = np.sum(f * psd) / np.sum(psd)
    log_f = np.log(f[1:])
    log_psd = np.log(psd[1:])
    spectral_slope = np.polyfit(log_f, log_psd, 1)[0]
    return {'peak_frequency': peak_frequency, 'spectral_centroid': spectral_centroid, 'spectral_slope': spectral_slope}

def load_model_and_scaler():
    with open('model.pkl', 'rb') as f:
        clf = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return clf, scaler

def clean_serial_data(raw_data):
    """Clean and validate serial data"""
    if not raw_data:
        return None
        
    # Remove null bytes and other non-printable characters except digits, dots, and minus
    cleaned = re.sub(r'[^\d\.\-]', '', raw_data)
    
    # Check if we have a valid number
    if cleaned and cleaned.replace('.', '').replace('-', '').isdigit():
        # Ensure we don't have multiple decimal points or invalid formats
        if cleaned.count('.') <= 1 and cleaned.count('-') <= 1:
            return cleaned
    return None

def initialize_serial(com_port, baud_rate, max_retries=5):
    """Initialize serial connection with retries"""
    for attempt in range(max_retries):
        try:
            ser = serial.Serial(com_port, baud_rate, timeout=1)
            print(f"Successfully connected to {com_port} at {baud_rate} baud")
            # Flush buffers to clear any garbage data
            ser.reset_input_buffer()
            ser.reset_output_buffer()
            time.sleep(2)  # Allow Arduino to reset
            return ser
        except serial.SerialException as e:
            print(f"Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                raise e

def get_feature_array(features):
    """Convert features to array in consistent order"""
    feature_order = [
        'E_alpha', 'E_beta', 'E_theta', 'E_delta',
        'alpha_beta_ratio', 'peak_frequency', 
        'spectral_centroid', 'spectral_slope'
    ]
    return np.array([[features[key] for key in feature_order]])

def main():
    COM_PORT = 'COM3'  # Change this to your actual COM port
    BAUD_RATE = 115200
    
    try:
        # Initialize serial connection
        ser = initialize_serial(COM_PORT, BAUD_RATE)
        
        # Load ML model and scaler
        clf, scaler = load_model_and_scaler()
        print("Model and scaler loaded successfully")
        
        # Print model information for debugging
        print(f"Model type: {type(clf)}")
        if hasattr(clf, 'classes_'):
            print(f"Model classes: {clf.classes_}")
        if hasattr(clf, 'n_features_in_'):
            print(f"Number of features expected: {clf.n_features_in_}")
        
        # Setup filters
        b_notch, a_notch, b_bandpass, a_bandpass = setup_filters(512)
        print("Filters initialized")
        
        # Data buffer
        buffer = deque(maxlen=512)
        
        # Statistics
        valid_readings = 0
        invalid_readings = 0
        predictions_count = {0: 0, 1: 0}
        
        print("Starting EEG data processing...")
        print("Press Ctrl+C to stop")
        print("Try different mental states to see if predictions change")
        
        while True:
            try:
                # Read serial data
                raw_data = ser.readline().decode('latin-1').strip()
                
                # Clean and validate data
                cleaned_data = clean_serial_data(raw_data)
                
                if cleaned_data:
                    try:
                        eeg_value = float(cleaned_data)
                        buffer.append(eeg_value)
                        valid_readings += 1
                        
                        # Print progress every 100 valid readings
                        if valid_readings % 100 == 0:
                            print(f"Valid readings: {valid_readings}, Invalid: {invalid_readings}")
                            print(f"Prediction distribution - Class 0: {predictions_count[0]}, Class 1: {predictions_count[1]}")
                        
                    except ValueError:
                        invalid_readings += 1
                        continue
                else:
                    invalid_readings += 1
                    continue

                # Process when buffer is full
                if len(buffer) == 512:
                    buffer_array = np.array(buffer)
                    
                    # Process EEG data
                    processed_data = process_eeg_data(buffer_array, b_notch, a_notch, b_bandpass, a_bandpass)
                    
                    # Extract features
                    psd_features = calculate_psd_features(processed_data, 512)
                    additional_features = calculate_additional_features(processed_data, 512)
                    features = {**psd_features, **additional_features}
                    
                    # Print feature values for debugging
                    if predictions_count[0] + predictions_count[1] < 5:  # Only print first few
                        print("\n=== FEATURE DEBUG ===")
                        for key, value in features.items():
                            print(f"{key}: {value:.4f}")
                        print("====================\n")
                    
                    # FIXED: Create feature array with consistent column names
                    feature_array = get_feature_array(features)
                    
                    # Create DataFrame with correct column names
                    df = pd.DataFrame(feature_array, columns=[
                        'E_alpha', 'E_beta', 'E_theta', 'E_delta',
                        'alpha_beta_ratio', 'peak_frequency', 
                        'spectral_centroid', 'spectral_slope'
                    ])
                    
                    X_scaled = scaler.transform(df)
                    
                    # Get prediction probabilities for debugging
                    if hasattr(clf, 'predict_proba'):
                        probabilities = clf.predict_proba(X_scaled)
                        print(f"Prediction probabilities: {probabilities}")
                    
                    prediction = clf.predict(X_scaled)
                    pred_class = int(prediction[0])
                    
                    # Update prediction counts
                    predictions_count[pred_class] += 1
                    
                    print(f"Predicted Class: {pred_class}")
                    print(f"Total predictions - Class 0: {predictions_count[0]}, Class 1: {predictions_count[1]}")
                    
                    # Execute actions based on prediction
                    if pred_class == 0:
                        print("*** ACTION: Pressing SPACE key ***")
                        pyautogui.keyDown('space')
                        time.sleep(0.3)  # Reduced duration
                        pyautogui.keyUp('space')
                        
                    elif pred_class == 1:
                        print("*** ACTION: Pressing W key ***")
                        pyautogui.keyDown('w')
                        time.sleep(0.3)  # Reduced duration
                        pyautogui.keyUp('w')
                    
                    # Clear buffer for next segment
                    buffer.clear()
                
            except KeyboardInterrupt:
                print("\nUser interrupted the process")
                break
            except Exception as e:
                print(f'Processing error: {e}')
                continue
                
    except serial.SerialException as e:
        print(f"Serial port error: {e}")
    except FileNotFoundError as e:
        print(f"File error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        # Cleanup
        try:
            if 'ser' in locals() and ser.is_open:
                ser.close()
                print("Serial port closed")
        except:
            pass
        print(f"Final stats - Valid: {valid_readings}, Invalid: {invalid_readings}")
        print(f"Final prediction distribution - Class 0: {predictions_count[0]}, Class 1: {predictions_count[1]}")

if __name__ == '__main__':
    main()