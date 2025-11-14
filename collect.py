# save as collect_training.py
import serial
import csv
import time
import datetime

COM_PORT = 'COM3'
BAUD_RATE = 115200

def collect_data_for_state(state_name, state_label, duration=30, samples_per_session=5):
    """
    Collect data for a specific mental state and append to sample.txt
    
    Args:
        state_name: Name of the mental state (e.g., 'relaxed', 'focused')
        state_label: Numeric label for this state (0 or 1)
        duration: How long to collect data per session (seconds)
        samples_per_session: How many sessions to run
    """
    
    ser = serial.Serial(COM_PORT, BAUD_RATE)
    
    print(f"\n{'='*50}")
    print(f"COLLECTING: {state_name.upper()} DATA (Label: {state_label})")
    print(f"Sessions: {samples_per_session}, Duration per session: {duration}s")
    print(f"Appending to: sample.csv")
    print(f"{'='*50}")  # FIXED: Changed = to *
    
    total_samples = 0
    
    for session in range(samples_per_session):
        print(f"\nSession {session + 1}/{samples_per_session}")
        print("Get ready in...")
        for i in range(3, 0, -1):
            print(f"{i}...")
            time.sleep(1)
        
        print("START! Maintain the mental state...")
        
        session_start = time.time()
        session_samples = 0
        
        # Open file in append mode
        with open('sample.csv', 'a', newline='') as txtfile:
            
            while time.time() - session_start < duration:
                try:
                    data = ser.readline().decode("latin-1").strip()
                    
                    values = data.split(',')
                    
                    if len(values) > 0 and values[0].isdigit():
                        # Append data in format: EEG_VALUE,LABEL
                        txtfile.write(f"{values[0]},{state_label}\n")
                        session_samples += 1
                        total_samples += 1
                        
                    # Show progress
                    elapsed = time.time() - session_start
                    if int(elapsed) % 5 == 0 and int(elapsed) > 0:
                        print(f"  {int(elapsed)}s elapsed...")
                        
                except Exception as e:
                    continue
        
        print(f"Session {session + 1} complete! Collected {session_samples} samples.")
        
        # Short break between sessions
        if session < samples_per_session - 1:
            print("Take a 10-second break...")
            time.sleep(10)
    
    ser.close()
    print(f"\n✅ Completed {samples_per_session} sessions for {state_name} state!")
    print(f"📊 Total samples collected: {total_samples}")
    return total_samples

def check_existing_data():
    """Check what data already exists in sample.csv"""
    try:
        with open('sample.csv', 'r') as f:
            lines = f.readlines()
            if lines:
                class_0 = 0
                class_1 = 0
                for line in lines:
                    if line.strip():
                        parts = line.strip().split(',')
                        if len(parts) == 2:
                            if parts[1] == '0':
                                class_0 += 1
                            elif parts[1] == '1':
                                class_1 += 1
                
                print(f"\n📊 Existing data in sample.csv:")
                print(f"   Class 0 (Relaxed): {class_0} samples")
                print(f"   Class 1 (Focused): {class_1} samples")
                print(f"   Total: {class_0 + class_1} samples")
                return class_0, class_1
    except FileNotFoundError:
        print("\n📝 sample.csv not found. Creating new file...")
        # Create empty file
        open('sample.csv', 'w').close()
        return 0, 0
    return 0, 0

def main():
    print("🚀 BCI Training Data Collection")
    print("This will collect balanced data and append to sample.csv")
    
    # Check existing data
    class_0, class_1 = check_existing_data()
    
    # Collect RELAXED state data (Class 0) if needed
    if class_0 < class_1:
        input("\nPress Enter to collect more RELAXED state data (Label 0)...")
        collect_data_for_state(
            state_name="relaxed", 
            state_label=0, 
            duration=30,           # 30 seconds per session
            samples_per_session=3  # 3 sessions to balance
        )
    
    # Collect FOCUSED state data (Class 1) if needed  
    if class_1 < class_0:
        input("\nPress Enter to collect more FOCUSED state data (Label 1)...")
        collect_data_for_state(
            state_name="focused", 
            state_label=1, 
            duration=30,           # 30 seconds per session
            samples_per_session=3  # 3 sessions to balance
        )
    
    # If data is balanced or empty, collect both
    if class_0 == class_1 or (class_0 == 0 and class_1 == 0):
        input("\nPress Enter to start collecting RELAXED state data (Label 0)...")
        collect_data_for_state(
            state_name="relaxed", 
            state_label=0, 
            duration=30,
            samples_per_session=3
        )
        
        input("\nPress Enter to start collecting FOCUSED state data (Label 1)...")
        collect_data_for_state(
            state_name="focused", 
            state_label=1, 
            duration=30,
            samples_per_session=3
        )
    
    # Show final stats
    class_0_final, class_1_final = check_existing_data()
    print(f"\n🎉 Data collection complete!")
    print(f"📈 Final balance - Class 0: {class_0_final}, Class 1: {class_1_final}")

if __name__ == '__main__':
    main()