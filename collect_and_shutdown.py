import os
import sys

# Add src to path if needed
sys.path.append('src')

from data_collector import collect_match_data, save_data

def main():
    print("Starting data collection...")
    data = collect_match_data()
    save_data(data, os.path.join('data', 'match_data2.pkl'))
    print(f"Data collected: {len(data)} samples")
    print("Shutting down PC...")
    os.system("shutdown /s /t 0")

if __name__ == "__main__":
    main()