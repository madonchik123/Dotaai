import os
import pickle

# Directory containing the partial pickle files
partial_dir = 'data/'
# Output file for the combined data
output_file = 'data/match_data.pkl'

def combine_pickles(partial_dir, output_file):
    combined_data = []

    for file_name in os.listdir(partial_dir):
        if file_name.endswith('.pkl') and file_name.startswith('match_data_'):
            file_path = os.path.join(partial_dir, file_name)
            print(f"Loading data from {file_path}")
            with open(file_path, 'rb') as f:
                try:
                    data = pickle.load(f)
                    combined_data.extend(data)
                except Exception as e:
                    print(f"Failed to load {file_path}: {e}")

    # Save the combined data
    with open(output_file, 'wb') as f:
        pickle.dump(combined_data, f)

    print(f"Combined data saved to {output_file}")

if __name__ == '__main__':
    combine_pickles(partial_dir, output_file)