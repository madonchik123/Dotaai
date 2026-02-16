import pandas as pd
from model import DotaItemRecommender
import os

def load_data(path):
    return pd.read_csv(path)

def main():
    data_path = os.path.join('data', 'dota_sample.csv')
    data = load_data(data_path)
    X = data.drop('item', axis=1)
    y = data['item']
    model = DotaItemRecommender()
    model.fit(X, y)
    model.save(os.path.join('models', 'dota_item_model.pkl'))
    print('Model trained and saved.')

if __name__ == "__main__":
    main()
