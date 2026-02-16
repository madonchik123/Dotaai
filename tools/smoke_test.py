from src import train_model

data = [{
    'hero_id':1,
    'allies_heroes':[2,3],
    'enemies_heroes':[4,5],
    'hero_items':[36,44],
    'allies_items':[[29],[125],[],[],[]],
    'enemies_items':[[77],[56],[],[],[]],
    'time':120,
    'next_item':145
}]

X,y,enc = train_model.preprocess_data(data)
print('X.shape=', X.shape)
print('enc_keys=', list(enc.keys()))
print('HAS_CATBOOST=', train_model.HAS_CATBOOST)
