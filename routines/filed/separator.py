import  pickle
import joblib


data = joblib.load('trained_rfr.bin')

joblib.dump(data[0], 'separated.bin')


