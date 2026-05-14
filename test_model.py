import pickle
import pandas as pd
import numpy as np
import random

scaler = pickle.load(open('scaler_save.pkl', 'rb'))
encoder = pickle.load(open('encoder_save.pkl', 'rb'))
model = pickle.load(open('model_save.pkl', 'rb'))

cols = ['sleep_duration', 'heart_rate', 'bmi', 'calorie_expenditure', 'step_count', 'exercise_duration', 'water_intake', 'diet_type', 'stress_level', 'sleep_quality', 'physical_activity_level', 'smoking_alcohol', 'gender']

preds = []
for _ in range(1000):
    num_data = pd.DataFrame([[random.randint(50, 120), random.uniform(15, 40), random.randint(1000, 4000), random.randint(0, 120), random.uniform(1, 5), random.uniform(4, 10), random.randint(1000, 20000)]], columns=['heart_rate', 'bmi', 'calorie_expenditure', 'exercise_duration', 'water_intake', 'sleep_duration', 'step_count'])
    cat_data = pd.DataFrame([[random.choice(['balanced', 'veg', 'non-veg']), random.choice(['low', 'medium', 'high']), random.choice(['good', 'average', 'poor']), random.choice(['active', 'moderate', 'sedentary']), random.choice(['no', 'occasional', 'yes']), random.choice(['male', 'female', 'other'])]], columns=['diet_type', 'stress_level', 'sleep_quality', 'physical_activity_level', 'smoking_alcohol', 'gender'])
    num_scaled = scaler.transform(num_data)[0]
    cat_encoded = encoder.transform(cat_data)[0]
    f_dict = {**dict(zip(num_data.columns, num_scaled)), **dict(zip(cat_data.columns, cat_encoded))}
    pred = model.predict(pd.DataFrame([[f_dict[c] for c in cols]], columns=cols))[0]
    preds.append(pred)

unique, counts = np.unique(preds, return_counts=True)
print("Distribution:", dict(zip(unique, counts)))
