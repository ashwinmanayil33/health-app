import pickle
import pandas as pd
import random

scaler = pickle.load(open('scaler_save.pkl', 'rb'))
encoder = pickle.load(open('encoder_save.pkl', 'rb'))
model = pickle.load(open('model_save.pkl', 'rb'))
cols = ['sleep_duration', 'heart_rate', 'bmi', 'calorie_expenditure', 'step_count', 'exercise_duration', 'water_intake', 'diet_type', 'stress_level', 'sleep_quality', 'physical_activity_level', 'smoking_alcohol', 'gender']

for _ in range(5000):
    hr = random.randint(50, 120)
    bmi = random.uniform(15, 40)
    cal = random.randint(1000, 4000)
    ex = random.randint(0, 120)
    w = random.uniform(1, 5)
    sl = random.uniform(4, 10)
    st = random.randint(1000, 20000)
    dt = random.choice(['balanced', 'veg', 'non-veg'])
    strl = random.choice(['low', 'medium', 'high'])
    slq = random.choice(['good', 'average', 'poor'])
    pa = random.choice(['active', 'moderate', 'sedentary'])
    smk = random.choice(['no', 'occasional', 'yes'])
    g = random.choice(['male', 'female', 'other'])
    
    num_data = pd.DataFrame([[hr, bmi, cal, ex, w, sl, st]], columns=['heart_rate', 'bmi', 'calorie_expenditure', 'exercise_duration', 'water_intake', 'sleep_duration', 'step_count'])
    cat_data = pd.DataFrame([[dt, strl, slq, pa, smk, g]], columns=['diet_type', 'stress_level', 'sleep_quality', 'physical_activity_level', 'smoking_alcohol', 'gender'])
    num_scaled = scaler.transform(num_data)[0]
    cat_encoded = encoder.transform(cat_data)[0]
    f_dict = {**dict(zip(num_data.columns, num_scaled)), **dict(zip(cat_data.columns, cat_encoded))}
    pred = model.predict(pd.DataFrame([[f_dict[c] for c in cols]], columns=cols))[0]
    if pred == 2:
        print(f"Class 2 Input: hr={hr}, bmi={bmi:.1f}, cal={cal}, ex={ex}, sl={sl:.1f}, st={st}, dt={dt}, strl={strl}, slq={slq}, pa={pa}, smk={smk}")
        break
