import streamlit as st
import pickle
import pandas as pd

# Load model, scaler, and encoder
model = pickle.load(open('model_save.pkl', 'rb'))
scaler = pickle.load(open('scaler_save.pkl', 'rb'))
encoder = pickle.load(open('encoder_save.pkl', 'rb'))

# Title
st.title("Student Health Prediction")

# Display a header image
st.image("header_image.png", use_container_width=True)

# Numerical Inputs
heart_rate = st.number_input("Heart Rate")
bmi = st.number_input("BMI")
calorie_expenditure = st.number_input("Calories Burned")
exercise_duration = st.number_input("Exercise Duration")
water_intake = st.number_input("Water Intake")
sleep_duration = st.number_input("Sleep Duration")
step_count = st.number_input("Step Count")

# Encoded Categorical Inputs
# Extract string options from the loaded encoder
diet_type_options = encoder.categories_[0]
stress_level_options = encoder.categories_[1]
sleep_quality_options = encoder.categories_[2]
physical_activity_options = encoder.categories_[3]
smoking_alcohol_options = encoder.categories_[4]
gender_options = encoder.categories_[5]

diet_type = st.selectbox("Diet Type", diet_type_options)
stress_level = st.selectbox("Stress Level", stress_level_options)
sleep_quality = st.selectbox("Sleep Quality", sleep_quality_options)
physical_activity_level = st.selectbox("Physical Activity Level", physical_activity_options)
smoking_alcohol = st.selectbox("Smoking/Alcohol", smoking_alcohol_options)
gender = st.selectbox("Gender", gender_options)

# Prediction
if st.button("Predict"):

    # 1. Scale numerical features (scaler expects exactly 7 features)
    num_data = pd.DataFrame([[
        heart_rate, bmi, calorie_expenditure, exercise_duration,
        water_intake, sleep_duration, step_count
    ]], columns=['heart_rate', 'bmi', 'calorie_expenditure', 'exercise_duration', 'water_intake', 'sleep_duration', 'step_count'])
    
    num_scaled = scaler.transform(num_data)[0]
    
    # 2. Encode categorical features (encoder expects exactly 6 features)
    cat_data = pd.DataFrame([[
        diet_type, stress_level, sleep_quality, physical_activity_level, smoking_alcohol, gender
    ]], columns=['diet_type', 'stress_level', 'sleep_quality', 'physical_activity_level', 'smoking_alcohol', 'gender'])
    
    cat_encoded = encoder.transform(cat_data)[0]
    
    # 3. Combine in the exact order expected by the model
    # Model expects: ['sleep_duration', 'heart_rate', 'bmi', 'calorie_expenditure', 'step_count', 'exercise_duration', 'water_intake', 'diet_type', 'stress_level', 'sleep_quality', 'physical_activity_level', 'smoking_alcohol', 'gender']
    
    num_scaled_dict = dict(zip(num_data.columns, num_scaled))
    cat_encoded_dict = dict(zip(cat_data.columns, cat_encoded))
    
    final_features_dict = {**num_scaled_dict, **cat_encoded_dict}
    
    model_columns = [
        'sleep_duration', 'heart_rate', 'bmi', 'calorie_expenditure', 'step_count', 
        'exercise_duration', 'water_intake', 'diet_type', 'stress_level', 
        'sleep_quality', 'physical_activity_level', 'smoking_alcohol', 'gender'
    ]
    
    final_input = pd.DataFrame([[final_features_dict[col] for col in model_columns]], columns=model_columns)
    
    # Prediction
    prediction = model.predict(final_input)

    # Output mapping (based on testing extreme inputs with the model)
    health_mapping = {
        0: "Poor",
        1: "Good",
        2: "Average"
    }
    
    # Get the word for the prediction, default to the number if not found
    condition_word = health_mapping.get(prediction[0], prediction[0])
    
    # Conditionally show animations and different message types
    if condition_word == "Good":
        st.balloons()
        st.success(f"Predicted Health Condition: {condition_word} 🎉")
    elif condition_word == "Poor":
        st.snow()
        st.error(f"Predicted Health Condition: {condition_word} ⚠️")
    else:  # Average
        st.warning(f"Predicted Health Condition: {condition_word}")