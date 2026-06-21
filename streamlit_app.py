
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- Load the trained model and preprocessing artifacts ---
try:
    model = joblib.load('best_gradientboosting_model.joblib')
    scaler = joblib.load('scaler.joblib')
    feature_columns = joblib.load('feature_columns.joblib')
    st.success("Machine learning model and preprocessing tools loaded successfully!")
except FileNotFoundError:
    st.error("Error: One or more required files (model, scaler, or feature columns) not found. Please ensure they were saved correctly.")
    st.stop() # Stop the app if essential files can't be loaded

# --- Preprocessing function for new input data ---
def preprocess_input(input_df):
    # 1. Handle 'Lot Frontage' missing values (impute with median used during training)
    #    NOTE: For a robust app, the median should be saved from training data.
    #    For simplicity here, assuming a fixed median or recomputing from a placeholder.
    #    In this example, we will just use 68.0, which was the median found during EDA.
    if 'Lot Frontage' in input_df.columns and input_df['Lot Frontage'].isnull().any():
        input_df['Lot Frontage'] = input_df['Lot Frontage'].fillna(68.0)
    
    # 2. Handle other missing values with mode (modes should be saved from training data)
    #    For simplicity, creating a dummy mode series, but in a real app, save modes.
    #    The original notebook used df.fillna(df.mode().iloc[0], inplace=True).
    #    To replicate, we'd need the modes for all columns at training time.
    #    Given the `df.fillna(df.mode().iloc[0],inplace=True)` fills NaNs column-wise with the mode of that column in the *entire* training dataframe,
    #    we'd ideally save the modes of all columns with NaNs from the training data.
    
    # Convert object columns to category first for one-hot encoding
    # This assumes we know which columns were originally 'object' type in the raw data
    # and that they are present in input_df.
    # For this example, we'll manually specify a few common categorical columns based on the original dataset.
    # In a full app, you'd save the list of original categorical columns.
    original_categorical_cols = ['MS Zoning', 'Street', 'Alley', 'Lot Shape', 'Land Contour', 
                                 'Utilities', 'Lot Config', 'Land Slope', 'Neighborhood', 
                                 'Condition 1', 'Condition 2', 'Bldg Type', 'House Style', 
                                 'Roof Style', 'Roof Matl', 'Exterior 1st', 'Exterior 2nd', 
                                 'Mas Vnr Type', 'Exter Qual', 'Exter Cond', 'Foundation', 
                                 'Bsmt Qual', 'Bsmt Cond', 'Bsmt Exposure', 'BsmtFin Type 1', 
                                 'BsmtFin Type 2', 'Heating', 'Heating QC', 'Central Air', 
                                 'Electrical', 'Kitchen Qual', 'Functional', 'Fireplace Qu', 
                                 'Garage Type', 'Garage Finish', 'Garage Qual', 'Garage Cond', 
                                 'Paved Drive', 'Pool QC', 'Fence', 'Misc Feature', 'Sale Type', 
                                 'Sale Condition']

    for col in original_categorical_cols:
        if col in input_df.columns:
            input_df[col] = input_df[col].astype('category')

    # Apply one-hot encoding
    input_encoded = pd.get_dummies(input_df, drop_first=True)

    # Reindex to ensure all feature columns match the training data
    # Fill missing columns (new categories not seen in input) with 0
    # This is critical to align the input features with the model's expected features (260 columns)
    input_final = input_encoded.reindex(columns=feature_columns, fill_value=0)

    # Scale numerical features using the *saved* scaler
    # Need to identify which columns are numerical before scaling
    # Assuming all columns in `feature_columns` that are not boolean are numerical after get_dummies
    numerical_cols_to_scale = [col for col in feature_columns if not input_final[col].dtype == 'bool']
    input_final[numerical_cols_to_scale] = scaler.transform(input_final[numerical_cols_to_scale])

    return input_final

# --- Streamlit App Layout ---
st.title("Ames Housing Price Prediction App")
st.write("Enter the features of the house to predict its sale price.")

st.header("Input Features (Illustrative Subset)")
st.info("**Note on Features:** The model was trained on 260 features, including many one-hot encoded categorical variables. For a fully functional production app, *all* features must be provided and preprocessed exactly as done during training. Here, only a few example inputs are shown.")

# Example Input Fields (a small subset for demonstration)
# Numerical features
ms_subclass = st.slider("MS SubClass (Dwelling type classification)", 20, 190, 60, step=10)
lot_frontage = st.number_input("Lot Frontage (Linear feet of street connected to property)", min_value=0.0, max_value=300.0, value=70.0)
lot_area = st.number_input("Lot Area (Lot size in square feet)", min_value=1000, max_value=200000, value=10000)
overall_qual = st.slider("Overall Qual (Overall material and finish quality)", 1, 10, 6)
overall_cond = st.slider("Overall Cond (Overall condition rating)", 1, 10, 5)
year_built = st.number_input("Year Built (Original construction date)", min_value=1800, max_value=2024, value=1980)
mas_vnr_area = st.number_input("Mas Vnr Area (Masonry veneer area in square feet)", min_value=0.0, max_value=1600.0, value=100.0)
bsmtfin_sf1 = st.number_input("BsmtFin SF 1 (Type 1 finished square feet)", min_value=0.0, max_value=6000.0, value=500.0)
total_bsmt_sf = st.number_input("Total Bsmt SF (Total square feet of basement area)", min_value=0.0, max_value=6000.0, value=1000.0)

# Example Categorical features (selected based on original features)
ms_zoning = st.selectbox("MS Zoning", ['A (agr)', 'C (all)', 'FV', 'RH', 'RL', 'RP', 'RM'], index=4)
neighborhood = st.selectbox("Neighborhood", ['Blmngtn', 'Blueste', 'BrDale', 'BrkSide', 'ClearCr', 'CollgCr', 'Crawfor', 'Edwards', 'Gilbert', 'Greens', 'GrnHill', 'IDOTRR', 'Landmrk', 'MeadowV', 'Mitchel', 'Names', 'NoRidge', 'NPkVill', 'NridgHt', 'NWAmes', 'OldTown', 'SWISU', 'Sawyer', 'SawyerW', 'Somerst', 'StoneBr', 'Timber', 'Veenker'], index=5)
sale_condition = st.selectbox("Sale Condition", ['Abnorml', 'AdjLand', 'Alloca', 'Family', 'Normal', 'Partial'], index=4)

# Create a dictionary from the input values
input_data = {
    'MS SubClass': ms_subclass,
    'Lot Frontage': lot_frontage,
    'Lot Area': lot_area,
    'Overall Qual': overall_qual,
    'Overall Cond': overall_cond,
    'Year Built': year_built,
    'Mas Vnr Area': mas_vnr_area,
    'BsmtFin SF 1': bsmtfin_sf1,
    'Total Bsmt SF': total_bsmt_sf,
    'MS Zoning': ms_zoning,
    'Neighborhood': neighborhood,
    'Sale Condition': sale_condition,
    # Placeholder for other features. You would add all 260 features here.
    # For simplicity, other numerical features will be zeroed out or set to default.
    # Other categorical features need to be handled carefully (e.g., set to a common category or NaN initially).
    # This part of the demo is crucial to understand for real deployment.
}

# Create a DataFrame from the input data
# Initialize with NaNs to allow for proper imputation if needed in preprocess_input
input_df_raw = pd.DataFrame([input_data])

# Need to ensure all original columns are present for preprocessing, even if filled with NaNs initially
# This is a simplified approach; in reality, you'd map user inputs to a full raw DataFrame structure.
# For now, we manually fill in some more columns to match expectation of `preprocess_input`.
# This list should ideally be loaded from training data if using raw feature names before OHE.
all_raw_cols = ['MS SubClass', 'MS Zoning', 'Lot Frontage', 'Lot Area', 'Street', 'Alley', 
                'Lot Shape', 'Land Contour', 'Utilities', 'Lot Config', 'Land Slope', 
                'Neighborhood', 'Condition 1', 'Condition 2', 'Bldg Type', 'House Style', 
                'Overall Qual', 'Overall Cond', 'Year Built', 'Year Remod/Add', 'Roof Style', 
                'Roof Matl', 'Exterior 1st', 'Exterior 2nd', 'Mas Vnr Type', 'Mas Vnr Area', 
                'Exter Qual', 'Exter Cond', 'Foundation', 'Bsmt Qual', 'Bsmt Cond', 
                'Bsmt Exposure', 'BsmtFin Type 1', 'BsmtFin SF 1', 'BsmtFin Type 2', 
                'BsmtFin SF 2', 'Bsmt Unf SF', 'Total Bsmt SF', 'Heating', 'Heating QC', 
                'Central Air', 'Electrical', '1st Flr SF', '2nd Flr SF', 'Low Qual Fin SF', 
                'Gr Liv Area', 'Bsmt Full Bath', 'Bsmt Half Bath', 'Full Bath', 'Half Bath', 
                'Bedroom AbvGr', 'Kitchen AbvGr', 'Kitchen Qual', 'TotRms AbvGrd', 'Functional', 
                'Fireplaces', 'Fireplace Qu', 'Garage Type', 'Garage Yr Blt', 'Garage Finish', 
                'Garage Cars', 'Garage Area', 'Garage Qual', 'Garage Cond', 'Paved Drive', 
                'Wood Deck SF', 'Open Porch SF', 'Enclosed Porch', '3Ssn Porch', 'Screen Porch', 
                'Pool Area', 'Pool QC', 'Fence', 'Misc Feature', 'Misc Val', 'Mo Sold', 'Yr Sold', 
                'Sale Type', 'Sale Condition']

# Fill in all raw columns, with NaNs for those not in input_data
full_input_df = pd.DataFrame(columns=all_raw_cols)
full_input_df = pd.concat([full_input_df, input_df_raw], ignore_index=True)

# Fill any remaining NaNs in numerical columns that were not handled by Lot Frontage and were not user-inputted.
# This is a simplification; ideally, you'd save imputation strategies for all columns.
for col in full_input_df.columns:
    if full_input_df[col].dtype == 'object' or full_input_df[col].dtype.name == 'category':
        if full_input_df[col].isnull().any():
            # This is a placeholder: in reality, you'd load pre-computed modes for each categorical column.
            # For the demo, we'll just fill with the most frequent category if it's not provided by user.
            # This relies on the global mode or a sensible default.
            full_input_df[col] = full_input_df[col].fillna(full_input_df[col].mode()[0] if not full_input_df[col].mode().empty else 'Missing')
    elif full_input_df[col].dtype in ['float64', 'int64']:
        if full_input_df[col].isnull().any():
            # This is a placeholder: fill with 0 or a pre-computed median/mean for other numerical NaNs
            full_input_df[col] = full_input_df[col].fillna(0.0) # Or a training-set mean/median


if st.button("Predict Sale Price"):
    try:
        # Preprocess the raw input data
        processed_input = preprocess_input(full_input_df)
        
        # Make prediction
        prediction = model.predict(processed_input)
        predicted_price = prediction[0]

        st.subheader(f"Predicted Sale Price: ${predicted_price:,.2f}")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.warning("Please ensure all input values are valid and that the preprocessing logic correctly handles all features.")

st.markdown("---<br>To run this Streamlit app, save this code as `streamlit_app.py` and run `streamlit run streamlit_app.py` in your terminal. You may need to install Streamlit (`pip install streamlit`).")
