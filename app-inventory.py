import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ==========================================
# 1. put your class here
# ==========================================
class UltraInventoryEngineV3:
    def __init__(self, output_dir="Inventory_Intelligence_v3"):
        self.output_dir = Path(output_dir)
        self.model_dir = self.output_dir / "models"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.label_encoders = {}
        self.config = {
            'lead_time_days': 5,
            'service_levels': {'critical': 2.33, 'high': 1.96, 'normal': 1.65, 'low': 1.28}
        }

    def preprocess_data(self, df):
        df = df.copy()
        df.columns = [c.strip() for c in df.columns]
        df['Date'] = pd.to_datetime(df[['Date_year', 'Date_month', 'Date_day']].rename(
            columns={'Date_year': 'year', 'Date_month': 'month', 'Date_day': 'day'}))
        df = df.sort_values('Date').reset_index(drop=True)
        df['day_of_week'] = df['Date'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['lag_1'] = df.groupby('Product ID')['Units Sold'].shift(1).fillna(0)
        df['rolling_mean_7'] = df.groupby('Product ID')['Units Sold'].transform(lambda x: x.rolling(7, min_periods=1).mean())
        if 'Product ID' in df.columns:
            le = LabelEncoder()
            df['prod_id_encoded'] = le.fit_transform(df['Product ID'].astype(str))
        return df

    def train_engine(self, df):
        features = ['prod_id_encoded', 'Date_month', 'Date_day', 'Price', 'Discount',
                    'Holiday/Promotion', 'Competitor Pricing', 'Category_Electronics',
                    'Category_Furniture', 'Category_Groceries', 'Category_Toys',
                    'Region_North', 'Region_South', 'Region_West',
                    'Weather Condition_Rainy', 'Weather Condition_Snowy', 'Weather Condition_Sunny',
                    'Seasonality_Spring', 'Seasonality_Summer', 'Seasonality_Winter',
                    'lag_1', 'rolling_mean_7']
        available_features = [f for f in features if f in df.columns]
        X = df[available_features].fillna(0)
        y = df['Units Sold']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        model.fit(X_train, y_train)
        return model, available_features

    def compute_optimization_metrics(self, df):
        sigma = df.groupby('Product ID')['Units Sold'].transform('std').fillna(0)
        df['Safety_Stock'] = (1.65 * sigma * np.sqrt(self.config['lead_time_days'])).astype(int)
        df['ROP'] = (df['rolling_mean_7'] * self.config['lead_time_days'] + df['Safety_Stock']).astype(int)
        
        conditions = [(df['Inventory Level'] <= (df['ROP'] * 0.5)), (df['Inventory Level'] <= df['ROP']), (df['Inventory Level'] > df['ROP'] * 2)]
        choices = ['🔴 CRITICAL_STOCKOUT', '🟡 REORDER_NOW', '🔵 OVERSTOCKED']
        df['Stock_Status'] = np.select(conditions, choices, default='🟢 OPTIMAL')
        
        if 'Price' in df.columns:
            df['Excess_Inventory_Value'] = np.where(df['Stock_Status'] == '🔵 OVERSTOCKED', (df['Inventory Level'] - df['ROP']) * df['Price'], 0)
        return df

# ==========================================
# 2. Here is streamlit app code
# ==========================================
st.set_page_config(page_title="AI Inventory Intelligence", layout="wide")
st.title("📦 AI-Powered Inventory Command Center")

uploaded_file = st.file_uploader("Upload Inventory CSV", type="csv")

if uploaded_file:
    engine = UltraInventoryEngineV3()
    df_raw = pd.read_csv(uploaded_file)
    
    with st.spinner('AI is analyzing data...'):
        processed_df = engine.preprocess_data(df_raw)
        model, features = engine.train_engine(processed_df)
        processed_df['Predicted_Demand'] = model.predict(processed_df[features].fillna(0))
        final_df = engine.compute_optimization_metrics(processed_df)
        
        # Metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Total items", len(final_df))
        c2.metric("Critical Stock", len(final_df[final_df['Stock_Status'] == '🔴 CRITICAL_STOCKOUT']))
        c3.metric("Efficiency", f"{(len(final_df[final_df['Stock_Status']=='🟢 OPTIMAL'])/len(final_df))*100:.1f}%")
        
        # Chart
        fig = px.pie(final_df, names='Stock_Status', title="Inventory Health")
        st.plotly_chart(fig)
        
        # Table
        st.dataframe(final_df[['Product ID', 'Inventory Level', 'ROP', 'Stock_Status']])