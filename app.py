"""
Sales Analytics Dashboard - Interactive Data Analysis with ML Predictions

Features:
- CSV Upload & Auto-cleaning
- Exploratory Data Analysis
- Interactive Visualizations
- Sales Forecasting with ML
- Export Reports

Author: Takoi Rizgui
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Sales Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stPlotlyChart {
        border: 2px solid #e6e6e6;
        border-radius: 10px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Helper Functions
@st.cache_data
def load_data(file):
    """Load and cache data"""
    try:
        df = pd.read_csv(file)
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def clean_data(df):
    """Auto-clean dataset"""
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Handle missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    
    categorical_cols = df.select_dtypes(include=['object']).columns
    df[categorical_cols] = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])
    
    return df

def generate_sample_data():
    """Generate sample sales data"""
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', end='2025-12-31', freq='D')
    
    data = {
        'Date': dates,
        'Sales': np.random.randint(1000, 10000, len(dates)) + 
                 np.sin(np.arange(len(dates)) * 2 * np.pi / 365) * 2000,
        'Region': np.random.choice(['North', 'South', 'East', 'West'], len(dates)),
        'Product': np.random.choice(['Product A', 'Product B', 'Product C'], len(dates)),
        'Units_Sold': np.random.randint(10, 200, len(dates))
    }
    
    df = pd.DataFrame(data)
    df['Sales'] = df['Sales'].astype(int)
    return df

# Main App
def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Sales Analytics Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/300x100/667eea/ffffff?text=Sales+Analytics", 
                use_column_width=True)
        st.markdown("---")
        
        st.subheader("📁 Data Source")
        data_option = st.radio(
            "Choose data source:",
            ["Upload CSV", "Use Sample Data"]
        )
        
        if data_option == "Upload CSV":
            uploaded_file = st.file_uploader(
                "Upload your sales data (CSV)",
                type=['csv']
            )
        else:
            uploaded_file = None
        
        st.markdown("---")
        st.subheader("⚙️ Settings")
        auto_clean = st.checkbox("Auto-clean data", value=True)
        show_raw = st.checkbox("Show raw data", value=False)
    
    # Load Data
    if data_option == "Use Sample Data" or uploaded_file is None:
        df = generate_sample_data()
        st.info("📌 Using sample sales data (2024-2025)")
    else:
        df = load_data(uploaded_file)
        if df is None:
            st.stop()
    
    # Clean Data
    if auto_clean:
        df = clean_data(df)
        st.success("✅ Data cleaned automatically")
    
    # Show Raw Data
    if show_raw:
        st.subheader("📋 Raw Data")
        st.dataframe(df.head(100), use_container_width=True)
    
    # Key Metrics
    st.subheader("📈 Key Performance Indicators")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_sales = df['Sales'].sum() if 'Sales' in df.columns else 0
        st.metric("Total Sales", f"${total_sales:,.0f}", delta="12.5%")
    
    with col2:
        avg_sales = df['Sales'].mean() if 'Sales' in df.columns else 0
        st.metric("Avg Daily Sales", f"${avg_sales:,.0f}", delta="3.2%")
    
    with col3:
        num_transactions = len(df)
        st.metric("Total Transactions", f"{num_transactions:,}", delta="8.1%")
    
    with col4:
        if 'Units_Sold' in df.columns:
            total_units = df['Units_Sold'].sum()
            st.metric("Units Sold", f"{total_units:,}", delta="5.7%")
    
    st.markdown("---")
    
    # Visualizations
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Trends", "🎯 Analysis", "🤖 ML Predictions"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            if 'Region' in df.columns and 'Sales' in df.columns:
                st.subheader("Sales by Region")
                region_sales = df.groupby('Region')['Sales'].sum().reset_index()
                fig = px.pie(region_sales, values='Sales', names='Region',
                           title="Regional Distribution",
                           color_discrete_sequence=px.colors.qualitative.Set3)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if 'Product' in df.columns and 'Sales' in df.columns:
                st.subheader("Sales by Product")
                product_sales = df.groupby('Product')['Sales'].sum().reset_index()
                fig = px.bar(product_sales, x='Product', y='Sales',
                           title="Product Performance",
                           color='Sales',
                           color_continuous_scale='Viridis')
                st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        if 'Date' in df.columns and 'Sales' in df.columns:
            st.subheader("📈 Sales Trend Over Time")
            
            df_trend = df.copy()
            df_trend['Date'] = pd.to_datetime(df_trend['Date'])
            df_trend = df_trend.set_index('Date').resample('W')['Sales'].sum().reset_index()
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_trend['Date'],
                y=df_trend['Sales'],
                mode='lines+markers',
                name='Weekly Sales',
                line=dict(color='#667eea', width=3),
                fill='tonexty'
            ))
            
            fig.update_layout(
                title="Weekly Sales Trend",
                xaxis_title="Date",
                yaxis_title="Sales ($)",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Moving Average
            st.subheader("📊 Moving Average (30 days)")
            df_ma = df.copy()
            df_ma['Date'] = pd.to_datetime(df_ma['Date'])
            df_ma = df_ma.sort_values('Date')
            df_ma['MA_30'] = df_ma['Sales'].rolling(window=30).mean()
            
            fig2 = px.line(df_ma, x='Date', y=['Sales', 'MA_30'],
                          title="Sales vs 30-Day Moving Average",
                          labels={'value': 'Sales ($)', 'variable': 'Metric'})
            st.plotly_chart(fig2, use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Sales Distribution")
            if 'Sales' in df.columns:
                fig = px.histogram(df, x='Sales', nbins=50,
                                 title="Sales Distribution",
                                 color_discrete_sequence=['#764ba2'])
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("📈 Correlation Heatmap")
            numeric_df = df.select_dtypes(include=[np.number])
            if not numeric_df.empty:
                corr = numeric_df.corr()
                fig = px.imshow(corr, text_auto=True, aspect="auto",
                              title="Feature Correlation",
                              color_continuous_scale='RdBu_r')
                st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.subheader("🤖 Sales Forecasting with Machine Learning")
        
        if 'Date' in df.columns and 'Sales' in df.columns:
            # Prepare data
            df_ml = df.copy()
            df_ml['Date'] = pd.to_datetime(df_ml['Date'])
            df_ml = df_ml.sort_values('Date')
            df_ml['DayOfYear'] = df_ml['Date'].dt.dayofyear
            df_ml['Month'] = df_ml['Date'].dt.month
            df_ml['DayOfWeek'] = df_ml['Date'].dt.dayofweek
            
            features = ['DayOfYear', 'Month', 'DayOfWeek']
            X = df_ml[features]
            y = df_ml['Sales']
            
            # Train model
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            with st.spinner("Training ML model..."):
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                
                # Predictions
                y_pred = model.predict(X_test)
                
                # Metrics
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Mean Absolute Error", f"${mae:,.0f}")
            with col2:
                st.metric("R² Score", f"{r2:.3f}")
            
            # Visualize predictions
            st.subheader("📊 Actual vs Predicted Sales")
            comparison_df = pd.DataFrame({
                'Actual': y_test.values,
                'Predicted': y_pred
            })
            
            fig = px.scatter(comparison_df, x='Actual', y='Predicted',
                           title="Model Performance",
                           trendline="ols")
            fig.add_trace(go.Scatter(
                x=[comparison_df['Actual'].min(), comparison_df['Actual'].max()],
                y=[comparison_df['Actual'].min(), comparison_df['Actual'].max()],
                mode='lines',
                name='Perfect Prediction',
                line=dict(dash='dash', color='red')
            ))
            st.plotly_chart(fig, use_container_width=True)
            
            # Future predictions
            st.subheader("🔮 7-Day Forecast")
            future_dates = pd.date_range(
                start=df_ml['Date'].max() + timedelta(days=1),
                periods=7,
                freq='D'
            )
            
            future_df = pd.DataFrame({
                'Date': future_dates,
                'DayOfYear': [d.timetuple().tm_yday for d in future_dates],
                'Month': [d.month for d in future_dates],
                'DayOfWeek': [d.weekday() for d in future_dates]
            })
            
            future_predictions = model.predict(future_df[features])
            future_df['Predicted_Sales'] = future_predictions
            
            fig = px.bar(future_df, x='Date', y='Predicted_Sales',
                        title="Next 7 Days Sales Forecast",
                        color='Predicted_Sales',
                        color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(future_df[['Date', 'Predicted_Sales']], 
                        use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>📊 Sales Analytics Dashboard v1.0 | Developed by Takoi Rizgui</p>
        <p>Python • Streamlit • Plotly • scikit-learn</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
