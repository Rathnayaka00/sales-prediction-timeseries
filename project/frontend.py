# frontend.py
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# Configuration
API_URL = "http://localhost:8000/predict"

st.set_page_config(page_title="Store Sales Forecaster", layout="wide")
st.title("📊 Store Sales Forecasting System")

# Sidebar for controls
st.sidebar.header("Controls")

if st.sidebar.button("Generate Forecast"):
    with st.spinner("Fetching predictions from Model..."):
        try:
            response = requests.get(API_URL)
            if response.status_code == 200:
                result = response.json()
                data = result["data"]
                
                # Process data into a usable DataFrame
                # The API returns a list of days, each containing a dict of all stores
                rows = []
                for day_entry in data:
                    day_num = day_entry['day']
                    forecasts = day_entry['forecast']
                    for store_fam, sales in forecasts.items():
                        # Parse "1_GROCERY I" into Store: 1, Family: GROCERY I
                        parts = store_fam.split('_', 1)
                        store_id = parts[0]
                        family = parts[1]
                        rows.append({
                            "Day": day_num,
                            "Store": store_id,
                            "Family": family,
                            "Sales": sales,
                            "ID_Full": store_fam
                        })
                
                df_results = pd.DataFrame(rows)
                st.session_state['forecast_df'] = df_results
                st.success("Forecast generated successfully!")
            else:
                st.error("Error connecting to backend.")
        except Exception as e:
            st.error(f"Connection failed: {e}")

# Display Results if available
if 'forecast_df' in st.session_state:
    df = st.session_state['forecast_df']

    # --- Filters ---
    st.subheader("Explore Predictions")
    
    col1, col2 = st.columns(2)
    with col1:
        # Get unique families
        families = sorted(df['Family'].unique())
        selected_family = st.selectbox("Select Product Family", families)
    
    with col2:
        # Get stores available for this family (usually all, but good practice)
        stores = sorted(df[df['Family'] == selected_family]['Store'].unique(), key=lambda x: int(x))
        selected_store = st.selectbox("Select Store ID", stores)

    # --- Filtering Data ---
    filtered_data = df[(df['Family'] == selected_family) & (df['Store'] == selected_store)]

    # --- KPI Metrics ---
    total_sales = filtered_data['Sales'].sum()
    avg_sales = filtered_data['Sales'].mean()
    
    m1, m2 = st.columns(2)
    m1.metric("Total Forecasted Sales (16 Days)", f"{total_sales:,.2f}")
    m2.metric("Average Daily Sales", f"{avg_sales:,.2f}")

    # --- Plotting ---
    fig = px.line(
        filtered_data, 
        x="Day", 
        y="Sales", 
        title=f"16-Day Forecast: {selected_family} (Store {selected_store})",
        markers=True
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Raw Data Table ---
    with st.expander("View Raw Forecast Data"):
        st.dataframe(filtered_data)

else:
    st.info("Click 'Generate Forecast' in the sidebar to start.")