import streamlit as st
import pandas as pd
import requests

st.title("FRUD DETECTION APP")

uploaded_file = st.file_uploader("upload file ", type=["csv"])

if uploaded_file is not None:
    df_input = pd.read_csv(uploaded_file)
    st.write("Sample from data")
    st.dataframe(df_input.head(3))

    if st.button("Predict Fraud"):
        
        df_clean = df_input.astype(object).where(pd.notnull(df_input), None)
        data_dict = df_clean.to_dict(orient='list')
        payload = {"inputs": data_dict}
        
        response = requests.post("http://127.0.0.1:8000/predict", json=payload)
        
        if response.status_code == 200:
            predictions = response.json()["predictions"]
            
            df_input['is_fraud'] = predictions
            st.success("model predicted successfully")
            st.dataframe(df_input)
            csv_output = df_input.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥Download (CSV)",
                data=csv_output, 
                file_name=f"scored_{uploaded_file.name}",
        
                mime="text/csv"
            )


        else:
            st.error("Error in API response")