import streamlit as st
import joblib
import numpy as np
import pandas as pd


st.set_page_config(
    page_title="MOVIE BOX OFFICE PREDICTION",
    layout='wide')
st.title("MOVIE BOX OFFICE COLLECTION")
st.write("This app will help us predict movie box office collections"
        "Using different models")


st.subheader("Models")

model=joblib.load("LinearRegression.pkl")
model1=joblib.load("RandomForestRegressor.pkl")
rfc=joblib.load("RandomForestClassifier.pkl")
Avg_expenses=st.number_input(
    "Avg_expenses",
    min_value=0,
    value=0)
Budget=st.number_input(
    "Budget",
    min_value=0,
    value=0)
Trailer_views=st.number_input(
    "Trailer_views",
    min_value=0,
    max_value=0)

if st.button("MOVIE BOX OFFICE COLLECTION"):
    input_data=pd.DataFrame({
        "Avg_expenses":[Avg_expenses],
        "Budget":[Budget],
        "Trailer_views":[Trailer_views]})
    prediction=model.predict(input_data)
    prediction1=model1.predict(input_data)
    col,col1=st.columns(2)
    with col:
        st.subheader("LinearRegresssion")
        st.success(f"{prediction[0]:.2f}")
        with col1:
            st.subheader("RandomForestRegressor")
            st.success(f"{prediction1[0]:.2f}")

Multiplex_coverage=st.number_input("Multiplex_coverage",min_value=0.0,value=0.0)
Movie_length=st.number_input("Movie_length",min_value=0.0,value=0.0)
Time_taken=st.number_input("Time_taken",min_value=0.0,value=0.0)
Twitter_hashtags=st.number_input("Twitter_hashtags",min_value=0.0,value=0.0)
Avg_age_actors=st.number_input("Avg_age_actors",min_value=0.0,value=0.0)
Num_multiplex=st.number_input("Num_multiplex",min_value=0.0,value=0.0)
Avg_rating=st.number_input("Avg_rating",min_value=0.0,value=0.0)
Collection=st.number_input("Collection",min_value=0.0,value=0.0)


my_model=st.selectbox("Model",['RandomForestClassifier'])

            
if st.button("OSCAR PREDICTION"):
    input_data1=pd.DataFrame({
        'Avg_expenses':[Avg_expenses],
        'Multiplex_coverage':[Multiplex_coverage],
        'Budget':[Budget],
        'Movie_length':[Movie_length],
        'Trailer_views':[Trailer_views],
        'Time_taken':[Time_taken],
        'Twitter_hashtags':[Twitter_hashtags],
        'Avg_age_actors':[Avg_age_actors],
        'Num_multiplex':[Num_multiplex],
        'Avg_rating':[Avg_rating],
        'Collection':[Collection]
    })
    if my_model=="RandomForestClassifier":
        prediction3=rfc.predict(input_data1)
        st.success(f"{prediction3[0]:.2f}")
    

