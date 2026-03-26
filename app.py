import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.cluster import KMeans

from mlxtend.frequent_patterns import apriori, association_rules

st.title("LuxeLoop AI Analytics Dashboard")

uploaded_file = st.file_uploader("Upload Dataset", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.header("Dataset Preview")
    st.dataframe(df.head())

    st.header("Descriptive Analytics")
    st.write(df.describe())

    # Classification
    st.header("Classification (Adoption Prediction)")
    if 'Adoption Binary' in df.columns:
        X = df.select_dtypes(include=np.number).drop(columns=['Adoption Binary'], errors='ignore')
        y = df['Adoption Binary']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        clf = RandomForestClassifier()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        st.write("Accuracy:", accuracy_score(y_test, y_pred))
        st.write("Precision:", precision_score(y_test, y_pred))
        st.write("Recall:", recall_score(y_test, y_pred))
        st.write("F1 Score:", f1_score(y_test, y_pred))

    # Regression
    st.header("Regression (Spend Prediction)")
    if 'Avg Spend INR' in df.columns:
        X = df.select_dtypes(include=np.number).drop(columns=['Avg Spend INR'], errors='ignore')
        y = df['Avg Spend INR']

        model = LinearRegression()
        model.fit(X, y)

        st.write("Regression Coefficients:", model.coef_)

    # Clustering
    st.header("Clustering")
    numeric_df = df.select_dtypes(include=np.number)
    kmeans = KMeans(n_clusters=3)
    df['Cluster'] = kmeans.fit_predict(numeric_df)

    st.write(df['Cluster'].value_counts())

    # Association Rules
    st.header("Association Rules")
    if df.select_dtypes(include='object').shape[1] > 0:
        basket = pd.get_dummies(df.select_dtypes(include='object'))
        frequent = apriori(basket, min_support=0.1, use_colnames=True)
        rules = association_rules(frequent, metric="lift", min_threshold=1)
        st.dataframe(rules.head())
