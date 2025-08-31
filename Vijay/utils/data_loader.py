import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64

def load_data():
    return pd.read_csv('data/historical_sports_data.csv')

def create_visualizations(df):
    plots = {}
    
    # Win/Loss Distribution
    plt.figure(figsize=(10,6))
    sns.countplot(x='result', data=df)
    plt.title('Win/Loss Distribution')
    buf = BytesIO()
    plt.savefig(buf, format='png')
    plots['result_dist'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    
    # Feature Importance
    plt.figure(figsize=(10,6))
    sns.barplot(x=feature_importances, y=feature_names)
    plt.title('Feature Importance')
    buf = BytesIO()
    plt.savefig(buf, format='png')
    plots['feature_imp'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    
    return plots