from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd

def clean_data(df):
    df = df.drop_duplicates()
    return df

def encode_data(df):
    le = LabelEncoder()

    for col in ['product_category', 'customer_region', 'payment_method']:
        df[col] = le.fit_transform(df[col])

    return df

def prepare_features(df):
    median_value = df["total_revenue"].median()
    df["high_revenue"] = (df["total_revenue"] > median_value).astype(int)

    X = df.drop(['total_revenue', 'high_revenue'], axis=1)
    y = df['high_revenue']

    X = pd.get_dummies(X, drop_first=True)

    return X, y

def split_and_scale(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test