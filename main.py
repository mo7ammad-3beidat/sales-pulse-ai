from src.data_loader import load_data
from src.preprocessing import clean_data, encode_data, prepare_features, split_and_scale
from src.model import train_model, evaluate_model
from src.visualize import plot_distribution

def main():
    df = load_data("data/dataset.csv")

    df = clean_data(df)
    df = encode_data(df)

    plot_distribution(df)

    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_and_scale(X, y)

    model = train_model(X_train, y_train)
    acc = evaluate_model(model, X_test, y_test)

    print(f"Accuracy: {acc}")

if __name__ == "__main__":
    main()