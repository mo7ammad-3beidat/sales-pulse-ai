import matplotlib.pyplot as plt
import seaborn as sns

def plot_distribution(df):
    plt.figure(figsize=(8,5))
    sns.histplot(df["total_revenue"], bins=30, kde=True)
    plt.title("Total Revenue Distribution")
    plt.show()