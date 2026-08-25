import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv('data/IRIS.csv')
print("DataFrame loaded successfully.")
print("====== Dataframe information =====\n")
print("First 5 rows of the DataFrame:")
print(df.head())
print("Shape of the DataFrame:")
print(df.shape)
print("----Columns in the DataFrame: ----")
print(df.columns.tolist())
print("----Structure of Dataframe:---- ")
df.info()
print("----Unique Flower Species in the DataFrame:----")
print(df['species'].unique())
print("----Count of each Flower Species in the DataFrame: ----")
print(df["species"].value_counts())
print("----Checking for missing values in the DataFrame: ----")
print(df.isnull().sum())
print("----Checking for duplicate rows in the DataFrame: ----")
print(df.duplicated().sum())
print("----Splitting the DataFrame into training and testing sets: ----")
X = df.drop('species', axis=1)
y = df['species']
print("\nFeatures (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("\nShape of X_train:", X_train.shape)
print("Shape of X_test:", X_test.shape)
print("Shape of y_train:", y_train.shape)
print("Shape of y_test:", y_test.shape)

from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier()

model.fit(X_train, y_train)

print("Model trained successfully!")
predictions = model.predict(X_test)
print("Predictions:")
print(predictions)
print("\nActual Values:")
print(y_test.values)

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy * 100:.2f}%")

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=X.columns
)

prediction = model.predict(new_flower)

print("\nPrediction for New Flower:")
print(prediction[0])

print(f"Predicted Species: {prediction[0]}")