import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv("student_data.csv")

print("\nStudent Performance Dashboard\n")

# Basic statistics
print("Average Score:", round(df["Score"].mean(), 2))
print("Highest Score:", df["Score"].max())
print("Lowest Score:", df["Score"].min())

# Top student
top_student = df.loc[df["Score"].idxmax()]

print("\nTop Student")
print(top_student["Name"])
print("Score:", top_student["Score"])

# Chart
plt.figure(figsize=(6,4))
plt.scatter(df["StudyHours"], df["Score"])

plt.title("Study Hours vs Score")
plt.xlabel("Study Hours")
plt.ylabel("Score")

plt.savefig("score_chart.png")

print("\nChart saved successfully.")

# Machine Learning model
X = df[["StudyHours"]]
y = df["Score"]

model = LinearRegression()
model.fit(X, y)

hours = float(input("\nEnter study hours: "))

prediction = model.predict([[hours]])

print(
    f"Predicted Score: {prediction.2f}"
)
