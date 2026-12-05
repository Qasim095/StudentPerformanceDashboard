import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


# Load data
df = pd.read_csv("student_data.csv")

print("=" * 40)
print("STUDENT PERFORMANCE DASHBOARD")
print("=" * 40)

# Show dataset
print("\nDataset:")
print(df)

# Statistics
average_score = df["Score"].mean()
highest_score = df["Score"].max()
lowest_score = df["Score"].min()

print("\nSTATISTICS")
print("-" * 20)
print(f"Average Score: {average_score:.2f}")
print(f"Highest Score: {highest_score}")
print(f"Lowest Score: {lowest_score}")

# Top student
top_student = df.loc[df["Score"].idxmax()]

print("\nTOP STUDENT")
print("-" * 20)
print(f"Name: {top_student['Name']}")
print(f"Score: {top_student['Score']}")

# Student rankings
print("\nSTUDENT RANKINGS")
print("-" * 20)

rankings = df.sort_values(by="Score", ascending=False)

print(
    rankings[["Name", "StudyHours", "Score"]]
)

# Create chart
plt.figure(figsize=(8, 5))

plt.scatter(
    df["StudyHours"],
    df["Score"],
    color="blue",
    s=100
)

plt.title("Study Hours vs Exam Score")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")

plt.grid(True)

plt.savefig("score_chart.png")

print("\nChart saved as 'score_chart.png'")

# Machine Learning Model
X = df[["StudyHours"]]
y = df["Score"]

model = LinearRegression()

model.fit(X, y)

# User prediction
hours = float(
    input(
        "\nEnter number of study hours: "
    )
)

prediction = model.predict([[hours]])

print(
    f"\nPredicted Score: {prediction.2f}"
)

print("\nProgram finished successfully.")
