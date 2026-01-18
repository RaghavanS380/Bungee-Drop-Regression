from matplotlib import pyplot as plt
import pandas as pd
import itertools

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
df = pd.read_csv("bungee_corrected - Sheet1.csv")

"""
x = df['mass']
y = df['extension']
z = df['length used']

# 2. Plot the triangulated surface
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# The plot_trisurf function handles the triangulation internally
ax.plot_trisurf(x, y, z, cmap='coolwarm', linewidth=0.2, antialiased=True)

# plt.scatter(df["mass"], df["extension"])
plt.show()
"""

X = df[["mass","extension"]].to_numpy()
y = df["length used"].to_numpy()
print(X)

# Create the polynomial regression model using a pipeline
degree = 1
model = make_pipeline(PolynomialFeatures(degree), LinearRegression())

# Fit the model to the data
model.fit(X, y)

list_a = list(np.linspace(0.1, 0.3, 201))
list_b = list(np.linspace(2, 5, 301))

combinations_iterator = itertools.product(list_a, list_b)
combinations_list = list(combinations_iterator)
x_pred = np.array(combinations_list)

# x_pred = np.hstack((np.linspace(0.1, 0.3, 9).reshape((9, 1)), np.linspace(3, 5.5, 11).reshape((11, 1))))
# x_pred = np.array([[0.1:0.3:0.025, 3:5.5:0.25]])
print(x_pred)
print(len(x_pred))
# Predict new results
y_pred = model.predict(x_pred)
print(y_pred)
print(len(y_pred))
data = np.hstack((x_pred, y_pred.reshape(len(y_pred), 1)))
print(data)

df_points = pd.DataFrame(data, columns=['mass', 'extension', 'length'])
print("Original DataFrame:")
print(df_points)
print("-" * 30)

df_reshaped = df_points.pivot(index='mass', columns='extension', values='length')

print("Reshaped DataFrame:")
print(df_reshaped.to_string())
df_reshaped.to_csv('output.csv')