import pandas as pd
import numpy as np

# pip install sklearn
from sklearn import linear_model, model_selection, metrics
from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn import tree

from sklearn import preprocessing

import pydotplus
from IPython.display import Image

launched_data = pd.read_excel("RocketLaunchDataCompleted.xlsx")
launched_data.head()
launched_data.columns
launched_data.info()

launched_data.isnull().sum().sort_values(ascending=False)
launched_data["Launched?"].value_counts()
launched_data.fillna({"Launched?": "N"}, inplace=True)

launched_data["Crewed or Uncrewed"].value_counts()
launched_data.fillna({"Crewed or Uncrewed": "Uncrewed"}, inplace=True)
launched_data["Crewed or Uncrewed"].value_counts()

launched_data["Condition"].value_counts()
launched_data.fillna({"Condition": "Fair"}, inplace=True)
launched_data["Condition"].value_counts()

launched_data["Wind Direction"].value_counts()
launched_data.fillna({"Wind Direction": "unknown"}, inplace=True)
launched_data["Wind Direction"].value_counts()

launched_data.drop([
    "Name",
    "Date",
    "Time (East Coast)",
    "Location",
    "Hist Ave Sea Level Pressure",
    "Sea Level Pressure",
    "Day Length",
    "Notes",
    "Hist Ave Visibility",
    "Hist Ave Max Wind Speed",
], axis=1, inplace=True)

launched_data.fillna(0, inplace=True)


launched_data.info()
label_encoder = preprocessing.LabelEncoder()
launched_data["Crewed or Uncrewed"].value_counts()
launched_data["Wind Direction"].value_counts()
launched_data["Condition"].value_counts()
launched_data["Crewed or Uncrewed"] = label_encoder.fit_transform(
    launched_data["Crewed or Uncrewed"]
)
launched_data["Wind Direction"] = label_encoder.fit_transform(
    launched_data["Wind Direction"]
)
launched_data["Condition"] = label_encoder.fit_transform(launched_data["Condition"])

y = launched_data["Launched?"]
X = launched_data.drop(
    ["Launched?"], axis=1)
X.info()

tree_model = DecisionTreeClassifier(random_state=0, max_depth=5)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=99
)

tree_model.fit(X_train, y_train)

predictions = tree_model.predict(X_test)
predictions

metrics.accuracy_score(y_test, predictions)
tree_model.score(X_test, y_test)

from sklearn.tree import export_graphviz

tree_str = export_graphviz(
    tree_model,
    feature_names=X.columns.values,
    class_names=["No Launch", "Launch"],
    filled=True,
    out_file=None,
)

graph = pydotplus.graph_from_dot_data(tree_str)

Image(graph.create_png())

X.info()
data_input = [1, 75, 68, 71, 0, 75, 55, 65, 0, 0.08, 0, 16, 15, 0, 0]
tree_model.predict([data_input])