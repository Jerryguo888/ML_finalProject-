import pandas as pd
import numpy as np

df = pd.read_csv("loan_prediction_training_data.csv")

df.describe()
df.info()

# 個人工作?  500上班  82自己個人工作
df["Self_Employed"].value_counts()
# 房產地區?  192鄉村  279半城市 111城市
df["Property_Area"].value_counts()
# 教育程度?  480本科以上 134本科以下 (不確定是指哪個畢業)
df["Education"].value_counts()

df["ApplicantIncome"].hist(bins=50)
df.boxplot(column="ApplicantIncome")
# 明顯看出有畢業的人(學歷比較高的人)的收入比較高
df.boxplot(column="ApplicantIncome", by="Education")

df["LoanAmount"].hist(bins=50)
df.boxplot(column="LoanAmount")
df.boxplot(column="LoanAmount", by="Education")
# 自己個人工作的人貸款金額比較少
df.boxplot(column="LoanAmount", by="Self_Employed")
df.boxplot(column="ApplicantIncome", by="Self_Employed")

temp1 = df["Credit_History"].value_counts(ascending=True)
temp1
temp2 = df.pivot_table(
    values="Loan_Status",
    index=["Credit_History"],
    aggfunc=lambda x: x.map({"Y": 1, "N": 0}).mean(),
)
temp2

temp2.plot(
    kind="bar",
    yticks=[0, 0.5, 1],
    ylabel="Probability of Loan Approval",
    title="Probability of Loan Approval based on Credit History",
)

temp3 = df.pivot_table(
    values="Loan_Status",
    index=["Property_Area"],
    aggfunc=lambda x: x.map({"Y": 1, "N": 0}).mean(),
)
temp3

temp4 = df.pivot_table(
    values="Loan_Status",
    index=["Self_Employed"],
    aggfunc=lambda x: x.map({"Y": 1, "N": 0}).mean(),
)
temp4

temp5 = pd.crosstab(df["Credit_History"], df["Loan_Status"])
temp5.plot(kind="bar", 
           stacked=True,
           color=['red','blue'],
)

temp6 = pd.crosstab([df["Credit_History"], df["Gender"]], df["Loan_Status"])
temp6.plot(kind="bar", stacked=True, color=['red','blue'])


df.isnull().sum().sort_values(ascending=False)

# Deal with missing values
df["Self_Employed"].value_counts()
# Fill missing values in Self_Employed with "No"
df.fillna({"Self_Employed": "No"}, inplace=True)

table = df.pivot_table(
    values="LoanAmount", 
    index="Self_Employed", 
    columns="Education", 
    aggfunc="median"
)

# 把缺失的LoanAmount值填入根據Self_Employed和Education的中位數
def fage(x):
    return table.loc[x["Self_Employed"], x["Education"]]

# Fill missing LoanAmount values based on Self_Employed and Education
df.fillna({"LoanAmount": df.apply(fage, axis=1)}, inplace=True)

df["LoanAmount"].hist(bins=20)
df["LoanAmount_log"] = np.log(df["LoanAmount"])
df["LoanAmount_log"].hist(bins=20)

df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
df["TotalIncome"].hist(bins=20)
df["TotalIncome_log"] = np.log(df["TotalIncome"])
df["TotalIncome_log"].hist(bins=20)

df.isnull().sum().sort_values(ascending=False)

df["Gender"].mode()[0]
df["Gender"].value_counts()

df.fillna({"Gender": df["Gender"].mode()[0]}, inplace=True)
df.fillna({"Married": df["Married"].mode()[0]}, inplace=True)
df.fillna({"Dependents": df["Dependents"].mode()[0]}, inplace=True)
df.fillna({"Loan_Amount_Term": df["Loan_Amount_Term"].mode()[0]}, inplace=True)
df.fillna({"Credit_History": df["Credit_History"].mode()[0]}, inplace=True)

df.dtypes
from sklearn.preprocessing import LabelEncoder

var_mod = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status",
]

le = LabelEncoder()
for i in var_mod:
    df[i] = le.fit_transform(df[i])

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, precision_score


def loan_model(model, data, predictors, outcome, t_size, rs_number):
    X = data[predictors]
    y = data[outcome]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=t_size, random_state=rs_number
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    return accuracy, recall, precision


# 1
outcome_var = "Loan_Status"
model = LogisticRegression()
predictor_var = ["Credit_History"]
a, r, p = loan_model(
    model=model,
    data=df,
    predictors=predictor_var,
    outcome=outcome_var,
    t_size=0.3,
    rs_number=6,
)
print(f"Accuracy:{a}")
print(f"Recall:{r}")
print(f"Precision:{p}")

# 2
outcome_var = "Loan_Status"
model2 = DecisionTreeClassifier()
predictor_var = ["Credit_History"]
a, r, p = loan_model(
    model=model2,
    data=df,
    predictors=predictor_var,
    outcome=outcome_var,
    t_size=0.3,
    rs_number=6,
)
print(f"Accuracy:{a}")
print(f"Recall:{r}")
print(f"Precision:{p}")

# 3
outcome_var = "Loan_Status"
model = LogisticRegression()
predictor_var = ["Credit_History", "Gender", "Married", "Education"]
a, r, p = loan_model(
    model=model,
    data=df,
    predictors=predictor_var,
    outcome=outcome_var,
    t_size=0.3,
    rs_number=6,
)
print(f"Accuracy:{a}")
print(f"Recall:{r}")
print(f"Precision:{p}")

# 4
outcome_var = "Loan_Status"
model3 = RandomForestClassifier(n_estimators=10)
predictor_var = ["Credit_History", "Gender", "Married", "Education"]
a, r, p = loan_model(
    model=model3,
    data=df,
    predictors=predictor_var,
    outcome=outcome_var,
    t_size=0.3,
    rs_number=6,
)
print(f"Accuracy:{a}")
print(f"Recall:{r}")
print(f"Precision:{p}")

# 5
outcome_var = "Loan_Status"
model3 = RandomForestClassifier(n_estimators=10)
predictor_var = [
    "Credit_History",
    "Gender",
    "Married",
    "Education",
    "Dependents",
    "Self_Employed",
    "Property_Area",
    "LoanAmount_log",
    "TotalIncome_log",
]
a, r, p = loan_model(
    model=model3,
    data=df,
    predictors=predictor_var,
    outcome=outcome_var,
    t_size=0.3,
    rs_number=6,
)
print(f"Accuracy:{a}")
print(f"Recall:{r}")
print(f"Precision:{p}")