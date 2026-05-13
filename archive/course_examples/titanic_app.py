import joblib
model_pretrained = joblib.load("Titanic-LR-20260325.pkl")
import pandas as pd
from flask import Flask, request, render_template

app = Flask(__name__)

@app.route("/")
def formPage():
    return render_template("form.html")

@app.route("/submit", methods=["POST"])
def submit():
    if request.method == "POST":
        # 可以拿到使用者在表單輸入的資料
        form_data = request.form
        # Gender
        Gender_Male = ""
        Gender_Female = ""
        if int(form_data["Gender"]) == 1:
            Gender_Male = "checked"
        else:
            Gender_Female = "checked"
        # Embarked Selection
        Embarked_C = ""
        Embarked_Q = ""
        Embarked_S = ""
        if form_data["Embarked"] == "C":
            Embarked_C = "selected"
        elif form_data["Embarked"] == "Q":
            Embarked_Q = "selected"
        else:
            Embarked_S = "selected"
        # Embarked Input
        Embarked_C_input = 0
        Embarked_Q_input = 0
        Embarked_S_input = 0
        if form_data["Embarked"] == "C":
            Embarked_C_input = 1
        elif form_data["Embarked"] == "Q":
            Embarked_Q_input = 1
        else:
            Embarked_S_input = 1

        data = [
            [
                int(form_data["PassengerId"]),
                float(form_data["Age"]),
                int(form_data["SibSp"]),
                int(form_data["Parch"]),
                float(form_data["Fare"]),
                int(form_data["Gender"]),
                Embarked_C_input,
                Embarked_Q_input,
                Embarked_S_input,
            ]
        ]

        df = pd.DataFrame(
            data,
            columns=[
                "PassengerId",
                "Age",
                "SibSp",
                "Parch",
                "Fare",
                "Sex_male",
                "Embarked_C",
                "Embarked_Q",
                "Embarked_S"
            ],
        )
        # 使用預訓練模型進行預測
        result = model_pretrained.predict(df)
        result_proba = model_pretrained.predict_proba(df)
        print(f"Result:{result}")
        print(f"Result Probabilities:{result_proba}")
        if result[0] == 1:
            prediction = f"存活(Y) - 系統信心 {result_proba[0][1]:.5f}"
        else:
            prediction = f"未存活(N) - 系統信心 {result_proba[0][0]:.5f}"
        return render_template(
            "form.html",
            PassengerId=form_data["PassengerId"],
            Age=form_data["Age"],
            SibSp=form_data["SibSp"],
            Parch=form_data["Parch"],
            Fare=form_data["Fare"],
            Gender_Male=Gender_Male,
            Gender_Female=Gender_Female,
            Embarked_C=Embarked_C,
            Embarked_Q=Embarked_Q,
            Embarked_S=Embarked_S,
            prediction=prediction,
        )


if __name__ == "__main__":
    app.run()