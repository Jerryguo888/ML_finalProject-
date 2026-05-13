import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier # 建議改用森林模型
import joblib

# 1. 載入資料
df_train = pd.read_csv("train.csv") # 建議重新訓練模型以確保特徵一致
df_test = pd.read_csv("test.csv")

# 2. 特徵工程函數 (確保 train/test 處理邏輯相同)
def preprocess(df):
    # 填補缺失值
    df["Age"] = df["Age"].fillna(df.groupby("Sex")["Age"].transform("median"))
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna("S")
    
    # 創造新特徵：家庭人數 (SibSp + Parch + 自己)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    
    # 轉換類別變數
    df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True, dtype=int)
    
    # 刪除不需要的文字欄位，但「保留 Pclass」
    drop_cols = ["Name", "Ticket", "Cabin", "PassengerId"]
    return df.drop(drop_cols, axis=1), df["PassengerId"]

# 處理資料
X_train_full = df_train.drop("Survived", axis=1)
y_train_full = df_train["Survived"]

X_train, _ = preprocess(X_train_full)
X_test, passenger_id = preprocess(df_test)

# 3. 建立並訓練更強的模型
# 如果你一定要用原有的 pkl，請跳過這步，但我建議現場練一個隨機森林
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train_full)

# 4. 預測
predictions = model.predict(X_test)

# 5. 儲存結果
forSubmissionDF = pd.DataFrame({
    "PassengerId": passenger_id, 
    "Survived": predictions
})
forSubmissionDF.to_csv("submission_rf_v1.csv", index=False)
print("優化後的檔案已匯出！")