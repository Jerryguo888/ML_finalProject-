# 匯入機器學習常用模組
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 載入資料集
df = pd.read_csv("train_data_titanic.csv")
# 顯示資料集的前五行
df.head()
df.info()
# 移除Name, Ticket欄位
df = df.drop(columns=["Name", "Ticket"])
# 透過seaborn的pairplot來觀察survived與Fare之間的關係
sns.pairplot(df[['Survived', 'Fare']], dropna=True)
sns.pairplot(df[["Survived", "PassengerId"]], dropna=True)
sns.pairplot(df[["Survived", "Pclass"]], dropna=True)
sns.pairplot(df[["Survived", "Sex"]], dropna=True)
# 製作一個Sex_num欄位，男生為1，女生為0
df['Sex_num'] = df['Sex'].map({'male': 1, 'female': 0})

sns.pairplot(df[["Survived", "Sex_num"]], dropna=True)
# 刪除 Sex_num 欄位
df = df.drop(columns=["Sex_num"])

# 活下來的人住得比較好 艙等比較好?  1.9對2.5
df.groupby("Survived").mean(numeric_only=True)

# 初步觀察整份資料的狀況
# 絕大多數都是沒有帶兄弟姊妹或是配偶過去的
df['SibSp'].value_counts()
# 大多數也是沒有帶父母子女的
df['Parch'].value_counts()
# 大多數是男性
df['Sex'].value_counts()

df.isnull().sum().sort_values(ascending=False)
df.isnull().sum() > len(df)/2

# 刪除 cabin 欄位
df = df.drop(columns=["Cabin"])

df.groupby('Sex')['Age'].median().plot(kind='bar')

df.groupby('Sex')['Age'].transform('median')

# 遇到年紀那格如果是空的就去使用前面的transform的表格
# implace=True 代表直接修改原本的df表格
df.fillna({"Age": df.groupby("Sex")["Age"].transform("median")}, inplace=True)

# idxmax這個方法會幫你回傳前面的label的值
df['Embarked'].value_counts().idxmax()
#value_counts()會幫你回傳每個label的數量
#idxmax()會幫你回傳數量最多的label的值
df.fillna({"Embarked": df['Embarked'].value_counts().idxmax()}, inplace=True)

# 想要處理性別還有embarked的欄位
# get_dummies會幫你把類別型的欄位轉換成數值型的欄位
# 簡單來說就是把它展開成不同的欄位，然後在每個欄位裡面放上0或1來表示原本的類別型欄位的值
df = pd.get_dummies(data=df, dtype='int',columns=['Sex', 'Embarked'])
# 刪除 Sex_female欄位
# 要刪掉其中一欄 不然會一直重複
df = df.drop(columns=["Sex_female"])

# 就是找關係係數
df.corr()

# 要刪掉生存是因為目標值要刪掉
# 要刪掉艙等是因為會對到價格的欄位，他們之間有太高的關聯性了，所以直接擇一不然會太多
X = df.drop(columns=["Survived", "Pclass"])
y = df["Survived"]
# 將資料集分為訓練集和測試集
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=67
)

# 建立邏輯迴歸模型
from sklearn.linear_model import LogisticRegression
# 指定一千是因為我們知道等等做的時候會不夠
# 如果是100的話沒辦法有最佳解，會一直跑下去
lr = LogisticRegression(max_iter=1000)
# 訓練模型
lr.fit(X_train, y_train)
# 預測測試集的存活情況
predictions = lr.predict(X_test)
# 模型評估
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, precision_score
accuracy_score(y_test, predictions)
recall_score(y_test, predictions)
precision_score(y_test, predictions)
# 畫出一個陣列，有四個數字
confusion_matrix(y_test, predictions)

pd.DataFrame(
    confusion_matrix(y_test, predictions),
    index=["真的沒存活 0", "真的存活 1"],
    columns=["預測沒存活 0", "預測存活 1"]
)

#Model Export
import joblib
joblib.dump(lr, "Titanic-LR-20260325.pkl", compress=3)