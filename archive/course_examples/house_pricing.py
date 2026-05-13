# 匯入機器學習常用模組
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# 載入資料集
df = pd.read_csv('Housing_Dataset_Sample.csv')
# 顯示資料集的前五行
df.head()
# 顯示資料集的統計資訊
df.describe().T
sns.displot(df['Price'])
sns.jointplot(x='Avg. Area Income', y='Price', data=df)
sns.pairplot(df)
df.info()

# 建立X變數，儲存df中除了price, address以外的欄位
X = df.iloc[:, :5]
# 建立y變數，儲存df中的price欄位
y = df['Price']
# 將資料集分為訓練集和測試集
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, 
                                                    y,
                                                    test_size=0.3,
                                                    random_state=54)

# 建立線性迴歸模型
from sklearn.linear_model import LinearRegression
reg = LinearRegression()
# 訓練模型
reg.fit(X_train, y_train)
# 預測測試集的價格
predictions = reg.predict(X_test)
predictions
# 模型評估
from sklearn.metrics import r2_score
r2_score(y_test, predictions)

# 繪製預測值與實際值的散點圖
plt.scatter(y_test, predictions, color='green', alpha=0.1)