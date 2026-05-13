import matplotlib.pyplot as plt
from sklearn import datasets
X, y = datasets.load_diabetes(return_X_y=True)

# 切分訓練集與測試集
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=5
)

# 建立線性回歸模型
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.fit(X_train, y_train)

# 預測
predictions = reg.predict(X_test)

# 評估模型
from sklearn.metrics import r2_score

r2_score(y_test, predictions)
plt.scatter(y_test, predictions, color="purple", alpha=0.1)