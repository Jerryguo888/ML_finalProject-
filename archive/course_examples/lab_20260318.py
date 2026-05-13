# 匯入機器學習常用模組
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# 載入資料集
df = pd.read_csv("lines_grades.csv")
# 顯示資料集的前五行
df.head()
df.info()

df.corr()
