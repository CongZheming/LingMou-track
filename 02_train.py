import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os
import warnings

warnings.filterwarnings('ignore')
print("⚙️ 数智脉搏大脑训练中...")

csv_path = 'digital_pulse_v8_1.csv'
if not os.path.exists(csv_path): raise ValueError("数据不存在！")

df = pd.read_csv(csv_path, header=None)
y = df.iloc[:, 0].values; X = df.iloc[:, 1:].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlp = MLPClassifier(hidden_layer_sizes=(256, 128, 64, 32), activation='relu',
                    solver='adam', max_iter=2000, random_state=42, verbose=True)
mlp.fit(X_train, y_train)

print(f"\n🎯 训练成功！准确率: {np.mean(mlp.predict(X_test) == y_test)*100:.2f}%")
joblib.dump(mlp, 'digital_pulse_v8_1.pkl')