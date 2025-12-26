from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
X, y = dataset()
scaler = StandardScaler()
X = scaler.fit_transform(X)
model = SVC(kernel='rbf', probability=True)
model.fit(X, y)