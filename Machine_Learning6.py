import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("Sütunlar:", df.columns.tolist())
print("\nBoş xanalar:\n", df.isnull().sum())
df=df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)

df['Age']=df["Age"].fillna(df["Age"].median())
df["Embarked"]=df["Embarked"].fillna(df["Embarked"].mode()[0])

df['Sex']=df["Sex"].map({"male":1,"female":0})
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)

print("\nTəmizlənmiş datanın ilk 5 sətri:\n", df.head())
print("\nQalan boş xanalar:\n", df.isnull().sum())

X=df.drop("Survived",axis=1)
y=df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model=LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)
texmin=model.predict(X_test)
print(f"Dəqiqlik (Accuracy): {accuracy_score(y_test, texmin)*100:.2f}%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, texmin))