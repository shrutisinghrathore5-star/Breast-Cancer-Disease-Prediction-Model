import pandas as pd
data=pd.read_csv("breast-cancer-wisconsin-data.csv")
df=pd.DataFrame(data)
df=df.drop('id',axis=1) #remove unnecessary columns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

df['diagnosis']=df['diagnosis'].map({'M':0,'B':1}) #Converts M=0 & B=1

x=df.drop('diagnosis',axis=1) #remove diagnosis column (target) keep others
y=df['diagnosis'] #take only diagnosis column (target)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2) #split data into training and test

model=LogisticRegression() #load model
model.fit(x_train,y_train) #learns from training data

prediction=model.predict(x_test) #predicts testing data
print("ACCURACY ",accuracy_score(y_test,prediction)) #compares prediction and test results

pickle.dump(model,open("model.pkl","wb"))

from sklearn.linear_model import LogisticRegression

model.fit(x, y)


pickle.dump(x.columns, open('columns.pkl','wb'))