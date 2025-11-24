
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score
import joblib
import yaml

class Fit_Data:
    def __init__(self, path_Xtrn, path_Xtst, path_ytrn, path_ytst):
        self.path_Xtrn = path_Xtrn
        self.path_Xtst = path_Xtst
        self.path_ytrn = path_ytrn
        self.path_ytst = path_ytst
        
    def fit_model(self):
        X_train = pd.read_csv( self.path_Xtrn)
        X_test = pd.read_csv( self.path_Xtst)
        y_train = pd.read_csv( self.path_ytrn)
        y_test = pd.read_csv( self.path_ytst)
        params = yaml.safe_load(open('params.yaml'))['params']
        with mlflow.start_run():
            model = RandomForestClassifier(n_estimators = params['n_estimators'],
                                          random_state = params['random_state'],
                                          max_depth=params['max_depth'])
            model.fit(X_train,y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test,y_pred)
            joblib.dump(model, "src/model/model.pkl")
            
            mlflow.log_param("model" , "RandomForestClassifier")
            mlflow.log_metric("accuracy", acc)
            mlflow.sklearn.log_model(model, "model")
            mlflow.log_artifact("src/model/model.pkl")

        print("Эксперимент завершён и записан в MLflow")
        print(f"Accuracy: {acc:.4f}")

if __name__ == "__main__":
    fiter = Fit_Data('data/prod/X_train.csv','data/prod/X_test.csv','data/prod/y_train.csv','data/prod/y_test.csv')
    fiter.fit_model()
