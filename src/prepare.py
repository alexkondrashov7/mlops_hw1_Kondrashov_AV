import pandas as pd
from sklearn.model_selection import train_test_split

class Prepare_data:
    def __init__(self, path):
        self.path = path

    def prepare(self, test_size : float = 0.2 , RANDOM_STATE : int =  42):
        data = pd.read_csv(self.path)
        X = data.drop("label", axis = 1)
        y = data['label']
        X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=test_size,random_state=RANDOM_STATE)
        X_train.to_csv('data/prod/X_train.csv', index=False)
        X_test.to_csv('data/prod/X_test.csv', index=False)
        y_train.to_csv('data/prod/y_train.csv', index=False)
        y_test.to_csv('data/prod/y_test.csv', index=False)

if __name__ == "__main__":
    prep = Prepare_data('data/raw/wine.csv')
    prep.prepare()
