import numpy as np

class KNN:
    def __init__(self, X_train, Y_train, k=3, metric='euclidean'):
        self.X_train = X_train
        self.Y_train = Y_train
        self.k = k
        self.metric = metric

    #finding the distance
    def euclidean_distance(self, x1, x2):
        return np.linalg.norm(x1 - x2)

    def predict(self, X_test):
        predictions = []

        for x_test in X_test:
            distances = [self.euclidean_distance(x_test, x_train) for x_train in self.X_train]

            k_indices = np.argsort(distances)[:self.k]
            k_labels = [self.Y_train[i] for i in k_indices]

            predicted_label = max(set(k_labels), key=k_labels.count)
            predictions.append(predicted_label)
        return np.array(predictions)

    def accuracy(self, X_test, y_test):
        y_prediction = self.predict(X_test)
        return np.sum(y_prediction == y_test) / len(y_test)
