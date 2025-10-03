"""
Lab: Ensemble Methods on Iris and Wine Datasets
Based on Python Machine Learning (2nd Edition) - Chapter 7
"""

# ==============================
# Imports
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn import datasets

# ==============================
# Part 1 — Majority Voting Classifier (Iris dataset)
# ==============================

class MajorityVoteClassifier(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"
    _estimator_type = "classifier"
    """A majority vote ensemble classifier"""

    def __init__(self, classifiers, vote='classlabel', weights=None):
        self.classifiers = classifiers
        self.named_classifiers = {key: value for key, value in self._name_estimators(classifiers)}
        self.vote = vote
        self.weights = weights

    def fit(self, X, y):
        """Fit classifiers"""
        self.lablenc_ = LabelEncoder()
        self.lablenc_.fit(y)
        self.classes_ = self.lablenc_.classes_
        self.classifiers_ = []
        for clf in self.classifiers:
            fitted_clf = clone(clf).fit(X, self.lablenc_.transform(y))
            self.classifiers_.append(fitted_clf)
        return self

    def predict(self, X):
        """Predict class labels"""
        if self.vote == 'probability':
            maj_vote = np.argmax(self.predict_proba(X), axis=1)
        else:
            predictions = np.asarray([clf.predict(X) for clf in self.classifiers_]).T
            maj_vote = np.apply_along_axis(
                lambda x: np.argmax(np.bincount(x, weights=self.weights)),
                axis=1, arr=predictions)
        maj_vote = self.lablenc_.inverse_transform(maj_vote)
        return maj_vote

    def predict_proba(self, X):
        """Predict class probabilities"""
        probas = np.asarray([clf.predict_proba(X) for clf in self.classifiers_])
        avg_proba = np.average(probas, axis=0, weights=self.weights)
        return avg_proba

    def get_params(self, deep=True):
        """Get classifier parameter names for GridSearch"""
        if not deep:
            return super(MajorityVoteClassifier, self).get_params(deep=False)
        else:
            out = self.named_classifiers.copy()
            for name, step in self.named_classifiers.items():
                for key, value in step.get_params(deep=True).items():
                    out['%s__%s' % (name, key)] = value
            return out

    def _name_estimators(self, estimators):
        """Helper to name estimators like sklearn does internally"""
        return [(type(est).__name__.lower(), est) for est in estimators]


# Prepare Iris dataset
iris = datasets.load_iris()
X, y = iris.data[50:, [1, 2]], iris.target[50:]
le = LabelEncoder()
y = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1, stratify=y
)

# Define classifiers
clf1 = LogisticRegression(penalty='l2', C=0.001, random_state=1)
clf2 = DecisionTreeClassifier(max_depth=1, criterion='entropy', random_state=0)
clf3 = KNeighborsClassifier(n_neighbors=1, p=2, metric='minkowski')

pipe1 = Pipeline([['sc', StandardScaler()], ['clf', clf1]])
pipe3 = Pipeline([['sc', StandardScaler()], ['clf', clf3]])

clf_labels = ['Logistic regression', 'Decision tree', 'KNN']
print('\n=== Part 1: Individual classifiers (Iris dataset) ===\n')
for clf, label in zip([pipe1, clf2, pipe3], clf_labels):
    scores = cross_val_score(estimator=clf, X=X_train, y=y_train, cv=10, scoring='roc_auc')
    print("ROC AUC: %0.2f (+/- %0.2f) [%s]" % (scores.mean(), scores.std(), label))

# Majority voting classifier
mv_clf = MajorityVoteClassifier(classifiers=[pipe1, clf2, pipe3])
clf_labels += ['Majority voting']
all_clf = [pipe1, clf2, pipe3, mv_clf]

print('\n=== Part 1: Majority voting classifier (Iris dataset) ===\n')
for clf, label in zip(all_clf, clf_labels):
    scores = cross_val_score(estimator=clf, X=X_train, y=y_train, cv=10, scoring='roc_auc')
    print("ROC AUC: %0.2f (+/- %0.2f) [%s]" % (scores.mean(), scores.std(), label))


# ==============================
# Part 2 — Bagging on Wine dataset (2-feature, binary)
# ==============================

print('\n=== Part 2: Bagging on Wine dataset ===\n')

df_wine = pd.read_csv(
    'https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data',
    header=None
)
df_wine.columns = ['Class label', 'Alcohol', 'Malic acid', 'Ash', 'Alcalinity of ash',
                   'Magnesium', 'Total phenols', 'Flavanoids', 'Nonflavanoid phenols',
                   'Proanthocyanins', 'Color intensity', 'Hue',
                   'OD280/OD315 of diluted wines', 'Proline']

# Drop class 1 → keep only classes 2 and 3
df_wine = df_wine[df_wine['Class label'] != 1]
y = df_wine['Class label'].values
X = df_wine[['Alcohol', 'OD280/OD315 of diluted wines']].values

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1, stratify=y
)

# Base decision tree
tree = DecisionTreeClassifier(criterion='entropy', random_state=1, max_depth=None)

# Bagging classifier
bag = BaggingClassifier(estimator=tree, n_estimators=500,
                       max_samples=1.0, max_features=1.0,
                       bootstrap=True, bootstrap_features=False,
                       n_jobs=1, random_state=1)

# Train and evaluate
tree.fit(X_train, y_train)
bag.fit(X_train, y_train)

print("Decision Tree train/test acc: %.3f/%.3f" %
      (accuracy_score(y_train, tree.predict(X_train)),
       accuracy_score(y_test, tree.predict(X_test))))
print("Bagging train/test acc: %.3f/%.3f" %
      (accuracy_score(y_train, bag.predict(X_train)),
       accuracy_score(y_test, bag.predict(X_test))))

# ==============================
# Part 3 — AdaBoost
# ==============================

print('\n=== Part 3: AdaBoost on Wine dataset ===\n')

tree = DecisionTreeClassifier(criterion='entropy', random_state=1, max_depth=1)
ada = AdaBoostClassifier(estimator=tree, n_estimators=500, learning_rate=0.1, random_state=1)

tree.fit(X_train, y_train)
ada.fit(X_train, y_train)

print("Decision stump train/test acc: %.3f/%.3f" %
      (accuracy_score(y_train, tree.predict(X_train)),
       accuracy_score(y_test, tree.predict(X_test))))
print("AdaBoost train/test acc: %.3f/%.3f" %
      (accuracy_score(y_train, ada.predict(X_train)),
       accuracy_score(y_test, ada.predict(X_test))))

# Error convergence
ada_train_err, ada_test_err = [], []
for y_train_pred, y_test_pred in zip(ada.staged_predict(X_train), ada.staged_predict(X_test)):
    ada_train_err.append(1 - accuracy_score(y_train, y_train_pred))
    ada_test_err.append(1 - accuracy_score(y_test, y_test_pred))

plt.plot(range(1, len(ada_train_err) + 1), ada_train_err, label='Training error', color='blue')
plt.plot(range(1, len(ada_test_err) + 1), ada_test_err, label='Test error', color='red', linestyle='--')
plt.xlabel('Number of boosting iterations')
plt.ylabel('Error')
plt.legend(loc='upper right')
plt.title('AdaBoost Error Convergence')
plt.show()


# ==============================
# Part 4 — Comparing All Ensemble Methods (Iris dataset full)
# ==============================

print('\n=== Part 4: Comparison of all methods on full Iris dataset ===\n')

iris = datasets.load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)

# Classifiers
clf_lr = LogisticRegression(random_state=1, max_iter=200)
clf_knn = KNeighborsClassifier()
clf_dt = DecisionTreeClassifier(random_state=1)
clf_rf = RandomForestClassifier(random_state=1)

# Ensemble methods
voting_clf = VotingClassifier(estimators=[
    ('lr', clf_lr), ('knn', clf_knn), ('dt', clf_dt), ('rf', clf_rf)], voting='hard')

bagging_clf = BaggingClassifier(base_estimator=clf_dt, n_estimators=100, random_state=1)
adaboost_clf = AdaBoostClassifier(base_estimator=clf_dt, n_estimators=100, random_state=1)

classifiers = [clf_lr, clf_knn, clf_dt, clf_rf, voting_clf, bagging_clf, adaboost_clf]
classifier_names = ['Logistic Regression', 'KNN', 'Decision Tree', 'Random Forest',
                    'Voting Classifier', 'Bagging', 'AdaBoost']

results = []
for clf, name in zip(classifiers, classifier_names):
    scores = cross_val_score(clf, X_train, y_train, cv=10, scoring='accuracy')
    results.append({'Classifier': name,
                    'Mean Accuracy': scores.mean(),
                    'Std Accuracy': scores.std()})

results_df = pd.DataFrame(results)
print(results_df.sort_values('Mean Accuracy', ascending=False))


# ==============================
# Part 5 — Hyperparameter Tuning (Example for AdaBoost)
# ==============================

print('\n=== Part 5: Hyperparameter Tuning (AdaBoost, Bagging) ===\n')

param_grid_ada = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.1, 0.5, 1.0],
    'base_estimator__max_depth': [1, 2, 3]
}
ada = AdaBoostClassifier(base_estimator=DecisionTreeClassifier(random_state=1))
gs_ada = GridSearchCV(ada, param_grid_ada, cv=5, scoring='accuracy', n_jobs=-1)
gs_ada.fit(X_train, y_train)
print("AdaBoost best params:", gs_ada.best_params_)
print("AdaBoost best score:", gs_ada.best_score_)

param_grid_bag = {
    'n_estimators': [50, 100, 200],
    'max_samples': [0.5, 0.8, 1.0],
    'max_features': [0.5, 0.8, 1.0]
}
bag = BaggingClassifier(base_estimator=DecisionTreeClassifier(random_state=1), random_state=1)
gs_bag = GridSearchCV(bag, param_grid_bag, cv=5, scoring='accuracy', n_jobs=-1)
gs_bag.fit(X_train, y_train)
print("Bagging best params:", gs_bag.best_params_)
print("Bagging best score:", gs_bag.best_score_)
