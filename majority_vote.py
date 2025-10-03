import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier, BaggingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score

# =======================================================
# Part 1 — Majority Voting on Iris dataset (multiclass)
# =======================================================
print("\n=== Part 1: Majority Voting on Iris dataset ===")
iris = datasets.load_iris()
X, y = iris.data[:, [0, 2]], iris.target  # 2 features for visualization

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1, stratify=y
)

sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)

clf1 = LogisticRegression(max_iter=1000, random_state=1)
clf2 = DecisionTreeClassifier(max_depth=3, random_state=1)
clf3 = KNeighborsClassifier(n_neighbors=5)

clf_labels = ['Logistic Regression', 'Decision Tree', 'KNN']

print("\nIndividual classifier accuracies (10-fold CV):")
for clf, label in zip([clf1, clf2, clf3], clf_labels):
    scores = cross_val_score(clf, X_train_std, y_train, cv=10, scoring="accuracy")
    print("Accuracy: %.2f (+/- %.2f) [%s]" % (scores.mean(), scores.std(), label))

mv_clf = VotingClassifier(
    estimators=[('lr', clf1), ('dt', clf2), ('knn', clf3)],
    voting='hard'
)
scores = cross_val_score(mv_clf, X_train_std, y_train, cv=10, scoring="accuracy")
print("Accuracy: %.2f (+/- %.2f) [Majority Voting]" % (scores.mean(), scores.std()))

# =======================================================
# Part 2 — Bagging on Wine dataset (2-feature, binary)
# =======================================================
print("\n=== Part 2: Bagging on Wine dataset ===")
wine = datasets.load_wine()
X = wine.data[:, [0, 9]]  # alcohol + color intensity
y = wine.target

# Binary classification: class 0 vs class 1
X = X[y < 2]
y = y[y < 2]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1, stratify=y
)

tree = DecisionTreeClassifier(criterion='entropy', max_depth=None, random_state=1)
bag = BaggingClassifier(
    base_estimator=tree,
    n_estimators=500,
    max_samples=1.0,
    max_features=1.0,
    bootstrap=True,
    n_jobs=1,
    random_state=1
)

tree.fit(X_train, y_train)
bag.fit(X_train, y_train)

y_train_pred = tree.predict(X_train)
y_test_pred = tree.predict(X_test)
tree_train_acc = accuracy_score(y_train, y_train_pred)
tree_test_acc = accuracy_score(y_test, y_test_pred)

y_train_pred = bag.predict(X_train)
y_test_pred = bag.predict(X_test)
bag_train_acc = accuracy_score(y_train, y_train_pred)
bag_test_acc = accuracy_score(y_test, y_test_pred)

print('Decision Tree train/test acc: %.3f/%.3f' % (tree_train_acc, tree_test_acc))
print('Bagging train/test acc: %.3f/%.3f' % (bag_train_acc, bag_test_acc))

# =======================================================
# Part 3 — AdaBoost on Wine dataset
# =======================================================
print("\n=== Part 3: AdaBoost on Wine dataset ===")
tree_stump = DecisionTreeClassifier(criterion='entropy', max_depth=1, random_state=1)
ada = AdaBoostClassifier(
    base_estimator=tree_stump,
    n_estimators=500,
    learning_rate=0.1,
    random_state=1
)

tree_stump.fit(X_train, y_train)
y_train_pred = tree_stump.predict(X_train)
y_test_pred = tree_stump.predict(X_test)
stump_train_acc = accuracy_score(y_train, y_train_pred)
stump_test_acc = accuracy_score(y_test, y_test_pred)

ada.fit(X_train, y_train)
y_train_pred = ada.predict(X_train)
y_test_pred = ada.predict(X_test)
ada_train_acc = accuracy_score(y_train, y_train_pred)
ada_test_acc = accuracy_score(y_test, y_test_pred)

print('Decision stump train/test acc: %.3f/%.3f' % (stump_train_acc, stump_test_acc))
print('AdaBoost train/test acc: %.3f/%.3f' % (ada_train_acc, ada_test_acc))

# =======================================================
# Part 4 — Comparison plots
# =======================================================
print("\n=== Part 4: Visual comparison (Tree vs Bagging vs AdaBoost) ===")
from matplotlib.colors import ListedColormap

def plot_decision_regions(X, y, classifier, ax, title):
    markers = ('s', 'x')
    colors = ('red', 'blue')
    cmap = ListedColormap(colors)

    # plot decision surface
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, 0.02),
                           np.arange(x2_min, x2_max, 0.02))
    Z = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
    Z = Z.reshape(xx1.shape)
    ax.contourf(xx1, xx2, Z, alpha=0.3, cmap=cmap)
    ax.set_xlim(xx1.min(), xx1.max())
    ax.set_ylim(xx2.min(), xx2.max())

    # plot class samples
    for idx, cl in enumerate(np.unique(y)):
        ax.scatter(x=X[y == cl, 0], y=X[y == cl, 1],
                   alpha=0.8, c=colors[idx],
                   marker=markers[idx], label=f'Class {cl}', edgecolor='black')
    ax.set_title(title)

fig, axs = plt.subplots(1, 3, figsize=(15, 5))
plot_decision_regions(X_train, y_train, classifier=tree, ax=axs[0], title="Decision Tree")
plot_decision_regions(X_train, y_train, classifier=bag, ax=axs[1], title="Bagging")
plot_decision_regions(X_train, y_train, classifier=ada, ax=axs[2], title="AdaBoost")
plt.legend()
plt.tight_layout()
plt.show()
