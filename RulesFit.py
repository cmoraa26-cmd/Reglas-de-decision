def Rulesfit():
    from rulefit import RuleFit
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    import numpy as np

    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=42)

    model = RuleFit(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred = np.array(y_pred)
    y_pred = (y_pred > 0.5).astype(int)

    rules = model.get_rules()
    rules = rules[rules.coef !=0].sort_values('importance',ascending=False)
    print(rules.head(10).to_string(index=False))

    print(rules.head(10))

    return y_test, y_pred