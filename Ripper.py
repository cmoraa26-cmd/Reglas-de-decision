def Ripper():
    import pandas as pd
    import wittgenstein as lw
    from sklearn.model_selection import train_test_split

    # Cargar datos
    df = pd.read_csv("breast_cancer.csv")

    # Variables
    X = df.drop("target", axis=1)
    y = df["target"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    y_train_r = y_train.map({0: "Maligno", 1: "Benigno"}).astype(object)

    # Modelo
    ripper = lw.RIPPER()
    ripper.fit(X_train, y_train_r, pos_class="Maligno")

    y_pred = ripper.predict(X_test)
    y_pred = pd.Series(y_pred).map({"Maligno": 0, "Benigno": 1})
    y_pred = y_pred.fillna(1)

    for i, regla in enumerate(ripper.ruleset_.rules):
        r = str(regla)
        r = r.replace("^", " AND ")
        r = r.replace("V", " OR ")
        
        print(f"Regla {i+1}:")
        print(f"IF {r}")
        print("THEN Maligno\n")
    return y_test, y_pred