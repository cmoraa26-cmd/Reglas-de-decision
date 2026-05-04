from sklearn.metrics import accuracy_score, f1_score,confusion_matrix
from Arboldereglas import Arbol
from RulesFit import Rulesfit
from Ripper import Ripper

def evaluar(nombre, y_test, y_pred):
    print(f"\n---{nombre}---")
    print("Accuracy: ", accuracy_score(y_test, y_pred))
    print("F1: ", f1_score(y_test, y_pred))
    print("Matriz de confusión: ", confusion_matrix(y_test,y_pred))

#Ejecutar los modelos
y_test, y_pred = Arbol()
evaluar("Arbol", y_test,y_pred)

y_test, y_pred = Rulesfit()
evaluar("Rulesfit", y_test, y_pred)

y_test, y_pred = Ripper()
evaluar("RIPPER", y_test, y_pred)