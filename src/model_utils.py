import joblib
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

def train_model(X_train, y_train, model, model_path="model/best_model.pkl"):
    model.fit(X_train, y_train)
    joblib.dump(model, model_path)
    return model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    roc_auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    return {"roc_auc": roc_auc, "cm": cm, "report": report}

def load_model(model_path="model/best_model.pkl"):
    return joblib.load(model_path)
