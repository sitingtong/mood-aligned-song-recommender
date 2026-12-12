"""Run model comparison and evaluate the CV-selected classifier on the historical split."""
import argparse
import json
from pathlib import Path
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, confusion_matrix)
from src.model import DATA_PATH, ROOT, SEED, load_catalog, split_catalog, model_grids, pipeline


def evaluate(data_path, output, jobs):
    X_train, X_test, y_train, y_test = split_catalog(load_catalog(data_path))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, winner = [], None
    for name, estimator, grid in model_grids():
        search = GridSearchCV(pipeline(estimator), {f'model__{k}': v for k,v in grid.items()},
                              cv=cv, scoring='accuracy', n_jobs=jobs, error_score='raise')
        search.fit(X_train, y_train)
        record = {'name': name, 'cv': float(search.best_score_),
                  'cv_sd': float(search.cv_results_['std_test_score'][search.best_index_]),
                  'params': search.best_params_}
        results.append(record)
        if name != 'Baseline' and (winner is None or record['cv'] > winner[0]['cv']):
            winner = (record, search.best_estimator_)
        print(f"{name}: {record['cv']:.4f}", flush=True)
    record, model = winner
    predicted = model.predict(X_test)
    record['test'] = dict(accuracy=accuracy_score(y_test, predicted),
        macro_f1=f1_score(y_test, predicted, average='macro'),
        auc=roc_auc_score(y_test, model.predict_proba(X_test), multi_class='ovr', average='macro', labels=model.classes_),
        precision=precision_score(y_test, predicted, average='macro', zero_division=0),
        recall=recall_score(y_test, predicted, average='macro', zero_division=0),
        confusion=confusion_matrix(y_test, predicted, labels=model.classes_).tolist(), labels=model.classes_.tolist())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + '\n')
    print('Selected:', record['name'], '| test accuracy:', record['test']['accuracy'])
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA_PATH)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/model_evaluation.json')
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    evaluate(args.data, args.output, args.jobs)
