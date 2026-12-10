import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import roc_auc_score, accuracy_score, r2_score
from src.utils import log


def calculate_auc_score(labels, predicts):
    if np.unique(labels).shape[0] < 2:
        return np.nan
    if predicts.shape[1] == 2:
        return roc_auc_score(labels, predicts[:, 1])
    else:
        return roc_auc_score(labels, predicts, multi_class='ovo')


def calculate_r2_score(labels, predicts):
    return r2_score(labels, predicts)


def calculate_acc_score(labels, predicts):
    random_acc = np.unique(labels, return_counts=True)[1].max() / len(labels)
    return accuracy_score(labels, predicts.argmax(axis=1)), random_acc


def group_predictions(labels, predicts, groups):
    unique_groups, inverse_indices = np.unique(groups, return_inverse=True)
    n_groups = len(unique_groups)
    if len(predicts.shape) > 1:
        grouped_predicts = np.zeros((n_groups,predicts.shape[1]), dtype=np.float64)
    else:
        grouped_predicts = np.zeros((n_groups), dtype=np.float64)
    grouped_labels = np.zeros(n_groups, dtype=labels.dtype)
    for i in range(n_groups):
        mask = inverse_indices == i
        grouped_predicts[i] = predicts[mask].mean(axis=0)
        group_labels = np.unique(labels[mask])
        if group_labels.shape[0] != 1:
            raise ValueError(f"Group {unique_groups[i]} has inconsistent labels: {group_labels}")
        grouped_labels[i] = group_labels[0]

    return grouped_labels, grouped_predicts, unique_groups


def compute_metrics(experiment_path, is_classification_task, indent):
    experiment_results = []
    
    log("COMPUTING METRICS", indent=indent)
    split = 'test'
    
    for seed_dir in sorted(experiment_path.glob('seed_*'), key=lambda p: int(p.name.split('_')[-1])):
        seed_number = int(seed_dir.name.split('_')[-1])

        scores_filenames = sorted(seed_dir.glob(f'scores-{split}-f_*.pkl'))
        if not scores_filenames:
            continue

        labels_across_folds = []
        predicts_across_folds = []
        groups_across_folds = []
        
        for filename in scores_filenames:
            fold_labels, fold_predicts, fold_groups, _ = joblib.load(filename)
            labels_across_folds.append(fold_labels)
            predicts_across_folds.append(fold_predicts)
            groups_across_folds.append(fold_groups)

        experiment_labels = np.concatenate(labels_across_folds, axis=0)
        experiment_predicts = np.concatenate(predicts_across_folds, axis=0)
        experiment_groups = np.concatenate(groups_across_folds, axis=0)

        grouped_labels, grouped_predicts, _ = group_predictions(experiment_labels, experiment_predicts, experiment_groups)
        exp_res = {
            'seed': seed_number,
            'split': split,
        }
        if is_classification_task:
            exp_res['acc'], exp_res['random_acc'] = calculate_acc_score(grouped_labels, grouped_predicts)
            exp_res['auc'] = calculate_auc_score(grouped_labels, grouped_predicts)
        else:
            exp_res['r2'] = calculate_r2_score(grouped_labels, grouped_predicts)

        experiment_results.append(exp_res)

    experiment_results = pd.DataFrame(experiment_results)
    return experiment_results
