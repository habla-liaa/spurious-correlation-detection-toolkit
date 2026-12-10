import numpy as np
from sklearn.utils import resample
from src.model_development.metrics import group_predictions, calculate_acc_score, calculate_auc_score, calculate_r2_score
import tqdm
import joblib
import pandas as pd


def get_name(**kwargs):
    name = 'bootstrapped_metrics'
    name += f"-n_{kwargs['n_bootstraps']}"
    if kwargs.get('stratify'):
        name += '-stratified'
    return name


def get_repeated_indices(query, groups):
    group_to_idx = {group: idx for idx, group in enumerate(groups)}
    return np.array([group_to_idx[group] for group in query], dtype=int)


def calculate_bootstrapped_metrics(seed, labels, predicts, groups, stratify=False, strat_keys=None, is_classification_task=True):
    if stratify:
        stratify_by = strat_keys if strat_keys is not None else labels
        group_bootstrapped_sample = resample(groups, replace=True, n_samples=len(groups), random_state=seed, stratify=stratify_by)
    else:
        group_bootstrapped_sample = resample(groups, replace=True, n_samples=len(groups), random_state=seed)
    indexes = get_repeated_indices(group_bootstrapped_sample, groups)
    boot_labels = labels[indexes]
    boot_preds  = predicts[indexes]
    if is_classification_task:
        acc_value, random_acc = calculate_acc_score(boot_labels, boot_preds)
        auc_value = calculate_auc_score(boot_labels, boot_preds)
        return {
            'acc': acc_value,
            'random_acc': random_acc,
            'auc': auc_value,
        }
    else:
        return {'r2': calculate_r2_score(boot_labels, boot_preds)}


def bootstrap_predictions(seed_number, labels, predicts, groups, params, is_classification_task, group_strat_keys=None):
    grouped_labels, grouped_predicts, unique_groups = group_predictions(labels, predicts, groups)

    strat_keys = None
    if group_strat_keys is not None:
        strat_keys = np.array([group_strat_keys.get(g, '') for g in unique_groups])
    bootstrapped_results = []
    for boot_id in range(params['n_bootstraps']):
        boot_res = calculate_bootstrapped_metrics(seed_number * params['n_bootstraps'] + boot_id, grouped_labels,
                                                     grouped_predicts, unique_groups, stratify=params.get('stratify', False),
                                                     strat_keys=strat_keys,
                                                     is_classification_task=is_classification_task)
        boot_res['seed'] = seed_number
        boot_res['bootstrapping_id'] = boot_id
        bootstrapped_results.append(boot_res)
    return bootstrapped_results


def compute_bootstrapping(experiment_path, params, is_classification_task, group_strat_keys=None):
    bootstrapped_results = []
    seed_dirs = sorted(experiment_path.glob('seed_*'), key=lambda p: int(p.name.split('_')[-1]))
    for seed_dir in tqdm.tqdm(seed_dirs, desc=f"Bootstrapping was performed {params['n_bootstraps']} times for each seed"):
        seed_number = int(seed_dir.name.split('_')[-1])

        scores_filenames = sorted(seed_dir.glob('scores-test-f_*.pkl'))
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

        bootstrapped_results.extend(bootstrap_predictions(seed_number, experiment_labels, experiment_predicts, experiment_groups,
                                                          params, is_classification_task, group_strat_keys))

    return pd.DataFrame(bootstrapped_results)
    