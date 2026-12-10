import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collections import defaultdict

sys.path.append(str(Path(__file__).resolve().parents[1]))  # repository root -> src
from src.splits import create_splits
from src.model_development.bootstrapping import bootstrap_predictions


def read_config_from_path(path, base_path):
    experiment_config = path.replace(base_path, '').split('/')
    parsed = {}
    for text in experiment_config:
        if not text or '.pkl' in text:
            continue
        parts = text.split('-', 1)
        config_key = parts[0]
        config_value = parts[1] if len(parts) > 1 else ''
        if config_value == '':
            config_value = True
        parsed[config_key] = config_value
    return parsed


def get_common_tokens_with_root(process_names):
    groups = defaultdict(list)
    for name in process_names:
        tokens = re.split('-', name)
        if not tokens:
            continue
        process_type = tokens[0]
        
        groups[process_type].append({
            'tokens': tokens[1:],
            'root': process_type
        })
    
    root_common_tokens = {}
    for root, entries in groups.items():
        if not entries:
            continue
        common_tokens = set(entries[0]['tokens'])
        for entry in entries[1:]:
            common_tokens.intersection_update(entry['tokens'])
        root_common_tokens[root] = common_tokens
    
    return root_common_tokens


def compute_short_name_with_root(process_name, root_common_tokens):
    if not process_name:
        return process_name or ''

    tokens = re.split('-', process_name)
    process_type = tokens[0]
    if process_type not in root_common_tokens:
        return process_name 
    common_tokens = root_common_tokens[process_type]
    short_tokens = [token for token in tokens if token not in common_tokens]
    short_name = '-'.join(short_tokens) if short_tokens else process_type
    return short_name


def get_common_tokens(process_names):
    clean_tokens = [re.split('-', name) for name in process_names]
    if not clean_tokens:
        return set()

    common_tokens = set(clean_tokens[0])
    for tokens in clean_tokens[1:]:
        common_tokens.intersection_update(tokens)
    return common_tokens


def compute_short_name(process_name, common_tokens):
    if not process_name:
        return ''

    tokens = re.split('-', process_name)
    short_tokens = [token for token in tokens if token not in common_tokens]
    short_name = '-'.join(short_tokens) if short_tokens else ''
    return short_name


def cross_validate(samples, feature_columns, build_model, splits_params):
    """Cross-validates an sklearn model (build_model(seed)) with the same splits and seeds as the pipeline."""
    group_column = splits_params['group_column']
    indexed_samples = samples.set_index('sample_id')
    predictions, models = [], []
    for seed, repetition_splits in enumerate(create_splits(samples, splits_params)):
        for fold, (train_ids, val_ids, test_ids) in enumerate(repetition_splits):
            train, test = indexed_samples.loc[train_ids + val_ids], indexed_samples.loc[test_ids]
            model = build_model(seed * 1000 + fold).fit(train[feature_columns].to_numpy(), train['condition'].to_numpy())
            predictions.append(pd.DataFrame({
                'seed': seed, 'fold': fold, 'sample_id': test_ids, 'group': test[group_column].to_numpy(),
                'condition': test['condition'].to_numpy(),
                'probability': model.predict_proba(test[feature_columns].to_numpy())[:, 1],
            }))
            models.append({'seed': seed, 'fold': fold, 'model': model})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(models)


def bootstrap_metrics(predictions, bootstrapping_params):
    """Bootstrapped metrics of cross_validate's predictions, computed as in the pipeline."""
    results = []
    for seed, seed_predictions in predictions.groupby('seed'):
        probabilities = seed_predictions['probability'].to_numpy()
        results.extend(bootstrap_predictions(seed, seed_predictions['condition'].to_numpy(),
                                             np.column_stack([1 - probabilities, probabilities]),
                                             seed_predictions['group'].to_numpy(), bootstrapping_params,
                                             is_classification_task=True))
    return pd.DataFrame(results)
