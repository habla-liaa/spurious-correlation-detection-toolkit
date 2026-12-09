import argparse
import importlib
from pathlib import Path

import yaml

from src.splits import load_or_create_splits
from src.speech_alignments.vad_engine import load_or_create_alignments
from src.dataset_readers.preprocessing import adjust_audio_sample_rates, compute_target_from_aligns
from src.enhancement.enhancement_engine import (check_no_old_dataset_keys, check_enhancements,
                                                load_or_create_enhanced_subsets)
from src.features.features_engine import load_or_create_audio_representation
from src.model_development.system_engine import system_development
from src.utils import log


def load_dataset(config):
    dataset_cfg = config["dataset"]
    dataset_output_dir = Path(config["experiment_output_dir"]) / f'dataset-{dataset_cfg["name"]}'
    dataset_output_dir.mkdir(parents=True, exist_ok=True)

    module_path = f"src.dataset_readers.{dataset_cfg['name']}"
    try:
        dataset_module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(f"Could not import module '{module_path}': {exc}") from exc

    # validated before reading the dataset, so a wrong config fails at once
    check_no_old_dataset_keys(dataset_cfg)
    enhancements = check_enhancements(config.get('enhancements') or [])

    read_dataset = getattr(dataset_module, "read_dataset")
    subset_names = read_dataset(dataset_output_dir, dataset_cfg)

    subsets = []
    for subset_name in subset_names:
        subset_output_dir = dataset_output_dir / f'subset-{subset_name}'
        subset_output_dir.mkdir(parents=True, exist_ok=True)
        subset_output_dir = adjust_audio_sample_rates(subset_output_dir)
        subsets.append((subset_output_dir, subset_name))

    subsets += load_or_create_enhanced_subsets(dataset_output_dir, subsets, enhancements)
    return subsets


def run_pipeline(config):
    dataset_cfg = config["dataset"]
    cache = config.get("cache", False)
    log("CACHE MODE: " + ("ON" if cache else "OFF"), newline=True)

    log("=" * 80, newline=True)
    log(f"START PIPELINE: dataset={dataset_cfg['name']}")
    log("=" * 80)

    subsets = load_dataset(config)
    config["dataset_names"] = [subset_name for _, subset_name in subsets]

    aligners_cfg = config.get("aligners", [])
    features_cfg = config.get("features", [])
    models_cfg = config.get("models", [config.get('model')])
    for subset_output_dir, subset_name in subsets:
        log("#" * 90, indent=1)
        log(f"SUBSET: {subset_name}", indent=1)
        for aligner_cfg in aligners_cfg:
            log('PREPROCESSING ALIGNMENTS', indent=2)
            aligner_params = aligner_cfg.get('params', {}).copy()
            aligner_params['experiment_output_dir'] = str(subset_output_dir)
            aligner_params['subset'] = subset_name
            alignment_dirs = load_or_create_alignments(subset_output_dir, aligner_cfg['name'], aligner_params, indent=2, cache=cache)
            if not features_cfg: 
                log("!! INFO :: No features specified in the configuration. Alignments will be created but no experiments will be run.", indent=2)
                continue
            
            for alignment_dir in alignment_dirs:
                log("-" * 90, indent=2)
                if config.get('keep_segments_that_contain'):
                    if config['keep_segments_that_contain'] == 'speech' and 'non_speech' in str(alignment_dir):
                        log(f'!! INFO :: Skipping alignment of non-speech', indent=3)
                        continue
                    elif config['keep_segments_that_contain'] == 'non_speech' and 'non_speech' not in str(alignment_dir):
                        log(f'!! INFO :: Skipping alignment of speech-only', indent=3)
                        continue
                    elif config['keep_segments_that_contain'] not in ['speech', 'non_speech']:
                        raise ValueError(f"Invalid value for 'keep_segments_that_contain': {config['keep_segments_that_contain']}. Must be 'speech' or 'non_speech'.")
                    
                log(f"ALIGNMENT: {alignment_dir.name}", indent=2)
                splits_dir = load_or_create_splits(subset_output_dir, alignment_dir, config["splits"], indent=2, cache=cache)
                
                for feature_cfg in features_cfg:
                    
                    log("-" * 90, indent=2)
                    features_dir = load_or_create_audio_representation(alignment_dir, feature_cfg['name'], feature_cfg.get('params', {}),
                                                                       indent=3, cache=cache)

                    for model_cfg in models_cfg:
                        if model_cfg.get('predict_column', 'condition') != 'condition':
                            compute_target_from_aligns(subset_output_dir, alignment_dir, model_cfg['predict_column'])
                        model_cfg['group_column'] = config["splits"]['group_column'] if not model_cfg.get('group_column') else model_cfg['group_column']
                        model_cfg['stratify_columns'] = config["splits"].get('stratify_columns', [])
                        
                        experiment_dir = system_development(subset_output_dir, features_dir, splits_dir, model_cfg, indent=3, cache=cache)
                  
                        with (experiment_dir / 'config.yaml').open('w', encoding='utf-8') as config_file:
                            yaml.safe_dump(config, config_file)
                        log(f"EXPERIMENT SAVED: {str(experiment_dir).replace(config['experiment_output_dir'], '')}", indent=3)
            

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--cache', dest='cache', action='store_true')
    parser.add_argument('-cf', '--config', dest='config_file', required=True, help='Path to the configuration YAML file')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    config = yaml.safe_load(Path(args.config_file).read_text())
    config['cache'] = args.cache

    run_pipeline(config)
