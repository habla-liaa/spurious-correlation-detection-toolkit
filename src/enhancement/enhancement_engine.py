"""Enhanced subsets from the 'enhancements' config section (see the README).

A denoiser is a module in src/enhancement/denoisers/ that defines SAMPLE_RATE, check_params(params),
get_subset_tag(**params), get_audios_dir_tag(**params), load_model(params) and
denoise(model, normalized_file, output_file, params, float_output, indent, sample_id).
"""
import importlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tqdm

from src.dataset_readers.preprocessing import adjust_audio_sample_rates
from src.enhancement.loudness_normalization import NORMALIZATIONS, check_normalization
from src.utils import load_pickle, save_pickle, log


DEFAULT_N_JOBS = 8
NORMALIZATION_ONLY_SAMPLE_RATE = 48000  # DeepFilterNet's, so normalized-only subsets match the enhanced ones
ENTRY_KEYS = {'apply_to', 'normalization', 'denoiser', 'n_jobs'}
OLD_DATASET_KEYS = ('apply_enhance',)


def check_no_old_dataset_keys(dataset_cfg):
    old_keys = [key for key in OLD_DATASET_KEYS if key in dataset_cfg]
    if old_keys:
        raise ValueError(f"The dataset keys {old_keys} were replaced by the 'enhancements' section of the config, "
                         f"see the README")


def get_denoiser_module(denoiser_name):
    module_path = f"src.enhancement.denoisers.{denoiser_name}"
    try:
        return importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(f"Module {module_path} error: {exc}") from exc


def check_denoiser(denoiser_cfg, position):
    if denoiser_cfg is None:
        return None
    if not isinstance(denoiser_cfg, dict) or 'name' not in denoiser_cfg or set(denoiser_cfg) - {'name', 'params'}:
        raise ValueError(f"enhancements[{position}].denoiser must be {{name: <denoiser>, params: {{...}}}}, got {denoiser_cfg!r}")
    denoiser_module = get_denoiser_module(denoiser_cfg['name'])
    return {'name': denoiser_cfg['name'], 'params': denoiser_module.check_params(denoiser_cfg.get('params') or {})}


def check_enhancements(enhancements_cfg):
    if not isinstance(enhancements_cfg, list):
        raise ValueError(f"'enhancements' must be a list of entries, got {enhancements_cfg!r}")
    enhancements = []
    for position, entry in enumerate(enhancements_cfg):
        if not isinstance(entry, dict):
            raise ValueError(f"enhancements[{position}] must be a mapping, got {entry!r}")
        unknown = set(entry) - ENTRY_KEYS
        if unknown:
            raise ValueError(f"Unknown keys in enhancements[{position}]: {sorted(unknown)}. Available: {sorted(ENTRY_KEYS)}")
        apply_to = entry.get('apply_to')
        if not isinstance(apply_to, list) or not apply_to or not all(isinstance(subset, str) for subset in apply_to):
            raise ValueError(f"enhancements[{position}].apply_to must be a non-empty list of subset names, got {apply_to!r}")
        if 'normalization' not in entry:
            raise ValueError(f"enhancements[{position}] needs a normalization")
        enhancements.append({'apply_to': apply_to,
                             'normalization': check_normalization(entry['normalization']),
                             'denoiser': check_denoiser(entry.get('denoiser'), position),
                             'n_jobs': entry.get('n_jobs', DEFAULT_N_JOBS)})

    names = [get_subset_name(enhancement, base_subset) for enhancement in enhancements for base_subset in enhancement['apply_to']]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"Repeated enhanced subsets: {repeated}")
    return enhancements


def get_subset_name(enhancement, base_subset):
    normalization_tag = NORMALIZATIONS[enhancement['normalization']]['subset_tag']
    denoiser = enhancement['denoiser']
    if denoiser is None:
        return f"normalized{normalization_tag}-{base_subset}"
    denoiser_tag = get_denoiser_module(denoiser['name']).get_subset_tag(**denoiser['params'])
    return f"enhanced{normalization_tag}{denoiser_tag}-{base_subset}"


def get_audios_dir_name(enhancement):
    normalization_tag = NORMALIZATIONS[enhancement['normalization']]['audios_dir_tag']
    denoiser = enhancement['denoiser']
    if denoiser is None:
        return f"normalized-audios{normalization_tag}"
    denoiser_tag = get_denoiser_module(denoiser['name']).get_audios_dir_tag(**denoiser['params'])
    return f"enhanced-audios{normalization_tag}{denoiser_tag}"


def enhance_audios(dataset_output_dir, sample_ids, enhancement, indent):
    files = list(sample_ids)
    output_dir = Path(dataset_output_dir, get_audios_dir_name(enhancement))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_files = {file: output_dir / f"{Path(file).stem}.wav" for file in files}
    pending = [(Path(file), output_file, sample_ids[file]) for file, output_file in output_files.items()
               if not output_file.exists()]
    log(f"{len(files) - len(pending)} already in {output_dir.name}/, {len(pending)} pending "
        f"(ffmpeg in {enhancement['n_jobs']} threads)", indent=indent)
    if not pending:
        return {file: str(output_file) for file, output_file in output_files.items()}

    normalization = NORMALIZATIONS[enhancement['normalization']]
    denoiser = enhancement['denoiser']
    denoiser_module = get_denoiser_module(denoiser['name']) if denoiser is not None else None
    model = denoiser_module.load_model(denoiser['params']) if denoiser is not None else None
    sample_rate = denoiser_module.SAMPLE_RATE if denoiser is not None else NORMALIZATION_ONLY_SAMPLE_RATE
    with ThreadPoolExecutor(max_workers=enhancement['n_jobs']) as pool:
        futures = {pool.submit(normalization['function'], original_file, output_file, sample_rate, indent): (original_file, output_file, sample_id)
                   for original_file, output_file, sample_id in pending}
        for future in tqdm.tqdm(as_completed(futures), total=len(futures)):
            original_file, output_file, sample_id = futures[future]
            normalized_file = future.result()
            if denoiser is None:
                normalized_file.rename(output_file)
                continue
            try:
                denoiser_module.denoise(model, normalized_file, output_file, denoiser['params'],
                                        normalization['float_output'], indent, sample_id)
            finally:
                normalized_file.unlink(missing_ok=True)
            if not output_file.exists():
                log(f"Failed writing enhanced audio for file: {original_file}", indent=indent)
                raise ValueError("Error writing enhanced audio")
    return {file: str(output_file) for file, output_file in output_files.items()}


def load_or_create_enhanced_subsets(dataset_output_dir, subsets, enhancements, indent=2):
    resampled_dirs = {subset_name: subset_dir for subset_dir, subset_name in subsets}
    for enhancement in enhancements:
        missing = [subset for subset in enhancement['apply_to'] if subset not in resampled_dirs]
        if missing:
            raise ValueError(f"The enhancements apply_to {missing}, but the dataset reader only returned the subsets "
                             f"{list(resampled_dirs)}")

    enhanced_subsets = []
    for enhancement in enhancements:
        for base_subset in enhancement['apply_to']:
            subset_name = get_subset_name(enhancement, base_subset)
            denoiser = enhancement['denoiser']
            denoiser_description = 'none' if denoiser is None else f"{denoiser['name']} {denoiser['params']}"
            log(f"ENHANCEMENT {subset_name} (normalization: {enhancement['normalization']}, denoiser: "
                f"{denoiser_description})", indent=indent)
            metadata = load_pickle(Path(resampled_dirs[base_subset], 'metadata.pkl'))
            sample_ids = dict(zip(metadata['file'].astype(str), metadata['sample_id']))
            enhanced_files = enhance_audios(dataset_output_dir, sample_ids, enhancement, indent)
            metadata['file'] = metadata['file'].map(enhanced_files)
            subset_dir = Path(dataset_output_dir, f'subset-{subset_name}')
            save_pickle(metadata, subset_dir, 'metadata')
            float_output = NORMALIZATIONS[enhancement['normalization']]['float_output']
            enhanced_subsets.append((adjust_audio_sample_rates(subset_dir, float_output=float_output), subset_name))
    return enhanced_subsets
