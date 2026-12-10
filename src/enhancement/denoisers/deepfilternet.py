"""DeepFilterNet denoiser. atten_lim_db (optional) limits the attenuation of each time-frequency bin; unset means
no limit.
"""
import math


SAMPLE_RATE = 48000
PARAMS = {'atten_lim_db'}


def check_params(params):
    unknown = set(params) - PARAMS
    if unknown:
        raise ValueError(f"Unknown deepfilternet params: {sorted(unknown)}. Available: {sorted(PARAMS)}")
    limit = params.get('atten_lim_db')
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 < limit < math.inf):
        raise ValueError(f"Invalid atten_lim_db: {limit!r}. Must be a positive number of dB or null (no limit)")
    return {'atten_lim_db': None if limit is None else float(limit)}


def get_subset_tag(**kwargs):
    limit = kwargs['atten_lim_db']
    return '' if limit is None else f'att{limit:g}db'


def get_audios_dir_tag(**kwargs):
    limit = kwargs['atten_lim_db']
    return '' if limit is None else f'-atten_lim_{limit:g}db'


def load_model(params):
    from df.enhance import init_df
    model, df_state, _ = init_df()
    if df_state.sr() != SAMPLE_RATE:
        raise ValueError(f"DeepFilterNet works at {df_state.sr()} Hz, but the audios are normalized at {SAMPLE_RATE} Hz")
    return model, df_state


def denoise(model, normalized_file, output_file, params, float_output, indent, sample_id):
    import torch
    import torchaudio
    from df.enhance import enhance, load_audio, save_audio

    model, df_state = model
    normalized_audio, _ = load_audio(normalized_file, sr=df_state.sr())
    enhanced_audio = enhance(model, df_state, normalized_audio, atten_lim_db=params['atten_lim_db'])
    if float_output:  # save_audio writes 16-bit, which would wrap peaks above 0 dBFS
        torchaudio.save(output_file, torch.atleast_2d(torch.as_tensor(enhanced_audio)), df_state.sr(),
                        encoding='PCM_F', bits_per_sample=32)
    else:
        save_audio(output_file, enhanced_audio, sr=df_state.sr())
