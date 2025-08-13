import subprocess
import os
import pandas as pd
from langcodes import *
from eval import evaluate, load_conllu_file

TREEBANKS_DIR = 'ud-treebanks-v2.14'
UDPIPE_CLIENT = "python3 udpipe2_client.py"
UD_EVAL_FILE = "python3 eval.py"
EXCLUDED_MODELS = {
    "czech", 'turkish_german'
}
EXCLUDED_TREEBANKS = {
    "qaf_arabizi", "qfn_fame", "qtd_sagt", "qte_tect",
    "ar_nyuad", "en_gumreddit", "gun_dooley",
    "ja_bccwj", "ja_bccwjluw",
    "swl_sslc", "tr_imst",
    "kfm_aha", "nap_rb", "nyq_aha", "soj_aha",
    # "bxr_bdt", "hsb_ufal", "kk_ktb", "kmr_mg", "lij_glt", "olo_kkpp",
    # "ky_ktmu", "de_lit", "de_pud"
}
lang_to_isocode = {
    'classical_chinese': 'lzh',
    'maghrebi_arabic_french': 'qaf',
    'naija': 'pcm',
    'pomak': 'qpm',
}


def get_models() -> pd.DataFrame:
    result = subprocess.run(
        UDPIPE_CLIENT.split() + ['--list_models'],
        capture_output=True, text=True
    )
    models = {
        'language': [],
        'isocode': [],
        'variant': [],
        'version': [],
        'name': [],
    }
    for line in result.stdout.strip().split("\n"):
        if not line or line.startswith('Default model:'):
            continue
        split = line.split('-')
        language = split[0]
        if len(split) == 4:
            version = split[2]
            variant = ''
        elif len(split) == 5:
            version = split[3]
            variant = split[1]
        else:
            print(f"Unexpected model format: {line}")
            continue
        if version != '2.12':
            continue
        if language in EXCLUDED_MODELS:
            continue
        try:
            langcode = Language.find(' '.join(language.split('_')))
            isocode = langcode.to_alpha3()
        except LookupError:
            if language in lang_to_isocode:
                isocode = lang_to_isocode[language]
            else:
                print(f"Could not find ISO code for language: {language}")
                continue
        models['language'].append(language)
        models['isocode'].append(isocode)
        models['variant'].append(variant)
        models['version'].append(version)
        models['name'].append(line)
    return pd.DataFrame(models)


def get_treebanks() -> pd.DataFrame:
    treebanks = {
        'isocode': [],
        'path': [],
    }
    for directory in os.listdir(TREEBANKS_DIR):
        dir_path = os.path.join(TREEBANKS_DIR, directory)
        if not os.path.isdir(dir_path):
            continue
        for file in os.listdir(dir_path):
            if not file.endswith('-test.conllu'):
                continue
            if not file.split('/')[-1].split('-')[0] in EXCLUDED_TREEBANKS:
                lang = Language.get(file.split('-')[0].split('_')[0]).to_alpha3()
                treebanks['isocode'].append(lang)
                treebanks['path'].append(os.path.join(dir_path, file))
            else:
                print(f"Excluding treebank {file}")
    return pd.DataFrame(treebanks)


def strip_conllu(input_file: str, output_file: str) -> None:
    with open(input_file, "r", encoding="utf-8") as f_in, \
         open(output_file, "w", encoding="utf-8") as f_out:
        for line in f_in:
            if line.startswith("#") or not line.strip():
                f_out.write(line)
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) != 10:
                f_out.write(line)
                continue
            f_out.write("\t".join([cols[0], cols[1]] + ["_"] * 8) + "\n")


def run_udpipe_model(model: str, input_file: str, output_file: str) -> None:
    cmd = f"{UDPIPE_CLIENT} {input_file} --model {model} --outfile {output_file} --tagger '' --parser ''"
    result = subprocess.run(cmd.split(), capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running UDPipe model: {result.stderr}")
        raise RuntimeError(f"Failed to run UDPipe model {model}")


def run_ud_eval(gold_file: str, sys_file: str) -> dict[str, float]:
    gold_conllu = load_conllu_file(gold_file)
    sys_conllu = load_conllu_file(sys_file)
    results = evaluate(gold_conllu, sys_conllu)
    return {
        'UPOS': results['UPOS'].aligned_accuracy,
        'UAS': results['UAS'].aligned_accuracy,
        'LAS': results['LAS'].aligned_accuracy
    }


def strip_conllu_to_str(input_file: str) -> str:
    """Reads a .conllu file and returns stripped contents as a string."""
    output_lines = []
    with open(input_file, "r", encoding="utf-8") as f_in:
        for line in f_in:
            if line.startswith("#") or not line.strip():
                output_lines.append(line)
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) != 10:
                output_lines.append(line)
                continue
            output_lines.append("\t".join([cols[0], cols[1]] + ["_"] * 8) + "\n")
    return "".join(output_lines)
