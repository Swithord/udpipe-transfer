import eval
from utils import get_models, get_treebanks, strip_conllu, run_udpipe_model, run_ud_eval
import os
from tqdm import tqdm
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Thread-safe print and file writing
write_lock = threading.Lock()

def process_pair(model_row, tree_row):
    if tree_row['isocode'] == model_row['isocode']:
        return None  # skip same-language
    target_treebank = os.path.basename(tree_row['path']).split('-')[0]
    strip_conllu(tree_row['path'], f'temp_{tree_row["isocode"]}_{model_row["isocode"]}.conllu')
    try:
        run_udpipe_model(model_row['language'], f'temp_{tree_row["isocode"]}_{model_row["isocode"]}.conllu', f'temp_out_{tree_row["isocode"]}_{model_row["isocode"]}.conllu')
    except Exception as e:
        return f"Error processing model {model_row['language']} with treebank {target_treebank}: {e}"
    try:
        temp_results = run_ud_eval(tree_row['path'], f'temp_out_{tree_row["isocode"]}_{model_row["isocode"]}.conllu')
    except eval.UDError as e:
        return f"Error evaluating model {model_row['language']} with treebank {target_treebank}: {e}"

    result_line = f"{model_row['isocode']},{target_treebank},{tree_row['isocode']}," \
                  f"{temp_results['UPOS']},{temp_results['UAS']},{temp_results['LAS']}\n"
    with write_lock:
        with open('results.csv', 'a', encoding='utf-8') as f:
            f.write(result_line)
    os.remove(f'temp_{tree_row["isocode"]}_{model_row["isocode"]}.conllu')
    os.remove(f'temp_out_{tree_row["isocode"]}_{model_row["isocode"]}.conllu')
    return None

# --- setup ---
models = get_models().drop_duplicates(subset=['isocode'], keep='first').reset_index(drop=True)

if os.path.isfile('results.csv'):
    existing_results = pd.read_csv('results.csv')
    existing_isocodes = existing_results['source'].unique()
    models = models[~models['isocode'].isin(existing_isocodes)].reset_index(drop=True)

print(f"Found {len(models)} models, covering {len(models['isocode'].unique())} unique languages.")

treebanks = get_treebanks()
print(f"Found {len(treebanks)} treebanks, covering {len(treebanks['isocode'].unique())} unique languages.")

# --- multithread ---
tasks = []
with ThreadPoolExecutor(max_workers=4) as executor:  # adjust threads based on API limits
    for _, model_row in models.iterrows():
        for _, tree_row in treebanks.iterrows():
            tasks.append(executor.submit(process_pair, model_row, tree_row))

    for future in tqdm(as_completed(tasks), total=len(tasks)):
        err = future.result()
        if err:
            print(err)
