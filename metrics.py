import json
from bleurt import score
from bart_score import BARTScorer
import concurrent.futures
import evaluate
import requests
import tensorflow as tf
from tqdm import tqdm
import numpy as np

with open("./evaluation.txt", "r", encoding="utf-8") as file:
    system_prompt = file.read()

APIKEY = "your-api-key"
headers = {
    "Authorization": f"Bearer {APIKEY}",
    "Content-Type": "application/json"
}
url = "https://api.nuwaapi.com/v1/chat/completions"


def get_score(preds, refs):
    scores = {}
    (
        bert_precison,
        bert_recall,
        bert_f1,
        bert_precison_std,
        bert_recall_std,
        bert_f1_std,
    ) = BERT_score(preds, refs)

    gpt_score, gpt_std = get_gpt_score(preds, refs)
    bart_score, bart_score_std = BART_score(preds, refs)
    bleurt_score, bleurt_score_std = BLEURT_score(preds, refs)
        
    tokens_predict = [s.split() for s in preds]
    usr, _ = unique_sentence_percent(tokens_predict)

    scores["gpt_score"] = gpt_score
    scores["bert_precision"] = bert_precison
    scores["bert_recall"] = bert_recall
    scores["bert_f1"] = bert_f1
    scores["usr"] = usr

    scores["gpt_std"] = gpt_std
    scores["bert_precision_std"] = bert_precison_std
    scores["bert_recall_std"] = bert_recall_std
    scores["bert_f1_std"] = bert_f1_std

    scores["bart_score"] = bart_score
    scores["bart_score_std"] = bart_score_std
    scores["bleurt_score"] = bleurt_score
    scores["bleurt_score_std"] = bleurt_score_std
    return scores


def get_gpt_response(prompt):
    data = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "model":"gpt-3.5-turbo",
    }
    response = requests.post(url, headers=headers, json=data)
    response_data = response.json()
    result = response_data["choices"][0]["message"]["content"]
    return float(result)


def get_gpt_score(predictions, references):
    prompts = []
    for i in range(len(predictions)):
        prompt = {
            "prediction": predictions[i],
            "reference": references[i],
        }
        prompts.append(json.dumps(prompt))

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(get_gpt_response, prompt) for prompt in prompts]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(prompts), desc="Processing GPT responses"):
            results.append(future.result())

    return np.mean(results), np.std(results)

def two_seq_same(sa, sb):
    if len(sa) != len(sb):
        return False
    for wa, wb in zip(sa, sb):
        if wa != wb:
            return False
    return True

def unique_sentence_percent(sequence_batch):
    unique_seq = []
    for seq in sequence_batch:
        # seq is a list of words
        count = 0
        for uni_seq in unique_seq:
            if two_seq_same(seq, uni_seq):
                count += 1
                break
        if count == 0:
            unique_seq.append(seq)

    return len(unique_seq) / len(sequence_batch), len(unique_seq)

def BERT_score(predictions, references):
    bertscore = evaluate.load("bertscore")
    results = bertscore.compute(
        predictions=predictions,
        references=references,
        lang="en",
        rescale_with_baseline=True,
    )
    precision = results["precision"]
    recall = results["recall"]
    f1 = results["f1"]
    return (
        np.mean(precision),
        np.mean(recall),
        np.mean(f1),
        np.std(precision),
        np.std(recall),
        np.std(f1),
    )

def BART_score(predictions, references):
    bart_scorer = BARTScorer(device='cuda', checkpoint='facebook/bart-large-cnn')
    scores = []
    for i in tqdm(range(0, len(predictions), 4), desc="Computing BART scores"):
        batch_pred = predictions[i:i+4]
        batch_ref = references[i:i+4]
        batch_scores = bart_scorer.score(batch_pred, batch_ref, batch_size=4)
        scores.extend(batch_scores)
    return np.mean(scores), np.std(scores)

def BLEURT_score(predictions, references):
    bleurt_ops = score.create_bleurt_ops()
    scores = []
    for ref, pred in tqdm(zip(references, predictions), total=len(references), desc="Computing BLEURT scores"):
        ref_tensor = tf.constant([ref])
        pred_tensor = tf.constant([pred])
        bleurt_out = bleurt_ops(references=ref_tensor, candidates=pred_tensor)
        scores.append(bleurt_out["predictions"][0])
    return np.mean(scores), np.std(scores)

import math
def mean_absolute_error(predicted, max_r, min_r, mae=True):
    total = 0
    for (r, p) in predicted:
        if p > max_r:
            p = max_r
        if p < min_r:
            p = min_r

        sub = p - r
        if mae:
            total += abs(sub)
        else:
            total += sub ** 2

    return total / len(predicted)

def root_mean_square_error(predicted, max_r, min_r):
    mse = mean_absolute_error(predicted, max_r, min_r, False)
    return math.sqrt(mse)