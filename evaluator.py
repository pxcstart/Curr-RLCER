import argparse
import torch
import json
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, AutoTokenizer
from Stage1_judge_rec import extract_answer_content
from Stage2_choose_rec import get_final_answer
from metrics import get_score, mean_absolute_error, root_mean_square_error
from tqdm import tqdm
import os
import pickle as pkl


def get_choose_prompt(problem):
    problem = problem.replace("please explain why the user would enjoy this item.", 
                              "please choose the most appropriate score from the following options to reflect the user's level of enjoying for the item.\n A.1\nB.2\n C.3\nD.4\nE.5\n")
    QUESTION_TEMPLATE_OPEN = (
        "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags. Ensure your final answer is exactly one of the provided option letters without any additional text.")
    return [
            {"role": "user", "content": QUESTION_TEMPLATE_OPEN.format(Question=problem)},
        ]

def get_open_prompt(problem):
    QUESTION_TEMPLATE_OPEN = (
        "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags.")
    return [
            {"role": "user", "content": QUESTION_TEMPLATE_OPEN.format(Question=problem)},
        ]

def get_response(problem, mode):
    if mode == "OPEN":
        prompt = get_open_prompt(problem)
    else:
        prompt = get_choose_prompt(problem)
    text = tokenizer.apply_chat_template(
        prompt,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to("cuda")
    generated_ids = model.generate(**model_inputs,max_new_tokens=512)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

@torch.no_grad
def get_response_batch(problems, mode, batch_size):
    outputs = []
    for i in tqdm(range(0, len(problems), batch_size), desc="Processing batches"):
        if mode=='OPEN':
            batch = list(map(get_open_prompt,problems[i:i+batch_size]))
        else:
            batch = list(map(get_choose_prompt,problems[i:i+batch_size]))
        texts = tokenizer.apply_chat_template(batch, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        generated = model.generate(**inputs, max_new_tokens=512)
        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated)]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        outputs.extend(response)
    return outputs

def get_rating(response): 
    inputs = score_tokenizer([response], return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = scorer(**inputs).logits.squeeze(0)
        rating = torch.argmax(logits, dim=-1).item() + 1.0
        return rating

def cons(r1, r2):  # r1 and r2 are the ratings ∈ [1, 2, 3, 4, 5]
    return 1 - abs(r1 - r2) / 4  

def get_acc(r0, r1, r2, beta):
    accuracy = (cons(r0, r1) + cons(r0, r2)) / 2
    coherence = cons(r1, r2)
    return (1 - beta) * accuracy + beta * coherence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="clothing", help="Dataset name")
    parser.add_argument("--beta", type=float, default=0.5, help="Balance Accuracy and Consistency")
    args = parser.parse_args()

    scorer_name = f"./model/bert-sentiment"
    scorer = AutoModelForSequenceClassification.from_pretrained(scorer_name).to("cuda")
    score_tokenizer = AutoTokenizer.from_pretrained(scorer_name)

    model_name = f"./model/Ablation_dpo/{args.dataset}"
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto") #.to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    with open(f"./dataset/{args.dataset}/test/explain_grpo_{args.dataset}_test.jsonl", "r") as f:
        data = [json.loads(line) for line in f.readlines()]

    rank_dict = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5}
    acc_list = []
    predict_list = []
    reference_list = []
    epsilon = 1e-6

    problems = [sample['problem'] for sample in data]
    open_responses = []
    choose_responses = []
    if not os.path.exists(f"./dataset/{args.dataset}/test_ablation_dpo_response.jsonl"):
        open_responses = get_response_batch(problems, mode="OPEN", batch_size=16)
        choose_responses = get_response_batch(problems, mode="CHOOSE", batch_size=16)
        assert len(open_responses)==len(choose_responses)==len(data)
        with open(f"./dataset/{args.dataset}/test_ablation_dpo_response.jsonl", "w", encoding="utf-8") as file:
            for ores, cres in zip(open_responses, choose_responses):
                file.write(json.dumps({"Choose":cres, "Open":ores}, ensure_ascii=False)+"\n")
        print("Data Process Done")
    else:
        with open(f"./dataset/{args.dataset}/test_ablation_dpo_response.jsonl", "r", encoding="utf-8") as file:
            response_list = [json.loads(line) for line in file]
        for sample in response_list:
            open_responses.append(sample['Open'])
            choose_responses.append(sample['Choose'])

    rating_test = []
    for idx, sample in enumerate(data):
        r0 = sample['rating']  # ground_truth rating
        response = extract_answer_content(open_responses[idx])
        if response is None: 
            continue
        predict_list.append(response)
        reference_list.append(sample['solution'])
        
        choose = get_final_answer(choose_responses[idx])
        if choose is None: 
            continue
        
        r1 = rank_dict[choose]
        r2 = get_rating(response)
        rating_test.append([r0,r1])

        acc = get_acc(r0, r1, r2, args.beta)
        acc_list.append(acc)

    print("Data Predict Done")

    with open(f"./dataset/{args.dataset}/tst_ablation_dpo_predictions.pkl", "wb") as f:
        pkl.dump(predict_list, f)
    with open(f"./dataset/{args.dataset}/tst_ablation_dpo_references.pkl", "wb") as f:
        pkl.dump(reference_list, f)
        
    accuracy = sum(acc_list) / len(acc_list)
    scores = get_score(predict_list, reference_list)

    MAE = mean_absolute_error(rating_test, 5, 1)
    RMSE = root_mean_square_error(rating_test, 5, 1)
    print(f"MAE: {MAE:.4f}")
    print(f"RMSE: {RMSE:.4f}")
 
    print("----------Evaluate Start---------")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Dataset: {args.dataset}")
    print("Explanability Evaluation Metrics:")
    print(f"gpt_score: {scores['gpt_score']:.4f}")
    print(f"bert_precision: {scores['bert_precision']:.4f}")
    print(f"bert_recall: {scores['bert_recall']:.4f}")
    print(f"bert_f1: {scores['bert_f1']:.4f}")
    print(f"bart_score: {scores['bart_score']:.4f}")
    print(f"bleurt_score: {scores['bleurt_score']:.4f}")
    print(f"usr: {scores['usr']:.4f}")
    print("-"*30)
    print("Standard Deviation:")
    print(f"gpt_std: {scores['gpt_std']:.4f}")
    print(f"bert_precision_std: {scores['bert_precision_std']:.4f}")
    print(f"bert_recall_std: {scores['bert_recall_std']:.4f}")
    print(f"bert_f1_std: {scores['bert_f1_std']:.4f}")
    print(f"bart_score_std: {scores['bart_score_std']:.4f}")
    print(f"bleurt_score_std: {scores['bleurt_score_std']:.4f}")
    print("----------Evaluat End---------")
