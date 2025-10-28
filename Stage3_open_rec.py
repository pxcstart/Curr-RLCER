from trl import GRPOConfig, GRPOTrainer, ModelConfig, ScriptArguments, TrlParser, get_peft_config
from trl.models.utils import unwrap_model_for_generation
from transformers import AutoModelForSequenceClassification, AutoTokenizer, GPT2LMHeadModel, GPT2Tokenizer, TrainingArguments
from torch.utils.data import Dataset
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer
import torch.nn.functional as F
import torch
import math
import json
import re

@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'length', 'format', "accuracy", "coherence".
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["length", "format", "accuracy", "coherence"],
        metadata={"help": "List of reward functions. Possible values: 'length', 'format', 'accuracy', 'coherence'"},
    )

SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)
QUESTION = "Given the profile and review of user and item, please explain why the user would enjoy this item."

class Stage4Dataset(Dataset):
    def __init__(self, data_path: str, script_args: GRPOScriptArguments,val=False):
        super(Stage4Dataset, self).__init__()
        self.script_args = script_args
        import yaml
        with open(data_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            if val:
                dataset = data.get("val_datasets")
            else:
                dataset = data.get("train_datasets")
        json_path = dataset[0].get("json_path")
        if json_path.endswith(".jsonl"):
            cur_data_dict = []
            with open(json_path, "r") as json_file:
                # print('json_path',json_path)
                for line in json_file:
                    cur_data_dict.append(json.loads(line.strip()))
        elif json_path.endswith(".json"):
             with open(json_path, "r") as json_file:
                cur_data_dict = json.load(json_file)
        else:
            raise ValueError(f"Unsupported file type: {json_path}")
        self.dataset = cur_data_dict

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        example  = self.dataset[idx]
        # Format into conversation
        def make_conversation(example):
            return {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": example["problem"]},
                ],
            }
        
        QUESTION_TEMPLATE_CHOOSE = (
            "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags.Ensure your final answer is easy and fluency. ")

        def make_conversation_choose(example):
            return {
                "prompt": [
                    {"role": "user", "content": QUESTION_TEMPLATE_CHOOSE.format(Question=example["problem"])},
                ],
            }
        
        return {
            'problem': example["problem"],
            'solution': example["solution"],
            'prompt': make_conversation_choose(example)["prompt"],
            'rating': example["rating"]
        }
    
def extract_answer_content(text):
    # <answer>...</answer>
    match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if match:
        return match.group(1).strip()
        
    # <answer>...<answer>
    match = re.search(r'<answer>(.*?)(?:<answer>|$)', text, re.DOTALL)
    if match:
        return match.group(1).strip()
        
    # <answer>...
    match = re.search(r'<answer>(.*?)$', text, re.DOTALL)
    if match:
        return match.group(1).strip()
        
    # <answer>...<answer>
    match = re.search(r'<answer>(.*?)(?:<answer>|$)', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

def length_reward(completions, **kwargs):
    """Reward function that checks the length of the completion."""
    rewards = []
    for completion in completions:
        content = extract_answer_content(completion[0]["content"])
        if content is None or len(content.split()) > 100:
            rewards.append(0.0)
        elif len(content.split()) <= 50:
            rewards.append(1.0)
        else:  # length between 50 and 100
            rewards.append(0.5)
    return rewards

def format_reward(completions, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    # pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    matches = []
    for completion in completions:
        content = completion[0]["content"]
        pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
        # completion_contents = [completion[0]["content"] for completion in completions]
        matches.append(re.fullmatch(pattern, content, re.DOTALL))
    return [1.0 if match else 0.0 for match in matches]

def coherence_reward(completions, rating, accelerator, **kwargs):
    rewards = []
    with torch.inference_mode(), unwrap_model_for_generation(classifier, accelerator) as unwrapped_model:
        for completion, r in zip(completions, rating):
            content = extract_answer_content(completion[0]["content"])
            if content is None:
                rewards.append(0.0)
                continue
            inputs = classifier_tokenizer([content], return_tensors="pt", padding=True, truncation=True).to(classifier.device)
            logits = unwrapped_model(**inputs).logits.squeeze(0)
            pr = torch.argmax(logits, dim=-1).item() + 1.0
            reward = 1 - abs(r-pr)/4
            rewards.append(reward)
    return rewards

def accuracy_reward(completions, solution, accelerator, **kwargs):
    rewards = []
    with torch.inference_mode(), unwrap_model_for_generation(vec_model, accelerator) as unwrapped_model:
        for completion, sol in zip(completions, solution):
            emb1 = vec_model.encode(completion[0]["content"], convert_to_tensor=True).unsqueeze(0)
            emb2 = vec_model.encode(sol, convert_to_tensor=True).unsqueeze(0)
            sim = F.cosine_similarity(emb1, emb2)
            rewards.append(sim.item())
    return rewards

if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    # Load coherence Classifier
    global classifier, classifier_tokenizer
    classifier_dir = "./model/bert-sentiment"  # nlptown/bert-base-multilingual-uncased-sentiment
    classifier = AutoModelForSequenceClassification.from_pretrained(classifier_dir).to("cuda")
    classifier_tokenizer = AutoTokenizer.from_pretrained(classifier_dir)

    global vec_model
    vec_model = SentenceTransformer("your-path-to-text encoder")

    reward_funcs_registry = {
        "length": length_reward,
        "format": format_reward,
        "accuracy": accuracy_reward,
        "coherence": coherence_reward
    }
    
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    reward_processing_classes = [None, None, None, classifier_tokenizer]
    # reward_processing_classes = [None, None, None]
    
    # Load the dataset
    train_dataset  = Stage4Dataset(script_args.dataset_name, script_args, val=False)
    val_dataset = Stage4Dataset(script_args.dataset_name, script_args, val=True)

    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        reward_processing_classes=reward_processing_classes,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=get_peft_config(model_args)
    )
    trainer.train()
    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)
