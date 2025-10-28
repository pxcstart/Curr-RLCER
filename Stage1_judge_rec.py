from trl import GRPOConfig, GRPOTrainer, ModelConfig, ScriptArguments, TrlParser, get_peft_config
from transformers import TrainingArguments
from torch.utils.data import Dataset
from dataclasses import dataclass, field
import json
import re

@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format"],
        metadata={"help": "List of reward functions. Possible values: 'accuracy', 'format'"},
    )

SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)
QUESTION = "Given the profile and review of user and item, judge the user whether like the item or not."

class Stage1Dataset(Dataset):
    def __init__(self, data_path: str, script_args: GRPOScriptArguments,val=False):
        super(Stage1Dataset, self).__init__()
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
                # # print('json_path',json_path)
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
        
        QUESTION_TEMPLATE_JUDGE = (
            "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags. Ensure your final answer is exactly 'yes' or 'no'.")

        def make_conversation_judge(example):
            return {
                "prompt": [
                    {"role": "user", "content": QUESTION_TEMPLATE_JUDGE.format(Question=example["problem"])},
                ],
            }
        
        return {
            'problem': example["problem"],
            'solution': example["solution"],
            'prompt': make_conversation_judge(example)["prompt"]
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

def extract_yes_no_answers(content):
    answer=None
    try:
        content = content.lower().strip()

        yes_pattern = r'(?<![a-z])(yes|true|correct)(?![a-z])'
        no_pattern = r'(?<![a-z])(no|false|incorrect)(?![a-z])'

        if re.search(yes_pattern, content, re.IGNORECASE):
            answer = 'yes'
        elif re.search(no_pattern, content, re.IGNORECASE):
            answer = 'no'
    except:
        pass  
    return answer

def accuracy_reward(completions, solution, **kwargs):
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    for content, sol in zip(contents, solution):
        reward = 0.0
        try:
            student_answer= extract_yes_no_answers(extract_answer_content(content))
            solution= extract_yes_no_answers(extract_answer_content(sol))
            
            if student_answer !=None:
                reward = 1.0 if (student_answer== solution) else 0.0
            else:
                print(f'None yes or no in answers! content:{content}')
        except Exception:
            pass  # Keep reward as 0.0 if both methods fail
        rewards.append(reward)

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


reward_funcs_registry = {
    "accuracy": accuracy_reward,
    "format": format_reward,
}

if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    # Load the dataset
    train_dataset  = Stage1Dataset(script_args.dataset_name, script_args, val=False)
    val_dataset = Stage1Dataset(script_args.dataset_name, script_args, val=True)

    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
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
