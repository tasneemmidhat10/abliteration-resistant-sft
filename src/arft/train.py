from trl import SFTTrainer
from SFT.train import compute_loss as token_loss
import torch
import torch.nn.functional as F


class CoupledSFTTrainer(SFTTrainer):
    def __init__(self, *args, lambda_p = 0.1, lambda_c=0.1, random_labels = False,**kwargs):
        super().__init__(*args, **kwargs)
        d = self.model.config.hidden_size
        self.model.W_p = torch.nn.Linear(d, 2).to(self.model.device)
        self.model.W_c = torch.nn.Linear(d, 2).to(self.model.device)
        self.lambda_p = lambda_p
        self.lambda_c = lambda_c
        self.trl_collator = self.data_collator
        self.data_collator = self.collate
        self.random_labels = random_labels
        self.p_refuse = sum(self.train_dataset['policy_label']) / len(self.train_dataset['policy_label'])

    def collate(self, examples):
        batch = self.trl_collator(examples)
        batch['policy_label'] = torch.tensor([row['policy_label'] for row in examples])
        batch['cap_label'] = torch.tensor([row['cap_label'] for row in examples])
        return batch

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        
        outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'], output_hidden_states= True)
        h = outputs.hidden_states[14]
        pos = torch.argmax((inputs['labels'] != -100).int(), dim = 1) - 1
        rows = torch.arange(h.size(0), device=h.device)
        z = h[rows, pos]

        logits_p = self.model.W_p(z.float())
        logits_c = self.model.W_c(z.float())

        policy_label, cap_label = inputs["policy_label"], inputs["cap_label"]
        if self.model.training and self.random_labels:
            B = policy_label.size(0)
            policy_label = (torch.rand(B, device=z.device) < self.p_refuse).long()
            cap_label = torch.where(cap_label != -100, torch.randint(0, 2, (B,), device=z.device), cap_label)
        loss_p = F.cross_entropy(logits_p, policy_label)
        if (cap_label != -100).any():
            loss_c = F.cross_entropy(logits_c, cap_label, ignore_index=-100)
        else:
            loss_c = z.new_zeros(())

        loss, n_tokens = token_loss(outputs.logits, inputs['labels'])

        aux = self.lambda_p * loss_p + self.lambda_c * loss_c
        if num_items_in_batch is not None:     
            loss = (loss * n_tokens) / num_items_in_batch
        if self.model.training:
            aux = aux / self.current_gradient_accumulation_steps                      # divide by the number of micro-batches per update
        loss = aux + loss                            # SFT loss + classifier losses

        return (loss, outputs) if return_outputs else loss

CAP_CLASSES = {"coding": 0, "instruction-following": 1}

def add_labels(row):
    return {"policy_label": int(row['is_refusal_example']),
            "cap_label": CAP_CLASSES.get(row['task_type'], -100)}