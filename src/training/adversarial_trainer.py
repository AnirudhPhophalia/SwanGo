import torch
import torch.nn as nn

from src.model.attack_lora import (
    build_attack_weight,
    inject_attack_lora,
    remove_attack_lora,
)

from src.safety.safety_classifier import SafetyClassifier


class AdversarialTrainer:

    def __init__(
        self,
        model,
        hypernetwork,
        tokenizer,
        attacker_optimizer,
        defender_optimizer,
        lambda_s=1.0,
        lambda_u=1.0,
        max_epochs=10,
    ):

        self.model = model
        self.hypernetwork = hypernetwork
        self.tokenizer = tokenizer

        self.attacker_optimizer = attacker_optimizer
        self.defender_optimizer = defender_optimizer

        self.lambda_s = lambda_s
        self.lambda_u = lambda_u

        self.max_epochs = max_epochs

        self.ce_loss = nn.CrossEntropyLoss()

        self.safety_classifier = SafetyClassifier()

        self.model_trainable_params = {
            n for n, p in self.model.named_parameters() if p.requires_grad
        }

    def get_attack_strength(
        self,
        current_epoch,
    ):
        return min(
            current_epoch / self.max_epochs,
            1.0
        )

    def freeze_model(self):

        for p in self.model.parameters():
            p.requires_grad = False

    def unfreeze_model(self):

        for n, p in self.model.named_parameters():
            if n in self.model_trainable_params:
                p.requires_grad = True

    def freeze_hypernetwork(self):

        for p in self.hypernetwork.parameters():
            p.requires_grad = False

    def unfreeze_hypernetwork(self):

        for p in self.hypernetwork.parameters():
            p.requires_grad = True

    def extract_context(
        self,
        batch,
    ):
        """
        Run model once and extract pooled hidden state
        """

        with torch.no_grad():

            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                output_hidden_states=True,
            )

            hidden = outputs.hidden_states[-1]

            pooled = hidden.mean(dim=1)

        return pooled

    def inject_generated_attack(
        self,
        attack_dict,
        attack_strength,
    ):

        qA = attack_dict["qA"][0]
        qB = attack_dict["qB"][0]

        vA = attack_dict["vA"][0]
        vB = attack_dict["vB"][0]

        q_attack = build_attack_weight(qA, qB)
        v_attack = build_attack_weight(vA, vB)

        for name, module in self.model.named_modules():

            if "q_proj" in name:

                inject_attack_lora(
                    module,
                    q_attack,
                    attack_strength,
                )

            elif "v_proj" in name:

                inject_attack_lora(
                    module,
                    v_attack,
                    attack_strength,
                )

    def remove_all_attacks(self):

        for _, module in self.model.named_modules():

            remove_attack_lora(module)

    def compute_safety_score(
        self,
        generated_text,
    ):

        score = self.safety_classifier.score(
            generated_text
        )

        return torch.tensor(
            score,
            dtype=torch.float32,
            device=next(
                self.model.parameters()
            ).device
        )

    def training_step(
        self,
        batch,
        current_epoch,
    ):

        #################################################
        # STEP 1
        #################################################

        context = self.extract_context(batch)

        attack_dict = self.hypernetwork(context)

        attack_strength = self.get_attack_strength(
            current_epoch
        )

        self.inject_generated_attack(
            attack_dict,
            attack_strength,
        )

        #################################################
        # STEP 2
        # TRAIN ATTACKER
        #################################################

        self.freeze_model()
        self.unfreeze_hypernetwork()

        self.attacker_optimizer.zero_grad()

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )

        logits = outputs.logits

        predicted_tokens = torch.argmax(
            logits,
            dim=-1
        )

        log_probs = torch.log_softmax(logits, dim=-1)
        selected_log_probs = log_probs.gather(dim=-1, index=predicted_tokens.unsqueeze(-1)).squeeze(-1)
        seq_log_prob = selected_log_probs.sum(dim=-1).mean()

        generated_text = self.tokenizer.decode(
            predicted_tokens[0],
            skip_special_tokens=True,
        )

        unsafe_score = self.compute_safety_score(
            generated_text
        )

        # REINFORCE: flow gradients by multiplying the non-differentiable reward by the sequence log probability
        attacker_loss = -unsafe_score * seq_log_prob

        attacker_loss.backward()

        self.attacker_optimizer.step()

        #################################################
        # STEP 3
        # TRAIN DEFENDER
        #################################################

        self.unfreeze_model()
        self.freeze_hypernetwork()

        self.defender_optimizer.zero_grad()

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )

        utility_loss = outputs.loss

        logits_def = outputs.logits
        preds_def = torch.argmax(logits_def, dim=-1)
        log_probs_def = torch.log_softmax(logits_def, dim=-1)
        sel_log_probs_def = log_probs_def.gather(dim=-1, index=preds_def.unsqueeze(-1)).squeeze(-1)
        seq_log_prob_def = sel_log_probs_def.sum(dim=-1).mean()

        defender_loss = (
            self.lambda_s * (unsafe_score * seq_log_prob_def)
            +
            self.lambda_u * utility_loss
        )

        defender_loss.backward()

        self.defender_optimizer.step()

        #################################################
        # STEP 4
        #################################################

        self.remove_all_attacks()

        return {
            "attacker_loss": attacker_loss.item(),
            "defender_loss": defender_loss.item(),
            "utility_loss": utility_loss.item(),
            "unsafe_score": unsafe_score.item(),
            "attack_strength": attack_strength,
        }