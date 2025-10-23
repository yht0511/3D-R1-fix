import torch
import importlib
from torch import nn
from typing import Callable, List, Dict, Any, Optional, Tuple, Union
import utils.reflexion as reflexion

class CaptionNet(nn.Module):
    
    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_detector is True:
            self.detector.eval()
            for param in self.detector.parameters():
                param.requires_grad = False
        return self
    
    def pretrained_parameters(self):
        if hasattr(self.captioner, 'pretrained_parameters'):
            return self.captioner.pretrained_parameters()
        else:
            return []
    
    def __init__(self, args, dataset_config, train_dataset):
        super(CaptionNet, self).__init__()
        
        self.freeze_detector = args.freeze_detector
        self.use_reflexion = args.use_reflexion
        self.detector = None
        self.captioner = None

        # Store reflexion args
        if self.use_reflexion:
            self.reflexion_evaluator_llm = getattr(args, 'reflexion_evaluator_llm', 'openai-gpt-3.5-turbo')
            self.reflexion_reflection_llm = getattr(args, 'reflexion_reflection_llm', 'openai-gpt-3.5-turbo')
            self.reflexion_max_iterations = getattr(args, 'reflexion_max_iterations', 3)
            self.reflexion_vector_store_path = getattr(args, 'reflexion_vector_store_path', None)
        
        if args.detector is not None:
            if args.detector == "detector_PointTransformerV3":
                detector_module = importlib.import_module(
                    f'models.point_transformer_v3.detector'
                )
                self.detector = detector_module.detector_PointTransformerV3(args, dataset_config)
            else:
                detector_module = importlib.import_module(
                    f'models.{args.detector}.detector'
                )
                self.detector = detector_module.detector(args, dataset_config)
        
        if args.captioner is not None:
            captioner_module = importlib.import_module(
                f'models.{args.captioner}.captioner'
            )
            self.captioner = captioner_module.captioner(args, train_dataset)
        
        self.train()
        
    def forward(self, batch_data_label: dict, is_eval: bool=False, task_name: str=None, tokenizer: Any=None) -> dict:
        
        outputs = {'loss': torch.zeros(1)[0].cuda()}
        
        if self.detector is not None:
            if self.freeze_detector is True:
                outputs = self.detector(batch_data_label, is_eval=True)
            else:
                outputs = self.detector(batch_data_label, is_eval=is_eval)
                
        if self.freeze_detector is True:
            outputs['loss'] = torch.zeros(1)[0].cuda()
        
        if self.captioner is not None:
            if self.use_reflexion and is_eval: # Reflexion only during evaluation
                
                def predict(prompts: List[str], indices: List[int]) -> List[str]:
                    # Create a sub-batch for the active indices
                    sub_batch = {}
                    for key, value in batch_data_label.items():
                        if isinstance(value, list) and len(value) == len(batch_data_label['instruction']):
                            sub_batch[key] = [value[i] for i in indices]
                        else:
                            sub_batch[key] = value 
                    
                    # Tokenize the new prompts from the reflexion agent before passing to the captioner
                    tokenized_prompts = tokenizer(
                        prompts,
                        return_tensors='pt',
                        padding=True,
                        truncation=True,
                        max_length=512  # Use a reasonable max length for the prompts
                    ).to(outputs['box_corners'].device)

                    sub_batch['instruction'] = tokenized_prompts.input_ids
                    sub_batch['instruction_mask'] = tokenized_prompts.attention_mask

                    # Create a sub-version of the detector outputs for the captioner
                    sub_detector_outputs = {}
                    for key, value in outputs.items():
                        if isinstance(value, torch.Tensor) and value.shape[0] == len(batch_data_label['instruction']):
                            sub_detector_outputs[key] = value[indices]
                        else:
                            sub_detector_outputs[key] = value

                    # Run the captioner on the sub-batch
                    sub_outputs = self.captioner(
                        sub_detector_outputs,
                        sub_batch, 
                        is_eval=is_eval, 
                        task_name=task_name
                    )

                    # Decode the output_ids to strings for the agent
                    decoded_outputs = tokenizer.batch_decode(
                        sub_outputs['output_ids'], 
                        skip_special_tokens=True
                    )
                    return decoded_outputs

                # Ensure instructions are strings, not tensors
                if isinstance(batch_data_label['instruction'], torch.Tensor):
                    original_instructions = tokenizer.batch_decode(
                        batch_data_label['instruction'], 
                        skip_special_tokens=True
                    )
                else:
                    original_instructions = batch_data_label['instruction']

                agent = reflexion.build_agent(
                    actor_vlm_callable=predict,
                    evaluator_llm=self.reflexion_evaluator_llm,
                    reflector_llm=self.reflexion_reflection_llm,
                    max_iterations=self.reflexion_max_iterations,
                    vector_store_path=self.reflexion_vector_store_path,
                )
                
                all_trials = agent.run(original_instructions)
                
                # For the final output, we take the answer from the last trial of each instruction
                final_answers = [trial[-1].trajectory.answer for trial in all_trials]

                # We need to return a dictionary similar to the original captioner output.
                # Here we just encode the final answers. A more robust implementation might
                # need to reconstruct the full output dictionary with all tensors.
                final_output_ids = tokenizer(final_answers, return_tensors='pt', padding=True).input_ids.cuda()
                outputs = {'output_ids': final_output_ids}

            else:
                outputs = self.captioner(
                    outputs, 
                    batch_data_label, 
                    is_eval=is_eval, 
                    task_name=task_name
                )
        else:
            batch, nproposals, _, _ = outputs['box_corners'].shape
            outputs['lang_cap'] = [
                ["this is a valid match!"] * nproposals
            ] * batch
        return outputs
