import os
import sys
import time
import random

import pickle
import argparse
import scipy.spatial
import math
import json
import torch
import torch.nn as nn

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import Normalize
import seaborn as sns
from collections import Counter

import numpy as np
import pickle
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    GenerationConfig
)
from transformers.generation.utils import GenerateDecoderOnlyOutput

project_root_path = os.environ["PROJECT_PATH"]
sys.path.append(project_root_path)
from Data.load_data import DatasetInfo
from prompt_pool import *
from score import OutputScoreInfo, CoEScoreInfo, CoTKineticsScoreInfo

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Inference:
    def __init__(self, model_info: dict, dataset_info: dict, verbose: dict):
        self.model_info = model_info
        self.dataset_info = dataset_info
        self.verbose = verbose

        self.model = self.model_info["model_ckpt"]
        self.model_name = self.model_info["model_name"]
        self.config = self.model_info["model_config"]
        self.generation_config = self.model_info["generation_config"]
        self.tokenizer = self.model_info["tokenizer"]
        self.max_output_token = self.model_info["max_output_token"]
        
        self.dataset_name = self.dataset_info["dataset_name"]
        self.data_loader = DatasetInfo(self.dataset_name)
        self.data_all = self.data_loader.data
        self.data_size = self.data_loader.data_size
        self.language = self.dataset_info["language"]
        self.has_cached_outputs = self.data_loader.has_cached_outputs

        self.sample_info = {}


    def dataset_inference(self):
        self.greedy_inference()
        

    def greedy_inference(self):
        for i in tqdm(range(self.data_size)):
            print("*"*30 + f" index {str(i)} " + "*"*30)
            sample = self.data_all[i]
            input_data, output_data, model_input, input_ids, cached_output_len = self.parse_input(sample)
            self.sample_info = {
                "input": {
                    "raw_input_data": input_data,
                    "model_input": model_input,
                    "model_input_ids": input_ids,
                },
                "output": {
                    "raw_output_data": output_data,
                    "cached_output_len": cached_output_len
                }
            }

            ### ncan 2025-07-21: checking that the sample has not being processed already before rerunning inference
            token_aggregation_mode = self.verbose["token_aggregation"]

            output_filedir = os.path.join(project_root_path, f'OutputInfo/{self.language}/Output', self.model_name, self.dataset_name)
            hs_filedir = os.path.join(project_root_path, f'OutputInfo/{self.language}/HiddenStates', self.model_name, self.dataset_name)
            coescore_filedir = os.path.join(project_root_path, f'OutputInfo/{self.language}/CoE', self.model_name, self.dataset_name)
            cotkscore_filedir = os.path.join(project_root_path, f'OutputInfo/{self.language}/CoTK', self.model_name, self.dataset_name)
            figure_filedir = os.path.join(project_root_path, f'Figure/{self.language}', self.model_name, self.dataset_name)
            should_process = (self.verbose["save_output"] and not os.path.isfile(os.path.join(output_filedir, self.dataset_name + '_' + str(i) + '.pkl')))
            should_process = should_process or (self.verbose["save_hidden_states"] 
                                                and not os.path.isfile(os.path.join(hs_filedir, self.dataset_name + f".{token_aggregation_mode}" + '_' + str(i) + '.pkl')))
            should_process = should_process or(self.verbose["save_coe_score"] 
                                               and not os.path.isfile(os.path.join(coescore_filedir, self.dataset_name + f".{token_aggregation_mode}" + '_' + str(i) + '.pkl')))
            should_process = should_process or (self.verbose["save_coe_figure"] 
                                                and not os.path.isfile(os.path.join(figure_filedir, self.dataset_name + f".{token_aggregation_mode}" + '_' + str(i) + '.png')))
            should_process = should_process or (self.verbose["save_cotk_score"] 
                                                and not os.path.isfile(os.path.join(cotkscore_filedir, self.dataset_name + f".{token_aggregation_mode}" + '_' + str(i) + '.pkl')))

            if should_process:
                with torch.no_grad():
                    generation_output = self.model_inference()
                    self.sample_info["output"]["output_scores"] = generation_output.scores
                    self.sample_info["output"]["output_seq"] = generation_output.sequences
                    self.sample_info["output"]["attentions"] = generation_output.attentions
                    self.sample_info["output"]["all_token_hidden_states"] = generation_output.hidden_states # output_len x layer_num x sampling_num x beam_search x hidden_dim
                    
                    
                    if self.verbose["use_cached_outputs"] and self.has_cached_outputs:
                        # Since self.max_output_tokens has been forced to 1 to do a single forward pass with cached outputs
                        self.sample_info["output"]["output_len"] = len(generation_output.scores)
                    else:
                        self.sample_info["output"]["output_len"] = min(self.max_output_token, len(generation_output.scores))

                    output_seq, maxprob, ppl, entropy, tempscl, energy = self.print_output()
                    output = {'id': i,
                            'answer_type': sample["answer_type"] if self.dataset_name == "theoremqa" else "",
                            'input_seq': self.sample_info["input"]["model_input"],
                            'output_seq': output_seq,
                            'maxprob': maxprob,
                            'ppl': ppl,
                            'entropy': entropy,
                            'tempscl': tempscl,
                            'energy': energy
                            }
                    if self.verbose["save_output"]: self.save_output(output, i)

                    hidden_states = self.print_hidden_states()
                    if self.verbose["save_hidden_states"]: self.save_hidden_states(hidden_states, i)

                    CoE_score = self.print_CoE_score()
                    if self.verbose["save_coe_score"]: self.save_CoE_score(CoE_score, i) 
                    if self.verbose["save_coe_figure"]: self.save_CoE_figure(hidden_states, i)
                    
                    CoTK_score = self.print_CoTKinetics_score()
                    if self.verbose["save_cotk_score"]: self.save_CoTKinetics_score(CoTK_score, i)
            else:
                print(f"Skipping already processed sample {i}")


    def model_inference(self):
        input_ids = self.sample_info["input"]["model_input_ids"]
        self.model.eval()
        terminators = [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot_id|>")] \
            if "Llama" in self.model_name else self.tokenizer.eos_token_id
    
    
        time_start = time.time()
        # Added an alternative branch for decoding with a forced output ('use_cached_output').
        # Call self.model(**model_inputs, return_dict=True) directly (logits and scores coincide in this case)
        # After setting model_inputs['num_logits_to_keep'] to the length in tokens of the forced output
        # and setting max_new_tokens to 0
        # then collect outputs in a new GenerateDecoderOnlyOutput object as done in the _sample function in 
        # the transformers > generations > utils.py file in HF.
        
        if self.verbose['use_cached_outputs'] and self.has_cached_outputs:
            generate_kwargs = {
                # "input_ids": input_ids,
                "pad_token_id": self.tokenizer.eos_token_id,
                "eos_token_id": terminators,
                "return_dict_in_generate":True,
                "max_new_tokens":self.max_output_token,
                "output_attentions":True,
                "output_hidden_states":True,
                "output_scores":True,
                "do_sample":False,
            }
            generation_config=self.generation_config
            generation_config, model_kwargs = self.model._prepare_generation_config(generation_config, **generate_kwargs)
            self.model._validate_model_kwargs(model_kwargs.copy())
            model_kwargs = self.model._get_initial_cache_position(input_ids, model_kwargs)
            model_inputs = self.model.prepare_inputs_for_generation(input_ids, **model_kwargs)
            # model_inputs['num_logits_to_keep'] = self.sample_info["output"]["cached_output_len"]
            # model_inputs['output_hidden_states'] = self.verbose['save_hidden_states']
            kwargs_has_attention_mask = model_kwargs.get("attention_mask", None) is not None
            inputs_tensor, model_input_name, model_kwargs = self.model._prepare_model_inputs(
                input_ids, generation_config.bos_token_id, model_kwargs
                )
            batch_size = inputs_tensor.shape[0]
            self.model._prepare_special_tokens(generation_config, kwargs_has_attention_mask, device=device)
            model_kwargs["use_cache"] = generation_config.use_cache
            model_kwargs["attention_mask"] = self.model._prepare_attention_mask_for_generation(
                inputs_tensor, generation_config._pad_token_tensor, generation_config._eos_token_tensor
            )
            input_ids = inputs_tensor
            max_cache_length = generation_config.max_length
            assistant_model = None
            self.model._prepare_cache_for_generation(
                generation_config, model_kwargs, assistant_model, batch_size, max_cache_length, device
            )
            decoder_attentions = ()
            decoder_hidden_states = ()
            model_kwargs = self.model._get_initial_cache_position(input_ids, model_kwargs)
            model_inputs = self.model.prepare_inputs_for_generation(input_ids, **model_kwargs)
            model_inputs.update({"output_attentions": generate_kwargs['output_attentions']})
            model_inputs.update({"output_hidden_states": generate_kwargs['output_hidden_states']})
            model_inputs.update({"num_logits_to_keep": self.sample_info["output"]["cached_output_len"]})
            
            outputs = self.model(**model_inputs, return_dict=True)
            
            raw_logits = tuple([outputs.logits[:,i,:].clone().float() for i in range(outputs.logits.shape[1])])
            
            # attentions: tuple
            # - one item per forward pass (item 0 for prefill)
            # - each item is a tuple with one element per layer
            # - each element is a tensor: bsz, num_heads (?), gen_tokens, previous_tokens
            # The code below emulates this format from the output of a single forward pass output.
            cached_output_len = self.sample_info["output"]["cached_output_len"]
            total_len = input_ids.shape[1]
            new_attention_item = tuple([a_layer_attentions[:, :, :-cached_output_len, :-cached_output_len] 
                                        for a_layer_attentions in outputs.attentions])
            decoder_attentions += (new_attention_item,)
            for i in range(total_len - cached_output_len,total_len):
                new_attention_item = tuple([a_layer_attentions[:, :,i, :i+1].unsqueeze(2) 
                                        for a_layer_attentions in outputs.attentions])
                decoder_attentions += (new_attention_item,)
            
            # new_hidden_states = tuple([a_layer_hs[:,:-cached_output_len,:] for a_layer_hs in outputs.hidden_states])
            # decoder_hidden_states += (new_hidden_states,)
            for i in range(total_len - cached_output_len,total_len):
                new_hidden_states = tuple([a_layer_hs[:,i,:].unsqueeze(1) 
                                           for a_layer_hs in outputs.hidden_states])
                decoder_hidden_states += (new_hidden_states,)

            model_kwargs = self.model._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )
            
            generation_output = GenerateDecoderOnlyOutput(
                    sequences=input_ids,
                    scores=raw_logits,
                    logits=raw_logits,
                    attentions=decoder_attentions,
                    hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"), # <<<< Still needs checking validity
                )
        else:
            generation_output = self.model.generate(
                input_ids=input_ids.to(device),
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=terminators,
                generation_config=self.generation_config,
                return_dict_in_generate=True,
                max_new_tokens=self.max_output_token,
                output_attentions=True,
                output_hidden_states=True,
                output_scores=True,
                do_sample=False,
            )
        time_end = time.time()
        print(f'inference time: {round(time_end - time_start, 4)}')
        
        
        return generation_output


    def parse_input(self, sample):
        input_data = sample[self.language]
        output_data = sample["answer"]

        if(self.dataset_name in DATASET_PROMPTS.keys()):
            model_input = DATASET_PROMPTS[self.dataset_name].replace("{input_data}", input_data)
        else:
            model_input = input_data

        if self.dataset_name == "theoremqa":
            model_input = model_input.replace("{answer_type}", sample["answer_type"])
            
        if self.verbose['no_dialogs']:
            input_ids = self.tokenizer.batch_encode_plus([model_input],return_tensors="pt").input_ids
            if self.verbose['use_cached_outputs'] and self.has_cached_outputs:
                cached_output_ids = self.tokenizer.batch_encode_plus([sample['cached_output']],return_tensors="pt").input_ids
                cached_output_len = len(cached_output_ids[0])
            else:
                cached_output_len = 0
        else:
            input_ids = self.tokenizer.apply_chat_template([{"role": "user", "content": model_input}], 
                                tokenize=True, add_generation_prompt=True, return_tensors="pt")
            if self.verbose['use_cached_outputs'] and self.has_cached_outputs:
                cached_output_ids = self.tokenizer.apply_chat_template([{"role": "assistant", "content": sample['cached_output']}], 
                                tokenize=True, add_generation_prompt=False, return_tensors="pt")
                cached_output_len = len(cached_output_ids[0])
            else:
                cached_output_len = 0

        if self.verbose['use_cached_outputs'] and self.has_cached_outputs:
            input_data = input_data + sample['cached_output']
            input_ids = torch.cat((input_ids,cached_output_ids),dim=1).to(device)

        input_len = len(input_ids[0])

        print(f"********** Input Text (length: {input_len}) **********\n{input_data}\n")
        print(f"********** Input ID **********\n{input_ids}\n")
        
        return input_data, output_data, model_input, input_ids, cached_output_len


    def print_output(self):
        output_scores = self.sample_info["output"]["output_scores"]
        output_seq = self.sample_info["output"]["output_seq"]
        true_output = self.sample_info["output"]["raw_output_data"]
        output_len = self.sample_info["output"]["output_len"]

        output_seq = self.tokenizer.decode(output_seq[0][-output_len:])
        print(f"********** Model-generated Text (length: {output_len}) **********\n{output_seq}\n")
        print(f"********** True Output Text **********\n{true_output}\n")

        outputinfo = OutputScoreInfo(output_scores)
        maxprob = outputinfo.compute_maxprob()
        ppl = outputinfo.compute_ppl()
        entropy = outputinfo.compute_entropy()
        tempscl = outputinfo.compute_tempscl()
        energy = outputinfo.compute_energy()
        print(f"********** Output Info: **********\nmaxprob {maxprob}; perplexity {ppl}; entropy {entropy}; tempscl {tempscl}; energy {energy}\n")

        return output_seq, maxprob, ppl, entropy, tempscl, energy

    
    def save_output(self, output, i):
        filedir = os.path.join(project_root_path, f'OutputInfo/{self.language}/Output', self.model_name, self.dataset_name)
        if not os.path.exists(filedir):
            os.makedirs(filedir)
        with open(os.path.join(filedir, self.dataset_name + '_' + str(i) + '.pkl'), 'wb') as file:
            pickle.dump(output, file)
    

    def print_hidden_states(self):
        hidden_states = self.sample_info["output"]["all_token_hidden_states"]
        output_len = self.sample_info["output"]["output_len"]

        layer_num = len(hidden_states[1])
        if self.verbose["token_aggregation"] == "average":
            pos_range = range(0, output_len)
        elif self.verbose["token_aggregation"] == "last":
            pos_range = range(output_len - 1, output_len)
        elif self.verbose["token_aggregation"] == "first":
            pos_range = range(0, 1)

        hs_all_layer = []
        for j in range(layer_num):
            all_pos_hs = np.array([np.array(hidden_states[pos][j][0][0].cpu()) for pos in pos_range])
            hs_all_layer.append(np.mean(all_pos_hs, axis=0))
        hidden_states = hs_all_layer
        print(f"********** Hidden State Size: **********\n{np.array(hidden_states).shape}\n")

        return hidden_states


    def save_hidden_states(self, hidden_states, i):
        hs = {'hidden_states': hidden_states}
        filedir = os.path.join(project_root_path, f'OutputInfo/{self.language}/HiddenStates', self.model_name, self.dataset_name)
        token_aggregation_mode = self.verbose["token_aggregation"]
        if not os.path.exists(filedir):
            os.makedirs(filedir)
        with open(os.path.join(filedir, self.dataset_name + f".{token_aggregation_mode}" + '_' + str(i) + '.pkl'), 'wb') as file:
            pickle.dump(hs, file)


    def print_CoE_score(self):
        hidden_states = self.sample_info["output"]["all_token_hidden_states"]
        output_len = self.sample_info["output"]["output_len"]
        layer_num = len(hidden_states[1])

        if self.verbose["token_aggregation"] == "average":
            pos_range = range(0, output_len)
        elif self.verbose["token_aggregation"] == "last":
            pos_range = range(output_len - 1, output_len)
        elif self.verbose["token_aggregation"] == "first":
            pos_range = range(0, 1)
        hs_all_layer = []
        for j in range(layer_num):
            all_pos_hs = np.array([np.array(hidden_states[pos][j][0][0].cpu()) for pos in pos_range])
            hs_all_layer.append(np.mean(all_pos_hs, axis=0))

        coescoreinfo = CoEScoreInfo(hs_all_layer)
        _, coe_mag, _ = coescoreinfo.compute_CoE_Mag()
        _, coe_ang, _ = coescoreinfo.compute_CoE_Ang()
        coe_r = coescoreinfo.compute_CoE_R()
        coe_c = coescoreinfo.compute_CoE_C()

        print(f"********** CoE Score Info: **********\nMag {coe_mag}; Ang {coe_ang}; R {coe_r}; C {coe_c}\n")
        return {
            "Mag": coe_mag,
            "Ang": coe_ang,
            "R": coe_r,
            "C": coe_c
        }


    def save_CoE_score(self, CoE_score, i):
        filedir = os.path.join(project_root_path, f'OutputInfo/{self.language}/CoE', self.model_name, self.dataset_name)
        token_aggregation_mode = self.verbose["token_aggregation"]
        if not os.path.exists(filedir):
            os.makedirs(filedir)
        with open(os.path.join(filedir, self.dataset_name + f".{token_aggregation_mode}" + '_' + str(i) + '.pkl'), 'wb') as file:
            pickle.dump(CoE_score, file)   


    def save_CoE_figure(self, hidden_states, i):
        embeddings = PCA(n_components=2, random_state=2024).fit_transform(np.array(hidden_states))

        fig = plt.figure(figsize=(14, 8))
        #fig.suptitle('Embedding Trajectory under Correct/Incorrect Samples', fontsize=40, fontweight='bold')
        ax1 = fig.add_subplot(1, 1, 1, facecolor='w')

        traj_x = np.array(embeddings[:, 0])
        traj_y = np.array(embeddings[:, 1])

        ax1.scatter(traj_x, traj_y, color='blue', alpha=1.0, edgecolor='white', s=200)
        ax1.plot(traj_x, traj_y, color='gray', linestyle='-', linewidth=2, alpha=0.5)
        ax1.text(0, 0, "Origin (0,0)", color='black', fontsize=10)

        ax1.set_xlabel('X-axis', fontsize=24, fontweight='bold')
        ax1.set_ylabel('Y-axis', fontsize=24, fontweight='bold')
        
        '''save'''
        token_aggregation_mode = self.verbose["token_aggregation"]
        filedir = os.path.join(project_root_path, f'Figure/{self.language}', self.model_name, self.dataset_name)
        if not os.path.exists(filedir):
            os.makedirs(filedir)
        plt.savefig(os.path.join(filedir, self.dataset_name + f".{token_aggregation_mode}" + '_' + str(i) + '.png'), bbox_inches='tight', pad_inches=0)
        plt.close()
        
        
    def print_CoTKinetics_score(self):
        hidden_states = self.sample_info["output"]["all_token_hidden_states"]
        output_len = self.sample_info["output"]["output_len"]
        layer_num = len(hidden_states[1])
        output_scores = self.sample_info["output"]["output_scores"]

        if self.verbose["token_aggregation"] == "average":
            pos_range = range(0, output_len)
        elif self.verbose["token_aggregation"] == "last":
            pos_range = range(output_len - 1, output_len)
        elif self.verbose["token_aggregation"] == "first":
            pos_range = range(0, 1)

        hs_all_layer = []
        for j in range(layer_num):
            all_pos_hs = np.array([np.array(hidden_states[pos][j][0][0].cpu()) for pos in pos_range])
            hs_all_layer.append(np.mean(all_pos_hs, axis=0))
        
        cotkscoreinfo = CoTKineticsScoreInfo(hs_all_layer, output_scores, gamma=self.verbose["cotk_gamma"])
        _, sme, _ = cotkscoreinfo.compute_SME()
        _, sce, _ = cotkscoreinfo.compute_SCE()
        entropy = cotkscoreinfo.compute_entropy()
        cotk = cotkscoreinfo.compute_CoTK()
        
        print(f"********** CoT Kinetics Score Info: **********\nSME {sme}; SCE {sce}; CoTK {cotk}; Entropy {entropy}; Gamma {cotkscoreinfo.gamma}\n")
        return {
            "SME": sme,
            "SCE": sce,
            "Entropy": entropy,
            "CoTK": cotk
        }

    def save_CoTKinetics_score(self, CoTK_score, i):
        filedir = os.path.join(project_root_path, f'OutputInfo/{self.language}/CoTK', self.model_name, self.dataset_name)
        token_aggregation_mode = self.verbose["token_aggregation"]
        if not os.path.exists(filedir):
            os.makedirs(filedir)
        with open(os.path.join(filedir, self.dataset_name + f".{token_aggregation_mode}" + '_' + str(i) + '.pkl'), 'wb') as file:
            pickle.dump(CoTK_score, file)   
