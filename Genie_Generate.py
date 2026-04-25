import os
import json
from util import logger
from train_util import dist_util
from util.util import (
    create_model_and_diffusion,
    args_to_dict,
)
# from transformers import set_seed
import torch
import collections
import argparse
from transformers import AutoTokenizer
import numpy as np
from functools import partial
from data_util.s2s_data_util import load_s2s_data
import torch.distributed as dist
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from data_util.s2s_data_util import S2S_dataset, QG_dataset_Diff
from torch.serialization import default_restore_location


from transformers import (
    BertModel,
    BertConfig,
    AutoTokenizer,
)
from data_util.text_data_util import load_data_text
from tqdm import tqdm
import random


def get_arguments():
    parser = argparse.ArgumentParser()

    # out path
    parser.add_argument('--generate_path', type=str, default='', help='output path')
    parser.add_argument('--eval_model_path', type=str, default='', help='model path')
    parser.add_argument('--num_samples', type=int, default=50, help='sample query')
    parser.add_argument('--interval_step', type=int, default=1, help='inference t interval step')

    # for transformer branch
    parser.add_argument('--text_max_len', type=int, default=32, help='max generated text length')

    # intermediate saving
    parser.add_argument('--save_intermediates', action='store_true',
                        help='save intermediate reverse-diffusion states')
    parser.add_argument('--save_steps_json', type=str, default='0,1,5,10,25,50,100,200,300,400,500,600,700,800,900,1000,1100,1200,1300,1400,1500,1600,1700,1800,1900',
                        help='comma-separated timesteps to save')
    parser.add_argument('--intermediate_out_dir', type=str, default='',
                        help='directory for intermediate pt/json outputs')

    # load model
    parser.add_argument('--model_arch', type=str, default='transformer', help='Core architecture of diffusion model')
    parser.add_argument('--model_channels', type=int, default=768,
                        help='Try to set it to the same size as the model hidden')
    parser.add_argument('--in_channel', type=int, default=768,
                        help='The input chanel size here must be the same as the word embedding size')
    parser.add_argument('--out_channel', type=int, default=768,
                        help='The dimension size of the output is recommended to be the same as that of word embedding for easy reasoning')
    parser.add_argument('--dropout', type=float, default=0.1, help='')
    parser.add_argument("--learn_sigma", default=False, action="store_true", help="Whether to learning variance")
    parser.add_argument('--logits_mode', type=int, default=1, help='final logits mode of Diffusion model')
    parser.add_argument('--vocab_size', type=int, default=30522, help='vocab size')
    parser.add_argument('--config_name', type=str, default='bert-base-uncased', help='')
    parser.add_argument('--token_emb_type', type=str, default='random', help='token embedding type')
    parser.add_argument("--init_pretrained", default=False, action="store_true",
                        help="Whether to using pretrain BERT encoder")

    # load diffusion
    parser.add_argument('--diffusion_steps', type=int, default=2000, help='Diffusion model maximum T')
    parser.add_argument('--use_kl', default=False, action="store_true",
                        help="Whether to using kl loss in Diffsion loss")
    parser.add_argument('--training_mode', type=str, default='e2e', help='using e2e simple loss or e2e loss')
    parser.add_argument('--noise_schedule', type=str, default='sqrt',
                        help='How to plan the noise change of Gaussian distribution')
    parser.add_argument('--predict_xstart', default=False, action="store_true",
                        help="Model prediction target, if True, predict xstart, if False, predict EPSILON")
    parser.add_argument("--sigma_small", default=False, action="store_true", help="about learning variance")
    parser.add_argument("--rescale_learned_sigmas", default=True, action="store_false", help="about learning variance")
    parser.add_argument("--rescale_timesteps", default=True, action="store_false", help="about time rescale")

    # data args
    parser.add_argument('--data_path', type=str, default='', help='data path')
    parser.add_argument('--data_name', type=str, default='', help='data name')
    parser.add_argument('--src_max_len', type=int, default=144, help='src max len')
    parser.add_argument('--tgt_max_len', type=int, default=32, help='tgt max len')
    parser.add_argument('--answer_max_len', type=int, default=10, help='tgt max len')

    # gen args
    parser.add_argument('--batch_size', type=int, default=64, help='')

    # seed
    parser.add_argument('--seed', type=int, default=101, help='')

    # multi-gpu
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument("--server_ip", type=str, default="", help="For distant debugging.")
    parser.add_argument("--server_port", type=str, default="", help="For distant debugging.")

    args = parser.parse_args()
    return args


CheckpointState = collections.namedtuple("CheckpointState",
                                                     ['model_dict', 'optimizer_dict', 'scheduler_dict', 'offset'])

def load_states_from_checkpoint(model_file: str) -> CheckpointState:
    logger.info('Reading saved model from %s', model_file)
    state_dict = torch.load(model_file, map_location=lambda s, l: default_restore_location(s, 'cpu'))
    logger.info('model_state_dict keys %s', state_dict.keys())
    return CheckpointState(**state_dict)


def safe_rank():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def safe_world_size():
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def parse_save_steps(save_steps_str):
    return sorted(set(int(x.strip()) for x in save_steps_str.split(",") if x.strip()))


'''
rounding
'''
def denoised_fn_round(args, model, text_emb, t):
    if args.model_arch == '1d-unet':
        text_emb = text_emb.permute(0, 2, 1)

    down_proj_emb = model.weight
    old_shape = text_emb.shape
    old_device = text_emb.device

    def get_efficient_knn(down_proj_emb, text_emb, dist='l2'):
        if dist == 'l2':
            emb_norm = (down_proj_emb ** 2).sum(-1).view(-1, 1)
            text_emb_t = torch.transpose(text_emb.view(-1, text_emb.size(-1)), 0, 1)
            arr_norm = (text_emb ** 2).sum(-1).view(-1, 1)
            dist = emb_norm + arr_norm.transpose(0, 1) - 2.0 * torch.mm(down_proj_emb, text_emb_t)
            dist = torch.clamp(dist, 0.0, np.inf)
        topk_out = torch.topk(-dist, k=1, dim=0)
        return topk_out.values, topk_out.indices

    dist_name = 'l2'
    if len(text_emb.shape) > 2:
        text_emb = text_emb.reshape(-1, text_emb.size(-1))

    _, indices = get_efficient_knn(
        down_proj_emb,
        text_emb.to(down_proj_emb.device),
        dist=dist_name
    )
    rounded_tokens = indices[0]
    new_embeds = model(rounded_tokens).view(old_shape).to(old_device)
    if args.model_arch == '1d-unet':
        new_embeds = new_embeds.permute(0, 2, 1)
    return new_embeds


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def setup_env(args):
    if args.local_rank == -1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        args.n_gpu = torch.cuda.device_count()
        args.world_size = 1
        args.rank = 0
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend="nccl")
        args.n_gpu = 1
        args.world_size = torch.distributed.get_world_size()
        args.rank = dist.get_rank()
    args.device = device


def decode_ids_from_sample(logits_model, sample, tokenizer):
    logits = logits_model.get_logits(sample)
    cands = torch.topk(logits, k=1, dim=-1)
    sample_id_list = cands.indices
    decoded = []
    for sample_id in sample_id_list:
        sentence = tokenizer.decode(sample_id.squeeze())
        decoded.append(clean(sentence))
    return decoded


def main():
    args = get_arguments()
    setup_env(args)

    if safe_rank() == 0:
        if not os.path.exists(args.generate_path):
            os.makedirs(args.generate_path, exist_ok=True)

    log_path = os.path.join(args.generate_path, 'log')
    logger.configure(dir=log_path)

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, diffusion = create_model_and_diffusion(args)
    model.to(args.device)
    model.eval()

    model_saved_state = load_states_from_checkpoint(args.eval_model_path)
    state_dict = model_saved_state.model_dict

    if "passage_encoder.embeddings.position_ids" in state_dict:
        print("Removing extra checkpoint key: passage_encoder.embeddings.position_ids")
        del state_dict["passage_encoder.embeddings.position_ids"]

    load_msg = model.load_state_dict(state_dict, strict=False)
    print(load_msg)

    pytorch_total_params = sum(p.numel() for p in model.parameters())
    logger.log(f'the parameter count is {pytorch_total_params}')

    if safe_world_size() > 1:
        model = DDP(
            model, device_ids=[safe_rank()], output_device=safe_rank(), find_unused_parameters=False,
        )

    logger.log("sampling text from random noise...")
    print("sample num is :", args.num_samples)
    print("sample interval step is :", args.interval_step)
    print("total inverse diffusion step is :", 2000 // args.interval_step)

    sample_fn = diffusion.p_sample_loop

    if safe_world_size() > 1:
        emb_model = model.module.word_embedding
    else:
        emb_model = model.word_embedding

    if args.model_arch == 'transformer':

        sample_shape = (args.num_samples, args.text_max_len, args.in_channel)
        sample = sample_fn(
            model,
            sample_shape,
            clip_denoised=False,
            denoised_fn=partial(denoised_fn_round, args, emb_model.to(args.device)),
            model_kwargs=None,
            top_p=-1.0,
        )
        print("sample result shape: ", sample.shape)
        print('decoding for e2e... ')

        logits_model = model.module if safe_world_size() > 1 else model
        logits = logits_model.get_logits(sample)
        cands = torch.topk(logits, k=1, dim=-1)
        sample_id_list = cands.indices
        print("decode id list example :", type(sample_id_list[0]), "  ", sample_id_list[0])

        logger.log("creating tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased', local_files_only=True)
        for sample_id in sample_id_list:
            sentence = tokenizer.decode(sample_id.squeeze())
            print(sentence)

    elif args.model_arch == 's2s_CAT':

        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased', local_files_only=True)
        print("-------------------------------------------------------------")
        print("start generate query from dev dataset, for every passage, we generate ", args.num_samples, " querys...")
        print("-------------------------------------------------------------")

        print("***** load " + args.data_name + " test src dataset*****")
        src = []
        test_src_path = os.path.join(args.data_path, args.data_name + "/org_data/test.src")
        with open(test_src_path, "r", encoding="utf-8") as ifile:
            for line in tqdm(ifile):
                line = line.strip()
                text = line
                src.append(text)

        print("***** load " + args.data_name + " dev tgt dataset*****")
        tgt = []
        test_tgt_path = os.path.join(args.data_path, args.data_name + "/org_data/test.tgt")
        with open(test_tgt_path, "r", encoding="utf-8") as ifile:
            for line in tqdm(ifile):
                line = line.strip()
                text = line
                tgt.append(text)

        shard_size = len(src) // args.world_size
        start_idx = args.rank * shard_size
        end_idx = start_idx + shard_size
        if args.rank == args.world_size - 1:
            end_idx = len(src)
        scr_data_piece = src[start_idx:end_idx]
        tgt_data_piece = tgt[start_idx:end_idx]

        print('generation for ', len(scr_data_piece), " src text from idx ", start_idx, " to ", end_idx)
        if args.data_name == "squadqg_data":
            test_dataset = QG_dataset_Diff(scr_data_piece, tgt_data_piece, tokenizer, src_maxlength=args.src_max_len,
                                       answer_maxlength=args.answer_max_len, tgt_maxlength=args.tgt_max_len)
            test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, drop_last=False,
                                         num_workers=4, collate_fn=QG_dataset_Diff.get_collate_fn())
        else:
            test_dataset = S2S_dataset(scr_data_piece, tgt_data_piece, tokenizer, src_maxlength=args.src_max_len,
                                       tgt_maxlength=args.tgt_max_len)
            test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, drop_last=False,
                                          num_workers=4, collate_fn=S2S_dataset.get_collate_fn())

        if args.generate_path is not None:
            model_gen_files = []
            if os.path.exists(args.generate_path):
                for item in os.scandir(args.generate_path):
                    if item.is_file():
                        if "gen_seed" in item.path:
                            model_gen_files.append(item.path)
                if len(model_gen_files) != 0 :
                    model_gen_files.sort(key=lambda f: int((f.split('_epoch')[-1]).split('.txt')[0]), reverse=True)
                    epoch_num = int((model_gen_files[0].split('_epoch')[-1]).split('.txt')[0])
                    logger.info("***** load " + model_gen_files[0] + " *****")
                else:
                    epoch_num = 0

        else:
            logger.info("generate_path is None")
            exit(0)

        logits_model = model.module if safe_world_size() > 1 else model

        save_steps = set(parse_save_steps(args.save_steps_json))
        if args.save_intermediates and not args.intermediate_out_dir:
            args.intermediate_out_dir = os.path.join(args.generate_path, "predx_intermediates")
        if args.save_intermediates and safe_rank() == 0:
            os.makedirs(args.intermediate_out_dir, exist_ok=True)

        for epoch in range(args.num_samples - epoch_num):
            each_sample_list = []
            print("-------------------------------------------------------------")
            print("start sample ", epoch+1+epoch_num, " epoch...")
            print("-------------------------------------------------------------")

            for index, batch in enumerate(tqdm(test_dataloader)):
                input_shape = (batch['src_input_ids'].shape[0], args.tgt_max_len, args.in_channel)
                src_input_ids = batch['src_input_ids'].to(args.device)
                src_attention_mask = batch['src_attention_mask'].to(args.device)
                model_kwargs = {'src_input_ids' : src_input_ids, 'src_attention_mask': src_attention_mask}

                if not args.save_intermediates:
                    sample = sample_fn(
                        model,
                        input_shape,
                        clip_denoised=False,
                        denoised_fn=partial(denoised_fn_round, args, emb_model.to(args.device)),
                        model_kwargs=model_kwargs,
                        top_p=-1.0,
                        interval_step=args.interval_step,
                    )

                    print("sample result shape: ", sample.shape)
                    print('decoding for e2e... ')

                    logits = logits_model.get_logits(sample)
                    cands = torch.topk(logits, k=1, dim=-1)
                    sample_id_list = cands.indices

                    print("sample control generate query: ")
                    for sample_id in sample_id_list:
                        sentence = tokenizer.decode(sample_id.squeeze())
                        each_sample_list.append(clean(sentence))
                else:
                    progressive = diffusion.p_sample_loop_progressive(
                        model,
                        input_shape,
                        clip_denoised=False,
                        denoised_fn=partial(denoised_fn_round, args, emb_model.to(args.device)),
                        model_kwargs=model_kwargs,
                        top_p=-1.0,
                        interval_step=args.interval_step,
                    )

                    reverse_indices = list(range(diffusion.num_timesteps))[::-1]
                    reverse_indices = [i for i in reverse_indices if i % args.interval_step == 0]

                    final_out = None

                    for cur_t, out in zip(reverse_indices, progressive):
                        final_out = out

                        if cur_t in save_steps and safe_rank() == 0:
                            pred_xstart_cpu = out["pred_xstart"].detach().cpu()
                            sample_cpu = out["sample"].detach().cpu()

                            decoded_pred_xstart = decode_ids_from_sample(
                                logits_model,
                                out["pred_xstart"].detach(),
                                tokenizer
                            )

                            step_record = {
                                "epoch": int(epoch + 1 + epoch_num),
                                "batch_index": int(index),
                                "timestep": int(cur_t),
                                "decoded_pred_xstart": decoded_pred_xstart,
                            }

                            base = f"epoch{epoch + 1 + epoch_num:03d}_batch{index:04d}_t{cur_t:04d}"
                            pt_path = os.path.join(args.intermediate_out_dir, base + ".pt")
                            json_path = os.path.join(args.intermediate_out_dir, base + ".json")

                            torch.save(
                                {
                                    "epoch": int(epoch + 1 + epoch_num),
                                    "batch_index": int(index),
                                    "timestep": int(cur_t),
                                    "pred_xstart": pred_xstart_cpu,
                                    "sample": sample_cpu,
                                    "decoded_pred_xstart": decoded_pred_xstart,
                                },
                                pt_path,
                            )

                            with open(json_path, "w", encoding="utf-8") as f:
                                json.dump(step_record, f, indent=2, ensure_ascii=False)

                    if final_out is None:
                        raise RuntimeError("No outputs were produced by p_sample_loop_progressive.")

                    final_sample = final_out["sample"]
                    print("sample result shape: ", final_sample.shape)
                    print('decoding for e2e... ')

                    final_decoded = decode_ids_from_sample(logits_model, final_sample.detach(), tokenizer)

                    print("sample control generate query: ")
                    for sentence in final_decoded:
                        each_sample_list.append(sentence)

            out_path = os.path.join(args.generate_path, "rank" + str(safe_rank()) + "_gen_seed_101" +
                                    "_num" + str(args.num_samples) + "_epoch" + str(epoch + 1 + epoch_num) + ".txt")
            with open(out_path, 'w') as f:
                for sentence in each_sample_list:
                    f.write(sentence + '\n')

    else:
        return NotImplementedError

def clean(sentence):
    sentence = sentence.replace('[CLS]', '')
    sentence = sentence.replace('[SEP]', '')
    sentence = sentence.replace('[PAD]', '')
    sentence = sentence.replace('[UNK]', 'unk')
    return sentence.strip()

if __name__ == "__main__":
    main()