import argparse
import os
import json

import numpy as np
import torch as th
import torch.distributed as dist
from transformers import set_seed
from functools import partial

from improved_diffusion.rounding import load_models, load_tokenizer
from improved_diffusion.test_util import get_weights, denoised_fn_round
from improved_diffusion import dist_util, logger
from improved_diffusion.script_util import (
    NUM_CLASSES,
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)


def main():
    set_seed(101)
    args = create_argparser().parse_args()

    dist_util.setup_dist()
    logger.configure()

    config_path = os.path.join(os.path.split(args.model_path)[0], "training_args.json")
    print(config_path)
    with open(config_path, "r") as f:
        training_args = json.load(f)

    training_args["batch_size"] = args.batch_size
    args.__dict__.update(training_args)
    args.sigma_small = True

    if isinstance(args.save_steps, str):
        args.save_steps = [int(x.strip()) for x in args.save_steps.split(",") if x.strip()]

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )

    model.to(dist_util.dev())
    model.eval()

    model2, tokenizer = load_models(
        args.modality,
        args.experiment,
        args.model_name_or_path,
        args.in_channel,
        os.path.split(args.model_path)[0],
    )

    if args.training_mode.startswith("e2e"):
        print("e2e, load the right model embeddings", "*" * 80)
        model2.weight = th.nn.Parameter(model.word_embedding.weight.clone().cpu())

    model3 = get_weights(model2, args)

    logger.log("sampling pred_xstart intermediates...")

    sample_fn = (
        diffusion.p_sample_loop_progressive
        if not args.use_ddim
        else diffusion.ddim_sample_loop_progressive
    )

    saved_batches = 0
    all_final_predx = []

    os.makedirs(args.out_dir, exist_ok=True)

    while saved_batches * args.batch_size < args.num_samples:
        model_kwargs = {}

        if args.class_cond:
            classes = th.randint(
                low=0, high=NUM_CLASSES, size=(args.batch_size,), device=dist_util.dev()
            )
            model_kwargs["y"] = classes

        if args.model_arch == "1d-unet":
            sample_shape = (args.batch_size, args.in_channel, args.image_size ** 2)
        else:
            sample_shape = (args.batch_size, args.image_size ** 2, args.in_channel)

        model_base_name = (
            os.path.basename(os.path.split(args.model_path)[0])
            + f".{os.path.split(args.model_path)[1]}"
        )
        inter_dir = os.path.join(args.out_dir, f"{model_base_name}.predx_intermediates")
        os.makedirs(inter_dir, exist_ok=True)

        save_steps = set(args.save_steps)

        progressive = sample_fn(
            model,
            sample_shape,
            clip_denoised=args.clip_denoised,
            denoised_fn=partial(denoised_fn_round, args, model3.cuda())
            if args.clamp == "clamp"
            else None,
            model_kwargs=model_kwargs,
            top_p=args.top_p,
        )

        reverse_indices = list(range(args.diffusion_steps))[::-1]

        last_predx = None

        for cur_t, out in zip(reverse_indices, progressive):
            pred_xstart = out["pred_xstart"]
            sample = out["sample"]

            if args.model_arch == "1d-unet":
                pred_xstart = pred_xstart.permute(0, 2, 1)
                sample = sample.permute(0, 2, 1)

            last_predx = pred_xstart.detach().cpu()

            if cur_t in save_steps and dist.get_rank() == 0:
                th.save(
                    {
                        "pred_xstart": pred_xstart.detach().cpu(),
                        "sample": sample.detach().cpu(),
                        "timestep": int(cur_t),
                        "batch_id": int(saved_batches),
                    },
                    os.path.join(inter_dir, f"batch{saved_batches:03d}_t{cur_t:04d}.pt"),
                )

        if dist.get_rank() == 0 and last_predx is not None:
            all_final_predx.append(last_predx.numpy())

        saved_batches += 1
        logger.log(f"created {saved_batches * args.batch_size} samples")

    if dist.get_rank() == 0:
        arr = np.concatenate(all_final_predx, axis=0)
        arr = arr[: args.num_samples]

        out_npz = os.path.join(
            args.out_dir, f"{model_base_name}.predx_final.samples_{args.top_p}.npz"
        )
        np.savez(out_npz, arr)
        print(f"saved final pred_xstart array to {out_npz}")

    dist.barrier()
    logger.log("pred_xstart intermediate sampling complete")


def create_argparser():
    defaults = dict(
        clip_denoised=False,
        num_samples=20,
        batch_size=5,
        use_ddim=False,
        mbr_sample=1,
        model_path="",
        model_arch="conv-unet",
        verbose="yes",
        out_dir="diffusion_lm/improved_diffusion/out_gen",
        save_steps="0,1,5,10,25,50,100,200,300,400,500,600,700,800,900,1000,1100,1200,1300,1400,1500,1600,1700,1800,1900",
    )
    text_defaults = dict(
        modality="text",
        dataset_name="wikitext",
        dataset_config_name="wikitext-2-raw-v1",
        model_name_or_path="predictability/diff_models/compress_e=5_b=60_m=gpt2_wikitext-103-raw-v1_None",
        experiment="gpt2_pre_compress",
        model_arch="trans-unet",
        preprocessing_num_workers=1,
        emb_scale_factor=1.0,
        top_p=-1.0,
        split="valid",
        clamp="clamp",
    )
    defaults.update(model_and_diffusion_defaults())
    defaults.update(text_defaults)

    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()