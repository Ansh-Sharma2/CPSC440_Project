import os
import json
import torch as th
from argparse import ArgumentParser

from improved_diffusion.rounding import load_models
from improved_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
)





def clean_text(text):
    text = text.replace(" ,", ",")
    text = text.replace(" .", ".")
    text = text.replace(" !", "!")
    text = text.replace(" ?", "?")
    text = text.replace(" ;", ";")
    text = text.replace(" :", ":")
    text = text.replace(" -", "-")
    text = text.replace(" '", "'")

def main():
    parser = ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    args = parser.parse_args()

    config_path = os.path.join(os.path.split(args.model_path)[0], "training_args.json")
    with open(config_path, "r") as f:
        training_args = json.load(f)

    class DummyArgs:
        pass

    full_args = DummyArgs()
    for k, v in training_args.items():
        setattr(full_args, k, v)
    full_args.sigma_small = True

    model, diffusion = create_model_and_diffusion(
        **args_to_dict(full_args, model_and_diffusion_defaults().keys())
    )
    model.load_state_dict(th.load(args.model_path, map_location="cpu"))
    model.eval()

    model2, tokenizer = load_models(
        full_args.modality,
        full_args.experiment,
        full_args.model_name_or_path,
        full_args.in_channel,
        os.path.split(args.model_path)[0],
    )

    if full_args.training_mode.startswith("e2e"):
        model2.weight = th.nn.Parameter(model.word_embedding.weight.clone().cpu())

    files = sorted([f for f in os.listdir(args.input_dir) if f.endswith(".pt")])

    with open(args.output_file, "w") as fout:
        for fname in files:
            path = os.path.join(args.input_dir, fname)
            obj = th.load(path, map_location="cpu")

            x = obj["sample"]
            if x.dim() == 2:
                x = x.unsqueeze(0)

            logits = model.get_logits(x)
            cands = th.topk(logits, k=1, dim=-1).indices

            decoded = []
            for seq in cands:
                if isinstance(tokenizer, dict):
                    text = " ".join([tokenizer[t.item()] for t in seq.squeeze(-1)])
                else:
                    text = tokenizer.decode(seq.squeeze(-1))
                decoded.append(text)

                text = clean_text(text)


            fout.write(f"===== {fname} =====\n")
            for i, text in enumerate(decoded):
                fout.write(f"[sample {i}] {text}\n")
            fout.write("\n")

    print(f"Wrote decoded intermediates to {args.output_file}")


if __name__ == "__main__":
    main()