import os
import re
import json
import torch as th
from argparse import ArgumentParser

from improved_diffusion.rounding import load_models
from improved_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
)


def parse_fname(fname):
    m = re.match(r"batch(\d+)_t(\d+)\.pt", fname)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def clean_spacing(text):
    text = text.replace(" .", ".")
    text = text.replace(" ,", ",")
    text = text.replace(" !", "!")
    text = text.replace(" ?", "?")
    text = text.replace(" ;", ";")
    text = text.replace(" :", ":")
    text = text.replace(" '", "'")
    return text.strip()


DELIM = "END START"

def split_raw_segments(text):
    parts = [clean_spacing(p) for p in text.split(DELIM)]
    return parts

def looks_complete(text):
    if not text:
        return False
    starts_ok = bool(re.match(r'^[A-Za-z0-9"\']', text))
    ends_ok = text.endswith(".") or text.endswith("!") or text.endswith("?")
    return starts_ok and ends_ok

def extract_complete_segments(text):
    parts = split_raw_segments(text)
    good = []
    for p in parts:
        if p and looks_complete(p):
            good.append(p)
    return good

def build_segment_slots(parts, n_slots=None):
    if n_slots is None:
        n_slots = len(parts)

    slots = []
    for i in range(n_slots):
        txt = parts[i] if i < len(parts) else ""
        slots.append({
            "slot_id": i,
            "text": txt,
            "is_nonempty": bool(txt),
            "looks_complete": looks_complete(txt),
            "unk_count": txt.split().count("UNK") if txt else 0,
            "char_len": len(txt),
            "token_len": len(txt.split()) if txt else 0,
        })
    return slots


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

    output = []

    for fname in files:
        batch_id, timestep = parse_fname(fname)
        path = os.path.join(args.input_dir, fname)
        obj = th.load(path, map_location="cpu")

        x = obj["pred_xstart"] if "pred_xstart" in obj else obj["sample"]
        if x.dim() == 2:
            x = x.unsqueeze(0)

        logits = model.get_logits(x)
        cands = th.topk(logits, k=1, dim=-1).indices

        decoded_samples = []
        for sample_id, seq in enumerate(cands):
            if isinstance(tokenizer, dict):
                text = " ".join([tokenizer[t.item()] for t in seq.squeeze(-1)])
            else:
                text = tokenizer.decode(seq.squeeze(-1))

            text = clean_spacing(text)

            parts = split_raw_segments(text)
            complete_segments = [p for p in parts if p and looks_complete(p)]

            decoded_samples.append(
                {
                    "sample_id": sample_id,
                    "raw_text": text,
                    "full_text": text,
                    "segments_raw": parts,
                    "num_segments_raw": len(parts),
                    "num_delimiters": max(0, len(parts) - 1),
                    "segment_slots": build_segment_slots(parts),
                    "complete_segments": complete_segments,
                    "joined_complete_text": " ".join(complete_segments),
                }
            )

        output.append(
            {
                "file": fname,
                "batch": batch_id,
                "timestep": timestep,
                "samples": decoded_samples,
            }
        )

    with open(args.output_file, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Wrote JSON decoded pred_xstart intermediates to {args.output_file}")


if __name__ == "__main__":
    main()