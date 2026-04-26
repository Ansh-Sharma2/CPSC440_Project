import json

with open("data/model_outputs_2.json", "r") as f:
    data = json.load(f)

# num_samples = len(data[0]["samples"])

# result = [[] for _ in range(num_samples)]

# for timestep_entry in data:
#     for sample in timestep_entry["samples"]:
#         sample_id = sample["sample_id"]
#         text = sample["text"]
#         result[sample_id].append(text)

# print(len(data))
# lengths = []

# for i in range(25):#len(result[0])):
#     print(f"{i}:")
#     # print(result[0][i])
#     lengths.append(len(result[0][i].split(" ")))
#     print("\n")

# print(lengths)
# print(min(lengths), max(lengths))

sequences = dict()

for intermediate_state in data:
    for sample_number, sample in enumerate(intermediate_state["samples"]):
        for segment_number, segment in enumerate(sample["complete_segments"]):
            position = (intermediate_state["batch"], sample_number, segment_number)
            sequences[position] = sequences.get(position, []) + [segment]

print(len(sequences))
