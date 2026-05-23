from datasets import load_from_disk

dataset = load_from_disk("data/processed/mech_uspto_31k_th")

print(dataset)

dataset.push_to_hub(
    "ClemGregArLu/mech_uspsto_31k_th",
    private=False
)