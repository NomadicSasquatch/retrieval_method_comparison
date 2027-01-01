
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

import numpy as np

from pathlib import Path

model_name = "arize-ai/resnet-50-fashion-mnist-quality-drift"

batch_size = 64

# Training samples in the fashionmnist dataset are dicts with PIL image objects which default colalte_fn does not convert properly
# override with preprocessing training samples into tensors
def collate_fn(batch):
    images = [sample["image"].convert("RGB") for sample in batch]
    # inputs is B X 3 X 224 X 224
    inputs = processor(images=images, return_tensors="pt")
    # print(f"Input batch shape: {inputs['pixel_values'].shape}")

    # labels is 1 X 64
    labels = torch.tensor([sample["label"] for sample in batch])
    # print(f"Input batch label shape: {labels.shape}")

    return (inputs["pixel_values"], labels)

def generate_embeddings(split: str):
    train_loader = DataLoader(dataset[split], batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"), collate_fn=collate_fn)

    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for batch_index, (pixel_values, labels) in enumerate(train_loader):
            if batch_index % 100 == 0:
                print(f"Batch Index {batch_index} / {len(train_loader)} has completed")

            pixel_values = pixel_values.to(device, non_blocking=True)
            outputs = model.resnet(pixel_values=pixel_values)

            embeddings = (outputs.pooler_output.flatten(1).cpu().numpy().astype(np.float32))
            all_embeddings.append(embeddings)
            all_labels.append(labels.numpy())

    all_embeddings = np.concatenate(all_embeddings, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    print(f"Embeddings shape: {all_embeddings.shape}")
    print(f"Labels shape: {all_labels.shape}")

    np.savez(f"data/fashion_mnist_{split}_embeddings.npz", embeddings=all_embeddings, labels=all_labels)

def main():
    global processor, model, device, dataset

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    dataset = load_dataset("zalando-datasets/fashion_mnist")

    print(dataset["train"][0])

    Path("data").mkdir(parents=True, exist_ok=True)

    train_embeddings_set = Path("data/fashion_mnist_train_embeddings.npz")
    test_embeddings_set = Path("data/fashion_mnist_test_embeddings.npz")

    if train_embeddings_set.is_file():
        print("Train split embeddings file exists already, skipping file generation.")
    else:
        print("Train split embeddings file does not exist, generating file.")
        generate_embeddings("train")

    if test_embeddings_set.is_file():
        print("Test split embeddings file exists already, skipping file generation.")
    else:
        print("Test split embeddings file does not exist, generating file.")
        generate_embeddings("test")

if __name__ == "__main__":
    main()
