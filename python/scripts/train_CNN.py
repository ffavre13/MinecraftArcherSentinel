import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scripts.constantes import CLASS_ENTITIES, EPOCH, SEED, TEST_RATIO, WAIT_LIMIT
from scripts.utils import CNN, CustomLoss
from tqdm import tqdm


def evaluate_model(model, test_loader, loss_function):
    """
    Compute the test loss
    """
    model.eval()

    test_loss = 0.0
    test_bce_loss = 0.0
    test_ciou_loss = 0.0
    test_mse_loss = 0.0
    for inputs, labels in test_loader:
        with torch.no_grad():
            outputs = model(inputs)
            loss, losses = loss_function(outputs, labels)

            test_loss += loss.item() * inputs.size(0)
            test_bce_loss += losses["bce"].item() * inputs.size(0)
            test_ciou_loss += losses["ciou"].item() * inputs.size(0)
            test_mse_loss += losses["mse"].item() * inputs.size(0)

    return (
        test_loss / len(test_loader.dataset),
        test_bce_loss / len(test_loader.dataset),
        test_ciou_loss / len(test_loader.dataset),
        test_mse_loss / len(test_loader.dataset),
    )


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Setup data
    label_path = []
    image_path = []
    for label in Path("frames/data_" + CLASS_ENTITIES[0]).glob("*/label.npy"):
        label_path.append(label)
        image_path.append(label.parent / "before.png")

    image_data = np.array([np.array(Image.open(image)) for image in image_path])
    label_data = np.array([np.load(label) for label in label_path])

    # Shuffle the data
    shuffle_index = np.random.permutation(len(image_data))
    image_data = image_data[shuffle_index]
    label_data = label_data[shuffle_index]

    # Split train/test
    split_index = int(len(image_data) * TEST_RATIO)

    X_test = image_data[0:split_index]
    X_train = image_data[split_index:]

    y_test = label_data[0:split_index]
    y_train = label_data[split_index:]

    # Flip train data (Data augmentation)
    X_train = np.concatenate([X_train, np.flip(X_train, axis=2)])
    y_train_flip = np.flip(y_train.copy(), axis=2)
    y_train_flip[:, :, :, 1] = 1 - y_train_flip[:, :, :, 1]
    y_train = np.concatenate([y_train, y_train_flip])

    # Create the tensor for the trainning
    X_test = torch.FloatTensor(X_test)
    X_train = torch.FloatTensor(X_train)

    y_test = torch.FloatTensor(y_test)
    y_train = torch.FloatTensor(y_train)

    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)

    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset, batch_size=32, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=32)

    # Model configuration
    model = CNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = CustomLoss()

    # Train model
    train_losses = []
    train_bce_losses = []
    train_ciou_losses = []
    train_mse_losses = []

    test_losses = []
    test_bce_losses = []
    test_ciou_losses = []
    test_mse_losses = []

    best_model = None
    best_test_loss = 999
    wait_limit = WAIT_LIMIT
    for epoch in tqdm(range(EPOCH)):
        if wait_limit == 0:
            print("[INFO] - Early stop")
            break

        model.train()
        epoch_loss = 0.0
        epoch_loss_bce = 0.0
        epoch_loss_ciou = 0.0
        epoch_loss_mse = 0.0
        for inputs, labels in tqdm(train_loader):
            # Put gradient to zero
            optimizer.zero_grad()

            # Predict the target position
            outputs = model(inputs)
            # Evaluate the prediction
            loss, losses = loss_function(outputs, labels)

            # Calculate the gradient
            loss.backward()
            # Update weights
            optimizer.step()

            # Save loss data
            epoch_loss += loss.item() * inputs.size(0)
            epoch_loss_bce += losses["bce"].item() * inputs.size(0)
            epoch_loss_ciou += losses["ciou"].item() * inputs.size(0)
            epoch_loss_mse += losses["mse"].item() * inputs.size(0)

        # Save train loss data for graph
        train_losses.append(epoch_loss / len(train_loader.dataset))
        train_bce_losses.append(epoch_loss_bce / len(train_loader.dataset))
        train_ciou_losses.append(epoch_loss_ciou / len(train_loader.dataset))
        train_mse_losses.append(epoch_loss_mse / len(train_loader.dataset))

        # Evaluate the model
        test_loss, test_bce_loss, test_ciou_loss, test_mse_loss = evaluate_model(
            model, test_loader, loss_function
        )

        # Save test loss data for graph
        test_losses.append(test_loss)
        test_bce_losses.append(test_bce_loss)
        test_ciou_losses.append(test_ciou_loss)
        test_mse_losses.append(test_mse_loss)

        # Save the best model if the model as improve
        if best_test_loss > test_loss:
            best_test_loss = test_loss
            best_model = copy.deepcopy(model.state_dict())
            wait_limit = WAIT_LIMIT
        else:
            wait_limit -= 1

    # Plot train/test loss
    plt.subplot(2, 2, 1)
    plt.plot(train_losses, label="Training loss")
    plt.plot(test_losses, label="Test loss")
    plt.ylim(0, 3)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train and test loss over time")
    plt.legend()
    plt.subplot(2, 2, 2)
    plt.plot(train_bce_losses, label="Training loss")
    plt.plot(test_bce_losses, label="Test loss")
    plt.ylim(0, 3)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train and test bce loss over time")
    plt.legend()
    plt.subplot(2, 2, 3)
    plt.plot(train_ciou_losses, label="Training loss")
    plt.plot(test_ciou_losses, label="Test loss")
    plt.ylim(0, 3)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train and test ciou loss over time")
    plt.legend()
    plt.subplot(2, 2, 4)
    plt.plot(train_mse_losses, label="Training loss")
    plt.plot(test_mse_losses, label="Test loss")
    plt.ylim(0, 0.5)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train and test mse loss over time")
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/target_detector_" + CLASS_ENTITIES[0] + ".png")
    torch.save(best_model, "models/target_detector_" + CLASS_ENTITIES[0] + ".pt")


if __name__ == "__main__":
    main()
