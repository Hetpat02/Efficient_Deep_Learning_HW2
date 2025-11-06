from __future__ import print_function
import os
import sys
import logging
import argparse
import time
from time import strftime
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import numpy as np
import yaml
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from vgg_cifar import vgg13

# settings
parser = argparse.ArgumentParser(description='PyTorch CIFAR10 pruning')
parser.add_argument('--epochs', type=int, default=20, metavar='N',
                    help='number of epochs to train (default: 20)')
parser.add_argument('--batch-size', type=int, default=64, metavar='N',
                    help='training batch size (default: 64)')
parser.add_argument('--seed', type=int, default=1, metavar='S',
                    help='random seed (default: 1)')
parser.add_argument('--load-model-path', type=str, default="model/cifar10_vgg13_acc_94.730.pt",
                    help='Path to pretrained model')
parser.add_argument('--sparsity-type', type=str, default='unstructured',
                    help="define sparsity_type: [unstructured, filter]")
parser.add_argument('--sparsity-method', type=str, default='omp',
                    help="define sparsity_method: [omp, imp]")
parser.add_argument('--yaml-path', type=str, default="./vgg13.yaml",
                    help='Path to yaml file')
parser.add_argument('--finetune-lr', type=float, default=0.01,
                    help='Learning rate for fine-tuning (default: 0.01)')

args = parser.parse_args()


def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.max(1, keepdim=True)[1]
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * float(correct) / float(len(test_loader.dataset))

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.4f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset), accuracy))

    return accuracy


def get_dataloaders(args):
    """
    Create train and test dataloaders for CIFAR-10 dataset.
    Applies data augmentation (padding, cropping, flipping) for training.
    """
    train_loader = torch.utils.data.DataLoader(
        datasets.CIFAR10('./data.cifar10', train=True, download=True,
                         transform=transforms.Compose([
                             transforms.Pad(4),
                             transforms.RandomCrop(32),
                             transforms.RandomHorizontalFlip(),
                             transforms.ToTensor(),
                             transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                         ])),
        batch_size=args.batch_size, shuffle=True)

    test_loader = torch.utils.data.DataLoader(
        datasets.CIFAR10('./data.cifar10', train=False, download=True,
                         transform=transforms.Compose([
                            transforms.ToTensor(),
                            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                        ])),
        batch_size=256, shuffle=False)

    return train_loader, test_loader


def read_prune_ratios_from_yaml(file_name, model):
    """
    Read user-defined layer-wise target pruning ratios from yaml file.
    """
    if not isinstance(file_name, str):
        raise Exception("filename must be a str")
    with open(file_name, "r") as stream:
        try:
            raw_dict = yaml.safe_load(stream)
            prune_ratio_dict = raw_dict['prune_ratios']

            # Get all CONV layer names from model
            model_layer_names = []
            for name, param in model.named_parameters():
                if 'features' in name and 'weight' in name and len(param.shape) == 4:
                    model_layer_names.append(name)

            # Check if yaml layer names match model layer names
            yaml_layer_names = list(prune_ratio_dict.keys())
            for layer_name in yaml_layer_names:
                if layer_name not in model_layer_names:
                    raise ValueError(f"Layer {layer_name} in YAML file does not exist in model!")

            return prune_ratio_dict

        except yaml.YAMLError as exc:
            print(exc)


def unstructured_prune(tensor: torch.Tensor, sparsity: float) -> torch.Tensor:
    """
    Implement magnitude-based unstructured pruning for weight tensor
    """
    num_elements = tensor.numel()
    num_to_prune = int(num_elements * sparsity)

    abs_tensor = torch.abs(tensor)
    threshold = torch.kthvalue(abs_tensor.view(-1), num_to_prune)[0]

    mask = (abs_tensor > threshold).float()
    tensor.data.mul_(mask)

    return mask


def filter_prune(tensor: torch.Tensor, sparsity: float) -> torch.Tensor:
    """
    Implement L2-norm-based filter pruning for weight tensor
    """
    num_filters = tensor.size(0)
    num_to_prune = int(num_filters * sparsity)

    if num_to_prune == 0:
        return torch.ones_like(tensor)
    if num_to_prune >= num_filters:
        return torch.zeros_like(tensor)

    filter_norms = torch.norm(tensor.view(num_filters, -1), p=2, dim=1)
    threshold = torch.kthvalue(filter_norms, num_to_prune)[0]

    filter_mask_1d = (filter_norms > threshold).float()
    mask = filter_mask_1d.view(-1, 1, 1, 1).expand_as(tensor)

    tensor.data.mul_(mask)

    return mask


def apply_pruning(model, prune_ratio_dict, sparsity_type, masks_dict):
    """
    Applies pruning to the model layers specified in prune_ratio_dict.
    """
    for name, param in model.named_parameters():
        if name in prune_ratio_dict:
            sparsity = prune_ratio_dict[name]
            if sparsity > 0:
                if sparsity_type == 'unstructured':
                    mask = unstructured_prune(param.data, sparsity)
                elif sparsity_type == 'filter':
                    mask = filter_prune(param.data, sparsity)
                else:
                    raise ValueError("Invalid sparsity_type")
                masks_dict[name] = mask


def test_sparsity(model, sparsity_type):
    """
    Calculates and prints the sparsity of the model.
    Only counts CONV layers.
    """
    print(f"Sparsity type is: {sparsity_type}")
    
    total_weights_all_convs = 0
    total_zeros_all_convs = 0
    total_filters_all_convs = 0
    total_empty_filters_all_convs = 0

    for name, param in model.named_parameters():
        if 'features' in name and 'weight' in name and len(param.shape) == 4:
            total_weights = param.numel()
            num_zeros = (param.data == 0).sum().item()
            
            total_weights_all_convs += total_weights
            total_zeros_all_convs += num_zeros

            if sparsity_type == "unstructured":
                print(f"(zero/total) weights of {name} is: ({num_zeros}/{total_weights}). Sparsity is: {100. * num_zeros / total_weights:.2f}%")
            
            elif sparsity_type == "filter":
                num_filters = param.size(0)
                filter_norms = torch.norm(param.data.view(num_filters, -1), p=2, dim=1)
                num_empty_filters = (filter_norms == 0).sum().item()
                
                total_filters_all_convs += num_filters
                total_empty_filters_all_convs += num_empty_filters
                print(f"(empty/total) filter of {name} is: ({num_empty_filters}/{num_filters}). filter sparsity is: {100. * num_empty_filters / num_filters:.2f}%")

    print("-" * 75)
    if sparsity_type == "unstructured":
        overall_sparsity = float(total_zeros_all_convs) / float(total_weights_all_convs)
        print(f"total number of zeros: {total_zeros_all_convs}, non-zeros: {total_weights_all_convs - total_zeros_all_convs}, overall sparsity is: {overall_sparsity:.4f}")
        return overall_sparsity
    
    elif sparsity_type == "filter":
        overall_filter_sparsity = float(total_empty_filters_all_convs) / float(total_filters_all_convs)
        print(f"total number of filters: {total_filters_all_convs}, empty-filters: {total_empty_filters_all_convs}, overall filter sparsity is: {overall_filter_sparsity:.4f}")
        return overall_filter_sparsity


def masked_retrain(model, train_loader, test_loader, device, masks_dict):
    """
    Fine-tune the pruned model while keeping pruned weights at zero.
    """
    finetune_epochs = args.epochs
    finetune_lr = args.finetune_lr

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=finetune_lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=finetune_epochs * len(train_loader), eta_min=4e-08)

    final_accuracy = 0.0
    
    # Print header once
    print("\nFine-tuning Progress:")
    print("Epoch | Average Loss | Accuracy")
    print("-" * 45)

    for epoch in range(finetune_epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            scheduler.step()

            # Apply mask to keep pruned weights at zero
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in masks_dict:
                        param.data.mul_(masks_dict[name])
        
        # Test after each epoch
        model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                test_loss += F.nll_loss(output, target, reduction='sum').item()
                pred = output.max(1, keepdim=True)[1]
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(test_loader.dataset)
        final_accuracy = 100. * float(correct) / float(len(test_loader.dataset))
        
        print(f"{epoch+1:2d}/{finetune_epochs:<2d} | {test_loss:12.4f} | {correct}/{len(test_loader.dataset)} ({final_accuracy:.4f}%)")
    
    print("-" * 45)
    return final_accuracy


def oneshot_magnitude_prune(model, sparsity_type, prune_ratio_dict, device, train_loader, test_loader):
    """
    Conduct one-shot magnitude pruning.
    """
    masks_dict = {}

    apply_pruning(model, prune_ratio_dict, sparsity_type, masks_dict)
    
    # Fine-tune the model
    final_accuracy = masked_retrain(model, train_loader, test_loader, device, masks_dict)
    
    return final_accuracy


def iterative_magnitude_prune(model, device, train_loader, test_loader, sparsity_type, final_prune_ratio_dict):
    """
    Conduct iterative magnitude pruning with at least 3 iterations.
    """
    num_iterations = 4
    masks_dict = {}
    final_accuracy = 0.0

    for i in range(num_iterations):
        current_sparsity_fraction = (i + 1) / num_iterations
        
        current_prune_ratio_dict = {name: ratio * current_sparsity_fraction 
                                    for name, ratio in final_prune_ratio_dict.items()}

        apply_pruning(model, current_prune_ratio_dict, sparsity_type, masks_dict)
        
        final_accuracy = masked_retrain(model, train_loader, test_loader, device, masks_dict)

    return final_accuracy


def prune_channels_after_filter_prune(model):
    """
    Prune channels in the next layer corresponding to pruned filters in the current layer.
    
    Questions to answer in report:
    1. After apply this function (further prune the corresponding channels), what is the change in sparsity?
    2. Will accuracy decrease, increase, or not change?
    3. Based on question 2, explain why?
    4. Can we apply this function to ResNet and get the same conclusion? Why?
    """
    conv_layer_indices = []
    for i, layer in enumerate(model.features):
        if isinstance(layer, nn.Conv2d):
            conv_layer_indices.append(i)
            
    for k in range(len(conv_layer_indices) - 1):
        current_conv_idx = conv_layer_indices[k]
        next_conv_idx = conv_layer_indices[k+1]
        
        current_conv = model.features[current_conv_idx]
        next_conv = model.features[next_conv_idx]
        
        weight = current_conv.weight.data
        num_filters = weight.size(0)
        
        filter_norms = torch.norm(weight.view(num_filters, -1), p=2, dim=1)
        pruned_filter_indices = (filter_norms == 0).nonzero(as_tuple=True)[0]

        if pruned_filter_indices.numel() > 0:
            next_weight = next_conv.weight.data
            
            in_channel_mask = torch.ones(next_weight.size(1), device=next_weight.device)
            in_channel_mask[pruned_filter_indices] = 0
            
            mask_4d = in_channel_mask.view(1, -1, 1, 1)
            next_weight.mul_(mask_4d)
            
    return model


def plot_sparsity_accuracy_comparison(results, save_path='sparsity_accuracy_comparison.png'):
    """
    Plot sparsity vs accuracy for all 4 pruned models.
    X-axis: overall sparsity ratio, Y-axis: accuracy
    """
    plt.figure(figsize=(10, 6))
    
    for result in results:
        method = result['method']
        sparsity_type = result['sparsity_type']
        sparsity = result['sparsity']
        accuracy = result['accuracy']
        
        label = f"{method.upper()}_{sparsity_type}"
        marker = 'o' if method == 'omp' else 's'
        color = 'blue' if sparsity_type == 'unstructured' else 'red'
        
        plt.scatter(sparsity * 100, accuracy, s=150, marker=marker, 
                   color=color, label=label, alpha=0.7, edgecolors='black', linewidths=2)
    
    plt.xlabel('Overall Sparsity (%)', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title('Sparsity vs Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved comparison plot to {save_path}")
    plt.close()


def plot_sparsity_mask(model, layer_name, save_path, sparsity_type):
    """
    Plot 2D sparsity mask visualization for one layer.
    Reshape 4D weights to 2D format (rows = filters, cols = channels * height * width)
    """
    # Find the layer
    weight = None
    for name, param in model.named_parameters():
        if name == layer_name:
            weight = param.data.cpu().numpy()
            break
    
    if weight is None:
        print(f"Warning: Layer {layer_name} not found!")
        return
    
    # Reshape from [out_channels, in_channels, height, width] to 2D
    out_channels = weight.shape[0]
    weight_2d = weight.reshape(out_channels, -1)
    
    # Create binary mask (1 for non-zero, 0 for zero)
    mask_2d = (weight_2d != 0).astype(float)
    
    plt.figure(figsize=(12, 8))
    plt.imshow(mask_2d, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    plt.colorbar(label='Weight Status', ticks=[0, 1])
    plt.xlabel('Weight Index (channels × height × width)', fontsize=11)
    plt.ylabel('Filter Index', fontsize=11)
    plt.title(f'Sparsity Mask for {layer_name}\n({sparsity_type} pruning)', fontsize=12, fontweight='bold')
    
    # Add custom legend
    legend_elements = [
        mpatches.Patch(facecolor='darkred', label='Pruned (Zero)'),
        mpatches.Patch(facecolor='darkgreen', label='Non-Zero')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved sparsity mask to {save_path}")
    plt.close()


def save_model_with_correct_naming(model, method, sparsity_type, sparsity, accuracy):
    """
    Save model with the exact naming format required:
    Omp_unstructured_0.80_acc_xxx.pt or Imp_filter_0.40_acc_xxx.pt
    """
    method_str = method.capitalize()
    sparsity_str = f"{sparsity:.2f}"
    accuracy_str = f"{accuracy:.2f}"
    
    filename = f"{method_str}_{sparsity_type}_{sparsity_str}_acc_{accuracy_str}.pt"
    torch.save(model.state_dict(), filename)
    print(f"\nModel saved to {filename}")
    return filename


def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Load model
    model = vgg13()
    model.load_state_dict(torch.load(args.load_model_path, map_location=device))
    if use_cuda:
        model.cuda()

    train_loader, test_loader = get_dataloaders(args)

    # Read pruning ratios from YAML
    prune_ratio_dict = read_prune_ratios_from_yaml(args.yaml_path, model)

    # Test dense model
    print("\n" + "="*75)
    print("Testing DENSE model accuracy:")
    print("="*75)
    dense_accuracy = test(model, device, test_loader)
    test_sparsity(model, args.sparsity_type)

    # Perform pruning
    print("\n" + "="*75)
    print(f"Starting {args.sparsity_method.upper()} with {args.sparsity_type} pruning")
    print("="*75)
    
    if args.sparsity_method == 'omp':
        final_accuracy = oneshot_magnitude_prune(model, args.sparsity_type, 
                                                prune_ratio_dict, device, 
                                                train_loader, test_loader)
    elif args.sparsity_method == 'imp':
        final_accuracy = iterative_magnitude_prune(model, device, train_loader, 
                                                  test_loader, args.sparsity_type, 
                                                  prune_ratio_dict)
    else:
        raise ValueError(f"Unknown sparsity method: {args.sparsity_method}")

    # Final results
    print("\n" + "="*75)
    print("FINAL RESULTS:")
    print("="*75)
    final_accuracy = test(model, device, test_loader)
    final_sparsity = test_sparsity(model, args.sparsity_type)

    # Save model with correct naming
    save_model_with_correct_naming(model, args.sparsity_method, args.sparsity_type, 
                                   final_sparsity, final_accuracy)

    # If filter pruning, test channel pruning
    if args.sparsity_type == 'filter':
        print("\n" + "="*75)
        print("Testing channel pruning after filter pruning...")
        print("="*75)
        print("Accuracy BEFORE channel pruning:")
        acc_before = test(model, device, test_loader)
        sparsity_before = test_sparsity(model, args.sparsity_type)
        
        model = prune_channels_after_filter_prune(model)
        
        print("\nAccuracy AFTER channel pruning:")
        acc_after = test(model, device, test_loader)
        sparsity_after = test_sparsity(model, args.sparsity_type)
        
        print("\n" + "="*75)
        print("CHANNEL PRUNING ANALYSIS:")
        print("="*75)
        print(f"Sparsity change: {sparsity_before:.4f} -> {sparsity_after:.4f} (Δ = {sparsity_after - sparsity_before:.4f})")
        print(f"Accuracy change: {acc_before:.2f}% -> {acc_after:.2f}% (Δ = {acc_after - acc_before:.2f}%)")
        print("="*75)


if __name__ == '__main__':
    main()