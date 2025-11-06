"""
Script to generate all required plots for HW2 after training all 4 models.
Run this after you have trained all 4 models.

Usage:
    python generate_plots.py
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from vgg_cifar import vgg13

def plot_sparsity_accuracy_comparison(results, save_path='sparsity_accuracy_comparison.png'):
    """
    Requirement 4a: Plot sparsity vs accuracy for all 4 pruned models.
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
    plt.title('Sparsity vs Accuracy Comparison of Four Pruned Models', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(fontsize=10, loc='best')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved comparison plot to {save_path}")
    plt.close()


def plot_sparsity_mask(model, layer_name, save_path, title_suffix):
    """
    Requirement 4b: Plot 2D sparsity mask visualization for one layer.
    - Reshape 4D weights to 2D format
    - Each row represents all weights from the same filter
    - Number of columns = # of channels * kernel_height * kernel_width
    - Use one color for non-zero weights, another for zero/pruned weights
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
    # Each row = one filter, columns = in_channels * height * width
    out_channels = weight.shape[0]
    weight_2d = weight.reshape(out_channels, -1)
    
    # Create binary mask (1 for non-zero, 0 for zero)
    mask_2d = (weight_2d != 0).astype(float)
    
    # Calculate statistics
    total_weights = mask_2d.size
    zero_weights = np.sum(mask_2d == 0)
    sparsity = 100.0 * zero_weights / total_weights
    
    plt.figure(figsize=(14, 8))
    plt.imshow(mask_2d, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    
    # Colorbar
    cbar = plt.colorbar(label='Weight Status', ticks=[0, 1])
    cbar.ax.set_yticklabels(['Pruned (0)', 'Non-zero (1)'])
    
    plt.xlabel(f'Weight Index (in_channels × kernel_h × kernel_w = {weight_2d.shape[1]})', fontsize=11)
    plt.ylabel(f'Filter Index (total filters = {out_channels})', fontsize=11)
    plt.title(f'Sparsity Mask: {layer_name}\n{title_suffix}\nLayer Sparsity: {sparsity:.2f}%', 
              fontsize=12, fontweight='bold')
    
    # Add custom legend
    legend_elements = [
        mpatches.Patch(facecolor='darkred', label=f'Pruned/Zero ({zero_weights} weights)'),
        mpatches.Patch(facecolor='darkgreen', label=f'Non-Zero ({total_weights - zero_weights} weights)')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved sparsity mask to {save_path}")
    plt.close()


def generate_all_plots():
    """
    Generate all required plots for the homework submission.
    """
    print("="*75)
    print("Generating Required Plots for HW2")
    print("="*75)
    
    # ==================== IMPORTANT ====================
    # UPDATE THESE VALUES WITH YOUR ACTUAL RESULTS
    # Run your experiments first, then update these dictionaries
    # ===================================================
    
    # Example results - REPLACE WITH YOUR ACTUAL VALUES
    results = [
        {
            'method': 'omp',
            'sparsity_type': 'unstructured',
            'sparsity': 0.80,  # 80%
            'accuracy': 89.50,  # REPLACE with your actual accuracy
            'model_path': 'Omp_unstructured_0.80_acc_93.77.pt'  # REPLACE
        },
        {
            'method': 'imp',
            'sparsity_type': 'unstructured',
            'sparsity': 0.80,  # 80%
            'accuracy': 90.20,  # REPLACE with your actual accuracy
            'model_path': 'Imp_unstructured_0.80_acc_93.51.pt'  # REPLACE
        },
        {
            'method': 'omp',
            'sparsity_type': 'filter',
            'sparsity': 0.40,  # 40%
            'accuracy': 91.00,  # REPLACE with your actual accuracy
            'model_path': 'Omp_filter_0.41_acc_93.03.pt'  # REPLACE
        },
        {
            'method': 'imp',
            'sparsity_type': 'filter',
            'sparsity': 0.40,  # 40%
            'accuracy': 91.80,  # REPLACE with your actual accuracy
            'model_path': 'Imp_filter_0.41_acc_93.19.pt'  # REPLACE
        }
    ]
    
    # Generate Figure 1: Sparsity vs Accuracy Comparison (Requirement 4a)
    print("\n[1/5] Generating sparsity vs accuracy comparison plot...")
    plot_sparsity_accuracy_comparison(results, 'figure_1_sparsity_accuracy_comparison.png')
    
    # Generate Figures 2-5: Sparsity Masks (Requirement 4b)
    # Using features.14.weight (256 filters, middle layer - good for visualization)
    print("\n[2/5] Generating sparsity mask for OMP Unstructured...")
    model = vgg13()
    model.load_state_dict(torch.load(results[0]['model_path'], map_location='cpu'))
    plot_sparsity_mask(model, 'features.14.weight', 
                      'figure_2_omp_unstructured_mask.png',
                      'OMP Unstructured 80%')
    
    print("\n[3/5] Generating sparsity mask for IMP Unstructured...")
    model = vgg13()
    model.load_state_dict(torch.load(results[1]['model_path'], map_location='cpu'))
    plot_sparsity_mask(model, 'features.14.weight', 
                      'figure_3_imp_unstructured_mask.png',
                      'IMP Unstructured 80%')
    
    print("\n[4/5] Generating sparsity mask for OMP Filter...")
    model = vgg13()
    model.load_state_dict(torch.load(results[2]['model_path'], map_location='cpu'))
    plot_sparsity_mask(model, 'features.14.weight', 
                      'figure_4_omp_filter_mask.png',
                      'OMP Filter 40%')
    
    print("\n[5/5] Generating sparsity mask for IMP Filter...")
    model = vgg13()
    model.load_state_dict(torch.load(results[3]['model_path'], map_location='cpu'))
    plot_sparsity_mask(model, 'features.14.weight', 
                      'figure_5_imp_filter_mask.png',
                      'IMP Filter 40%')
    
    print("\n" + "="*75)
    print("✓ All plots generated successfully!")
    print("="*75)
    print("\nGenerated files:")
    print("  1. figure_1_sparsity_accuracy_comparison.png")
    print("  2. figure_2_omp_unstructured_mask.png")
    print("  3. figure_3_imp_unstructured_mask.png")
    print("  4. figure_4_omp_filter_mask.png")
    print("  5. figure_5_imp_filter_mask.png")
    print("\nInclude these figures in your report!")
    print("="*75)


if __name__ == '__main__':
    print("\n" + "="*75)
    print("IMPORTANT: Before running this script, make sure to:")
    print("  1. Train all 4 models using main.py")
    print("  2. Update the 'results' list in this script with your actual:")
    print("     - Accuracies")
    print("     - Model file paths")
    print("  3. Ensure all 4 model .pt files are in the current directory")
    print("="*75)
    
    response = input("\nHave you updated the results and model paths? (yes/no): ")
    if response.lower() in ['yes', 'y']:
        generate_all_plots()
    else:
        print("\nPlease update the 'results' list in generate_plots.py first!")
        print("Then run this script again.")