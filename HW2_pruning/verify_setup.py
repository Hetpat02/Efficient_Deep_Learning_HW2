"""
Simple helper script to verify YAML file matches the model layer names.

This addresses the requirement in read_prune_ratios_from_yaml():
"""

import torch
import yaml
from vgg_cifar import vgg13


def print_conv_layer_names():
    # Print all CONV layer names in VGG13.

    model = vgg13()
    
    for name, param in model.named_parameters():
        if 'features' in name and 'weight' in name and len(param.shape) == 4:
            print(f"  {name}: {param.shape}")
    


def verify_yaml_matches_model(yaml_path):
    """
    Check if layer names in YAML file match the real layer names in the model.
    This is exactly what the requirement asks for in read_prune_ratios_from_yaml().
    """
    
    try:
        # Load YAML
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
            prune_ratios = data['prune_ratios']
        
        # Get model layer names
        model = vgg13()
        model_layer_names = []
        for name, param in model.named_parameters():
            if 'features' in name and 'weight' in name and len(param.shape) == 4:
                model_layer_names.append(name)
        
        # Check each YAML layer name
        print("\nChecking YAML layer names against model:")
        print("-"*75)
        all_valid = True
        
        for layer_name in prune_ratios.keys():
            if layer_name in model_layer_names:
                print(f"  ✓ {layer_name} - Valid")
            else:
                print(f"  ✗ {layer_name} - NOT FOUND IN MODEL!")
                all_valid = False
        
        print("-"*75)
        if all_valid:
            print("✓ All layer names in YAML match the model!")
        else:
            print("✗ Some layer names do NOT match! Please fix your YAML file.")
        
        print("="*75)
        
    except FileNotFoundError:
        print(f"\n✗ ERROR: File '{yaml_path}' not found!")
        print("="*75)
    except KeyError:
        print(f"\n✗ ERROR: YAML file must have 'prune_ratios:' key")
        print("="*75)


def main():
    # Step 1: Show layer names
    print_conv_layer_names()
    
    # Step 2: Verify YAML files if they exist
    import os
    yaml_files = ['vgg13.yaml', 'vgg13_unstructured.yaml', 'vgg13_filter.yaml']
    
    for yaml_file in yaml_files:
        if os.path.exists(yaml_file):
            verify_yaml_matches_model(yaml_file)


if __name__ == '__main__':
    main()